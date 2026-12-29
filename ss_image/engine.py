#!/usr/bin/env python3
"""
SS-Image 1.0 — Ultra-Light Local HD Image Generation Engine for Apple Silicon / Low-RAM Machines.
Pipeline: Z-Image-Turbo Q4 (4-bit MLX, FP16 compute) -> YuNet + GFPGAN v1.4 ONNX -> 2x Lanczos HD.
"""
from __future__ import annotations

import gc
import json
import pathlib
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import mlx.core as mx
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.z_image.variants.z_image import ZImage

from .face_restorer import restore_and_upscale


def load_zimage_q4(use_fp16: bool = True):
    cp = mx.float16 if use_fp16 else None
    model = ZImage(quantize=4, model_config=ModelConfig.z_image_turbo(), compute_precision=cp)
    disk_gb = 5.903
    hub = pathlib.Path.home() / ".cache/huggingface/hub/models--mflux-community--z-image-turbo-mflux-q4/snapshots"
    if hub.exists():
        snaps = list(hub.iterdir())
        if snaps:
            disk_gb = round(sum(f.stat().st_size for f in snaps[0].rglob("*") if f.is_file()) / 1e9, 3)
    return model, disk_gb


def run_with_model(
    model,
    disk_gb: float,
    prompt: str,
    out_path: str,
    width: int = 640,
    height: int = 640,
    steps: int = 6,
    seed: int = 42,
    enhance: bool = True,
    upscale: float = 2.0,
    load_sec: float = 0.0,
    image_path: str | None = None,
    image_strength: float | None = None,
) -> dict:
    mx.reset_peak_memory()
    t_gen0 = time.time()
    gen_kw = dict(seed=seed, prompt=prompt, num_inference_steps=steps, height=height, width=width)
    if image_path:
        gen_kw["image_path"] = str(image_path)
        if image_strength is not None:
            gen_kw["image_strength"] = float(image_strength)
    gen = model.generate_image(**gen_kw)
    gen_sec = round(time.time() - t_gen0, 2)
    peak_gb = round(mx.get_peak_memory() / 1e9, 3)

    pil_img = gen.image if hasattr(gen, "image") else gen
    del gen
    mx.clear_cache()

    filter_ms = 0
    faces_restored = 0
    if enhance:
        pil_img, filter_ms, faces_restored = restore_and_upscale(pil_img, upscale=upscale, face_weight=0.55)

    t_save0 = time.time()
    out_p = pathlib.Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pil_img.save(str(out_p), format="PNG", compress_level=1)
    save_ms = int(round((time.time() - t_save0) * 1000))
    mx.clear_cache()

    return {
        "ok": True,
        "model": "SS-Image 1.0 (Z-Image-Turbo Q4 FP16)",
        "output": str(out_p),
        "gen_width": width,
        "gen_height": height,
        "width": pil_img.width,
        "height": pil_img.height,
        "steps": steps,
        "seed": seed,
        "disk_gb": disk_gb,
        "load_sec": load_sec,
        "gen_sec": gen_sec,
        "filter_ms": filter_ms,
        "save_ms": save_ms,
        "faces_restored": faces_restored,
        "enhanced": enhance,
        "peak_ram_gb": peak_gb,
    }


def generate_one(
    prompt: str,
    out_path: str,
    width: int = 640,
    height: int = 640,
    steps: int = 6,
    seed: int = 42,
    enhance: bool = True,
    upscale: float = 2.0,
    image_path: str | None = None,
    image_strength: float | None = None,
) -> dict:
    t0 = time.time()
    model, disk_gb = load_zimage_q4(use_fp16=True)
    load_sec = round(time.time() - t0, 2)
    res = run_with_model(
        model, disk_gb, prompt, out_path, width, height, steps, seed,
        enhance=enhance, upscale=upscale, load_sec=load_sec,
        image_path=image_path, image_strength=image_strength,
    )
    del model
    gc.collect()
    mx.clear_cache()
    return res


class WarmModelState:
    """Keeps Q4 weights resident in RAM across requests (0s reload) and auto-unloads after idle timeout."""

    def __init__(self, idle_unload_sec: int = 600):
        self.lock = threading.Lock()
        self.model = None
        self.disk_gb = 0.0
        self.last_used = 0.0
        self.idle_unload_sec = idle_unload_sec

    def ensure_loaded(self):
        if self.model is not None:
            self.last_used = time.time()
            return self.model, self.disk_gb, 0.0
        t0 = time.time()
        self.model, self.disk_gb = load_zimage_q4(use_fp16=True)
        self.last_used = time.time()
        return self.model, self.disk_gb, round(time.time() - t0, 2)

    def maybe_unload_idle(self):
        with self.lock:
            if self.model is not None and (time.time() - self.last_used) > self.idle_unload_sec:
                del self.model
                self.model = None
                gc.collect()
                mx.clear_cache()


def serve_worker(port: int = 8791, host: str = "127.0.0.1", idle_unload_sec: int = 600) -> None:
    state = WarmModelState(idle_unload_sec=idle_unload_sec)

    def _reaper():
        while True:
            time.sleep(60)
            state.maybe_unload_idle()

    threading.Thread(target=_reaper, daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, payload: dict):
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            clean_path = self.path.split("?", 1)[0]
            if clean_path in ("/", "/index.html"):
                ui_file = pathlib.Path(__file__).resolve().parent.parent / "ui" / "index.html"
                if ui_file.exists():
                    raw = ui_file.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
            if clean_path.startswith("/outputs/"):
                fname = pathlib.Path(clean_path).name
                img_f = pathlib.Path.cwd() / "outputs" / fname
                if img_f.exists() and img_f.is_file():
                    raw = img_f.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
            if clean_path == "/health":
                self._send_json(200, {"ok": True, "loaded": state.model is not None, "model": "SS-Image 1.0"})
                return
            self._send_json(404, {"ok": False})

        def do_POST(self):
            if self.path != "/generate":
                self._send_json(404, {"ok": False})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                out_req = str(body.get("output", "")).strip()
                if not out_req:
                    fname = f"ss_{int(time.time())}_{int(body.get('seed', 42))}.png"
                    out_req = str(pathlib.Path.cwd() / "outputs" / fname)
                    rel_url = f"/outputs/{fname}"
                else:
                    rel_url = f"/outputs/{pathlib.Path(out_req).name}"
                with state.lock:
                    model, disk_gb, load_sec = state.ensure_loaded()
                    res = run_with_model(
                        model,
                        disk_gb,
                        prompt=str(body.get("prompt", "")).strip(),
                        out_path=out_req,
                        width=int(body.get("width", 640)),
                        height=int(body.get("height", 640)),
                        steps=int(body.get("steps", 6)),
                        seed=int(body.get("seed", 42)),
                        enhance=bool(body.get("enhance", True)),
                        upscale=float(body.get("upscale", 2.0)),
                        load_sec=load_sec,
                        image_path=body.get("image_path") or None,
                        image_strength=body.get("image_strength"),
                    )
                    res["url"] = rel_url
                    state.last_used = time.time()
                self._send_json(200, res)
            except Exception as e:
                self._send_json(500, {"ok": False, "error": str(e)})

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"[SS-Image 1.0] Warm HTTP Worker listening on http://{host}:{port}", flush=True)
    server.serve_forever()
