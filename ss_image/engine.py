#!/usr/bin/env python3
"""
SS-Image 1.0 — Cross-Platform Ultra-Light Local HD AI Image Generation Engine (0 VND Offline).
Auto-selects optimal backend:
  - macOS Apple Silicon (arm64): MLX + mflux (Z-Image-Turbo Q4 4-bit, FP16 compute)
  - Windows / Linux (NVIDIA CUDA / CPU): PyTorch + Diffusers (SDXL-Turbo / Z-Image FP16 + CPU offload)
Shared HD Post-Processing: Lanczos 2x (Y-Channel) + YuNet + GFPGAN v1.4 ONNX (Umeyama 5-pt).
"""
from __future__ import annotations

import gc
import json
import os
import pathlib
import platform
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .face_restorer import restore_and_upscale


def detect_backend() -> str:
    forced = os.environ.get("SS_IMAGE_BACKEND", "").strip().lower()
    if forced in ("mlx", "diffusers"):
        return forced
    if platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        return "mlx"
    return "diffusers"


def _load_mlx_model(use_fp16: bool = True):
    import mlx.core as mx  # type: ignore
    from mflux.models.common.config.model_config import ModelConfig  # type: ignore
    from mflux.models.z_image.variants.z_image import ZImage  # type: ignore

    cp = mx.float16 if use_fp16 else None
    model = ZImage(quantize=4, model_config=ModelConfig.z_image_turbo(), compute_precision=cp)
    disk_gb = 5.903
    hub = pathlib.Path.home() / ".cache/huggingface/hub/models--mflux-community--z-image-turbo-mflux-q4/snapshots"
    if hub.exists():
        snaps = list(hub.iterdir())
        if snaps:
            disk_gb = round(sum(f.stat().st_size for f in snaps[0].rglob("*") if f.is_file()) / 1e9, 3)
    return {"kind": "mlx", "model": model, "disk_gb": disk_gb}


def _load_diffusers_model():
    import torch  # type: ignore
    from diffusers import AutoPipelineForText2Image  # type: ignore

    has_cuda = torch.cuda.is_available()
    # Low-disk / CPU machines default to sd-turbo fp16 (~1.7 GB disk, fits in <3 GB free space!)
    # CUDA GPUs default to sdxl-turbo fp16 (~6.5 GB disk)
    default_repo = "stabilityai/sdxl-turbo" if has_cuda else "stabilityai/sd-turbo"
    repo_id = os.environ.get("SS_IMAGE_DIFFUSERS_REPO", default_repo)
    disk_gb = 6.5 if "sdxl" in repo_id.lower() else 1.75

    pipe = AutoPipelineForText2Image.from_pretrained(
        repo_id,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    )
    if has_cuda:
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing("auto")
        if hasattr(pipe, "vae"):
            if hasattr(pipe.vae, "enable_slicing"):
                pipe.vae.enable_slicing()
            if hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
        pipe.enable_model_cpu_offload()
    else:
        # Optimize for low-RAM Windows/Linux CPU: max attention slicing + VAE slicing + balanced threads
        torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing("max")
        if hasattr(pipe, "vae"):
            if hasattr(pipe.vae, "enable_slicing"):
                pipe.vae.enable_slicing()
            if hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
        pipe.to("cpu", dtype=torch.float32)
    return {"kind": "diffusers", "model": pipe, "disk_gb": disk_gb, "device": "cuda" if has_cuda else "cpu", "repo": repo_id}


def load_engine():
    backend = detect_backend()
    if backend == "mlx":
        return _load_mlx_model(use_fp16=True)
    return _load_diffusers_model()


def _unload_engine(eng: dict | None):
    if not eng:
        return
    kind = eng.get("kind")
    eng.clear()
    gc.collect()
    if kind == "mlx":
        try:
            import mlx.core as mx  # type: ignore
            mx.clear_cache()
        except Exception:
            pass
    elif kind == "diffusers":
        try:
            import torch  # type: ignore
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def run_with_engine(
    eng: dict,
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
    kind = eng["kind"]
    model = eng["model"]
    disk_gb = eng["disk_gb"]
    t_gen0 = time.time()
    peak_gb = 0.0

    if kind == "mlx":
        import mlx.core as mx  # type: ignore
        mx.reset_peak_memory()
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
        model_label = "SS-Image 1.0 (MLX Z-Image-Turbo Q4 FP16)"
    else:
        import torch  # type: ignore
        dev = eng.get("device", "cpu")
        repo_low = eng.get("repo", "").lower()
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        # sd-turbo is natively trained at 512px (faster & sharper on CPU); sdxl-turbo handles 640px+
        gen_w, gen_h = int(width), int(height)
        if "sd-turbo" in repo_low and max(gen_w, gen_h) > 512:
            ratio = 512.0 / float(max(gen_w, gen_h))
            gen_w = max(256, int(round(gen_w * ratio / 64.0)) * 64)
            gen_h = max(256, int(round(gen_h * ratio / 64.0)) * 64)
        eff_steps = max(1, min(int(steps), 4)) if "turbo" in repo_low else int(steps)
        with torch.inference_mode():
            out = model(
                prompt=prompt,
                width=gen_w,
                height=gen_h,
                num_inference_steps=eff_steps,
                guidance_scale=0.0 if "turbo" in repo_low else 5.0,
                generator=gen,
            )
        pil_img = out.images[0]
        gen_sec = round(time.time() - t_gen0, 2)
        if dev == "cuda":
            peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3)
            torch.cuda.empty_cache()
        model_label = f"SS-Image 1.0 (Diffusers {eng.get('repo')} · {dev.upper()})"

    filter_ms = 0
    faces_restored = 0
    if enhance:
        pil_img, filter_ms, faces_restored = restore_and_upscale(pil_img, upscale=upscale, face_weight=0.55)

    t_save0 = time.time()
    out_p = pathlib.Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pil_img.save(str(out_p), format="PNG", compress_level=1)
    save_ms = int(round((time.time() - t_save0) * 1000))

    return {
        "ok": True,
        "backend": kind,
        "model": model_label,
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
    eng = load_engine()
    load_sec = round(time.time() - t0, 2)
    res = run_with_engine(
        eng, prompt, out_path, width, height, steps, seed,
        enhance=enhance, upscale=upscale, load_sec=load_sec,
        image_path=image_path, image_strength=image_strength,
    )
    _unload_engine(eng)
    return res


class WarmModelState:
    """Keeps model resident in RAM/VRAM across requests (0s reload) and auto-unloads after idle timeout."""

    def __init__(self, idle_unload_sec: int = 600):
        self.lock = threading.Lock()
        self.eng: dict | None = None
        self.last_used = 0.0
        self.idle_unload_sec = idle_unload_sec

    def ensure_loaded(self):
        if self.eng is not None:
            self.last_used = time.time()
            return self.eng, 0.0
        t0 = time.time()
        self.eng = load_engine()
        self.last_used = time.time()
        return self.eng, round(time.time() - t0, 2)

    def maybe_unload_idle(self):
        with self.lock:
            if self.eng is not None and (time.time() - self.last_used) > self.idle_unload_sec:
                _unload_engine(self.eng)
                self.eng = None


def serve_worker(port: int = 8791, host: str = "127.0.0.1", idle_unload_sec: int = 600) -> None:
    state = WarmModelState(idle_unload_sec=idle_unload_sec)
    backend_name = detect_backend()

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
                self._send_json(200, {"ok": True, "loaded": state.eng is not None, "backend": backend_name, "model": "SS-Image 1.0"})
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
                    eng, load_sec = state.ensure_loaded()
                    res = run_with_engine(
                        eng,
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
    print(f"[SS-Image 1.0] Warm HTTP Worker ({backend_name}) listening on http://{host}:{port}", flush=True)
    server.serve_forever()
