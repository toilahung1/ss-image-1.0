#!/usr/bin/env python3
"""
Clean local Face Restoration + Natural HD Upscaler (YuNet + GFPGAN v1.4 ONNX).
Zero legacy basicsr/facexlib dependencies. Fast (~1-2s on Apple Silicon / CPU).
Auto-downloads ONNX weights into ~/.cache/ss-image/models on first run.
"""
from __future__ import annotations

import os
import pathlib
import time
import urllib.request
from typing import Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFilter

CACHE_DIR = pathlib.Path(os.environ.get("SS_IMAGE_CACHE_DIR", pathlib.Path.home() / ".cache" / "ss-image" / "models"))
YUNET_PATH = CACHE_DIR / "face_detection_yunet_2023mar.onnx"
GFPGAN_PATH = CACHE_DIR / "gfpgan_1.4.onnx"

YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
GFPGAN_URL = "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx"

# Standard FFHQ 512x512 5-point alignment template
_FFHQ_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)

_GFPGAN_SESS: Optional[ort.InferenceSession] = None
_GFPGAN_IN_NAME: str = "input"
_FEATHER_MASK: Optional[np.ndarray] = None


def _ensure_file(path: pathlib.Path, url: str) -> pathlib.Path:
    if path.exists() and path.stat().st_size > 10_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".downloading")
    print(f"[SS-Image] Downloading {path.name} ...", flush=True)
    urllib.request.urlretrieve(url, str(tmp))
    tmp.replace(path)
    return path


def _get_gfpgan() -> Optional[ort.InferenceSession]:
    global _GFPGAN_SESS, _GFPGAN_IN_NAME
    if _GFPGAN_SESS is not None:
        return _GFPGAN_SESS
    try:
        _ensure_file(GFPGAN_PATH, GFPGAN_URL)
    except Exception:
        return None
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _GFPGAN_SESS = ort.InferenceSession(str(GFPGAN_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
    _GFPGAN_IN_NAME = _GFPGAN_SESS.get_inputs()[0].name
    return _GFPGAN_SESS


def _get_feather_mask() -> np.ndarray:
    global _FEATHER_MASK
    if _FEATHER_MASK is None:
        mask = np.zeros((512, 512), dtype=np.float32)
        cv2.ellipse(mask, (256, 260), (190, 210), 0, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (61, 61), 26)
        _FEATHER_MASK = mask[..., None]
    return _FEATHER_MASK


def _estimate_similarity_5pt(src: np.ndarray, dst: np.ndarray) -> Optional[np.ndarray]:
    """Stable least-squares (Umeyama) 2D similarity transform for 5 landmarks (no LMEDS eye tilt)."""
    src_m = src.mean(axis=0)
    dst_m = dst.mean(axis=0)
    src_c = src - src_m
    dst_c = dst - dst_m
    var = float(np.sum(src_c ** 2))
    if var < 1e-6:
        return None
    cov = (dst_c.T @ src_c) / len(src)
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2, dtype=np.float32)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[1] = -1.0
    r = u @ np.diag(d) @ vt
    scale = float(np.sum(s * d)) / (var / len(src))
    t = dst_m - scale * (r @ src_m)
    m = np.zeros((2, 3), dtype=np.float32)
    m[:, :2] = scale * r
    m[:, 2] = t
    return m


def _is_frontal_enough(pts: np.ndarray, bw: float) -> bool:
    """Skip extreme side profiles where 5-point FFHQ warp distorts eyes."""
    le, re, nose = pts[0], pts[1], pts[2]
    eye_dist = float(np.linalg.norm(re - le))
    if eye_dist < max(16.0, bw * 0.22):
        return False
    ex_min, ex_max = min(float(le[0]), float(re[0])), max(float(le[0]), float(re[0]))
    margin = eye_dist * 0.18
    return (ex_min - margin) <= float(nose[0]) <= (ex_max + margin)


def _detect_faces(bgr: np.ndarray, score_thresh: float = 0.78) -> np.ndarray:
    try:
        _ensure_file(YUNET_PATH, YUNET_URL)
    except Exception:
        return np.empty((0, 15), dtype=np.float32)
    h, w = bgr.shape[:2]
    detector = cv2.FaceDetectorYN.create(
        str(YUNET_PATH), "", (w, h), score_threshold=score_thresh, nms_threshold=0.3, top_k=20
    )
    _, faces = detector.detect(bgr)
    if faces is None:
        return np.empty((0, 15), dtype=np.float32)
    return faces


def _restore_crop_512(sess: ort.InferenceSession, crop_rgb: np.ndarray) -> np.ndarray:
    inp = (crop_rgb.astype(np.float32) / 127.5) - 1.0
    inp = np.transpose(inp, (2, 0, 1))[None, ...]  # NCHW
    out = sess.run(None, {_GFPGAN_IN_NAME: inp})[0][0]
    out = np.clip((np.transpose(out, (1, 2, 0)) + 1.0) * 127.5, 0.0, 255.0)
    return out.astype(np.uint8)


def restore_and_upscale(
    pil_img: Image.Image,
    upscale: float = 2.0,
    face_weight: float = 0.55,
) -> Tuple[Image.Image, int, int]:
    """
    Upscale image cleanly with Lanczos + Y-channel unsharp mask and restore all detected faces via GFPGAN v1.4.
    Returns (enhanced_pil, elapsed_ms, num_faces_restored).
    """
    t0 = time.time()
    src = pil_img.convert("RGB")
    scale = max(1.0, float(upscale or 1.0))
    tw, th = int(round(src.width * scale)), int(round(src.height * scale))
    up_img = src.resize((tw, th), Image.Resampling.LANCZOS) if (tw, th) != src.size else src

    # Luminance-only detail crispness for hair/clothing/background (prevents color halo)
    ycbcr = up_img.convert("YCbCr")
    y_ch, cb_ch, cr_ch = ycbcr.split()
    y_ch = y_ch.filter(ImageFilter.UnsharpMask(radius=1.1, percent=38, threshold=3))
    up_img = Image.merge("YCbCr", (y_ch, cb_ch, cr_ch)).convert("RGB")

    rgb = np.asarray(up_img, dtype=np.uint8).copy()
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    faces = _detect_faces(bgr)
    sess = _get_gfpgan() if len(faces) > 0 else None

    restored_count = 0
    if sess is not None and len(faces) > 0:
        mask_512 = _get_feather_mask()
        h, w = rgb.shape[:2]
        canvas = rgb.astype(np.float32)
        fw = float(np.clip(face_weight, 0.0, 1.0))

        for face in faces:
            bw, bh = float(face[2]), float(face[3])
            if bw < 48 or bh < 48:
                continue
            pts = face[4:14].reshape(5, 2).astype(np.float32)
            if not _is_frontal_enough(pts, bw):
                continue
            M = _estimate_similarity_5pt(pts, _FFHQ_512)
            if M is None:
                continue
            # Adaptive weight: gentler on large/close-up faces to preserve natural eye gaze
            eff_fw = min(fw, 0.52) if min(bw, bh) >= 180 else min(max(fw, 0.62), 0.68)
            crop_rgb = cv2.warpAffine(
                rgb, M, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )
            restored_512 = _restore_crop_512(sess, crop_rgb)
            blended_512 = restored_512.astype(np.float32) * eff_fw + crop_rgb.astype(np.float32) * (1.0 - eff_fw)

            inv_M = cv2.invertAffineTransform(M)
            warped_face = cv2.warpAffine(blended_512, inv_M, (w, h), flags=cv2.INTER_CUBIC)
            warped_mask = cv2.warpAffine(mask_512, inv_M, (w, h), flags=cv2.INTER_LINEAR)[..., None]

            canvas = warped_face * warped_mask + canvas * (1.0 - warped_mask)
            restored_count += 1

        rgb = np.clip(canvas + 0.5, 0.0, 255.0).astype(np.uint8)

    elapsed_ms = int(round((time.time() - t0) * 1000))
    return Image.fromarray(rgb, mode="RGB"), elapsed_ms, restored_count
