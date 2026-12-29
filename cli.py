#!/usr/bin/env python3
"""CLI entrypoint for SS-Image 1.0."""
from __future__ import annotations

import argparse
import json

from ss_image.engine import generate_one, serve_worker


def main() -> None:
    ap = argparse.ArgumentParser(description="SS-Image 1.0 — Local HD AI Image Generator for Low-RAM Apple Silicon")
    ap.add_argument("--serve", action="store_true", help="Run as a warm resident HTTP worker")
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--output", default="output.png")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=640)
    ap.add_argument("--steps", type=int, default=6, help="4=Fast, 6=Balanced (default), 8=Pro")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--upscale", type=float, default=2.0, help="Output upscale factor (default 2.0 -> 1280x1280)")
    ap.add_argument("--no-enhance", action="store_true", help="Disable GFPGAN face restore + Lanczos HD")
    ap.add_argument("--image-path", default=None, help="Optional reference image for img2img")
    ap.add_argument("--image-strength", type=float, default=None, help="img2img denoise strength (0.0-1.0)")
    args = ap.parse_args()

    if args.serve:
        serve_worker(port=args.port, host=args.host)
        return

    if not args.prompt.strip():
        ap.error("--prompt is required when not running --serve")

    res = generate_one(
        prompt=args.prompt.strip(),
        out_path=args.output,
        width=args.width,
        height=args.height,
        steps=args.steps,
        seed=args.seed,
        enhance=not args.no_enhance,
        upscale=args.upscale,
        image_path=args.image_path,
        image_strength=args.image_strength,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
