# SS-Image 1.0 — Local HD AI Image Generation for Low-RAM Apple Silicon Machines ($0)

[English](README.en.md) | [Tiếng Việt](README.md)

> **Generate crisp `1280×1280` HD AI images locally on 8–16 GB Apple Silicon Macs (M1/M2/M3/M4) — 100% offline, $0 API cost, only 5.90 GB disk & 6.55 GB peak RAM.**

![SS-Image 1.0 Comparison — Raw Q4 640x640 vs HD 1280x1280 with GFPGAN v1.4](docs/comparison_raw_vs_hd.png)

---

## 1. Why Low-RAM Macs Struggle with HD Diffusion

Standard FP16 diffusion models (FLUX / Z-Image) typically require **12–24 GB disk space** and **14–20 GB RAM/VRAM** at `1024×1024+`. On 8–16 GB Apple Silicon laptops, that leads to heavy swap thrashing, 3–5 minute renders, or soft/pixelated faces if you downscale to `512–640px`.

## 2. How SS-Image 1.0 Solves It

```mermaid
flowchart LR
    A["Prompt"] --> B["Z-Image-Turbo Q4 4-bit MLX\n640×640 · 6 steps · FP16 compute\n(5.90 GB ROM · ~6.5 GB Peak RAM)"]
    B --> C["Warm Resident Worker\n0.0s reload between requests\nAuto-unloads after 10m idle"]
    C --> D["Lanczos 2× + Y-Channel Unsharp\n1280×1280 HD without color halos"]
    D --> E["YuNet + GFPGAN v1.4 ONNX\nUmeyama 5pt + Profile Guard (+2.1s)"]
    E --> F["1280×1280 HD PNG"]
```

- **4-bit Q4 Quantization + FP16 Compute (MLX)**: Shrinks footprint to **5.903 GB ROM** and **6.554 GB Peak RAM**, leaving plenty of memory for browsers and IDEs on a 16 GB M1 Pro.
- **2-Stage HD Pipeline (`640×640` → `1280×1280`)**: Fast 6-step base generation (~36s) + Lanczos 2× + luminance-only (`YCbCr` Y-channel) unsharp mask.
- **Artifact-Free Face Restoration (`YuNet + GFPGAN v1.4 ONNX`)**: Uses stable **Umeyama SVD 5-point similarity alignment** (preventing `LMEDS` eye tilt), an automatic **side-profile guard**, and **adaptive blend weights** (`0.52` close-up / `0.62–0.68` distant) — zero `basicsr`/`facexlib` dependency bloat.
- **Warm Resident HTTP Server**: Keeps weights hot in RAM (`0.0s` reload) and frees memory automatically after 10 minutes idle.

---

## 3. Real Benchmark (Apple Silicon M1 Pro 16GB)

Measured on the exact same `seed=2026`, `6 steps`:

| Setup | Disk (ROM) | Peak RAM | Model Load | Gen Time | HD + Face Restore | Output Resolution |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard FP16 (Reference)** | ~12–16 GB | ~14–16 GB | ~8–15s | ~90–150s | None | 1024×1024 |
| **Raw Q4 (`--no-enhance --upscale 1`)** | **5.903 GB** | **6.456 GB** | 2.24s | 35.81s | 0 ms | 640×640 |
| **SS-Image 1.0 HD (Default)** | **5.903 GB** | **6.554 GB** | **0.0s (Warm)** | **36.74s** | **2.10s (GFPGAN)** | **1280×1280 HD** |

> **Savings**: Cuts **~6–10 GB ROM** and **~7–9 GB Peak RAM** vs standard FP16 while running 100% locally for **$0**.

---

## 4. 1-Minute Local Deployment (macOS Apple Silicon, Windows & Linux)

**Automatic Dual-Backend Selection:**
- **macOS Apple Silicon (M1/M2/M3/M4)**: Native **MLX + `Z-Image-Turbo Q4`** (`5.903 GB ROM · 6.554 GB Peak RAM`).
- **Windows / Linux CPU-only (Ultra-Light)**: Automatically selects **`sd-turbo` (`fp16` weights, ~1.75 GB disk — ~2.1 GB total with GFPGAN)** so it fits even on machines with only ~3 GB free disk, never downloading 13 GB FP32 weights or `mlx`.
- **Windows / Linux NVIDIA CUDA**: Automatically runs **`sdxl-turbo` (`fp16` + CPU Offload, ~6.5 GB disk)**.

### Windows (1-click)
```bat
git clone https://github.com/toilahung1/ss-image-1.0.git
cd ss-image-1.0
run.bat
```

### macOS Apple Silicon & Linux (1-click)
```bash
git clone https://github.com/toilahung1/ss-image-1.0.git
cd ss-image-1.0
./run.sh
```
Both launchers automatically set up `.venv`, install OS-specific dependencies, start the Warm HTTP Server, and open the built-in **SS-Image 1.0 Web Studio** at `http://127.0.0.1:8791`.

### CLI Usage
```bash
python cli.py \
  --prompt "editorial studio portrait of a young Vietnamese woman wearing a cream linen blazer, soft window key light, 85mm lens, photorealistic" \
  --output portrait_hd.png \
  --steps 6 \
  --seed 2026
```

### Warm HTTP Server (`--serve`)
```bash
python cli.py --serve --port 8791
```
```bash
curl -X POST http://127.0.0.1:8791/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"editorial fashion portrait, soft studio light","output":"out.png","width":640,"height":640,"steps":6,"seed":42,"enhance":true,"upscale":2.0}'
```

## License
MIT License — free for personal, commercial, and community use.
