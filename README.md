# SS-Image 1.0 — Local HD AI Image Generation for Low-RAM Machines (0đ)

[English](README.en.md) | [Tiếng Việt](README.md)

> **Tạo ảnh AI độ phân giải HD `1280×1280` ngay trên máy cấu hình vừa / máy yếu (Apple Silicon 8–16 GB RAM) — hoàn toàn offline, 0đ chi phí API, không tràn RAM.**

![SS-Image 1.0 Comparison — Raw Q4 640x640 vs HD 1280x1280 with GFPGAN v1.4](docs/comparison_raw_vs_hd.png)

---

## 1. Tại sao máy yếu / RAM 16GB khó chạy AI tạo ảnh chuẩn HD?

Các model tạo ảnh hiện đại (như FLUX / Z-Image bản FP16 nguyên gốc) thường chiếm **12–24 GB dung lượng ổ cứng (ROM)** và cần **14–20 GB RAM/VRAM** khi render trực tiếp `1024×1024` hoặc `1280×1280`. Trên các máy phổ thông (MacBook M1/M2/M3 8–16 GB RAM), điều này gây:
- Đứng máy / swap ổ cứng nặng (`OOM`).
- Thời gian sinh 1 ảnh kéo dài 3–5 phút.
- Nếu hạ độ phân giải xuống `512–640px` cho nhẹ thì khuôn mặt và mắt bị vỡ/mờ khi phóng to.

## 2. Giải pháp của SS-Image 1.0

**SS-Image 1.0** kết hợp 4 kỹ thuật tối ưu tài nguyên để vừa nhẹ gấp đôi, vừa cho chất lượng ảnh HD tự nhiên:

```mermaid
flowchart LR
    A["Prompt (VI / EN)"] --> B["Z-Image-Turbo Q4 4-bit MLX\n640×640 · 6 steps · FP16 compute\n(5.90 GB ROM · ~6.5 GB Peak RAM)"]
    B --> C["Warm Resident Worker\n0s reload giữa các lần tạo\nTự giải phóng RAM sau 10p rảnh"]
    C --> D["Lanczos 2× + Y-Channel Unsharp\nLên nét 1280×1280 không viền màu"]
    D --> E["YuNet + GFPGAN v1.4 ONNX\nPhục hồi khuôn mặt tự nhiên (+2.1s)"]
    E --> F["Ảnh PNG 1280×1280 HD"]
```

1. **Lượng tử hóa 4-bit (`Q4`) + tính toán `FP16` trên MLX**: Nén trọng số từ ~12–16 GB xuống chỉ còn **5.90 GB ROM** và **~6.55 GB Peak RAM** — chạy mượt trên Mac M1 16GB mà vẫn còn dư RAM mở trình duyệt, IDE.
2. **Chiến lược render 2 chặng (`640×640` -> `1280×1280 HD`)**: Sinh bố cục & ánh sáng ở `640×640` trong `6 steps` (~36s) rồi upscale 2× bằng **Lanczos + UnsharpMask chỉ trên kênh sáng Y (YCbCr)** để giữ chi tiết vải/tóc mà không tạo viền màu giả.
3. **Phục hồi khuôn mặt tách lớp bằng `YuNet + GFPGAN v1.4 ONNX`**: Chỉ crop đúng vùng mặt (5-point FFHQ alignment), phục hồi ở `512×512` rồi trộn biên mờ (`feather mask`, `weight=0.82`) về ảnh gốc — **không cần `basicsr`/`facexlib` cồng kềnh**, tốn thêm chỉ **~2.1 giây**.
4. **Warm Resident HTTP Server**: Giữ model trên RAM giữa các lượt tạo (**`0.0s` nạp lại model**) và tự động giải phóng RAM (`mx.clear_cache()` + `gc.collect()`) sau 10 phút không dùng.

---

## 3. Benchmark thực tế (Apple Silicon M1 Pro 16GB)

Số liệu đo trực tiếp trên cùng `seed=2026`, `6 steps`:

| Cấu hình | Dung lượng đĩa (ROM) | Peak RAM | Thời gian nạp | Thời gian sinh ảnh | Hậu kỳ HD + Mặt | Độ phân giải đầu ra |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model FP16 tiêu chuẩn (tham chiếu)** | ~12–16 GB | ~14–16 GB | ~8–15s | ~90–150s | Không | 1024×1024 |
| **Raw Q4 (`--no-enhance --upscale 1`)** | **5.903 GB** | **6.456 GB** | 2.24s | 35.81s | 0 ms | 640×640 |
| **SS-Image 1.0 HD (Mặc định)** | **5.903 GB** | **6.554 GB** | **0.0s (Warm)** | **36.74s** | **2.10s (GFPGAN)** | **1280×1280 HD** |

> **Tiết kiệm tài nguyên**: Giảm **~6–10 GB ROM** và **~7–9 GB Peak RAM** so với FP16 chuẩn, chạy 100% cục bộ với chi phí **0đ**.

### Phân tích ảnh so sánh ở đầu trang
- **Bên trái (`Before — Raw Q4 640×640`)**: Khi zoom `2.5×` vào vùng mắt và viền hàm, chi tiết bị răng cưa nhẹ và lông mi/đồng tử hơi mờ.
- **Bên phải (`After — SS-Image 1.0 HD 1280×1280`)**: Sau chỉ `+2.1s` chạy Lanczos 2× + GFPGAN v1.4 ONNX, đồng tử sắc nét, lông mi rõ từng sợi, kết cấu da mịn tự nhiên và không bị "nhựa hóa".

---

## 4. Triển khai về máy trong 1 phút (Hỗ trợ cả macOS, Windows & Linux)

**Tự động chọn lõi tối ưu theo máy (Dual-Backend):**
- **macOS Apple Silicon (M1 / M2 / M3 / M4)**: Chạy lõi **MLX + `Z-Image-Turbo Q4`** (`5.903 GB ROM · 6.554 GB RAM`).
- **Windows / Linux không có GPU rời (CPU)**: Tự động chọn **`sd-turbo` bản `fp16` siêu nhẹ chỉ ~1.75 GB ổ cứng** (tổng kèm GFPGAN ~2.1 GB — chạy gọn ngay cả khi ổ `C:` chỉ còn ~3 GB trống!), không tải bản FP32 13 GB và không cài `mlx`.
- **Windows / Linux có NVIDIA CUDA**: Tự động chạy **`sdxl-turbo` bản `fp16`** (~6.5 GB ROM + CPU Offload).

### Trên Windows (Click đúp hoặc dán vào Command Prompt / PowerShell)
```bat
git clone https://github.com/toilahung1/ss-image-1.0.git
cd ss-image-1.0
run.bat
```
*(Nếu dùng card NVIDIA CUDA muốn nhanh gấp 10× trên Windows, cài thêm PyTorch CUDA từ `pytorch.org` trong `.venv`.)*

### Trên macOS Apple Silicon & Linux
```bash
git clone https://github.com/toilahung1/ss-image-1.0.git
cd ss-image-1.0
./run.sh
```
- Lần đầu chạy, `./run.sh` (hoặc `run.bat`) tự tạo `.venv`, cài đúng thư viện theo hệ điều hành và **tự mở giao diện Web Studio** tại `http://127.0.0.1:8791`.
- Khi bấm **Tạo ảnh HD** lần đầu, hệ thống tự tải trọng số từ HuggingFace và 2 file ONNX (`YuNet` + `GFPGAN v1.4`) vào `~/.cache/ss-image/models`. Các lần sau hoàn toàn offline 0đ!

### Cách 2: Tạo ảnh trực tiếp qua dòng lệnh (CLI)
```bash
source .venv/bin/activate
# Chế độ mặc định (6 steps -> 1280x1280 HD + GFPGAN)
python cli.py \
  --prompt "editorial studio portrait of a young Vietnamese woman wearing a cream linen blazer, soft window key light, 85mm lens, photorealistic" \
  --output portrait_hd.png \
  --steps 6 \
  --seed 2026

# Chế độ nhanh cho máy cấu hình thấp (4 steps, ~24s)
python cli.py --prompt "minimalist ceramic coffee cup on oak table, morning sunlight" --steps 4 --output coffee.png
```

### Cách 3: Tích hợp Warm HTTP API vào ứng dụng khác
```bash
./run.sh   # hoặc: python cli.py --serve --port 8791
```
Gọi API tạo ảnh:
```bash
curl -X POST http://127.0.0.1:8791/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "editorial fashion portrait, soft studio lighting, photorealistic",
    "output": "out.png",
    "width": 640,
    "height": 640,
    "steps": 6,
    "seed": 42,
    "enhance": true,
    "upscale": 2.0
  }'
```

---

## 5. Cấu trúc dự án

```text
ss-image-1.0/
├── cli.py                        # CLI & HTTP server entrypoint
├── requirements.txt              # Danh sách thư viện gọn nhẹ (không cần basicsr)
├── LICENSE                       # MIT License
├── docs/
│   └── comparison_raw_vs_hd.png  # Ảnh đối chứng thực tế 640px vs 1280px HD
└── ss_image/
    ├── __init__.py
    ├── engine.py                 # Core Z-Image-Turbo Q4 MLX + WarmModelState HTTP server
    └── face_restorer.py          # YuNet + GFPGAN v1.4 ONNX + YCbCr Lanczos Upscaler
```

## 6. Ghi nhận mã nguồn mở (Credits)
- [mflux](https://github.com/filipstrand/mflux) & Apple [MLX](https://github.com/ml-explore/mlx) cho runtime Apple Silicon.
- `mflux-community/z-image-turbo-mflux-q4` cho trọng số lượng tử hóa 4-bit.
- [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo) & [GFPGAN v1.4](https://github.com/TencentARC/GFPGAN) cho phục hồi khuôn mặt ONNX.

## License
Phát hành theo giấy phép **MIT License** — tự do sử dụng, chỉnh sửa và tích hợp cho cộng đồng máy yếu chạy AI tạo ảnh local.
