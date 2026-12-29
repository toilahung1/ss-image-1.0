#!/usr/bin/env bash
set -euo pipefail

echo "=== SS-Image 1.0 Installer (Apple Silicon M1/M2/M3/M4) ==="
if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "[Warning] SS-Image 1.0 MLX is optimized for macOS Apple Silicon (arm64)."
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Error: python3 not found. Please install Python 3.10+ first."
  exit 1
fi

echo "[1/3] Creating virtual environment (.venv)..."
"$PYTHON_BIN" -m venv .venv
source .venv/bin/activate

echo "[2/3] Upgrading pip & installing dependencies..."
pip install --upgrade pip -q
pip install -r requirements.txt

echo "[3/3] Verifying installation..."
python -c "import mlx.core, mflux, cv2, onnxruntime; print('OK: MLX + mflux + OpenCV + ONNX Runtime ready!')"

echo ""
echo "Setup complete! Run './run.sh' to open SS-Image 1.0 Web Studio at http://127.0.0.1:8791"
