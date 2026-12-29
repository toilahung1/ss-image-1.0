@echo off
setlocal
echo === SS-Image 1.0 Installer for Windows (Auto NVIDIA CUDA / Ultra-Light CPU) ===

where python >nul 2>nul
if errorlevel 1 (
  echo [Error] Python 3.10+ not found. Please install Python from https://www.python.org/downloads/
  pause
  exit /b 1
)

echo [1/4] Creating virtual environment (.venv)...
python -m venv .venv
call .venv\Scripts\activate.bat

echo [2/4] Detecting NVIDIA GPU...
where nvidia-smi >nul 2>nul
if errorlevel 1 (
  echo   No NVIDIA GPU detected -> Installing ultra-light CPU-only PyTorch (~200MB instead of 2.5GB)...
  pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
) else (
  echo   NVIDIA GPU detected -> Installing PyTorch CUDA 12.4...
  pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu124
)

echo [3/4] Installing remaining dependencies (no MLX, no pip cache bloat)...
pip install --no-cache-dir -r requirements.txt

echo [4/4] Verifying installation...
python -c "import torch, diffusers, cv2, onnxruntime; print('OK! CUDA available:', torch.cuda.is_available())"

echo.
echo Setup complete! Double-click run.bat (or run 'run.bat') to open SS-Image 1.0 Web Studio at http://127.0.0.1:8791
pause
