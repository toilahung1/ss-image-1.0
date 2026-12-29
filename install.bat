@echo off
setlocal
echo === SS-Image 1.0 Installer for Windows (PyTorch Diffusers + GFPGAN ONNX) ===

where python >nul 2>nul
if errorlevel 1 (
  echo [Error] Python 3.10+ not found. Please install Python from https://www.python.org/downloads/
  pause
  exit /b 1
)

echo [1/3] Creating virtual environment (.venv)...
python -m venv .venv
call .venv\Scripts\activate.bat

echo [2/3] Installing dependencies (no MLX on Windows)...
python -m pip install --upgrade pip -q
pip install -r requirements.txt

echo [3/3] Verifying installation...
python -c "import torch, diffusers, cv2, onnxruntime; print('OK! CUDA available:', torch.cuda.is_available())"

echo.
echo Setup complete! Double-click run.bat (or run 'run.bat') to open SS-Image 1.0 Web Studio at http://127.0.0.1:8791
pause
