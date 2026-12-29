@echo off
setlocal
set PORT=8791
if not exist ".venv\Scripts\python.exe" (
  echo .venv not found — running install.bat first...
  call install.bat
)
call .venv\Scripts\activate.bat
echo Starting SS-Image 1.0 Web Studio on http://127.0.0.1:%PORT% ...
start "" http://127.0.0.1:%PORT%
python cli.py --serve --port %PORT%
