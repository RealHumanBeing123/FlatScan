@echo off
rem Builds FlatScan.exe (a normal Windows program) into the "dist\FlatScan" folder.
rem Takes a few minutes the first time.
setlocal
cd /d "%~dp0"
call make_env.bat
if errorlevel 1 (
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt pyinstaller
if errorlevel 1 (
  echo Installing failed.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean --windowed --name FlatScan ^
  --collect-all rapidocr_onnxruntime --collect-all onnxruntime --collect-all pymupdf ^
  --exclude-module pkg_resources run.py
if errorlevel 1 (
  echo Build failed.
  pause
  exit /b 1
)
echo.
echo Done. Open dist\FlatScan\FlatScan.exe  (you can copy the whole FlatScan folder anywhere).
pause
