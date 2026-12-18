@echo off
REM Driving Assistant server: double-click this file.
REM The first time it installs everything into .venv (PyTorch, packages, sign board models: 10-30 min,
REM about 2-4 GB of downloads), then it starts the server. Later starts take a few seconds.
REM   run_server.bat         normal start (http, port 8000)
REM   run_server.bat https   HTTPS on port 8443 (phones then also send their motion sensors)
setlocal
cd /d "%~dp0"
title Driving Assistant server
set "PYTHONDONTWRITEBYTECODE=1"
set "PY=%~dp0.venv\Scripts\python.exe"

if exist "%PY%" goto installed
echo.
echo First start: installing the server (once).
set "BASE="
py -3.12 --version >nul 2>nul && set "BASE=py -3.12"
if not defined BASE python --version 2>nul | findstr /b /c:"Python 3.12" >nul && set "BASE=python"
if not defined BASE (
  echo [ERROR] Python 3.12 is needed. Install it from https://www.python.org/downloads/
  echo         ^(tick "Add python.exe to PATH"^), then double-click run_server.bat again.
  pause
  exit /b 1
)
%BASE% -m venv .venv || goto failed
"%PY%" -m pip install --upgrade pip --quiet
REM NVIDIA graphics card: the CUDA 12.6 build (works on GTX 10xx and newer), else the CPU build.
set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
where nvidia-smi >nul 2>nul && set "TORCH_INDEX=https://download.pytorch.org/whl/cu126"
echo Installing PyTorch from %TORCH_INDEX% ^(CPU about 1 GB, GPU about 3 GB^)
"%PY%" -m pip install torch==2.14.0 torchvision==0.29.0 --index-url %TORCH_INDEX% || goto failed
echo Installing the server packages
"%PY%" -m pip install -r server\requirements.txt || goto failed
REM EasyOCR without its own copy of OpenCV (it would clash with opencv-python)
"%PY%" -m pip install easyocr==1.7.2 --no-deps --quiet || goto failed

:installed
if not exist "server\weights\easyocr\arabic.pth" (
  echo Downloading the sign board reading models ^(about 300 MB, once^)
  "%PY%" server\tools\download_ocr_models.py || echo [WARNING] Sign boards will not be read until this download works.
)

REM Another server already on the port? Ask before stopping it.
set "PORT=8000"
if /i "%~1"=="https" set "PORT=8443"
set "OLD="
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /r /c:":%PORT% .*LISTENING"') do set "OLD=%%p"
if not defined OLD goto start
set "ANS="
set /p "ANS=Port %PORT% is already in use (pid %OLD%). Stop it and start the server? Type y and press Enter: "
if /i not "%ANS%"=="y" exit /b 1
taskkill /pid %OLD% /f >nul

:start
if /i "%~1"=="https" goto https
"%PY%" server\tools\server_helper.py links
start "" /b "%PY%" server\tools\server_helper.py announce
"%PY%" -m uvicorn app.main:app --app-dir server --host 0.0.0.0 --port 8000 --ws-per-message-deflate false
goto end

:https
"%PY%" server\tools\make_cert.py || goto failed
echo Open https://^<this laptop^>:8443/camera/live.html on the phones and accept the certificate warning once.
"%PY%" -m uvicorn app.main:app --app-dir server --host 0.0.0.0 --port 8443 --ssl-keyfile server\data\certs\key.pem --ssl-certfile server\data\certs\cert.pem --ws-per-message-deflate false
goto end

:failed
echo.
echo [ERROR] Something failed above. Check the internet connection and double-click run_server.bat again.
pause
exit /b 1

:end
endlocal
