@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>nul || (echo Install Python 3.10 or later from python.org, then run again. & pause & exit /b 1)
if not exist artifacts\model.onnx (
 echo Download model.onnx from https://github.com/DevPS326/mine-change-detection/releases, put it in artifacts\, then run again.
 pause
 exit /b 1
)
if not exist .venv\Scripts\python.exe (
 python -m venv .venv || (pause & exit /b 1)
)
.venv\Scripts\python.exe -m pip install -r requirements-serve.txt || (pause & exit /b 1)
echo Open http://127.0.0.1:8000 after Uvicorn starts.
.venv\Scripts\python.exe -m uvicorn service.app:app --host 127.0.0.1 --port 8000
pause
