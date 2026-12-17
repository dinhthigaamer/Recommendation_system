@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=%CD%\.venv\Scripts\python.exe"
set "PYTHONUTF8=1"
set "DEMO_REPLAY=1"
set "PORT=8000"
if not "%~1"=="" set "PORT=%~1"
if not exist "backend\live_v3.npz" (
  echo Missing backend\live_v3.npz. Extract the full source archive.
  exit /b 1
)
"%PY%" -c "import numpy,scipy,sklearn,pandas,fastapi,pydantic,openai,uvicorn"
if errorlevel 1 (
  echo Install backend requirements first. See README.md.
  exit /b 1
)
cd backend
if not exist "bookrec.db" (
  "%PY%" -m bookrec build-db
  if errorlevel 1 exit /b 1
)
"%PY%" -m bookrec import-demo
if errorlevel 1 exit /b 1
echo Reader UI: http://127.0.0.1:%PORT%/
if defined BOOKREC_ADMIN_PASSWORD (
  echo Admin workbench enabled at http://127.0.0.1:%PORT%/admin/
) else (
  echo Admin workbench locked. Set BOOKREC_ADMIN_PASSWORD before running to enable /admin/.
)
"%PY%" -m bookrec serve --port "%PORT%"
