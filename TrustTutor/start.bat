@echo off
rem Start TrustTutor: backend + built React app on http://localhost:8000
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
if not exist web\dist\index.html (
  echo Building the React app first...
  pushd web
  call npm install
  call npm run build
  popd
)
start "" http://localhost:8000
python -m uvicorn api.main:app --port 8000
