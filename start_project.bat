@echo off
cd backend
if not exist .venv python -m venv .venv
call .venv\Scripts\activate.bat
pip install -r requirements.txt || exit /b 1
python -m uvicorn app.main:app --port 8000
