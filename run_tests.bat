@echo off
cd backend
call .venv\Scripts\activate.bat
python -m pytest -q
