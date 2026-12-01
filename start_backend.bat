@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat || (echo Run setup.bat first & pause & exit /b 1)
cd 07_api_backend
python -m uvicorn main:app --port 8000
pause
