@echo off
cd /d "%~dp0"
if not exist .venv python -m venv .venv || goto :fail
call .venv\Scripts\activate.bat || goto :fail
python -m pip install --upgrade pip || goto :fail
pip install -r requirements-dev.txt || goto :fail
pip install facenet-pytorch --no-deps || goto :fail
python -m unittest discover tests || goto :fail
python smoke_test.py || goto :fail
python make_folders.py || goto :fail
cd 08_frontend
if not exist .env copy env.example .env
call npm install || goto :fail
echo. & echo SETUP FINISHED
pause
exit /b 0
:fail
echo. & echo SETUP FAILED - copy the error above
pause
exit /b 1
