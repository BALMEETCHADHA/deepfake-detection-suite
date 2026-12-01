@echo off
cd /d "%~dp0\08_frontend"
if not exist .env copy env.example .env
call npm run dev
pause
