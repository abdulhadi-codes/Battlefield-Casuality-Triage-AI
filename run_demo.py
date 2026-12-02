@echo off
set ROOT=C:\Users\ADMIN\Documents\BattleField\battlefield-casualty-triage
set PATH=%PATH%;C:\Users\ADMIN\flutter\bin

:: optional: run "run_demo.bat clean" to wipe the database first
if /i "%1"=="clean" del "%ROOT%\data\triage.db" 2>nul

start "Backend" cmd /k "cd /d %ROOT% && call .venv312\Scripts\activate && python -m uvicorn backend.app.main:app"
timeout /t 8 /nobreak >nul
start "Flutter" cmd /k "cd /d %ROOT%\flutter_app && flutter run -d chrome"