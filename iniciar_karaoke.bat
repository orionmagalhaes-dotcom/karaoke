@echo off
title VozAtiva AI Karaoke - Servidor Local
cd /d "%~dp0"
echo ======================================================
echo   VozAtiva AI Karaoke - Iniciando Servidor Local + PWA
echo   Acesse no navegador: http://localhost:8000
echo ======================================================
start "" http://localhost:8000
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
pause
