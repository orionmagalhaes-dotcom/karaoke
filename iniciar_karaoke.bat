@echo off
setlocal
title VozAtiva AI Karaoke - Servidor Local + Tunel
cd /d "%~dp0"

set "LANIP="
for /f "delims=" %%i in ('powershell -NoProfile -Command "(Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue ^| Where-Object { $_.IPAddress -notmatch '^127\.' -and $_.IPAddress -notmatch '^169\.254\.' -and $_.PrefixOrigin -ne 'WellKnown' } ^| Select-Object -First 1 -ExpandProperty IPAddress"') do set "LANIP=%%i"

echo ======================================================
echo   VozAtiva AI Karaoke - Servidor Local
echo.
echo   Neste PC:             http://localhost:8000
if defined LANIP echo   Wi-Fi (celular/outros): http://%LANIP%:8000
echo.
echo   Tuneis remotos abrem em outra janela (copie a URL
echo   que aparecer e cole em "Servidor" dentro do app).
echo ======================================================
echo.

REM Abre o tunel remoto em uma janela separada (Cloudflare se instalado, senao Serveo).
where cloudflared >nul 2>nul
if %errorlevel%==0 (
  start "VozAtiva Tunel (Cloudflare)" cmd /k "cloudflared tunnel --url http://127.0.0.1:8000"
) else (
  start "VozAtiva Tunel (Serveo)" cmd /k "ssh -o StrictHostKeyChecking=no -T -R 80:127.0.0.1:8000 serveo.net"
)

start "" http://localhost:8000

python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
pause
