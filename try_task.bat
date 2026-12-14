@echo off
rem Runs the task locally with researcher tools on. Close this window to stop it.
cd /d "%~dp0"
if not defined PORT set PORT=8080
start "" powershell -NoProfile -WindowStyle Hidden -Command "for ($i = 0; $i -lt 150; $i++) { try { (New-Object Net.Sockets.TcpClient '127.0.0.1', %PORT%).Close(); Start-Process 'http://127.0.0.1:%PORT%/?admin=1'; break } catch { Start-Sleep -m 200 } }"
npm start
