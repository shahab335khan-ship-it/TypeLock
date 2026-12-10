@echo off
rem TypeLock startup gate: start the server, wait until it is ready, then open Edge in fullscreen kiosk mode
cd /d "%~dp0..\src"
start "TypeLockServer" /min cmd /c "python typelock_server.py --kiosk > typelock_log.txt 2>&1"
for /l %%i in (1,1,90) do (
  curl -s -o nul -m 2 http://127.0.0.1:8765/challenge && goto ready
  ping -n 3 127.0.0.1 >nul
)
:ready
set EDGE="%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
if not exist %EDGE% set EDGE="%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"
start "" %EDGE% --kiosk http://127.0.0.1:8765 --edge-kiosk-type=fullscreen --user-data-dir="%TEMP%\typelock_profile" --no-first-run --disable-features=Translate
