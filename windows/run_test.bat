@echo off
rem TypeLock TEST: double-click. Installs dependencies on first run, then starts the server and opens the browser.
cd /d "%~dp0..\src"
pip install -r "%~dp0..\requirements.txt"
start "" http://127.0.0.1:8765
python typelock_server.py --debug
pause
