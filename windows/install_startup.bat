@echo off
rem Launch TypeLock automatically AFTER Windows login (shortcut in the Startup folder)
powershell -NoProfile -Command "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Startup')+'\TypeLock.lnk'); $s.TargetPath='%~dp0start_lock.bat'; $s.WorkingDirectory='%~dp0'; $s.WindowStyle=7; $s.Save()"
echo Done. TypeLock will start after your next Windows login.
pause
