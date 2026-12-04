@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto dependencies
py -3.12 -m venv .venv
if errorlevel 1 goto failed
:dependencies
".venv\Scripts\python.exe" -m pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch==2.6.0+cpu
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
powershell -NoProfile -Command "$s=New-Object -ComObject WScript.Shell; $p=Get-Location; $l=$s.CreateShortcut((Join-Path $p 'ViewBeyond.lnk')); $l.TargetPath=Join-Path $p 'Start ViewBeyond.cmd'; $l.WorkingDirectory=$p.Path; $l.IconLocation=(Join-Path $p 'ViewBeyond.ico')+',0'; $l.Save()"
if errorlevel 1 goto failed
echo Setup finished. Open ViewBeyond.lnk or Start ViewBeyond.cmd.
pause
exit /b 0
:failed
echo Setup did not finish. Check the error above and confirm 64-bit Python 3.12 is installed.
pause
exit /b 1
