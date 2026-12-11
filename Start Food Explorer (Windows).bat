@echo off
rem Double-click to start the Food Explorer (Windows).
cd /d "%~dp0"
set "PY="
for %%V in (3.12 3.13 3.11 3.14) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
  )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo.
  echo *** Python 3.11 or newer was not found.
  echo     Install Python 3.12 from https://www.python.org/downloads/ and double-click this file again.
  pause
  exit /b 1
)
%PY% launcher.py
pause
