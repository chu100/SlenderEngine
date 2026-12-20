@echo off
rem SlenderEngine Windows bootstrapper: double-click from Explorer or run from a shell.
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"
set "ROOT=%CD%"
set "SCRIPT_ARGS=%*"
set "VENV_PY=%ROOT%\.venv\Scripts\python.exe"
set "EXITCODE=0"
set "WIZARD_ARGS=--tui"
set "PY_EXE="
set "UV_EXE="
set "PIP_FAILED="

rem Classic conhost / redirected output gets the numbered-prompt fallback; Windows
rem Terminal (WT_SESSION), TERM, ANSICON and ConEmu advertise a VT100 console.
if not defined WT_SESSION if not defined TERM if not defined ANSICON if not defined ConEmuANSI set "WIZARD_ARGS=--plain"

call :run
set "EXITCODE=%ERRORLEVEL%"
echo.
if not "%EXITCODE%"=="0" (
  echo Setup did not finish successfully ^(exit code %EXITCODE%^).
  echo Press any key to close this window.
  pause >nul
)
exit /b %EXITCODE%

:run
if exist "%VENV_PY%" goto install_requirements

rem Find a Python 3.10+ or uv.  Prefer an installed interpreter so uv does not need
rem to download a second Python.
call :find_python
if defined PY_EXE goto create_venv

call :find_uv
if defined UV_EXE goto create_venv

goto install_uv

:find_uv
where uv >nul 2>nul
if errorlevel 1 goto find_uv_local
for /f "delims=" %%U in ('where uv 2^>nul') do if not defined UV_EXE set "UV_EXE=%%U"
if defined UV_EXE exit /b 0
:find_uv_local
if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.local\bin\uv.exe"
if defined UV_EXE exit /b 0
if exist "%USERPROFILE%\.cargo\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.cargo\bin\uv.exe"
exit /b 0

:install_uv
echo uv was not found.  SlenderEngine can use uv to provision Python and its
echo repo-local .venv (about 130 MiB including the interpreter).
set "ANS="
set /p "ANS=Install uv now? [y/N] "
if /I not "%ANS%"=="y" goto no_python
echo Installing uv with the official standalone installer...
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
if errorlevel 1 (
  echo Standalone installer failed; trying winget...
  winget install --id=astral-sh.uv -e
)
call :refresh_path
call :find_uv
if not defined UV_EXE goto no_python
goto create_venv

:find_python
rem py -3 launcher first.
where py >nul 2>nul
if not errorlevel 1 (
  py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
  if not errorlevel 1 (
    for /f "usebackq delims=" %%P in (`py -3 -c "import sys; print(sys.executable)"`) do set "PY_EXE=%%P"
    if defined PY_EXE exit /b 0
  )
)
where python >nul 2>nul
if not errorlevel 1 (
  python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
  if not errorlevel 1 (
    for /f "usebackq delims=" %%P in (`python -c "import sys; print(sys.executable)"`) do set "PY_EXE=%%P"
    if defined PY_EXE exit /b 0
  )
)
where python3 >nul 2>nul
if not errorlevel 1 (
  python3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
  if not errorlevel 1 (
    for /f "usebackq delims=" %%P in (`python3 -c "import sys; print(sys.executable)"`) do set "PY_EXE=%%P"
    if defined PY_EXE exit /b 0
  )
)
exit /b 0

:create_venv
call :find_uv
if defined UV_EXE goto create_venv_uv
echo Creating repo-local .venv with "%PY_EXE%" ...
"%PY_EXE%" -m venv "%ROOT%\.venv"
if errorlevel 1 goto venv_failed
goto install_requirements

:create_venv_uv
echo Creating repo-local .venv with uv...
if defined PY_EXE (
  "%UV_EXE%" venv "%ROOT%\.venv" --python "%PY_EXE%"
) else (
  "%UV_EXE%" venv "%ROOT%\.venv"
)
if errorlevel 1 goto venv_failed
goto install_requirements

:install_requirements
if not exist "%VENV_PY%" goto venv_failed
call :find_uv
if defined UV_EXE (
  "%UV_EXE%" pip install --python "%VENV_PY%" -r "%ROOT%\tools\requirements-setup.txt"
) else (
  "%VENV_PY%" -m pip install --upgrade pip
  "%VENV_PY%" -m pip install -r "%ROOT%\tools\requirements-setup.txt"
)
if errorlevel 1 set "PIP_FAILED=1"
if defined PIP_FAILED set "WIZARD_ARGS=--plain"
echo.
echo Launching SlenderEngine setup...
"%VENV_PY%" "%ROOT%\tools\slender_setup.py" %WIZARD_ARGS% %SCRIPT_ARGS%
exit /b %ERRORLEVEL%

:refresh_path
rem Re-read Machine + User PATH after an install in this same Explorer session.
for /f "usebackq delims=" %%P in (`powershell -NoProfile -Command "$m=[Environment]::GetEnvironmentVariable('Path','Machine'); $u=[Environment]::GetEnvironmentVariable('Path','User'); Write-Output ($m + ';' + $u)"`) do set "PATH=%%P;%PATH%"
exit /b 0

:no_python
echo.
echo Python 3.10+ (or uv) is required.  Install Python 3.12 with:
echo   winget install --id Python.Python.3.12 -e
echo or let uv provision a private Python, then run START.bat again.
exit /b 1

:venv_failed
echo.
echo Could not create the repo-local .venv.  You can still use a system Python with:
echo   python tools\slender_setup.py --plain
exit /b 1
