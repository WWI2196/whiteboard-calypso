@echo off
setlocal
pushd "%~dp0" || exit /b 1
where uv >nul 2>&1
if errorlevel 1 (
    echo Installing uv, the tool that sets up Calypso.
    winget install --id astral-sh.uv -e
    echo.
    echo Now close this window and open Start-Calypso.cmd again.
    pause
    exit /b 1
)
set "UV_PROJECT_ENVIRONMENT=.venv-win"
uv run --locked --no-default-groups --extra person --python 3.12 python -m calypso.launcher %*
set "rc=%errorlevel%"
if "%~1"=="" pause
popd
exit /b %rc%
