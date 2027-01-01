@echo off
setlocal
pushd "%~dp0" || exit /b 1
docker compose up --build --wait
if errorlevel 1 (
    echo Check that Docker Desktop is running Linux containers and port 8000 is free.
    pause
    exit /b 1
)
start "" "http://localhost:8000/"
echo Press any key here to stop the Calypso preview.
pause >nul
docker compose down
popd
