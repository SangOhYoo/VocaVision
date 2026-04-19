@echo off
setlocal enabledelayedexpansion

echo ========================================================
echo VocaVision Smart Launcher - ASCII Version
echo ========================================================
echo.

echo [1/3] Checking Dependencies...
python -m pip install -r d:/VocaVision/requirements.txt --quiet
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Dependency install failed.
    pause
    exit /b
)

echo [2/3] Checking Port 11434 and 11435...

netstat -ano | findstr :11434 | findstr LISTENING >nul
if %ERRORLEVEL% EQU 0 (
    echo [INFO] Port 11434 is busy. 
) else (
    echo [INFO] Starting Ollama GPU 0...
    start "Ollama0" cmd /k "set CUDA_VISIBLE_DEVICES=0 && set OLLAMA_HOST=127.0.0.1:11434 && ollama serve"
    timeout /t 5 >nul
)

netstat -ano | findstr :11435 | findstr LISTENING >nul
if %ERRORLEVEL% EQU 0 (
    echo [INFO] Port 11435 is busy.
) else (
    echo [INFO] Starting Ollama GPU 1...
    start "Ollama1" cmd /k "set CUDA_VISIBLE_DEVICES=1 && set OLLAMA_HOST=127.0.0.1:11435 && ollama serve"
    timeout /t 5 >nul
)

echo [3/3] Launching App...
python d:/VocaVision/app.py

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] App crashed.
    pause
)

endlocal
