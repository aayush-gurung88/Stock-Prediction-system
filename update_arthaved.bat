@echo off
setlocal
set "PROJECT_DIR=C:\Users\TUFF\Desktop\ArthaVed"
set "PYTHON_EXE=%PROJECT_DIR%\.venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
    echo ERROR: Virtual-environment Python not found: "%PYTHON_EXE%"
    exit /b 1
)

cd /d "%PROJECT_DIR%\scripts"
"%PYTHON_EXE%" run_pipeline.py %*
exit /b %ERRORLEVEL%
