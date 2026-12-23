@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0\.."

if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
) else (
    echo [WARN] .venv not found. Using system Python. Run scripts\setup_win_rtx50.ps1 first for RTX 5070 Ti CUDA 12.8 setup.
)

set "PIN_ARG="
if not "%~1"=="" (
    set "PIN_ARG=--pin %~1"
)

echo Starting aperture-style-lab Mobile RLHF Studio on 0.0.0.0:8765 ...
python -m aperture_style_lab.cli serve --host 0.0.0.0 --port 8765 --qr %PIN_ARG%
endlocal
