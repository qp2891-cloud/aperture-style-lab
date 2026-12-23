@echo off
setlocal
cd /d "%~dp0\.."

if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
) else (
    echo [WARN] .venv not found. Using system Python. Run scripts\setup_win_rtx50.ps1 first for RTX 5070 Ti CUDA 12.8 setup.
)

echo Starting aperture-style-lab Local Studio at http://127.0.0.1:8765 ...
python -m aperture_style_lab.cli serve --host 127.0.0.1 --port 8765 --open
endlocal
