<#
.SYNOPSIS
    aperture-style-lab Windows environment setup for NVIDIA RTX 5070 Ti (Blackwell, sm_120).
.DESCRIPTION
    1. Checks nvidia-smi (GPU/driver/VRAM) and Python version (3.11 or 3.12 recommended).
    2. Creates a local .venv virtual environment.
    3. Installs PyTorch with CUDA 12.8 (cu128) for RTX 50-series sm_120 compatibility.
    4. Installs aperture-style-lab with optional image format codecs (HEIC/RAW/EXIF),
       ONNX export/runtime packages, optional lpips perceptual loss (-WithLpips), and test tools.
    5. Runs a CUDA + sm_120 + perceptual backend smoke test.
.PARAMETER WithLpips
    Optionally install lpips for Track 2-B perceptual loss. If omitted, built-in
    zero-download Multi-Scale Frequency + SSIM + Skin Micro-Texture loss is used automatically.
#>

param(
    [switch]$WithLpips
)

$ErrorActionPreference = "Stop"

Write-Host "=== aperture-style-lab: Windows RTX 5070 Ti Setup ===" -ForegroundColor Cyan

# 1. Diagnose GPU
Write-Host "`n[1/5] Checking NVIDIA GPU..." -ForegroundColor Yellow
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
} else {
    Write-Warning "nvidia-smi not found. Install the latest NVIDIA Game Ready / Studio Driver (572+ for RTX 5070 Ti)."
}

# 2. Diagnose Python
Write-Host "`n[2/5] Checking Python..." -ForegroundColor Yellow
$pythonCmd = $null
foreach ($candidate in @("python", "py -3.12", "py -3.11")) {
    try {
        $ver = Invoke-Expression "$candidate --version" 2>&1
        if ($LASTEXITCODE -eq 0 -and $ver -match "Python 3\.(1[0-3])") {
            $pythonCmd = $candidate
            Write-Host "Found: $ver ($candidate)" -ForegroundColor Green
            break
        }
    } catch {}
}
if (-not $pythonCmd) {
    Write-Error "Python 3.10-3.13 not found (3.11 or 3.12 recommended). Install Python from https://www.python.org/downloads/."
}

# 3. Create .venv
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot
Write-Host "`n[3/5] Creating virtual environment at $projectRoot\.venv..." -ForegroundColor Yellow
if (-not (Test-Path ".venv")) {
    Invoke-Expression "$pythonCmd -m venv .venv"
}
$venvPy = Join-Path $projectRoot ".venv\Scripts\python.exe"
$venvPip = Join-Path $projectRoot ".venv\Scripts\pip.exe"

& $venvPy -m pip install --upgrade pip wheel setuptools

# 4. Install PyTorch CUDA 12.8 (required for Blackwell sm_120) + project extras
Write-Host "`n[4/5] Installing PyTorch (CUDA 12.8 / cu128) & dependencies..." -ForegroundColor Yellow
& $venvPip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
& $venvPip install -e ".[formats,dev]" onnx onnxruntime onnxscript
if ($WithLpips) {
    Write-Host "Installing optional lpips for Track 2-B perceptual loss..." -ForegroundColor Yellow
    & $venvPip install lpips
} else {
    Write-Host "Skipping optional lpips (re-run with -WithLpips to install). Built-in Frequency+SSIM+Skin perceptual loss or torchvision VGG16 will be used automatically." -ForegroundColor DarkGray
}

# 5. Smoke test CUDA + sm_120 + format capabilities + perceptual backend
Write-Host "`n[5/5] Running CUDA sm_120, format & perceptual backend smoke test..." -ForegroundColor Yellow
$smokeCode = @'
import sys
import torch
print("Python:", sys.version)
print("PyTorch:", torch.__version__, "CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"GPU: {name} | Compute capability: sm_{cap[0]}{cap[1]}")
    x = torch.randn(256, 256, device="cuda")
    y = (x @ x.T).mean().item()
    print(f"CUDA matmul smoke test OK (mean={y:.4f})")
else:
    print("WARNING: CUDA is NOT available. Check NVIDIA driver & cu128 wheel install.")

from aperture_style_lab.io.image_loader import get_format_capabilities
from aperture_style_lab.hd.losses import detect_perceptual_backend
print("Image format capabilities:", get_format_capabilities())
print("Track 2-B perceptual backend:", detect_perceptual_backend())
'@
& $venvPy -c $smokeCode

Write-Host "`nSetup complete! Launch the local studio with: scripts\run_studio.bat" -ForegroundColor Green
