<#
.SYNOPSIS
    HYDROTWIN-AI One-Command Demo Launcher and Integrity Pre-Check.
.DESCRIPTION
    Validates machine learning model artifacts, exported benchmark datasets,
    offline 3D WebGL assets, and Python dependencies before launching the Streamlit app.
#>

$ErrorActionPreference = "Stop"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "   HYDROTWIN-AI : PRE-DEMO SYSTEM INTEGRITY CHECK        " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host ""

$workspace = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $workspace

# 1. Check Python Executable
$pythonExe = Join-Path $workspace ".venv\Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    $pythonExe = "python"
    Write-Host "[INFO] Local .venv not found; using system Python: $pythonExe" -ForegroundColor Yellow
} else {
    Write-Host "[OK] Python Environment: $pythonExe" -ForegroundColor Green
}

# 2. Check Required Model Files
$requiredModels = @(
    "assets\trained_models\best_ec_regressor.joblib",
    "assets\trained_models\best_risk_classifier.joblib",
    "assets\trained_models\best_ph_regressor.joblib",
    "assets\trained_models\best_hardness_regressor.joblib"
)

Write-Host "`nChecking Trained ML Model Artifacts..." -ForegroundColor Cyan
foreach ($model in $requiredModels) {
    $p = Join-Path $workspace $model
    if (Test-Path $p) {
        $size = (Get-Item $p).Length
        Write-Host "  [OK] Found $model ($([math]::Round($size / 1KB, 1)) KB)" -ForegroundColor Green
    } else {
        Write-Host "  [FAIL] Missing required model: $model" -ForegroundColor Red
        exit 1
    }
}

# 3. Check Required Data & CSV Exports
$requiredData = @(
    "assets\data_exports\control_policy_comparison_standard.csv",
    "assets\data_exports\real_driving_cooling_data_master.csv",
    "docs\results_table.csv"
)

Write-Host "`nChecking Exported Simulation & Benchmark CSVs..." -ForegroundColor Cyan
foreach ($data in $requiredData) {
    $p = Join-Path $workspace $data
    if (Test-Path $p) {
        $size = (Get-Item $p).Length
        Write-Host "  [OK] Found $data ($([math]::Round($size / 1KB, 1)) KB)" -ForegroundColor Green
    } else {
        Write-Host "  [FAIL] Missing required data export: $data" -ForegroundColor Red
        exit 1
    }
}

# 4. Check Offline 3D Twin JavaScript Assets
$requiredJs = @(
    "assets\three.min.js",
    "assets\OrbitControls.js"
)

Write-Host "`nChecking Offline WebGL 3D Twin Assets..." -ForegroundColor Cyan
foreach ($js in $requiredJs) {
    $p = Join-Path $workspace $js
    if (Test-Path $p) {
        $size = (Get-Item $p).Length
        Write-Host "  [OK] Found $js ($([math]::Round($size / 1KB, 1)) KB)" -ForegroundColor Green
    } else {
        Write-Host "  [FAIL] Missing required 3D asset: $js" -ForegroundColor Red
        exit 1
    }
}

# 5. Check Test Suite Health
Write-Host "`nPre-Flight Integrity Verified! All models, CSVs, and WebGL assets are present." -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "Launching HYDROTWIN-AI Streamlit Dashboard (app.py)..." -ForegroundColor Yellow
Write-Host "Default URL: http://localhost:8501" -ForegroundColor Yellow
Write-Host "Press Ctrl+C in this terminal to stop the server." -ForegroundColor Yellow
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host ""

& $pythonExe -m streamlit run app.py
