param(
    [ValidateSet("smoke", "full", "all")]
    [string]$Mode = "all"
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
Set-Location $ProjectRoot

$DataCfg = "data/data.yaml"
$ImgSize = 640
$SmokeEpochs = 10
$BaselineEpochs = 100
$ProjectDir = "runs/train"
$ProjectDirAbs = Join-Path $ProjectRoot "runs/train"
$LocalModel = "weights/yolov8n.pt"
$ModelName = "yolov8n.pt"
$env:YOLO_CONFIG_DIR = $ProjectRoot

if ([string]::IsNullOrWhiteSpace($env:RUN_TAG)) {
    $RunTag = Get-Date -Format "yyyyMMdd_HHmmss"
} else {
    $RunTag = $env:RUN_TAG
}

$SmokeRunName = "fall_yolov8n_smoke_$RunTag"
$FullRunName = "fall_yolov8n_baseline_$RunTag"

if (Test-Path $LocalModel) {
    $ModelPath = $LocalModel
} else {
    $ModelPath = $ModelName
}

function Show-Banner([string]$Title) {
    Write-Host ""
    Write-Host "============================================================"
    Write-Host $Title
    Write-Host "============================================================"
}

function Show-CommonInfo {
    Write-Host "[INFO] project root: $ProjectRoot"
    Write-Host "[INFO] mode        : $Mode"
    Write-Host "[INFO] model       : $ModelPath"
    Write-Host "[INFO] data        : $DataCfg"
    Write-Host "[INFO] imgsz       : $ImgSize"
    Write-Host "[INFO] run tag     : $RunTag"
}

function Run-Smoke {
    Show-Banner "Step 1/2: 10-epoch smoke test"
    Show-CommonInfo
    Write-Host "[INFO] epochs      : $SmokeEpochs"
    Write-Host "[INFO] save dir    : $ProjectDirAbs/$SmokeRunName"
    python scripts/check_runtime_lock.py

    yolo task=detect mode=train `
        model=$ModelPath `
        data=$DataCfg `
        imgsz=$ImgSize `
        epochs=$SmokeEpochs `
        batch=16 `
        workers=4 `
        project=$ProjectDirAbs `
        name=$SmokeRunName

    python scripts/append_experiment_log.py `
        --mode smoke `
        --save-dir "$ProjectDirAbs/$SmokeRunName" `
        --data-cfg $DataCfg `
        --model $ModelPath `
        --imgsz $ImgSize `
        --epochs $SmokeEpochs `
        --run-tag $RunTag
}

function Run-Full {
    Show-Banner "Step 2/2: formal YOLOv8n baseline training"
    Show-CommonInfo
    Write-Host "[INFO] epochs      : $BaselineEpochs"
    Write-Host "[INFO] save dir    : $ProjectDirAbs/$FullRunName"
    python scripts/check_runtime_lock.py

    yolo task=detect mode=train `
        model=$ModelPath `
        data=$DataCfg `
        imgsz=$ImgSize `
        epochs=$BaselineEpochs `
        batch=16 `
        workers=4 `
        project=$ProjectDirAbs `
        name=$FullRunName

    python scripts/append_experiment_log.py `
        --mode full `
        --save-dir "$ProjectDirAbs/$FullRunName" `
        --data-cfg $DataCfg `
        --model $ModelPath `
        --imgsz $ImgSize `
        --epochs $BaselineEpochs `
        --run-tag $RunTag
}

switch ($Mode) {
    "smoke" { Run-Smoke }
    "full" { Run-Full }
    "all" {
        Run-Smoke
        Run-Full
    }
}

Show-Banner "Training script finished"
Write-Host "[INFO] Outputs are saved under $ProjectDir/"
