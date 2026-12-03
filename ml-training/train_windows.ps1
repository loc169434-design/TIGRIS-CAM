<#
.SYNOPSIS
    TIGRIS CAM — 1-Click Windows Training, Aesthetic Ingestion & FP16 TFLite Export Pipeline.

.DESCRIPTION
    Turnkey PowerShell script for Windows 10/11 (CUDA GPU or CPU):
    1. Verifies `uv` and synchronizes Python 3.12 dependencies (`uv sync` — skips macOS-only `coremltools`).
    2. Creates `data\user_media\<scene_class>` folders if missing and ingests curated TikTok videos (.mp4/.mov/.webm)
       & check-in photos (.jpg/.jpeg/.png/.webp) using True Curated Aesthetic Inverse-Warping.
    3. Fine-tunes `TigrisDirectorNet` warm-starting from `checkpoints\best_director.pt` or the Git-tracked
       portable `export\out\tigris_director_v3_fp16.npz` weights (`--user-local-weight 5.0`).
    4. Exports `export\out\tigris_director_fp16.tflite` + `tigris_director_meta.json` (`--version $Version`)
       and copies both directly into `..\app\src\main\assets\ml\`.

.EXAMPLE
    .\train_windows.ps1 -RequirePerson
    .\train_windows.ps1 -Epochs 8 -LearningRate 0.00015 -Version 4 -RequirePerson
#>

[CmdletBinding()]
param(
    [int]$Epochs = 10,
    [int]$Version = 4,
    [switch]$RequirePerson,
    [switch]$AllowPersonlessScenes,
    [double]$LearningRate = 0.00015,
    [int]$BatchSize = 32,
    [double]$UserLocalWeight = 5.0,
    [ValidateSet("auto", "cuda", "cpu", "mps")]
    [string]$Device = "auto",
    [string]$InputDir = "data\user_media"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

Push-Location $PSScriptRoot
try {
    Write-Host "=================================================================" -ForegroundColor Yellow
    Write-Host " TIGRIS CAM — Windows AI Director Aesthetic Training Pipeline    " -ForegroundColor Yellow
    Write-Host "=================================================================" -ForegroundColor Yellow

    # 1. Ensure `uv` is available on PATH (including fresh installs in the current session)
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        $CandidateDirs = @(
            Join-Path $env:USERPROFILE ".local\bin"
            Join-Path $env:USERPROFILE ".cargo\bin"
        )
        foreach ($Dir in $CandidateDirs) {
            if (Test-Path (Join-Path $Dir "uv.exe")) {
                $env:PATH = "$Dir;$env:PATH"
                break
            }
        }
    }

    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        Write-Host "[ERROR] Khong tim thay 'uv'. Cai dat bang 1 lenh PowerShell sau roi chay lai:" -ForegroundColor Red
        Write-Host '  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"' -ForegroundColor Cyan
        exit 1
    }

    # 2. Sync Python 3.12 virtual environment (`coremltools` automatically skipped on win32)
    Write-Host "`n[1/5] Dong bo moi truong Python 3.12 voi uv sync..." -ForegroundColor Cyan
    uv sync
    if ($LASTEXITCODE -ne 0) {
        throw "uv sync that bai (exit code $LASTEXITCODE)."
    }

    # Check GPU / CPU runtime status
    $HasNvidiaSmi = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
    $TorchCudaInfo = uv run python -c "import torch; print(f'cuda={torch.cuda.is_available()}|name={torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"
    Write-Host "      Thiet bi PyTorch hien tai: $TorchCudaInfo" -ForegroundColor Gray
    if ($HasNvidiaSmi -and ($TorchCudaInfo -like "cuda=False*")) {
        Write-Host "      [Goi y] Phat hien card NVIDIA nhung PyTorch dang la ban CPU. Neu muon bat CUDA RTX nhanh hon:" -ForegroundColor DarkYellow
        Write-Host "              uv pip install --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126" -ForegroundColor DarkYellow
    }

    # 3. Prepare `data\user_media\` + 12 scene subfolders and ingest local media if present
    $SceneFolders = @(
        "cafe_table", "stairs_steps", "ledge_bench", "railing_balcony",
        "street_walkway", "wall_facade", "park_foliage", "waterfront_beach",
        "indoor_window", "corridor_arch", "night_city", "open_plaza"
    )
    New-Item -ItemType Directory -Force -Path $InputDir | Out-Null
    foreach ($Scene in $SceneFolders) {
        New-Item -ItemType Directory -Force -Path (Join-Path $InputDir $Scene) | Out-Null
    }

    $MediaExts = @(".mp4", ".mov", ".webm", ".jpg", ".jpeg", ".png", ".webp")
    $MediaFiles = @(
        Get-ChildItem -Path $InputDir -Recurse -File -ErrorAction SilentlyContinue |
            Where-Object { $MediaExts -contains $_.Extension.ToLowerInvariant() }
    )

    if ($MediaFiles.Count -gt 0) {
        $UseRequirePerson = $RequirePerson.IsPresent -or (-not $AllowPersonlessScenes.IsPresent)
        $PersonFlag = if ($UseRequirePerson) { "--require-person" } else { "--no-require-person" }

        Write-Host "`n[2/5] Phat hien $($MediaFiles.Count) file video/anh trong '$InputDir' -> Chay Inverse Aesthetic Warping ($PersonFlag)..." -ForegroundColor Cyan
        uv run python -m data_synth.05_ingest_local_tiktok_or_photos `
            --input-dir $InputDir `
            --device $Device `
            $PersonFlag
        if ($LASTEXITCODE -ne 0) {
            throw "Buoc 05_ingest_local_tiktok_or_photos that bai (exit code $LASTEXITCODE)."
        }
    } else {
        Write-Host "`n[2/5] Khong co file moi trong '$InputDir'." -ForegroundColor DarkYellow
    }

    $TrainManifest = Join-Path $PSScriptRoot "data\manifests\train.jsonl"
    if (-not (Test-Path $TrainManifest) -or ((Get-Item $TrainManifest).Length -eq 0)) {
        Write-Host "`n[CHUA CO DU LIEU TRAIN]" -ForegroundColor Yellow
        Write-Host "Hay tha anh check-in dep (.jpg/.png/.webp) hoac video TikTok (.mp4/.mov) co nguoi that tao dang vao:" -ForegroundColor White
        Write-Host "  $(Resolve-Path $InputDir)\<ten_boi_canh>\" -ForegroundColor Green
        Write-Host "Vi du: data\user_media\cafe_table\, data\user_media\street_walkway\, data\user_media\night_city\" -ForegroundColor Gray
        Write-Host "Sau do chay lai: .\train_windows.ps1 -RequirePerson" -ForegroundColor Cyan
        exit 1
    }

    # 4. Fine-tune TigrisDirectorNet warm-starting from `best_director.pt` or portable `tigris_director_v3_fp16.npz`
    $BestPt = Join-Path $PSScriptRoot "checkpoints\best_director.pt"
    $PortableNpz = Join-Path $PSScriptRoot "export\out\tigris_director_v3_fp16.npz"
    $WarmStartArgs = @()
    if (Test-Path $BestPt) {
        Write-Host "`n[3/5] Fine-tune TigrisDirectorNet (warm-start tu checkpoints\best_director.pt)..." -ForegroundColor Cyan
        $WarmStartArgs = @("--resume-from", $BestPt)
    } elseif (Test-Path $PortableNpz) {
        Write-Host "`n[3/5] Fine-tune TigrisDirectorNet (warm-start tu ban v3 gon nhe export\out\tigris_director_v3_fp16.npz)..." -ForegroundColor Cyan
        $WarmStartArgs = @("--resume-from", $PortableNpz)
    } else {
        Write-Host "`n[3/5] Train TigrisDirectorNet tu MobileNetV4-Small pretrained..." -ForegroundColor Cyan
    }

    uv run python -m train.train_mps `
        @WarmStartArgs `
        --epochs $Epochs `
        --batch-size $BatchSize `
        --lr $LearningRate `
        --user-local-weight $UserLocalWeight `
        --device $Device
    if ($LASTEXITCODE -ne 0) {
        throw "Buoc train.train_mps that bai (exit code $LASTEXITCODE)."
    }

    # 5. Export FP16 `.tflite` + `tigris_director_meta.json` (CoreML automatically skipped on Windows)
    Write-Host "`n[4/5] Xuat goi model FP16 TFLite (version = $Version)..." -ForegroundColor Cyan
    uv run python -m export.export_models `
        --checkpoint $BestPt `
        --version $Version
    if ($LASTEXITCODE -ne 0) {
        throw "Buoc export.export_models that bai (exit code $LASTEXITCODE)."
    }

    # 6. Copy exported `.tflite` + `meta.json` into Android assets
    $ExportedTflite = Join-Path $PSScriptRoot "export\out\tigris_director_fp16.tflite"
    $ExportedMeta = Join-Path $PSScriptRoot "export\out\tigris_director_meta.json"
    $AndroidMlDir = Join-Path $PSScriptRoot "..\app\src\main\assets\ml"

    Write-Host "`n[5/5] Dong bo model sang Android App & OTA Vault..." -ForegroundColor Cyan
    if (Test-Path $AndroidMlDir) {
        Copy-Item -Path $ExportedTflite -Destination (Join-Path $AndroidMlDir "tigris_director_fp16.tflite") -Force
        Copy-Item -Path $ExportedMeta -Destination (Join-Path $AndroidMlDir "tigris_director_meta.json") -Force
        Write-Host "      Da chep tigris_director_fp16.tflite + tigris_director_meta.json vao app\src\main\assets\ml\" -ForegroundColor Green
    }

    $MetaJson = Get-Content -Path $ExportedMeta -Raw | ConvertFrom-Json
    Write-Host "`n=================================================================" -ForegroundColor Green
    Write-Host " HOAN TAT! Model v$($MetaJson.version) san sang tren dien thoai:" -ForegroundColor Green
    Write-Host "  - File TFLite : export\out\tigris_director_fp16.tflite ($($MetaJson.artifacts.tflite_fp16.size_mb) MB)" -ForegroundColor White
    Write-Host "  - SHA-256     : $($MetaJson.sha256)" -ForegroundColor Gray
    Write-Host "  - Cach 1 (OTA khong can cai lai App): cd ..\backend && uv run uvicorn app.main:app --host 0.0.0.0 --port 8000" -ForegroundColor Cyan
    Write-Host "  - Cach 2 (Dong goi cung APK / Git)  : git status -> commit ml-training/export/out & app/src/main/assets/ml" -ForegroundColor Cyan
    Write-Host "=================================================================" -ForegroundColor Green
}
finally {
    Pop-Location
}
