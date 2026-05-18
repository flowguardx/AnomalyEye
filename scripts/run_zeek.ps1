<#
.SYNOPSIS
    Run Zeek on .pcap / .pcapng under InputDir; write logs per capture under OutputDir.

    Captures must already use a .pcap or .pcapng suffix (rename CIC cap* files first).

.EXAMPLE
    .\scripts\run_zeek.ps1 -InputDir data\raw\cse-cic-ids2018\pcap -OutputDir data\zeek_logs\cse-cic-ids2018

.EXAMPLE
    .\scripts\run_zeek.ps1 -ZeekExe "C:\Tools\zeek\bin\zeek.exe" -Recurse
#>
param(
    [string]$InputDir  = "data/raw",
    [string]$OutputDir = "data/zeek_logs",
    [string]$ZeekExe = "",
    [switch]$Recurse
)

$ErrorActionPreference = "Stop"
$script:MinCaptureBytes = 24  # skip only empty/tiny files; no capinfos/tcpdump preflight

function Resolve-ZeekExecutable {
    param([string]$Explicit)
    if ($Explicit -and (Test-Path -LiteralPath $Explicit)) {
        return (Resolve-Path -LiteralPath $Explicit).Path
    }
    $cmd = Get-Command zeek -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source) {
        return $cmd.Source
    }
    if ($env:ZEEK_HOME) {
        $p = Join-Path $env:ZEEK_HOME "bin\zeek.exe"
        if (Test-Path -LiteralPath $p) { return (Resolve-Path -LiteralPath $p).Path }
        $p = Join-Path $env:ZEEK_HOME "zeek.exe"
        if (Test-Path -LiteralPath $p) { return (Resolve-Path -LiteralPath $p).Path }
    }
    $candidates = @(
        "C:\Program Files\Zeek\bin\zeek.exe",
        "C:\Zeek\bin\zeek.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c) { return (Resolve-Path -LiteralPath $c).Path }
    }
    return $null
}

function Test-NonEmptyCapture {
    param([string]$Path)
    try {
        return ((Get-Item -LiteralPath $Path).Length -ge $script:MinCaptureBytes)
    } catch {
        return $false
    }
}

function Get-ZeekCaptureStem {
    param([string]$PcapPath)
    $name = [System.IO.Path]::GetFileName($PcapPath)
    if ($name -match '\.(pcapng|pcap)$') {
        return ($name -replace '\.(pcapng|pcap)$', '')
    }
    return $name
}

function Get-CaptureCandidates {
    param(
        [string]$Dir,
        [bool]$RecurseDirs
    )
    $params = @{
        Path = $Dir
        File = $true
        Include = @("*.pcap", "*.pcapng")
        ErrorAction = "SilentlyContinue"
    }
    if ($RecurseDirs) {
        $params["Recurse"] = $true
    }
    return Get-ChildItem @params
}

$zeek = Resolve-ZeekExecutable -Explicit $ZeekExe
if (-not $zeek) {
    Write-Error @"
Zeek executable not found.

Fix one of the following:
  1) Install Zeek and add it to PATH: https://docs.zeek.org/en/master/install.html
  2) Set environment variable ZEEK_HOME to your Zeek install root (expects ...\bin\zeek.exe)
  3) Pass full path: .\scripts\run_zeek.ps1 -ZeekExe 'C:\Path\to\zeek.exe'

On Windows, Zeek is often run from WSL/Linux; then use: bash scripts/run_zeek.sh ...
"@
    exit 1
}

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$zeekLocal = Join-Path $repoRoot "zeek\site\local.zeek"
if (Test-Path -LiteralPath $zeekLocal) {
    $zeekPolicy = @((Resolve-Path -LiteralPath $zeekLocal).Path)
} else {
    $zeekPolicy = @("local")
}

$InputDir = (Resolve-Path -LiteralPath $InputDir).Path
$OutputDir = (Resolve-Path -LiteralPath (New-Item -ItemType Directory -Path $OutputDir -Force)).Path
$failLog = Join-Path $OutputDir "_zeek_failures.log"
if (Test-Path $failLog) { Remove-Item $failLog -Force }

Write-Host "[INFO] Using Zeek: $zeek"
Write-Host "[INFO] Input: $InputDir | Output: $OutputDir"
Write-Host "[INFO] Zeek policy: $($zeekPolicy -join ' ')"

$seen = @{}
$jobs = @()

foreach ($file in (Get-CaptureCandidates -Dir $InputDir -RecurseDirs $Recurse)) {
    if (-not (Test-NonEmptyCapture -Path $file.FullName)) {
        Write-Warning "[SKIP] Empty or too small ($($file.Length) bytes): $($file.Name)"
        continue
    }

    $key = $file.FullName.ToLowerInvariant()
    if ($seen.ContainsKey($key)) { continue }
    $seen[$key] = $true
    $jobs += @{
        Path = $file.FullName
        DisplayName = $file.Name
    }
}

if ($jobs.Count -eq 0) {
    Write-Warning "No .pcap / .pcapng under: $InputDir — rename captures to .pcap first."
    exit 0
}

$ok = 0
$fail = 0

foreach ($job in $jobs) {
    $pcapPath = $job.Path
    $stem = Get-ZeekCaptureStem -PcapPath $pcapPath
    $out = Join-Path $OutputDir $stem

    Write-Host "[INFO] Processing $($job.DisplayName) -> $out"

    if (-not (Test-Path $out)) {
        New-Item -ItemType Directory -Path $out | Out-Null
    }

    Push-Location $out
    try {
        & $zeek -C -r $pcapPath "LogAscii::use_json=F" @zeekPolicy
        if ($LASTEXITCODE -eq 0) {
            $conn = Join-Path $out "conn.log"
            if (Test-Path -LiteralPath $conn) {
                $lines = (Get-Content -LiteralPath $conn | Measure-Object -Line).Lines
                Write-Host "[OK] conn.log ($lines lines)"
            } else {
                Write-Host "[OK] Zeek finished (no conn.log)"
            }
            $ok++
        } else {
            $fail++
            Write-Warning "[WARN] Zeek failed (exit $LASTEXITCODE): $($job.DisplayName)"
            Add-Content -Path $failLog -Value "$($job.DisplayName)`texit=$LASTEXITCODE"
        }
    } catch {
        $fail++
        Write-Warning "[WARN] Zeek failed: $($job.DisplayName) — $_"
        Add-Content -Path $failLog -Value "$($job.DisplayName)`terror=$_"
    } finally {
        Pop-Location
    }
}

Write-Host "[DONE] Zeek logs under: $OutputDir (ok=$ok, failed=$fail)"
if ($fail -gt 0) {
    Write-Host "[INFO] Failure list: $failLog"
    exit 1
}
