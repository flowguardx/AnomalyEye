<#
.SYNOPSIS
    Validate .pcap / .pcapng files and copy (or hard-link) intact captures to an output folder.

.EXAMPLE
    .\scripts\filter_valid_pcaps.ps1 `
        -InputDir data\raw\cse-cic-ids2018\Tuesday-20-02-2018\pcap `
        -OutputDir data\raw\cse-cic-ids2018\Tuesday-20-02-2018\pcap_valid

.EXAMPLE
    .\scripts\filter_valid_pcaps.ps1 -InputDir ... -OutputDir ... -DryRun
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$InputDir,
    [Parameter(Mandatory = $true)]
    [string]$OutputDir,
    [switch]$Recurse,
    [switch]$DryRun,
    [switch]$Link,
    [int]$TimeoutSec = 600,
    [int]$MinCaptureBytes = 24
)

$ErrorActionPreference = "Stop"

function Test-PcapValid {
    param(
        [string]$Path,
        [int]$TimeoutSeconds
    )
    $len = (Get-Item -LiteralPath $Path).Length
    if ($len -lt $MinCaptureBytes) {
        return @{ Ok = $false; Reason = "too_small:${len}_bytes" }
    }

    $capinfos = Get-Command capinfos -ErrorAction SilentlyContinue
    $tcpdump = Get-Command tcpdump -ErrorAction SilentlyContinue

    $psi = $null
    if ($capinfos) {
        $psi = @{
            FilePath = $capinfos.Source
            ArgumentList = @("-t", $Path)
        }
    } elseif ($tcpdump) {
        $psi = @{
            FilePath = $tcpdump.Source
            ArgumentList = @("-nn", "-r", $Path)
        }
    } else {
        return @{ Ok = $false; Reason = "no_capinfos_or_tcpdump" }
    }

    $nullOut = Join-Path $env:TEMP "filter_valid_pcaps_out.tmp"
    $errOut = Join-Path $env:TEMP "filter_valid_pcaps_err.tmp"
    if (Test-Path $nullOut) { Remove-Item $nullOut -Force }
    if (Test-Path $errOut) { Remove-Item $errOut -Force }
    $proc = Start-Process @psi -NoNewWindow -PassThru `
        -RedirectStandardOutput $nullOut -RedirectStandardError $errOut
    $finished = $proc.WaitForExit($TimeoutSeconds * 1000)
    $err = ""
    if (Test-Path $errOut) {
        $err = (Get-Content $errOut -Raw -ErrorAction SilentlyContinue)
        Remove-Item $errOut -Force -ErrorAction SilentlyContinue
    }
    if (Test-Path $nullOut) { Remove-Item $nullOut -Force -ErrorAction SilentlyContinue }
    if (-not $finished) {
        try { $proc.Kill() } catch { }
        return @{ Ok = $false; Reason = "timeout:${TimeoutSeconds}s" }
    }
    if ($proc.ExitCode -eq 0) {
        return @{ Ok = $true; Reason = "" }
    }
    $snippet = if ($err.Length -gt 200) { $err.Substring(0, 200) } else { $err }
  return @{ Ok = $false; Reason = ($snippet -replace "`n", " ").Trim() }
}

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$inputPath = if ([System.IO.Path]::IsPathRooted($InputDir)) { $InputDir } else { Join-Path $repoRoot $InputDir }
$outputPath = if ([System.IO.Path]::IsPathRooted($OutputDir)) { $OutputDir } else { Join-Path $repoRoot $OutputDir }

if (-not (Test-Path -LiteralPath $inputPath)) {
    Write-Error "Input not found: $inputPath"
}

New-Item -ItemType Directory -Path $outputPath -Force | Out-Null
$validLog = Join-Path $outputPath "_valid_pcaps.log"
$invalidLog = Join-Path $outputPath "_invalid_pcaps.log"
"" | Set-Content $validLog
"" | Set-Content $invalidLog

$files = Get-ChildItem -Path $inputPath -File -Include *.pcap, *.pcapng -ErrorAction SilentlyContinue
if ($Recurse) {
    $files = Get-ChildItem -Path $inputPath -File -Recurse -Include *.pcap, *.pcapng -ErrorAction SilentlyContinue
}

$total = @($files).Count
if ($total -eq 0) {
    Write-Warning "No .pcap / .pcapng under: $inputPath"
    exit 0
}

Write-Host "[INFO] Input: $inputPath"
Write-Host "[INFO] Output: $outputPath | Files: $total | Timeout: ${TimeoutSec}s"

$ok = 0
$bad = 0
$i = 0

foreach ($file in $files) {
    $i++
    Write-Host -NoNewline "[$i/$total] $($file.Name) ... "
    $result = Test-PcapValid -Path $file.FullName -TimeoutSeconds $TimeoutSec
    if ($result.Ok) {
        Write-Host "OK"
        $ok++
        Add-Content $validLog $file.FullName
        if (-not $DryRun) {
            $dest = Join-Path $outputPath $file.Name
            if ($Link) {
                try {
                    if (Test-Path $dest) { Remove-Item $dest -Force }
                    New-Item -ItemType HardLink -Path $dest -Target $file.FullName | Out-Null
                } catch {
                    Copy-Item -LiteralPath $file.FullName -Destination $dest -Force
                }
            } else {
                Copy-Item -LiteralPath $file.FullName -Destination $dest -Force
            }
        }
    } else {
        Write-Host "INVALID ($($result.Reason))"
        $bad++
        Add-Content $invalidLog "$($file.FullName)`t$($result.Reason)"
    }
}

Write-Host "[DONE] valid=$ok invalid=$bad (of $total)"
Write-Host "[INFO] Valid list:   $validLog"
Write-Host "[INFO] Invalid list: $invalidLog"
if ($bad -gt 0) { exit 1 }
