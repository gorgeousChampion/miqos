param(
    [string]$BuildDir = (Join-Path $PSScriptRoot '..\build\dev\Release')
)

$ErrorActionPreference = 'Stop'
$cli = Get-Item -LiteralPath (Join-Path $BuildDir 'miqos.exe')
$probe = Get-Item -LiteralPath (Join-Path $BuildDir 'profile_benchmark.exe')

function Measure-MiqosLaunch {
    $process = New-Object System.Diagnostics.Process
    $process.StartInfo.FileName = $cli.FullName
    $process.StartInfo.UseShellExecute = $false
    $process.StartInfo.CreateNoWindow = $true
    $process.StartInfo.RedirectStandardOutput = $true
    $process.StartInfo.RedirectStandardError = $true
    try {
        $watch = [System.Diagnostics.Stopwatch]::StartNew()
        [void]$process.Start()
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
        $process.WaitForExit()
        $watch.Stop()
        if ($process.ExitCode -ne 0 -or $stderr.Result -or
            $stdout.Result -notmatch 'Discovery: Complete') {
            throw "Incomplete CLI profile. $($stderr.Result)"
        }
        $watch.Elapsed.TotalMilliseconds
    } finally {
        $process.Dispose()
    }
}

function Get-MiqosSummary([string]$Metric, [double[]]$Samples) {
    # Exactly 20 measurements. The nearest-rank 95th percentile is sample 19.
    $sorted = $Samples | Sort-Object
    [pscustomobject]@{
        Metric = $Metric
        Min = $sorted[0]
        Median = ($sorted[9] + $sorted[10]) / 2
        P95 = $sorted[18]
        Max = $sorted[19]
    }
}

# Discard one warm-up for each executable.
$null = Measure-MiqosLaunch
$launches = 1..20 | ForEach-Object { Measure-MiqosLaunch }
$profiles = foreach ($i in 0..20) {
    $line = & $probe.FullName
    if ($LASTEXITCODE -ne 0 -or $line -notmatch '^([\d.]+),(\d+),(\d+),(\d+)$') {
        throw "Invalid profiler sample $i"
    }
    if ($i -eq 0) {
        $adapters = $Matches[4]
        continue
    }
    if ($Matches[4] -ne $adapters) { throw "Adapter count changed on sample $i" }
    [pscustomobject]@{
        Time = [double]$Matches[1]
        Peak = [double]$Matches[2] / 1MB
        Private = [double]$Matches[3] / 1MB
    }
}

Write-Host "CLI size $($cli.Length) bytes, $adapters adapters, 20 samples per executable"
Get-MiqosSummary 'CLI lifecycle (ms)' $launches
Get-MiqosSummary 'Hardware snapshot (ms)' $profiles.Time
Get-MiqosSummary 'Probe peak working set (MiB)' $profiles.Peak
Get-MiqosSummary 'Probe private commit (MiB)' $profiles.Private
