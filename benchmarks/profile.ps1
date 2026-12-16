param(
    [string]$BuildDir = (Join-Path $PSScriptRoot '..\build\dev\Release'),
    [ValidateSet('passive','windows','nvml')]
    [string]$Mode = 'passive'
)

$ErrorActionPreference = 'Stop'
$cli = Get-Item -LiteralPath (Join-Path $BuildDir 'miqos.exe')
$probe = Get-Item -LiteralPath (Join-Path $BuildDir 'profile_benchmark.exe')
$Mode = $Mode.ToLowerInvariant()

function Measure-MiqosLaunch {
    $process = New-Object System.Diagnostics.Process
    $process.StartInfo.FileName = $cli.FullName
    $process.StartInfo.Arguments = '--ram-mib 4096'
    if ($Mode -ne 'passive') { $process.StartInfo.Arguments += ' --gpu-mib 6144' }
    if ($Mode -eq 'nvml') { $process.StartInfo.Arguments += ' --nvml' }
    $process.StartInfo.UseShellExecute = $false
    $process.StartInfo.CreateNoWindow = $true
    $process.StartInfo.RedirectStandardOutput = $true
    $process.StartInfo.RedirectStandardError = $true
    try {
        $watch = [System.Diagnostics.Stopwatch]::StartNew()
        [void]$process.Start()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        $stdout = $process.StandardOutput.ReadToEnd()
        $stderr = $stderrTask.GetAwaiter().GetResult()
        $process.WaitForExit()
        $watch.Stop()
        if ($process.ExitCode -ne 0 -or $stderr -or
            $stdout -notmatch 'Discovery: Complete' -or
            $stdout -notmatch 'Snapshot only' -or
            $stdout -match 'Memory warning:' -or
            ($Mode -eq 'nvml' -and $stdout -notmatch 'NVML physical VRAM')) {
            $details = "$stderr $stdout" -replace '[\r\n]+',' '
            throw "Incomplete $Mode CLI profile (exit $($process.ExitCode), $($watch.ElapsedMilliseconds) ms, $($stdout.Length) chars). $details"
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

# Report first observations separately. No assumption about the OS cache or power state.
$firstLaunch = Measure-MiqosLaunch
$launches = 1..20 | ForEach-Object { Measure-MiqosLaunch }
$profiles = foreach ($i in 0..20) {
    $line = & $probe.FullName $Mode
    if ($LASTEXITCODE -ne 0 -or $line -notmatch '^([\d.]+),(\d+),(\d+),(\d+),(\d+)$') {
        throw "Invalid profiler sample $i"
    }
    if ($i -eq 0) {
        $firstProbe = [double]$Matches[1]
        $adapters = $Matches[4]
        continue
    }
    if ($Matches[4] -ne $adapters) { throw "Adapter count changed on sample $i" }
    [pscustomobject]@{
        Time = [double]$Matches[1]
        Peak = [double]$Matches[2] / 1MB
        Private = [double]$Matches[3] / 1MB
        Resident = [double]$Matches[5] / 1MB
    }
}

Write-Host "$Mode, CLI size $($cli.Length) bytes, $adapters adapters, 20 samples per executable"
Write-Host "First CLI $firstLaunch ms, first probe after CLI suite $firstProbe ms"
Get-MiqosSummary 'CLI lifecycle (ms)' $launches
Get-MiqosSummary 'Snapshot + budgets (ms)' $profiles.Time
Get-MiqosSummary 'Probe peak working set (MiB)' $profiles.Peak
Get-MiqosSummary 'Post-query working set (MiB)' $profiles.Resident
Get-MiqosSummary 'Probe private commit (MiB)' $profiles.Private
