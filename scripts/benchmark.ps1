# Run from any directory in a regular Windows PowerShell console.
[CmdletBinding()]
param(
    [ValidateSet('cpu','gpu','gpu-small','kv-stories','kv-qwen','kv-long')][string[]]$Suite = @('cpu'),
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}$')][string]$Run = 'smoke',
    [ValidateRange(1,30)][int]$Rounds = 1,
    [ValidateRange(0,450)][int]$MaxNew = 0,
    [switch]$Summary
)
$ErrorActionPreference = 'Stop'
$runner = Join-Path $PSScriptRoot '..\benchmarks\reliability.py'
$cacheSuites = @($Suite | Where-Object { $_ -like 'kv-*' })
if ($cacheSuites.Count) {
    if ($cacheSuites.Count -ne $Suite.Count) { throw 'Run calibration and KV suites separately.' }
    $runner = Join-Path $PSScriptRoot '..\benchmarks\kv.py'
}
$options = @('-B', '-u', $runner, '--run', $Run, '--rounds', $Rounds, '--max-new', $MaxNew)
if ($Summary) { $options += '--summary' }
& python @options @Suite
exit $LASTEXITCODE
