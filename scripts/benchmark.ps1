# Run from any directory in a regular Windows PowerShell console.
[CmdletBinding()]
param(
    [ValidateSet('cpu','gpu','gpu-small','kv-stories','kv-qwen','kv-long','moe','moe-cpu','moe-restricted','moe-experts','moe-parity','moe-auto','moe-heldout','memory-stories','memory-qwen','memory-olmoe','profiles')][string[]]$Suite = @('cpu'),
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}$')][string]$Run = 'smoke',
    [ValidateRange(1,30)][int]$Rounds = 1,
    [ValidateRange(0,450)][int]$MaxNew = 0,
    [string]$Model,
    [ValidateRange(0,1048576)][int]$RamMiB = 0,
    [ValidateRange(0,1048576)][int]$GpuMiB = 0,
    [ValidateRange(0,1048576)][int]$RestrictedMiB = 0,
    [ValidateRange(1,1000000)][int]$Requests = 1,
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
$moe = @($Suite | Where-Object { $_ -like 'moe*' })
if ($Requests -gt 1 -and ($Suite.Count -ne 1 -or $Suite[0] -notin 'moe-auto','moe-heldout')) {
    throw 'Expected request count applies only to automatic MoE validation.'
}
$memory = @($Suite | Where-Object { $_ -like 'memory-*' })
if ($Suite -contains 'profiles') {
    if ($Suite.Count -ne 1 -or $Rounds -ne 1 -or $Model -or $RamMiB -or $GpuMiB -or $RestrictedMiB) {
        throw 'Run profiles alone with its fixed workload and limits.'
    }
    $options[2] = Join-Path $PSScriptRoot '..\benchmarks\profiles.py'
} elseif ($memory.Count) {
    if ($Suite.Count -ne 1 -or $RestrictedMiB) { throw 'Use one memory suite and one GPU ceiling.' }
    $options[2] = Join-Path $PSScriptRoot '..\benchmarks\memory_trials.py'
    if (!$Summary) {
        if (!$Model -or !$RamMiB) { throw 'Provide -Model and explicit -RamMiB.' }
        $options += @('--model', (Resolve-Path -LiteralPath $Model).Path, '--ram', $RamMiB, '--gpu', $GpuMiB)
    }
} elseif ($moe.Count) {
    if ($Suite.Count -ne 1) { throw 'Use one MoE suite per run.' }
    $options[2] = Join-Path $PSScriptRoot '..\benchmarks\moe.py'
    if ($Suite[0] -in 'moe-parity','moe-auto') {
        $options[2] = Join-Path $PSScriptRoot '..\benchmarks\moe_validation.py'
    }
    if ($Suite[0] -eq 'moe-heldout') {
        $options[2] = Join-Path $PSScriptRoot '..\benchmarks\moe_heldout.py'
        if (!$PSBoundParameters.ContainsKey('Requests')) { $Requests = 10 }
        $options += @('--requests', $Requests)
    }
    if ($Suite[0] -eq 'moe-auto') { $options += @('--requests', $Requests) }
    if (!$Summary) {
        if (!$Model -or !$RamMiB) { throw 'Provide -Model and explicit -RamMiB.' }
        $options += @('--model', (Resolve-Path -LiteralPath $Model).Path,
                      '--ram', $RamMiB, '--gpu', $GpuMiB, '--restricted', $RestrictedMiB)
    }
} elseif ($Model -or $RamMiB -or $GpuMiB -or $RestrictedMiB) {
    throw 'Model and resource options apply only to memory and MoE suites.'
}
if ($Summary) { $options += '--summary' }
& python @options @Suite
exit $LASTEXITCODE
