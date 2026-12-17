# Paired inference trials. Both arms use the identical verified llama.cpp
# API path. The reference holds worker threads at eight. Refuse mismatched
# placements, prompt lengths or generation lengths instead of pooling results.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$MathModel,
    [Parameter(Mandatory)][string]$StoriesModel,
    [string]$Build = 'build/m5/Release',
    [string]$Engine = 'build/engine-b13361',
    [ValidateRange(1,5)][int]$Repeats = 3
)
$ErrorActionPreference = 'Stop'
$cli = Join-Path $Build 'miqos.exe'
$profile = & $cli
if ($LASTEXITCODE -or !($profile -match 'Physical cores: 24$')) {throw 'Reference requires the documented 24-core host'}
if ((Get-FileHash -LiteralPath $StoriesModel).Hash -ne '6151B1929D7F5AA3385D9DDEF3393E55587C0A55DE661562322BC51DFDA93A04' -or
    (Get-FileHash -LiteralPath $MathModel).Hash -ne '7e03cee8c65b9ebf9ca14ddb010aca27b6b18e6c70f2779e94e7451d9529c091') {
    throw 'Unexpected benchmark file'
}
$cases = @(
    @('StoriesCPU',0,0,0),
    @('StoriesGPU',2048,7,1),
    @('StoriesSplit',580,1,1),
    @('QwenFull',7000,29,1),
    @('QwenSplit',3500,21,0)
)
foreach ($case in $cases) {
    $name, $cap, $layers, $cache = $case
    if ($name.StartsWith('Qwen')) {
        $model = $MathModel
        $task = 'math'
        $context = 2048
        $prompt = 'Find the sum of all integers from 1 to 100. Explain the reasoning step by step. Solution:'
        $inputCount = 24
        $tokens = 64
        $ram = 8192
    } else {
        $model = $StoriesModel
        $task = 'completion'
        $context = 128
        $prompt = 'Once upon a time, there was a little girl who'
        $inputCount = 12
        $tokens = 32
        $ram = 1536
    }
    for ($i=0; $i -le $Repeats; ++$i) {
        $arms = if ($i -eq 0) { 'warmup' } elseif ($i % 2) { 'fixed','plan' } else { 'plan','fixed' }
        foreach ($arm in $arms) {
            $options = @('run','--engine-dir',$Engine,'--ram-mib',$ram,'--task',$task,
                         '--context',$context,'--tokens',$tokens,'--prompt',$prompt)
            if ($cap) { $options += @('--require-gpu','--nvml','--gpu-mib',$cap) }
            $expectedThreads = 23
            if ($arm -eq 'fixed') {
                $options += @('--reserve-cores',16)
                $expectedThreads = 8
            }
            $watch = [Diagnostics.Stopwatch]::StartNew()
            $lines = & $cli @options $model
            $watch.Stop()
            if ($LASTEXITCODE) { throw "$name $arm trial $i failed" }
            $row = [ordered]@{case=$name; arm=$arm; trial=$i; wall_ms=$watch.Elapsed.TotalMilliseconds}
            $headers = $lines | Where-Object {$_ -match '^llama.cpp b13361  (Vulkan|CPU)  context='}
            if (!$headers) {throw 'Unknown build'}
            $text = ($lines -join "`n")
            $metrics = $text.Substring($text.LastIndexOf("llama.cpp b13361  "))
            foreach ($m in [regex]::Matches($metrics, '(\w+)=([-0-9.]+)')) {
                $row[$m.Groups[1].Value] = $m.Groups[2].Value
            }
            if ($row.input -ne $inputCount -or $row.output -ne $tokens -or $row.threads -ne $expectedThreads -or
                $row.offload -ne $layers -or $row.gpu_cache -ne $cache -or $row.context -ne $context -or
                $row.ac_start -ne 1 -or $row.ac_end -ne 1) {throw "Non-equivalent run $name $arm"}
            # All rows need the same schema for Export-Csv, including CPU-only trials.
            foreach ($field in 'gpu_samples','start_deciC','end_deciC','max_deciC','max_mW',
                     'limit_mW','limit_min_mW','limit_max_mW','min_MHz','max_MHz') {
                if (!$row.Contains($field)) { $row[$field] = $null }
            }
            [pscustomobject]$row
        }
    }
}
