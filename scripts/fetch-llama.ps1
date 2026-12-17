# Explicit, local-only installation of the reviewed release. No PATH changes.
[CmdletBinding()]
param([switch]$Cuda)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dir = Join-Path $root 'build/engine-b13361'
$sdk = Join-Path $dir 'sdk'
if ($Cuda) { $dir = Join-Path $root 'build/engine-b13361-cuda' }
New-Item -ItemType Directory -Force -Path $sdk | Out-Null
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$hashes = @{}
foreach ($line in Get-Content (Join-Path $root 'cmake/llama-b13361.sha256')) {
    $name, $digest = $line.Split(' ')
    $hashes[$name] = $digest
}
function Confirm-EngineFile([string]$Path) {
    $name = Split-Path -Leaf $Path
    if ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ne $hashes[$name]) {
        throw "SHA-256 mismatch for $name. Refusing to use the file."
    }
}
function Get-EngineAsset([string]$Url, [string]$Path) {
    if (!(Test-Path -LiteralPath $Path)) {
        $temporary = "$Path.$([guid]::NewGuid()).download"
        Invoke-WebRequest -Uri $Url -OutFile $temporary -UseBasicParsing
        if ((Get-FileHash -LiteralPath $temporary).Hash -ne $hashes[(Split-Path -Leaf $Path)]) {
            throw 'Official download failed integrity verification'
        }
        [IO.File]::Move($temporary, $Path)
    }
    Confirm-EngineFile $Path
}
Add-Type -AssemblyName System.IO.Compression.FileSystem
function Install-EngineMembers([string]$Zip, [string[]]$Members) {
    $archive = Join-Path $dir $Zip
    Get-EngineAsset "https://github.com/ggml-org/llama.cpp/releases/download/b13361/$Zip" $archive
    $package = [IO.Compression.ZipFile]::OpenRead($archive)
    try {
        foreach ($name in $Members) {
            $file = Join-Path $dir $name
            if (!(Test-Path -LiteralPath $file)) {
                [IO.Compression.ZipFileExtensions]::ExtractToFile($package.GetEntry($name), $file)
            }
            Confirm-EngineFile $file
        }
    } finally { $package.Dispose() }
}

$common = 'libomp.dll','ggml-base.dll','ggml.dll','ggml-cpu-haswell.dll','llama.dll'
if ($Cuda) {
    foreach ($line in Get-Content (Join-Path $root 'cmake/cuda-b13361.sha256')) {
        $name, $digest = $line.Split(' ')
        $hashes[$name] = $digest
    }
    Install-EngineMembers 'llama-b13361-bin-win-cuda-12.4-x64.zip' ($common + 'ggml-cuda.dll')
    Install-EngineMembers 'cudart-llama-bin-win-cuda-12.4-x64.zip' @('cudart64_12.dll','cublasLt64_12.dll','cublas64_12.dll')
} else {
    Install-EngineMembers 'llama-b13361-bin-win-vulkan-x64.zip' ($common + 'ggml-vulkan.dll')
}
foreach ($name in ($hashes.Keys | Where-Object { $_.EndsWith('.h') })) {
    $subdir = if ($name -eq 'llama.h') { 'include' } else { 'ggml/include' }
    Get-EngineAsset "https://raw.githubusercontent.com/ggml-org/llama.cpp/b13361/$subdir/$name" (Join-Path $sdk $name)
}
Write-Output "Verified llama.cpp b13361 in $dir"
