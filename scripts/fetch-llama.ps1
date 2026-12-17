# Explicit, local-only installation of the reviewed release. No PATH changes.
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dir = Join-Path $root 'build/engine-b13361'
$sdk = Join-Path $dir 'sdk'
New-Item -ItemType Directory -Force -Path $sdk | Out-Null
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
$zip = 'llama-b13361-bin-win-vulkan-x64.zip'
$archive = Join-Path $dir $zip
Get-EngineAsset "https://github.com/ggml-org/llama.cpp/releases/download/b13361/$zip" $archive
Add-Type -AssemblyName System.IO.Compression.FileSystem
$package = [IO.Compression.ZipFile]::OpenRead($archive)
try {
    foreach ($name in $hashes.Keys) {
        if ($name.EndsWith('.dll')) {
            $file = Join-Path $dir $name
            if (!(Test-Path -LiteralPath $file)) {
                [IO.Compression.ZipFileExtensions]::ExtractToFile($package.GetEntry($name), $file)
            }
            Confirm-EngineFile $file
        } elseif ($name.EndsWith('.h')) {
            $subdir = if ($name -eq 'llama.h') { 'include' } else { 'ggml/include' }
            Get-EngineAsset "https://raw.githubusercontent.com/ggml-org/llama.cpp/b13361/$subdir/$name" (Join-Path $sdk $name)
        }
    }
} finally { $package.Dispose() }
Write-Output "Verified llama.cpp b13361 in $dir"
