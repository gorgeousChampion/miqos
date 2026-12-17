# Save local metadata only. A checkpoint is a pointer to the live worktree.
[CmdletBinding()]
param(
    [ValidateSet('Manual', 'PostToolUse', 'PreCompact', 'Stop')]
    [string]$Event = 'Manual',
    [ValidateRange(5, 3600)][int]$ThrottleSeconds = 60,
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$')][string]$Label,
    [string[]]$Artifact = @()
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root 'build'
$destination = Join-Path $build 'checkpoints'
if ($Event -ne 'Manual' -and ($Label -or $Artifact.Count)) {
    throw 'Labels and explicit artifact references are manual options.'
}
foreach ($folder in $build, $destination) {
    $item = New-Item -ItemType Directory -Force -Path $folder
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
        throw "Expected a real repository directory at $folder"
    }
}

$latest = Join-Path $destination 'latest.json'
$lockPath = Join-Path $destination 'writer.lock'
$lock = $null
try {
    $lock = [IO.File]::Open($lockPath, 'OpenOrCreate', 'ReadWrite', 'None')
} catch [IO.IOException] {
    if ($Event -eq 'PostToolUse') { return }
    # A simultaneous hook usually finishes in less than one second.
    for ($attempt = 0; $attempt -lt 10 -and !$lock; ++$attempt) {
        Start-Sleep -Milliseconds 100
        try { $lock = [IO.File]::Open($lockPath, 'OpenOrCreate', 'ReadWrite', 'None') }
        catch [IO.IOException] { }
    }
    if (!$lock) { throw 'Another checkpoint writer is active.' }
}

try {
    $now = [DateTime]::UtcNow
    if ($Event -eq 'PostToolUse' -and [IO.File]::Exists($latest) -and
        ($now - [IO.File]::GetLastWriteTimeUtc($latest)).TotalSeconds -lt $ThrottleSeconds) { return }

    $head = & git --no-optional-locks -C $root rev-parse HEAD
    if ($LASTEXITCODE -ne 0) { throw 'Cannot read repository HEAD.' }
    $status = @(& git --no-optional-locks -C $root -c core.quotepath=false status --porcelain=v1 --branch --untracked-files=all)
    if ($LASTEXITCODE -ne 0 -or !$status.Count) { throw 'Cannot read repository status.' }

    # Scan shallow build outputs and CTest's standard log paths. Do not
    # open artifacts, recurse through SDKs or copy engines or models.
    $directories = @(Get-Item -LiteralPath $build)
    $directories += @(Get-ChildItem -LiteralPath $build -Directory | Where-Object {
        $_.Name -ne 'checkpoints' -and !($_.Attributes -band [IO.FileAttributes]::ReparsePoint)
    })
    $files = @(foreach ($directory in $directories) {
        Get-ChildItem -LiteralPath $directory.FullName -File | Where-Object {
            $_.Extension -in '.csv', '.log', '.json'
        }
        $testing = Join-Path $directory.FullName 'Testing/Temporary'
        if (Test-Path -LiteralPath $testing -PathType Container) {
            Get-ChildItem -LiteralPath $testing -File -Filter 'LastTest*.log'
        }
        $evidence = Get-Item -LiteralPath (Join-Path $directory.FullName 'evidence') -ErrorAction SilentlyContinue
        if ($evidence.PSIsContainer -and !($evidence.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            Get-ChildItem -LiteralPath $evidence.FullName -File | Where-Object {
                $_.Extension -in '.csv', '.log', '.json'
            }
        }
    })
    foreach ($path in $Artifact) {
        $relativePath = Join-Path $root $path
        $resolved = (Resolve-Path -LiteralPath $relativePath).ProviderPath
        if (!$resolved.StartsWith("$root\", [StringComparison]::OrdinalIgnoreCase)) {
            throw 'Artifact references must be relative to the repository.'
        }
        $files += Get-Item -LiteralPath $resolved
    }
    $references = @(foreach ($file in ($files | Sort-Object FullName -Unique)) {
        if (!$file.PSIsContainer -and !($file.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            [ordered]@{
                path = $file.FullName.Substring($root.Length + 1).Replace('\', '/')
                bytes = $file.Length
                modified_utc = $file.LastWriteTimeUtc.ToString('o')
            }
        }
    })
    $handoff = Get-Item -LiteralPath (Join-Path $root 'HANDOFF.md')
    $json = [ordered]@{
        schema = 1
        captured_utc = $now.ToString('o')
        event = $Event
        commit = $head
        branch_status = $status[0]
        changed_files = @($status | Select-Object -Skip 1)
        handoff = 'HANDOFF.md'
        handoff_modified_utc = $handoff.LastWriteTimeUtc.ToString('o')
        artifacts = $references
    } | ConvertTo-Json -Depth 5

    $encoding = New-Object Text.UTF8Encoding $false
    if ($Label) {
        $name = Join-Path $destination "$Label.json"
        $save = [IO.File]::Open($name, 'CreateNew', 'Write', 'None')
        try {
            $bytes = $encoding.GetBytes($json)
            $save.Write($bytes, 0, $bytes.Length)
        } finally { $save.Dispose() }
    }

    $temporary = Join-Path $destination 'latest.tmp'
    [IO.File]::WriteAllText($temporary, $json, $encoding)
    if ([IO.File]::Exists($latest)) {
        [IO.File]::Replace($temporary, $latest, (Join-Path $destination 'previous.json'))
    }
    else { [IO.File]::Move($temporary, $latest) }
    if ($Event -eq 'Manual') { Write-Output $latest }
} finally {
    $lock.Dispose()
}
