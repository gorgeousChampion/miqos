# Resume Miqos work

Read `HANDOFF.md` and compare its last verified state with the live
worktree. Use the snapshot to locate evidence and reconcile files that
changed after the handoff.

```powershell
./scripts/checkpoint.ps1 -Label before-benchmark
Get-Content build/checkpoints/latest.json -Raw | ConvertFrom-Json
```

The script records UTC times, Git HEAD, porcelain status and artifact
paths with sizes and timestamps. It scans immediate build folders, their
`evidence` directories and CTest's standard log location. Use `-Artifact`
for additional repository-relative paths. Keep previous run outputs under
distinct filenames before running again. The checkpoint records metadata
and references. Keep the original working tree and artifacts for recovery.

`build/checkpoints/latest.json` is replaced atomically, with the preceding
snapshot in `previous.json`. Named snapshots refuse to overwrite an
existing name. The ignored build tree holds all snapshots. The script
leaves the index, sources, artifacts, prompts and transcripts alone.
It runs locally using Windows PowerShell and Git.

## Codex hooks on Windows

A trusted project layer can load `.codex/hooks.json`. Review and trust the
three project entries in `/hooks` in a Codex client that exposes hook
review. Trust is tied to the hook definition. Hook availability depends on
the host surface and sandbox. [Codex hooks documentation](https://developers.openai.com/codex/hooks)

| Event | Local action |
|---|---|
| PostToolUse | Checkpoint at most once per minute. |
| PreCompact | Take a fresh snapshot before compaction. |
| Stop | Take a fresh snapshot when the agent yields. |

Commands run from the Git root, save metadata and return without sending
model instructions. They ignore hook payloads and require no API calls.
PreCompact and Stop can be absent during abrupt termination. Keep the
manual handoff and checkpoint before expensive work in every client.

### Check delivery from the client

The 6C.5 Windows session had a trusted project entry. Individual hook
approval was unconfirmed. After more than 60 seconds and further tool
calls, the latest file still showed Manual and an older commit. Invoking
the handler manually wrote the expected event. This verifies only the
script. Keep using named checkpoints until client delivery is observed.

1. Open Codex CLI in the repository and enter `/hooks`. Inspect the
   project source `.codex/hooks.json`. Review and trust each intended
   PostToolUse, PreCompact and Stop definition and check it is enabled.
   Changed definitions require another review. See the
   [Codex hook trust instructions](https://developers.openai.com/codex/hooks).
2. Start a fresh session in the same checkout. Wait over 60 seconds
   since the last checkpoint. Ask Codex to run `git status --short`
   and finish without manually invoking the checkpoint script.
3. In a separate PowerShell console at the repository root, inspect
   both snapshots. A Stop event may have moved PostToolUse into previous.

```powershell
git rev-parse HEAD
foreach ($name in 'latest','previous') {
    Get-Content "build/checkpoints/$name.json" -Raw |
        ConvertFrom-Json | Select-Object captured_utc,event,commit
}
```

Look for fresh times, matching HEAD and the event names. PreCompact
requires a separate real compaction. A user-run simulation with
`-Event` cannot establish any of these deliveries.

## Recovery verification

Use a named snapshot and stop the first shell. In a fresh PowerShell
process, read `HANDOFF.md`, inspect `git status`, and read
`build/checkpoints/latest.json`. The handoff supplies the engineering
action. The JSON supplies the commit, changed paths and artifact
references. The Milestone 5 drill also invoked all three configured
commands from a repository subdirectory, checked throttling and verified
that the existing inference CSV retained its SHA-256. The drill tests the
local commands. Live event delivery depends on client trust and support.
