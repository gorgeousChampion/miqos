# Miqos handoff

## Resume at Milestone 6B.2

6B.1 verified on Windows 11, 17 December 2026. Read AGENTS.md,
[DECISIONS.md](DECISIONS.md) and [benchmark 010](docs/benchmarks/010-integrity.md).
Base `9fb7384`, server probes `8a179d5`, placement and execution probes
`e3f7532`. The documentation commit follows. See `git log -1` and
`build/checkpoints/latest.json` for current HEAD and outstanding paths.
The owner's pre-existing .gitignore edit is unrelated. No live benchmark
process remained at handoff. Stop before 6C. No automatic tuning.

**Next action** — Check available RAM with
`./build/m6b/Release/miqos.exe --nvml --ram-mib 8192 --gpu-mib 3500`.
Qwen partial needs at least 4783 MiB **available** before the balanced
reserve and additional worker overhead. Last snapshot was 3.10 GiB.
Only with sufficient headroom and idle engines run the cap command below
in a new folder. Otherwise work on the offline calibration checks first.
Never stop other workloads or reduce the guard.

## Verified state and evidence

- 24/24 Release and 24/24 Debug. CMake links the verified b13361 SDK
  adapter. Driver 617.71, RTX 4060 Laptop, i9-14900HX, AC. No new downloads.
- Preserve `build/m5/inference.csv` and `build/m6a/matrix/` (156 attempts,
  summary hash unchanged). Under `build/m6b/`, keep `resident/` (8 server
  sessions and 24 completed requests), `miqos-resident/trials/` (2 sessions
  and 6 requests), `audit.json`, `cap/trials/` (two pre-load refusals),
  `stories-733.log`, `stories-735.log`, `stories-738.log` and both
  `verified-*.log` files. No reason to rerun completed sessions.
- Controlled Ollama cold TTFT 28–35 s after preload, resident short
  99–110 ms. Cold decode slowed with FA off. The underlying host/driver
  stall is unproven. Default warm prompts reused 23 template tokens.
- All 12 historical CUDA failures reached 3166 MiB local plus 1454–1458
  shared. b13361 includes output in every GPU suffix. Pageable CPU weights
  replaced pinned model storage. Full Qwen peak shared fell to 88 MiB.
  At 3500 MiB the offline plan selects 15 blocks plus output and host KV.
  Low available RAM prevented live verification. Stories at 735 MiB ran
  3 blocks plus output. 733 refused and 738 fit all blocks.
- `initial-build.log` records a duplicate local name, fixed. The first
  cap diagnostic reported the final GPU failure alone. Mixed-pressure
  diagnostics now cover RAM too. A reduced pre-load worker allowance can
  request one lower placement. Synthetic tests cover the retry signal and
  bounds. A real pressure transition remains unverified.

## Commands

Use the VS bundled CMake PATH in AGENTS.md. The existing m6b build is
configured. Reconfigure if inputs change. Preserve LastTest.log before
repeating CTest. Keep distinct evidence filenames for subsequent runs.

```powershell
$model = "$HOME\.ollama\models\blobs\sha256-7e03cee8c65b9ebf9ca14ddb010aca27b6b18e6c70f2779e94e7451d9529c091"
cmake -S . -B build/m6b -G "Visual Studio 17 2022" -A x64 "-DMIQOS_STORIES:FILEPATH=$PWD/build/stories15M-q4_0.gguf" "-DMIQOS_QWEN:FILEPATH=$model"
cmake --build build/m6b --config Release --parallel 4
ctest --test-dir build/m6b -C Release --output-on-failure --no-tests=error
cmake --build build/m6b --config Debug --parallel 4
ctest --test-dir build/m6b -C Debug --output-on-failure --no-tests=error
./build/m6b/Release/recommend_test.exe --qwen $model
python -B benchmarks/audit.py
```

Future trials only, with sufficient headroom. Same output directory resumes
the same protocol including failures. Changed inputs require a fresh folder.

```powershell
python -B benchmarks/calibrate.py --model $model --mode cap --out build/m6b/cap-ready
python -B benchmarks/calibrate.py --model $model --mode screen --out build/m6b/screen
```

## 6B.2 acceptance work

1. Compare partial Qwen predicted vs sampled host/local/shared, actual
   CUDA buffers, host KV, layer count, 46 inputs and 256 outputs. Guard
   sampling can miss transient allocations. Review pressure rollback.
2. Profile equivalent runs before and after any overhead change. Hashing
   took 1.06–1.41 s and the first identity lookup 531–552 ms. Inspect
   src/llama_runtime.hpp and src/llama_adapter.cpp. Keep locked SHA-256,
   PCI matching, fresh worker checks, isolation and cancellation.
3. Complete benchmarks/calibrate.py and benchmarks/probe.hpp. Only cap and
   resident modes exercised. Test interrupted screen resume, stop under
   pressure, validate observed FA, KV, actual CPU affinity and token counts.
   Separate mismatched power limits, drivers and backend identities in
   summaries. Check quality and invalidate stale records before reuse.
   Exercise CPU 4/8 and P/E classes, CUDA/Vulkan, batch/microbatch, FA and
   Q8 keys. The adaptive screen is bounded to 11 initial + 4 repeat trials.
   No automatic consumption of this evidence in shipping code.
4. Extend tests/calibration_test.py and CTest, document limitations and
   results, update decisions and commit. Keep checkpoints current.
