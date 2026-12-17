# Miqos handoff

## 6B.2 verified, 17 December 2026

Stopped before 6C. Base `9a1a12c`, execution `09a2db8`, calibration
`747df8d`, then the documentation commit. Compare Git status and HEAD
with `build/checkpoints/latest.json`. Preserve the owner's unrelated
.gitignore edit and all prior evidence, especially build/m5/inference.csv,
build/m6a/matrix and build/m6b. No downloads or system changes.
Read [decisions](DECISIONS.md) and [benchmark 011](docs/benchmarks/011-calibration.md).

Release and Debug 24/24 each. Keep verified-*-last.log and the
earlier runtime-last.log. New evidence under build/m6b2 includes baseline,
hash, identity, overlap and nvml (3 runs each), pilot.log, screen (9 GPU
successes, unchanged first trial after resume, four CPU cases deferred),
cores (12 Stories fixture successes), ollama-idle and miqos-idle
(3 requests each), cap-deferred.json and cap (two successful 3500 MiB
runs at 5327/5479 MiB free, 16/29 CUDA, host KV, 46 in, 256 out).
All 18 screen requests matched token IDs. Long-form cap wording changed
versus full offload but both gave 5050.

All 24 schema 2 trial records revalidated against logs, probe and scripts.
No benchmark engines running. The 3500 MiB case is complete. Do not
repeat it without changed inputs or a new diagnostic question.

## Fresh session

First run `git status --short --branch -uall`, `git log -3 --oneline`
and compare the checkpoint. For a calibration review, read
`build/m6b2/screen/summary.json` alongside its protocol and run
`python -B tests/calibration_test.py` if the code changed. No pending
engine run. Do not start automatic optimization without a new request.

With at least 7400 MiB available and the same machine, power and binaries,
the following can fill the deferred Qwen CPU rows. A changed protocol
requires a fresh output folder. Keep previous builds, logs and trials.

```powershell
$model = "$HOME\.ollama\models\blobs\sha256-7e03cee8c65b9ebf9ca14ddb010aca27b6b18e6c70f2779e94e7451d9529c091"
python -B benchmarks/calibrate.py --model $model --mode screen --out build/m6b2/screen
```

Do not infer a winning configuration. The laptop changed power limits
between runs. Desktop, battery, CPU thermals, sustained production idle
and a real budget-reduction retry are unmeasured. Probe working set was
61 MiB before discovery and 85 MiB after worker exit. CUDA init absorbed
most of the old identity cost. A trace would help isolate it. Future
selection must recheck budgets and require compatible quality evidence.
