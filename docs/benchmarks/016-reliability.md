# 016 · Targeted optimizer reliability and calibration cost

Development checks on 18 December 2026, Windows 11 x64, i9-14900HX,
RTX 4060 Laptop, AC, b13361, Release at 761ac39 including history
29ba171. Runner 291d706. Same fixture digests as [015](015-plan.md).
New synthetic prompts. No warm-up, one fresh process per delivery.
This tests decisions and persistence. **No break-even or new independent
performance verdict was established.** The individual trials below
cannot support throughput rankings.

## Why 015 had no GPU reuse

The three Ask pairs used private stores, the same locked model path,
executable, prompt, context, policy and hardware. Counts below come from
the preserved seed logs and individual protected files. The historical
CLI did not record the full lookup key. No field-level reconstruction
from the later delivery telemetry is possible.

| Pair | Saved | What the evidence establishes |
|---|---:|---|
| 1 | 2 | One CUDA and one Vulkan trial at 80 W. Budget stop. Lookup 0.97 ms. |
| 2 | 1 | CUDA unranked at 72.076–80 W. One Vulkan record at 78.721–80 W. Budget stop. Lookup 0.59 ms. |
| 3 | 0 | Both unranked at 70.840–77.944 and 63.544–80 W. No evidence existed to restore. |

The first two lookups ended too quickly to hash Qwen's weights. Version
2 hashed the exact GPU limit and the 10 °C temperature bucket for **every**
adapter into the pre-hash directory. Either could hide the records before
any DPAPI, configuration, model or sample check. The older traces cannot
distinguish those changes from another early lookup failure. The adapter LUID
and leading plans were stable, with no evidence of weight, binary, driver
or workload changes. Instant and seed horizons differed by design and
were never part of that key. Free RAM rose in every pair and affected
the eligible set. Free memory and observed graphics clocks were never
identity fields. None of the seeds could have proved a winner even with
a perfect lookup. Each would need three compatible samples per arm.

[History v3](../optimizer.md) keeps the exact host, driver, build, model,
workload and settings bindings. It separates dynamic GPU checks from
the lookup key and reports the stage of a miss under `--details`.
Protected records are evidence only. Plans still need current budgets
and successful engine verification. Current resource shortfalls can
exclude a plan before lookup or reject its saved peak. Ordinary
hardware detection, file locks, package integrity and worker checks
are unchanged. Saved clocks are descriptive, since the idle reading
does not establish loaded frequency.

## Selection and economics

All 225 repeated Tale launches from 015 used the same setting without
calibration. The four horizon checks also skipped trials. Differences
at 25 requests therefore cannot demonstrate payback. All one-off modes
kept the same CPU thread count as the fastest measured manual CPU
configuration. Different medians on that setting expose launch noise.
Under the cap the candidates included a faster median at fewer threads,
but small gaps and varying load times did not justify a new preference.

Story history round three did change the setting. The alternative's
three seed rates were 2863–3336 tok/s against 2449–2665 for the
incumbent. Its subsequent delivery fell to 2370. It qualified by
separation even under the revised rule. This is evidence of limited
repeatability. Maximizing decode also ignores lookup and cold latency.
The other two hits retained the initial setting. Neither elimination
of the incumbent nor a consistent wall-time gain was demonstrated.

Two policy weaknesses were reproducible without using held-out prompts.
A median-only switch could promote a challenger whose worst objective
cost nearly matched the incumbent's best. Memory ties could also displace
the incumbent. Require full range separation by more than 5% and retain
efficiency as an explicit objective. Discount speculative gains, charge
observed lookup on each future request and include elapsed search in
the [admission calculation](../optimizer.md). A deliberate Deep override
can still collect bounded evidence. No 015 records entered the new store.

## Smoke results

Under `build/m6c5/runs`, each suite used its own seed history. All
successful checks verified requested context and output count, AC,
delivery backend, no fallback and resource peaks. Native GPU telemetry
must remain below 80 °C. Each row describes one sequence.

| Run / suite | Observations |
|---|---|
| verify / cpu | Paused at 2/6 and resumed at 3. Quick and Deep at 25 requests each launched zero trials. Each estimated 4–32 ms savings versus 256–2048 ms comparison cost. The 1 MiB negative test refused before loading. Forced Deep saved 11 samples. Instant restored all 11 in 3.54 ms lookup and kept the incumbent. |
| verify / gpu-small | Stories CUDA. Two unstable trials rejected. One saved trial restored across processes at 80.000 → 79.783 W and 47 → 48 °C. Lookup 3.64 ms. GPU local/shared peaks 130/78 MiB. |
| verify / gpu | Qwen CUDA. Both trials rejected at 67.685–80 and 55–79.350 W. Seed inconclusive. No retry in that store. |
| second / gpu | New Qwen seed saved one of three attempts. Immediate Instant rejected a 46 → 59 °C shift. The same store after idle qualified at 47 °C and 80 W. GPU local/shared peaks 4576/88 MiB. |

The separate `01-after-idle.json` Qwen follow-up started 33 seconds
after the first lookup started. It used the unchanged seed and the
runner's `launch` function with arm `lookup`, followed by `changed`.
This extra diagnostic is outside the standard schedule. The first
inconclusive result remains in place. Changing the prompt prevented
reuse in all three tested stores. Both GPU hits were partial evidence.
Neither qualified for a ranking change. The successful Qwen lookup
cost 2476.58 ms within a 7664.84 ms delivery. Protecting identity by
hashing the entire model is expensive. Investigate trusted-session
amortization before relying on cold lookups to save time. Temperature
and power bands remain conservative assumptions. No controls were altered.

## Standalone PowerShell

From the repository root in a normal Windows PowerShell console, with
the Release build in `build/m6c5/Release`, pinned engine directories,
Python 3.10+ and existing local fixtures. No Codex or third-party Python
packages are needed. Use the same Windows account for DPAPI. Leave
other inference engines idle and connect AC. GPU suites use NVML and
the existing single-NVIDIA-device profiler. The suite name selects
Stories CPU, Stories CUDA (`gpu-small`) or Qwen CUDA (`gpu`).

```powershell
./scripts/benchmark.ps1 -Suite cpu -Run local1 -Rounds 3 -MaxNew 2
./scripts/benchmark.ps1 -Suite cpu -Run local1 -Rounds 3
./scripts/benchmark.ps1 -Suite gpu-small,gpu -Run local1 -Rounds 1
./scripts/benchmark.ps1 -Suite cpu -Run local1 -Rounds 3 -Summary
./scripts/benchmark.ps1 -Suite gpu-small,gpu -Run local1 -Rounds 1 -Summary
```

The first command deliberately pauses. Repeat the desired command
without `-MaxNew` to resume. Ctrl+C interrupts the active worker and
keeps completed records. Keep the terminal open. The shared runner lock
prevents parallel benchmark loops. Extend rounds up to 30 per suite.
Each round uses a private store and one explicit Deep seed bounded to
6/30/60 seconds for CPU/small GPU/Qwen. RAM caps are 1536/1536/8192 MiB,
GPU caps 0/2048/7000 MiB and minimum free RAM 2048/3100/3100 MiB.
No capped Qwen placement is attempted by these suites.

Results live under `build/m6c5/runs/<Run>/<Suite>`. The manifest
binds executable, fixture, machine, runner and workload. Use a new
run name after a build or protocol change. Checksum and log digest
mismatches abort. Each completed launch is sealed immediately. Inspect
the retained log if a suite stops with a nonzero exit. Inconclusive or
failed trials stay closed. Use a new run label for a separate experiment.
Summary mode reads existing evidence without launching inference and
regenerates `summary.json` for the requested rounds. Medians and ranges
include successful checks only. Review failed attempts in their own JSON.

## Verification

Running the two successful suites again executed zero new launches.
Offline tests exercised interrupted record retention, incompatible
manifests, tampered logs, missing seed files, power variation, budget
termination, objective separation and resource changes. Fresh VS 2022
x64 build with both real fixtures and b13361 enabled. Release and Debug
each passed 26/26 CTest cases. Logs and LastTest copies are under
`build/m6c5`. The following offline suites passed 3, 7 and 5 tests.

```powershell
python -B benchmarks/test_reliability.py
python -B benchmarks/test_validation.py
python -B benchmarks/test_heldout.py
```
