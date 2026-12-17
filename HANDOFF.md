# Miqos handoff

6C.1 complete on main. Stop here. Base 227341f, policy a590080,
runtime 83ca713, GPU host work and variable timing corrections 8b63937.
Release and Debug 26/26 plus targeted Release optimizer.policy for the
additional host thread assertion. Stories Deep selected 8 threads and
Instant reused all 11 new observations. Qwen Instant and Quick used
Vulkan with 8 host threads. Quick excluded a power-variable trial.
Keep all of build/m6c1, especially stories (original 13 observations),
stories-final (11), qwen, qwen-final, tree, idle*.log and test logs.
The 3500 MiB automatic Qwen case remains deferred at 4078 MiB available
against the 5300 MiB screen. Preserve the separate 6B.2 capped result.
Hook command drill passed including throttling (hook-check.log). Live
event delivery unconfirmed. Continue explicit named checkpoints.
See [design](docs/optimizer.md) and [evidence](docs/benchmarks/012-optimizer.md).
Optional NVML exceeded the 30 MiB target in held probes. The earlier
larger tree footprint remains unexplained. No independent regret result.
Preserve the unrelated .gitignore change. No push.

When separately authorized for 6C.2, first freeze held-out feasible
configurations and matched workloads, power and memory conditions for
the independent reference. If the idle RAM screen passes, resume the
missing cap case with the same Release executable, AC and model from 012.
Completed case JSON files are skipped by the runner.

```powershell
python -B benchmarks/optimizer.py --model $model --suite qwen --out build/m6c1/qwen-final
```
