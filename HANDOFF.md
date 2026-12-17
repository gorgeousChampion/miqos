# Miqos handoff

6C.2 complete on main. Stop before 6D. No push. The existing unrelated
.gitignore edit is the only intended local change outside the commits.

Base d7cfd4f. Protocol df9d4c3, cold runner c869190, analysis and resident
runner 8617b1a, reporting correction b528b00. See [frozen protocol](docs/benchmarks/013-plan.md)
and [results](docs/benchmarks/013-validation.md). No optimizer changes.
All 60 cold and 30 resident sessions completed. Default Ollama reused
template tokens. Qwen Instant cold throughput regret 17.65% across AC
runs. No complete strict power comparison or Qwen history hit. Stories
Deep helped decode but no request break-even. Automatic CUDA 3500 MiB
passed once at 6045 MiB available with 14 blocks plus output.

Preserve build/m6c2 including raw logs, both resident reports, per-arm
history and regression logs. Keep all older evidence, especially
build/m6c1/stories (13 observations), stories-final (11) and
qwen-final/cap.json. Seven offline tests passed. Fresh Debug and Release
each passed 26/26. No reruns needed. Use explicit named checkpoints.

Next when authorized, define a fresh holdout to test backend-neutral cold
startup and prefill estimates, power-aware early exit and CPU shortlist
diversity. Keep 013 as baseline. Do not tune and revalidate on its prompts.
