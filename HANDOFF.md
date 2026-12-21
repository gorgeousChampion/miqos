# Miqos handoff

6D.3 from 702ced0. V1 scope frozen. Preserve owner CONTINUATION.md,
.gitignore and tests/budget_test.cpp edits, models, history and evidence.
Use build/m6d3. Only existing Stories, Qwen and OLMoE approved for smoke,
7168 MiB RAM / 5632 MiB GPU ceilings. No settings changes, locks or push.
Stop before 6D.4.

6D.3 complete. df85199 added guarded loading and calibration, dbeb681
added the runner, 494236f added preflight recovery and regression tests.
Debug guardD and Release guardR passed 47/47 each. See
docs/benchmarks/022-memory.md for the standalone commands and results.
Keep build/m6d3/runs/smoke022 immutable including its archived probe
and runner. Rechecked all 11 sealed rows offline. Eight successes in
four matched pairs. Three CUDA mappings rejected before loading.
Keep copy as incumbent. No live locks or real large CUDA mmap results.
MoE remains opt-in. No more trials required for this phase.

Next action is to wait for authorization for 6D.4. Check HEAD and
owner changes on resume. Do not repeat the smoke measurements.
