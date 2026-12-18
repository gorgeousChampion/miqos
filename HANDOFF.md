# Miqos handoff

6D.2D independent validation from cef7549. V1 scope frozen. Preserve
CONTINUATION.md, owner .gitignore and tests/budget_test.cpp edits,
calibration, all prior evidence and models. No production optimizer
changes, push, downloads or dynamic caching. Stop before 6D.3.
Use build/m6d2d and only approved OLMoE under 7168 MiB RAM and
2048/3500/5632 MiB GPU caps. See docs/benchmarks/021-plan.md.

6D.2D independent smoke complete. Protocol 26b32a8 and harness 4c639b7.
See docs/benchmarks/021-moe-validation.md for analysis and exact commands.
Release and Debug 44/44 each. Logs under build/m6d2d/heldout-*.
Original build/m6d2d/runs/hold021/moe-heldout holds 17 sealed jobs.
Verified manifest, runner, executable, checksums, memory traces and
summary. A matching Release binary is also preserved beside the suite.
Do not rebuild in place before an identical resume. Do not rerun rows.

No optimizer changes. Eight automatic runs matched direct replay on
208/208 choices. Narrow content passed but exact compliance failed on
both prompts in every placement. Keep opt-in only. Ten requests did
not fund calibration. No warm-history claim. Frozen remaining workloads
and repeats are for standalone use only. Await explicit direction before
6D.3. No additional measurements required for this checkpoint.
