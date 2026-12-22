# Miqos handoff

6F from 4152b8e / profiles-complete (matched). Keep .gitignore,
tests/budget_test.cpp, CONTINUATION.md and all prior artifacts unchanged.
No downloads, push or 7A. See docs/benchmarks/025-plan.md for frozen
scope, original engine and ceilings 7168/5632 MiB. Use build/m6f.

Protocol frozen before measurement. Next configure b13361 with Stories
and Qwen from m6e cache in fresh m6f, build both configurations and run
tests. Implement test-only 025 runner and idle I/O, review safety paths,
record findings in docs/V1_CORE_READINESS.md and ROADMAP.md.
