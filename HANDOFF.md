# Miqos handoff

6D.2D independent validation from cef7549. V1 scope frozen. Preserve
CONTINUATION.md, owner .gitignore and tests/budget_test.cpp edits,
calibration, all prior evidence and models. No production optimizer
changes, push, downloads or dynamic caching. Stop before 6D.3.
Use build/m6d2d and only approved OLMoE under 7168 MiB RAM and
2048/3500/5632 MiB GPU caps. See docs/benchmarks/021-plan.md.
26b32a8 protocol. Release test-only harness built. Synthetic direct replay and four offline heldout tests passed. Begin frozen 17-job smoke under runs/hold021. First verify one direct control, then resume.
