# Miqos handoff

6C.4 independent validation of 93a8fca. Protocol 1888549, cold runner
89e4afd. Preserve .gitignore and tests/budget_test.cpp local edits, all
histories and build evidence. No changes to production or frozen rules.
6C.4 complete. See docs/benchmarks/015-heldout.md. All 347 attempts
sealed (345 matched, expected refusal, retained 1-ask-old load failure)
plus 21 resident sessions. All 15 capped trials matched. Do not repeat.
5f18c91 offline tools reproduce both build/m6c4 final JSON analyses.
Release and Debug CTest 26/26 each and Python 12/12 passed.
No mode met every target. No reliable calibration break-even. Same
models and hardware only. Next action is owner review of the report
and priorities before any new optimizer work. Keep 015 out of tuning.
Manual PostToolUse simulation succeeded, live events not observed.
Use labelled snapshots including build/checkpoints/c4-complete.json.
Stop before 6D. No push.
