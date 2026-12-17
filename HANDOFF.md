# Miqos handoff

## Milestone 6B.2 in progress, stop before 6C

Started at 9a1a12c with matching checkpoint and only the owner's unrelated
.gitignore edit. Keep all prior evidence including build/m6a and build/m6b.
Read benchmark 010 and DECISIONS.md. No downloads. Use build/m6b2 for new
work. Initial available RAM 4239 MiB, below the 4783 MiB plus worker
headroom needed for capped Qwen. Defer until sufficient. No other engines.
Next measure the existing 6B.1 probe with calibrate.py --mode profile,
then optimize locked SHA-256 and duplicate discovery. Complete the bounded
screen, resident idle and release checks, regression tests and benchmark 011.

Release configured with pinned b13361 SDK. Baseline 3/3 valid in build/m6b2/baseline, SHA 1114-1544 ms, identity 532-586 ms. Next build and profile the parallel CUDA verification change in hash/.

Hash 3/3, median 722 ms vs 1289. Next test parent identity reuse with fresh pre-load match and refreshed retry in identity/.

Parent PCI reuse confirmed, but median init increased from 140 to 643 ms. Next test overlapping Windows adapter lookup with verification in overlap/. Keep fresh guard.

Windows-only overlap 3/3, still 630-745 ms backend init. Next compare with requested NVML overlap in nvml/.

NVML overlap also moved cost to init. Removed extra lookup. Keep identity version. Added identity and equal-size tamper tests. Next Release build and execution regressions.

Release runtime 4/4 execution checks. Next run one isolated controlled Ollama session with three idle windows in ollama-idle/. Existing 010 timings remain separate. Finish benchmark-only Miqos instrumentation and calibration.
