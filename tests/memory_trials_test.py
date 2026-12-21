"""Offline guardrails for benchmark 022. No inference or resource sampling."""
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"benchmarks"))
import memory_trials as m

jobs = list(m.jobs("memory-olmoe", 2))
assert len(jobs) == len({j["ident"] for j in jobs}) == 16
assert [j["mode"] for j in jobs if j["arm"] == "cpu"] == ["copy","mmap","mmap","copy"]
assert [j["mode"] for j in jobs if j["arm"] == "layers"] == ["copy","mmap","pageable"] + ["pageable","mmap","copy"]
message = "Unexpected error: Full model mapping exceeds live memory allowances. Use copy loading.\n"
assert m.preflight_refusal(jobs[1], 1, message)
assert not m.preflight_refusal(jobs[0], 1, message)
assert not m.preflight_refusal(jobs[1], 2, message)
assert not m.preflight_refusal(jobs[1], 1, "worker started\n"+message)
assert not m.preflight_refusal(jobs[1], 1, "Allocation failed")
summary = m.summarize([dict(jobs[1],status="declined"),dict(jobs[2],status="failed")])
assert summary["declined"] == [jobs[1]["ident"]] and summary["failed"] == [jobs[2]["ident"]]
assert not summary["pairs"] and not summary["groups"]

with tempfile.TemporaryDirectory() as tmp:
    log = Path(tmp)/"test.log"
    log.write_text(message)
    row = log.with_suffix(".json")
    m.v.seal(row,dict(jobs[1],status="declined",log=log.name,log_sha=m.b.sha(log)))
    assert m.v.completed(row)
    log.write_text("changed")
    try:
        m.v.completed(row)
    except ValueError:
        pass
    else:
        raise AssertionError("tampered evidence accepted")
