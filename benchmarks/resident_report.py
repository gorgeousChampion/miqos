"""Analyze separately from cold regret. Print output and operating-point groups."""
from collections import defaultdict
import hashlib
import re

from regret import raw_row, summary
from validate import OUT, b, plan

FOLDER = OUT / "resident"


def probe_outputs(log):
    text = log.read_bytes().replace(b"\r\n", b"\n").split(
        b"Verifying engine and resources before loading...\n", 1)[1]
    # The parent can publish the last timing before draining the final
    # bytes of worker output. TOKENS is printed only after that drain.
    body, marker, _ = text.partition(b"\nTOKENS 0 ")
    parts = re.split(rb"\nREQUEST id=\d+ [^\n]*\n", body)
    if not marker or len(parts) != 4:
        raise ValueError("Cannot separate probe responses")
    parts[2] += parts[3]
    return [hashlib.sha256(answer).hexdigest() for answer in parts[:3]]


def server_config(row):
    case = row["case"]
    if case == "default":
        return "native"
    target = "Vulkan" if case == "direct-vulkan" else "CUDA"
    confirmed = (row.get("observed_offload") == 29 and row.get("observed_ctx") == 4096 and
                 row.get("observed_threads") == 8 and row.get("observed_device", "").startswith(target)
                 and row["kv_device"] == [row["observed_device"]] and row["batch"] == ["128"]
                 and row["microbatch"] == ["128"] and row["flash"] == ["disabled"]
                 and row["cache"] == [["f16", "f16"]])
    return "confirmed" if confirmed else "unconfirmed"


def prefix_counts(log):
    # Later cache lines within one task describe prefill progress.
    first = {}
    for task, count in re.findall(r"task (\d+) \| cached n_tokens = (\d+)", log.read_text(errors="replace")):
        first.setdefault(task, int(count))
    return list(first.values()) if len(first) == 3 else [None] * 3


def extract(row):
    case = row["case"]
    probe = case in plan.RESIDENT
    log = FOLDER / row["log"]
    requests = row["requests"]
    if len(requests) != 3:
        raise ValueError("Incomplete session")
    if probe:
        digests = probe_outputs(log)
        config = "confirmed"  # calibrate.parse checked the runtime trace
        prefixes = [0] * 3
    else:
        digests = [q["text_sha"] for q in requests]
        config = server_config(row)
        prefixes = prefix_counts(log)
    for index, (shape, q) in enumerate(zip(("warmup", "long", "short"), requests)):
        cached = q.get("cached")
        clean = cached in (None, 0) and prefixes[index] == 0
        ok = (row["end_ac"] == "AC" and q["output"] == plan.RESIDENT_TOKENS
              and all(q.get(k) and q[k] > 0 for k in ("first_ms", "total_ms", "input", "prompt_ms", "decode_ms")))
        yield dict(case=case, shape=shape, round=row["round"], config=config, reset=clean,
                   valid=bool(ok and clean), complete=bool(ok), prefix=prefixes[index],
                   text_sha=digests[index], input=q["input"], output=q["output"],
                   first=q["first_ms"], total=q["total_ms"],
                   prefill=1000*q["input"]/q["prompt_ms"] if q.get("prompt_ms") else None,
                   rate=1000*(q["output"]-1)/q["decode_ms"] if q.get("decode_ms") else None)


def analyze():
    rows, failures, sessions = [], [], []
    for case in (*plan.RESIDENT, *plan.SERVERS):
        for i in range(1, plan.REPEATS + 1):
            path = FOLDER / f"{i}-{case}.json"
            if not path.exists():
                failures.append((path.stem, "missing"))
                continue
            r = raw_row(path)
            if (r["round"], r["case"]) != (i, case):
                raise ValueError("Unexpected session")
            if r["status"] != "ok":
                failures.append((path.stem, r["error"]))
                continue
            sessions.append(r)
            rows.extend(extract(r))
    groups, native, token_text = defaultdict(list), defaultdict(list), {}
    for session in sessions:
        if session["case"] in plan.RESIDENT:
            for q, text in zip(session["requests"], probe_outputs(FOLDER / session["log"])):
                if token_text.setdefault(q["output_sha256"], text) != text:
                    raise ValueError("Inconsistent probe text for identical token IDs")
    for row in rows:
        if row["case"] == "default" and row["complete"]:
            native[(row["shape"], row["input"], row["prefix"])].append(row)
        elif row["valid"]:
            # Never silently pool divergent outputs or default formatting.
            groups[(row["case"], row["shape"], row["input"], row["text_sha"], row["config"])].append(row)
    results = []
    for (case, shape, count, digest, config), sample in groups.items():
        stats = {k: summary([q[k] for q in sample]) for k in ("prefill", "rate", "first", "total")}
        results.append(dict(case=case, shape=shape, input=count, text_sha=digest, config=config,
                            n=len(sample), **stats))
    # Native sampled outputs vary. Never use this descriptive group for matched comparisons.
    for (shape, count, prefix), sample in native.items():
        stats = {k: summary([q[k] for q in sample]) for k in ("rate", "first", "total")}
        results.append(dict(case="default", shape=shape, input=count, text_sha="varies", prefix=prefix,
                            config="native", n=len(sample), prefill=[None], **stats))
    return dict(sessions=sessions, rows=rows, failures=failures, summary=results)


if __name__ == "__main__":
    report = analyze()
    b.save(OUT / "resident-report.json", report)
    print("Sessions", len(report["sessions"]), "cached or incomplete", sum(not q["valid"] for q in report["rows"]),
          "missing or failed", len(report["failures"]))
    for r in report["summary"]:
        if r["shape"] != "warmup":
            print(r["case"], r["config"], r["shape"], r["input"], r["text_sha"][:8], r["n"],
                  r["rate"], *(round(r[k][0], 1) if r[k][0] else "-" for k in ("first", "prefill", "total")))
