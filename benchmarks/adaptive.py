"""6C.3 development only. Reuse the now-seen 013 workloads, limits and runner."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import median

import optimizer
import validate as v
from validate import b, c, plan

EXE = b.ROOT / "build/m6c3/Release/miqos.exe"


def matrix(kind):
    # Preserve 013 order within the one-request subset. Private repeated
    # cases explore the economic gate and persistence on identical inputs.
    for i, shape, arm in v.schedule(kind):
        if arm in ("instant", "quick", "deep"):
            yield i, shape, arm, 1
    if kind == "cpu":
        yield 4, "long", "quick", 4096
        yield 4, "long", "deep", 4096
        yield 4, "long", "history", 1
    else:
        yield 4, "short", "deep", 100


def parse(folder, name, anchor):
    row = json.loads((folder / (name + ".json")).read_bytes())
    log = folder / row["log"]
    if row["exit"] or row["power"] != "AC" or row["power_end"] != "AC":
        raise ValueError("Review retained failure " + name)
    if not re.fullmatch(re.escape(name) + r"-\d+\.log", row["log"]):
        raise ValueError("Unexpected log path")
    text = log.read_bytes().replace(b"\r\n", b"\n")
    start, report = text.rsplit(b"\nllama.cpp b13361  ", 1)
    header, answer = start.rsplit(b"Verifying engine and resources before loading...\n", 1)
    header = header.decode()
    stats = c.metrics(report.decode())
    decision = c.metrics(re.search(r"(?m)^Optimizer .+", header)[0])
    config = re.search(r"(?m)^Execution fallbacks=(\d+) (.+)", header)
    match = (hashlib.sha256(answer).hexdigest() == anchor["text_sha"]
             and all(stats[k] == anchor[k] for k in ("input", "output", "context", "allocated_ctx"))
             and "cache=F16/F16" in report.decode() and stats["ac_start"] == stats["ac_end"] == 1)
    return dict(name=name, log_sha=b.sha(log), config=config[2], fallbacks=int(config[1]),
                wall_ms=row["wall_ms"], matched=match, stop=re.search(r"Search ended \((.+)\)\.", header)[1],
                calibration=re.search(r"(?m)^Calibration expected_requests=.+", header)[0],
                **decision, **stats)


def run(kind, label, analyze):
    folder = b.ROOT / "build/m6c3" / label / kind
    folder.mkdir(parents=True, exist_ok=True)
    baseline = v.OUT / (kind + "-report.json")
    prior = json.loads(baseline.read_bytes())["rows"]
    model = c.STORIES if kind == "cpu" else b.MODEL_SHA
    if not analyze and b.sha(v.MODELS[kind]) != model:
        raise ValueError("Unexpected model")
    protocol = dict(build=b.sha(EXE), model=model, cpu=kind == "cpu", inputs=b.sha(Path(plan.__file__)),
                    runner=b.sha(Path(__file__)), helper=b.sha(Path(v.__file__)),
                    trial=b.sha(Path(optimizer.__file__)), baseline=b.sha(baseline))
    c.bind(folder / "protocol.json", protocol)
    rows = []
    for i, shape, arm, requests in matrix(kind):
        name = f"{i}-{shape}-{arm}"
        path = folder / (name + ".json")
        history = folder / f"{i}-{shape}-{'deep' if arm == 'history' else arm}-history"
        if not path.exists():
            if analyze:
                continue
            v.screen(2048 if kind == "cpu" else 3100)
            args = v.args_for(kind, shape, arm, history) + ["--requests", requests]
            optimizer.trial(EXE, args, folder, name, False)
        anchor = next(r for r in prior if r["arm"] == plan.MANUAL[kind][0] and r["shape"] == shape)
        row = parse(folder, name, anchor)
        evidence = folder / (name + ".verified")
        c.bind(evidence, dict(result=b.sha(path), log=row["log_sha"]))
        rows.append(dict(arm=arm, shape=shape, repeat=i == 4, **row))
        if not row["matched"]:
            raise ValueError("Output or configuration mismatch " + name)
    b.save(folder / "summary.json", rows)
    for shape, arm in sorted({(r["shape"], r["arm"]) for r in rows if not r["repeat"]}):
        def metrics(data):
            values = [r for r in data if r["arm"] == arm and r["shape"] == shape and not r.get("repeat")]
            return [round(median(r[k] for r in values), 2)
                    for k in ("generation_tok_s", "wall_ms", "elapsed_ms")]
        print(kind, shape, arm, metrics(prior), "->", metrics(rows))
    if not analyze:
        b.require_idle()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("cpu", "gpu"))
    p.add_argument("--label", default="development")
    p.add_argument("--analyze", action="store_true")
    opts = p.parse_args()
    if not re.fullmatch("[a-z][a-z0-9-]{0,40}", opts.label):
        p.error("Expected lowercase run label")
    v.locked(lambda: run(opts.kind, opts.label, opts.analyze))
