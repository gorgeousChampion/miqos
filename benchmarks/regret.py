"""Analyze preserved 6C.2 rows without executing inference or reading optimizer history."""
from collections import Counter, defaultdict
import hashlib
import json
from math import ceil
import re
from statistics import median

from validate import OUT, b, c, completed, plan, schedule


def regret(value, reference, throughput):
    if reference <= 0 or value <= 0:
        raise ValueError("Positive observations required")
    return 100 * (1 - value / reference if throughput else value / reference - 1)


def clear(faster, slower):
    return (len(faster) == len(slower) == plan.REPEATS and
            max(faster) < .95 * min(slower))


def break_even(cost, new, old):
    if not clear(new, old):
        return None
    return ceil(max(0, cost) / (median(old) - median(new)))


def summary(values):
    return [round(v, 3) for v in (median(values), min(values), max(values))] if values else []


def raw_row(path):
    if not completed(path):
        raise ValueError(f"Missing {path}")
    return json.loads(path.read_bytes())


def cold(kind, i, shape, arm):
    folder = OUT / kind
    row = raw_row(folder / f"{i}-{shape}-{arm}.json")
    if (row["round"], row["shape"], row["arm"]) != (i, shape, arm):
        raise ValueError("Unexpected row")
    row["valid"] = False
    if row["exit"]:
        return row
    text = (folder / row["log"]).read_bytes().replace(b"\r\n", b"\n")
    before, report = text.rsplit(b"\nllama.cpp b13361  ", 1)
    decisions, answer = before.rsplit(b"Verifying engine and resources before loading...\n", 1)
    report = report.decode()
    backend = report.split()[0].lower()
    row.update(c.metrics(report), backend=backend, text_sha=hashlib.sha256(answer).hexdigest(),
               elapsed_ms=0, fallbacks=0, attempts=0, evaluated=0, reused=0)
    gpu = kind == "gpu"
    ctx, tokens, ram, cap, *_ = plan.GPU if gpu else plan.CPU
    details = decisions.decode(errors="replace")
    if arm in plan.MODES:
        row.update(c.metrics(re.search(r"(?m)^Optimizer .+", details)[0]))
        actual = re.search(r"(?m)^Execution fallbacks=(\d+) llama.cpp (.+)", details)
        row["fallbacks"] = int(actual[1])
        row["config"] = actual[2].split(", LUID")[0]
        row["stop"] = re.search(r"Search ended \((.+)\)\.", details)[1]
        row["confidence"] = re.search(r"(?m)^Optimizing .+", details)[0]
        row["accepted"] = len(re.findall(r"(?m)^  current ", details))
        if not row["config"].lower().startswith(backend + ", " + str(row["threads"]) + " thread"):
            return row
    elif arm != backend + str(row["threads"]):
        return row
    row["net"] = row["wall_ms"] - row["elapsed_ms"]
    row["interval"] = 1000 / row["generation_tok_s"]
    row["strict"] = not gpu or (0 < row.get("max_deciC", 0) < 700 and
                                70000 <= row.get("limit_min_mW", 0) <= row.get("limit_max_mW", 0) <= 80000)
    row["valid"] = (row["end_ac"] == "AC" and row["ac_start"] == row["ac_end"] == 1 and
                    row["context"] == ctx and row["allocated_ctx"] == (ctx + 255)//256*256 and
                    row["output"] == tokens and row["input"] > 0 and "cache=F16/F16" in report and
                    row["offload"] == (29 if gpu else 0) and row["gpu_cache"] == int(gpu) and
                    row["peak_local"] + row["peak_shared"] <= cap * 2**20 and
                    row["peak_ws"] <= ram * 2**20 and row["net"] > 0)
    return row


def analyze(kind):
    rows = [cold(kind, *item) for item in schedule(kind)]
    manual = plan.MANUAL[kind]
    report = {}
    for shape in sorted({r["shape"] for r in rows}):
        selected = [r for r in rows if r["shape"] == shape]
        anchor = {(r["input"], r["text_sha"]) for r in selected if r["arm"] == manual[0] and r["valid"]}
        if len(anchor) != 1:
            raise ValueError("Missing or unstable anchor output")
        groups = defaultdict(list)
        for r in selected:
            r["matched"] = r["valid"] and (r["input"], r["text_sha"]) in anchor
            if r["matched"]:
                key = r["arm"]
                if key == "history" and not r["reused"]:
                    key = "miss"
                groups[key].append(r)
        for strict in ([False, True] if kind == "gpu" else [False]):
            arms = {}
            for key, data in groups.items():
                sample = [r for r in data if not strict or r["strict"]]
                if sample:
                    arms[key] = describe(sample)
            report[shape + ("-strict" if strict else "")] = arms
            refs = [a for a in manual if a in arms and arms[a]["n"] == plan.REPEATS]
            if not refs:
                continue
            for metric in ("generation_tok_s", "wall_ms", "net"):
                throughput = metric == "generation_tok_s"
                best = (max if throughput else min)(refs, key=lambda k: arms[k][metric][0])
                for arm, value in arms.items():
                    if value["n"] == plan.REPEATS:
                        med = lambda k: median(r[metric] for r in groups[k])
                        value[metric + "_vs"] = [best, round(regret(med(arm), med(best), throughput), 3)]
            if "instant" not in arms or arms["instant"]["n"] != plan.REPEATS:
                continue
            for arm in ("quick", "deep", "history"):
                if arm not in arms or arms[arm]["n"] != plan.REPEATS:
                    continue
                def values(key, field):
                    return [r[field] for r in groups[key]]
                cost = median(values("deep" if arm == "history" else arm, "elapsed_ms"))
                cost -= median(values("instant", "elapsed_ms"))
                for field in ("interval", "net"):
                    current = values(arm, field)
                    if arm == "history" and field == "net":
                        current = values(arm, "wall_ms")
                    prior = values("instant", "wall_ms" if arm == "history" and field == "net" else field)
                    arms[arm][field + "_payback"] = break_even(cost, current, prior)
    return dict(rows=rows, summary=report)


def describe(data):
    stats = {key: summary([r[key] for r in data if r.get(key) is not None])
             for key in ("wall_ms", "net", "load_ms", "first_ms", "prompt_tok_s", "generation_tok_s",
                         "elapsed_ms", "generated", "hard_rejected", "retained", "attempts", "evaluated",
                         "reused", "accepted", "available", "peak_ws", "process_tree_peak_ws", "peak_local",
                         "peak_shared", "max_mW", "max_deciC", "limit_min_mW", "limit_max_mW")}
    return dict(stats, n=len(data), configs=Counter(r.get("config", r["arm"]) for r in data),
                fallbacks=sum(r["fallbacks"] for r in data),
                total_search_ms=sum(r["elapsed_ms"] for r in data))


if __name__ == "__main__":
    for key in ("cpu", "gpu"):
        result = analyze(key)
        b.save(OUT / (key + "-report.json"), result)
        print(key, "matched", sum(r["matched"] for r in result["rows"]), "/", len(result["rows"]))
        for group, arms in result["summary"].items():
            for arm, data in arms.items():
                print(group, arm, data["n"], *(round(data[k][0], 2) for k in
                      ("generation_tok_s", "wall_ms", "net", "elapsed_ms")),
                      *(data.get(k, [None, "-"])[1] for k in ("generation_tok_s_vs", "wall_ms_vs")),
                      data.get("interval_payback"), data.get("net_payback"))
