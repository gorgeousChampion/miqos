"""020. Short teacher-forced comparisons and opt-in automatic placement."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
import time

import moe

b, c, v = moe.b, moe.c, moe.v
ROOT = b.ROOT / "build/m6d2c"
PROBE = ROOT / "Release/calibration_probe.exe"
CLI = PROBE.with_name("miqos.exe")
MODEL = "3bd9ec48045f526508956ef663c5c11dbb3ef791a06f4e10a6be88379c40e1fe"
TASKS = [(moe.PROMPT, "3719"),
         ("The capital of France is Paris. The capital of Italy is Rome.\n"
          "What is the capital of Italy? Reply with one word.\nAnswer:", "Rome"),
         ("Calculate 12 + 7. Reply with only the number.\nAnswer:", "19")]


def jobs(cfg, rounds):
    for n in range(1, rounds + 1):
        for task in range(len(TASKS)):
            if cfg["suite"] == "moe-auto":
                cases = [(f"{mode}-{cap}", None, None, cap)
                         for mode in ("instant", "quick", "deep") for cap in cfg["caps"]]
            else:
                high, mid, low = cfg["caps"]
                cases = [("full", 16, 0, high), ("prefix", 16, 8, high),
                         ("layers", 8, 8, high), ("cpu", 0, 16, 0),
                         ("low-layer", 4, 12, low), ("low-expert", 16, 12, low),
                         ("mid-layer", 9, 7, mid), ("mid-expert", 16, 6, mid),
                         ("experts", 16, 16, high)]
            for name, blocks, prefix, cap in cases:
                yield dict(ident=f"{n:02}-{task}-{name}", arm=name, round=n, task=task,
                           blocks=blocks, prefix=prefix, cap=cap)


def compare(x, y):
    if not x or len(x) != len(y) or not all(map(math.isfinite, x + y)):
        raise ValueError("Invalid logits")

    def softmax(values):
        peak = max(values)
        e = [math.exp(z-peak) for z in values]
        total = math.fsum(e)
        return [z/total for z in e]

    def top(values):
        return sorted(range(len(values)), key=values.__getitem__, reverse=True)[:5]

    a, d = top(x), top(y)
    return dict(max_abs=max(abs(i-j) for i, j in zip(x, y)), greedy=a[0] == d[0],
                common_top5=len(set(a) & set(d)), js_nats=moe.kv.divergence(softmax(x), softmax(y)))


def trace(path):
    raw = path.read_text(encoding="utf8", errors="replace")

    def line(label):
        values = re.findall("^" + label + " (.+)$", raw, re.M)
        if len(values) != 1:
            raise ValueError("Missing or repeated " + label)
        return values[0]

    ids = list(map(int, line("INPUT").split()))
    tokens = list(map(int, line("TOKENS 0").split()))
    routes = [list(map(int, row.split())) for row in re.findall("^ROUTE (.+)$", raw, re.M)]
    if routes and (len(routes) != 16 or any(len(r) not in (8, len(ids)*8) or
            any(len(set(r[i:i+8])) != 8 or not 0 <= min(r[i:i+8]) <= max(r[i:i+8]) < 64
                for i in range(0, len(r), 8)) for r in routes)):
        raise ValueError("Unexpected router shape or indices")
    return (ids, tokens, routes, list(map(float, line("FIRST").split())),
            list(map(float, line("REFERENCE").split())), c.metrics(line("DIRECT")))


def comparison(base, other):
    ids, tokens, routes, first, _, _ = base
    inp, out, layers, values, _, _ = other
    if ids != inp or list(map(len, routes)) != list(map(len, layers)):
        raise ValueError("Non-equivalent input or routing shapes")
    divergence = next((i for i, (x, y) in enumerate(zip(tokens, out)) if x != y),
                      None if tokens == out else min(len(tokens), len(out)))
    overlap = [len(set(a[i:i+8]) & set(d[i:i+8])) for a, d in zip(routes, layers)
               for i in range(0, len(a), 8)]
    return dict(first_difference=divergence, route_overlap=sum(overlap)/(8*len(overlap)) if overlap else None,
                changed_routes=sum(x != 8 for x in overlap) if overlap else None, **compare(first, values))


def launch(folder, job, cfg, binding):
    free = v.screen(1024)
    tag = job["ident"] + "-" + str(time.time_ns())
    log = folder / (tag + ".log")
    cap = job["cap"]
    prompt, expected = TASKS[job["task"]]
    parity = cfg["suite"] == "moe-parity"
    env = b.environment()
    if parity:
        args, _ = moe.arguments(dict(cfg, prompt=prompt, gpu=cap), job)
        env.update(MIQOS_QUALITY="1", MIQOS_PARITY="1")
    else:
        mode = job["arm"].split("-")[0]
        history = (["--history", folder/"history"/mode, "--requests", cfg["requests"]]
                   if cfg["requests"] > 1 and mode != "instant" else ["--no-history"])
        args = [CLI, "run", "--moe-auto", "--details", "--nvml", *history,
                "--objective", "generation", "--optimize", mode,
                "--prompt", prompt, "--ram-mib", cfg["ram"], "--gpu-mib", cap,
                "--context", cfg["context"], "--tokens", cfg["tokens"], cfg["model"]]
    row = dict(**job, binding=binding, available=free, start=time.time(), log=log.name, status="failed")
    try:
        with b.server(args, PROBE.parent, log, env) as proc:
            row["exit"] = proc.wait(timeout=240)
        if row["exit"] == 0:
            if parity:
                row.update(moe.parse(log, job, cfg, cap))
                ids, tokens, routes, first, ref, direct = trace(log)
                if (len(ids) != row["metrics"]["input"] or len(first) < max(ids + tokens)+1 or
                        hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest() != row["prompt"]
                        or direct["compared"] != len(tokens)):
                    raise ValueError("Prompt or direct decode mismatch")
                row.update(direct=direct, direct_first=compare(first, ref), routes=len(routes))
                if direct["mismatches"] or row["direct_first"]["max_abs"] != 0:
                    raise ValueError("Direct replay differs from the adapter")
            else:
                raw = log.read_text(encoding="utf8", errors="replace")
                report = raw[raw.rindex("llama.cpp b13361  "):]
                stats = c.metrics(report)
                g, prefix = stats["effective_blocks"], stats["cpu_prefix"]
                if (not 0 <= g <= 16 or not 16-g <= prefix <= 16 or stats["routed_cpu"] != 3*prefix
                        or stats["routed_gpu"] != 3*(16-prefix) or bool(g) != bool(stats["peak_local"])
                        or not stats["verified"] or stats["effective_blocks"] != stats["requested_blocks"]
                        or "cache=F16/F16 " not in report or stats["context"] != cfg["context"]
                        or max(stats["peak_ws"], stats["peak_commit"]) > cfg["ram"] * moe.kv.MIB
                        or stats["peak_local"] + stats["peak_shared"] > cap * moe.kv.MIB
                        or not 1 < stats["output"] <= cfg["tokens"]):
                    raise ValueError("Invalid automatic placement")
                row.update(metrics=stats, optimizer=c.metrics(re.search(r"^Optimizer .+$", raw, re.M)[0]), answer=raw.split("Verifying engine and resources before loading...")[-1]
                           .split("llama.cpp b13361  ")[0].strip())
            row.update(status="ok", strict=row["answer"].strip() == expected,
                       correct=re.findall(r"\w+", row["answer"])[:1] == [expected])
    except KeyboardInterrupt:
        row.update(status="interrupted", log_sha=b.sha(log) if log.exists() else None)
        v.seal(folder / (tag + ".interrupted.json"), row)
        raise
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.TimeoutExpired) as exc:
        row["error"] = str(exc)[:180]
    row.update(end_ac=b.power_source(), log_sha=b.sha(log) if log.exists() else None)
    if log.with_suffix(".memory").exists():
        row["memory_sha"] = b.sha(log.with_suffix(".memory"))
    v.seal(folder / (job["ident"] + ".json"), row)
    return row


def report(folder, rows):
    refs, comparisons, groups = {}, {}, {}
    for row in rows:
        if row["status"] != "ok":
            continue
        group = groups.setdefault(row["arm"], [])
        group.append(row["metrics"]["generation_tok_s"])
        if "direct" in row:
            key = (row["round"], row["task"])
            if row["arm"] == "full":
                refs[key] = row
            elif key in refs:
                ref = refs[key]
                comparisons[row["ident"]] = dict(
                    ppl_delta=row["suffix_ppl"]-ref["suffix_ppl"],
                    **comparison(trace(folder/ref["log"]), trace(folder/row["log"])))
    failed = [r["ident"] for r in rows if r["status"] != "ok"]
    outcomes = {r["ident"]: dict(first_answer=r["correct"], exact=r["strict"],
                gpu=r["metrics"]["effective_blocks"], cpu_prefix=r["metrics"]["cpu_prefix"],
                threads=r["metrics"]["threads"], gpu_cache=r["metrics"]["gpu_cache"])
                for r in rows if r["status"] == "ok"}
    b.save(folder / "summary.json", dict(comparisons=comparisons, failed=failed, outcomes=outcomes,
           generation_tok_s={k: moe.summary(x) for k, x in groups.items()}))
    print(folder, sum(map(len, groups.values())), "completed,", len(failed), "failed")


def run(a):
    moe.PROBE = PROBE
    folder = ROOT / "runs" / a.run / a.suite
    manifest = folder / "protocol.json"
    if not a.summary:
        v.screen(1024)
        folder.mkdir(parents=True, exist_ok=True)
        cfg = moe.protocol(a)
        if cfg["sha"] != MODEL or not 0 < a.restricted < 3500 < a.gpu:
            raise ValueError("020 requires OLMoE Q4_K_M and caps bracketing 3500 MiB")
        cfg.update(caps=[a.gpu, 3500, a.restricted], tasks=[list(task) for task in TASKS], runner=b.sha(Path(__file__)))
        if a.suite == "moe-auto":
            cfg.update(cli=b.sha(CLI), requests=a.requests)
        c.bind(manifest, cfg)
    cfg = json.loads(manifest.read_bytes())
    binding = b.sha(manifest)
    rows, new = [], 0
    try:
        for job in jobs(cfg, 30 if a.summary else a.rounds):
            path = folder / (job["ident"] + ".json")
            if path.exists():
                saved = json.loads(path.read_bytes())
                if not re.fullmatch(job["ident"] + r"-[0-9]+\.log", saved["log"]):
                    raise ValueError("Unexpected trial path")
            if v.completed(path):
                row = json.loads(path.read_bytes())
                if row["binding"] != binding or any(row[k] != x for k, x in job.items()):
                    raise ValueError("Protocol or trial changed")
                if "memory_sha" in row and b.sha((folder / row["log"]).with_suffix(".memory")) != row["memory_sha"]:
                    raise ValueError("Memory trace changed")
            elif a.summary or (a.max_new and new >= a.max_new):
                continue
            else:
                print("Starting", job["ident"], flush=True)
                row = launch(folder, job, cfg, binding)
                new += 1
            rows.append(row)
            if not a.summary and (row["status"] != "ok" or row["end_ac"] != "AC"
                                  or row["metrics"].get("max_deciC", 0) >= 800):
                print("Stopped at retained result", path, row.get("error", ""))
                return 1
    finally:
        report(folder, rows)
    return int(any(r["status"] != "ok" for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("moe-auto", "moe-parity"))
    parser.add_argument("--model", type=Path)
    for option in ("ram", "gpu", "restricted", "max-new"):
        parser.add_argument("--" + option, type=int, default=0)
    parser.add_argument("--requests", type=int, default=1)
    parser.add_argument("--rounds", type=int, choices=range(1, 31), default=1)
    parser.add_argument("--run", required=True)
    parser.add_argument("--summary", action="store_true")
    options = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}", options.run) or not 0 <= options.max_new <= 450:
        parser.error("Invalid label or limit")
    if not 1 <= options.requests <= 1000000 or options.requests > 1 and options.suite != "moe-auto":
        parser.error("Invalid request count")
    (b.ROOT / "build/m6a").mkdir(parents=True, exist_ok=True)
    try:
        v.locked(lambda: sys.exit(run(options)))
    except KeyboardInterrupt:
        sys.exit(130)
