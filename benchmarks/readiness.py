"""025. Frozen Windows readiness trials. Run one suite at a time from PowerShell."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from statistics import median

import validate as v
from validate import b, c

ROOT = b.ROOT / "build/m6f"
CLI = ROOT / "Release/miqos.exe"
STORY = "The yellow kite landed beside a sleeping turtle. When the turtle woke up,"
MATH = "Find the sum of the first 43 positive odd integers and justify the formula step by step."
# prompt, context, output, RAM, GPU, free RAM screen
CASES = {
    "cpu": (STORY, 128, 32, 1536, 0, 2048),
    "full": (MATH, 4096, 64, 7168, 5632, 3100),
    "cap": (MATH, 4096, 64, 7168, 3500, 5300),
    "long": ("A log entry contains no numbers. " * 160 + MATH, 4096, 128, 7168, 5632, 3100),
    "idle": (STORY, 128, 32, 1536, 0, 2048),
}


def fixed(suite):
    return ["cpu4", "cpu8", "cpu23"] if suite == "cpu" else ["cuda8", "cuda23", "vulkan8"]


def jobs(suite):
    if suite == "idle":
        yield 1, "idle"
        yield 1, "resident"
        return
    arms = fixed(suite) + ["instant", "quick", "deep"]
    if suite == "cpu":
        arms.append("seed")
    for i in range(3):
        for arm in arms[i:] + arms[:i]:
            yield i+1, arm
            if arm == "seed":
                yield i+1, "hit"


def command(suite, arm, store):
    prompt, ctx, tokens, ram, gpu, _ = CASES[suite]
    if arm == "idle":
        return [CLI.with_name("idle_benchmark.exe")], {}
    env = {}
    exe = CLI
    if arm == "resident":
        exe = CLI.with_name("calibration_probe.exe")
        env = dict(MIQOS_SECOND=prompt, MIQOS_THIRD=prompt, MIQOS_IDLE="1")
        arm = "cpu8"
    args = [exe, "run", "--prompt", prompt, "--task", "math" if gpu else "completion",
            "--context", ctx, "--tokens", tokens, "--ram-mib", ram, "--details",
            v.MODELS["gpu" if gpu else "cpu"]]
    if gpu:
        args += ["--gpu-mib", gpu, "--require-gpu", "--nvml"]
    match = re.fullmatch(r"(cpu|cuda|vulkan)(\d+)", arm)
    if match:
        engine = "engine-b13361-cuda" if match[1] == "cuda" else "engine-b13361"
        args += ["--engine-dir", b.ROOT/"build"/engine, "--backend", match[1],
                 "--reserve-cores", 24-int(match[2])]
    else:
        mode = {"seed": "deep", "hit": "instant"}.get(arm, arm)
        args += ["--optimize", mode, "--objective", "balanced" if gpu else "generation",
                 "--history", store]
        if mode != "instant":
            args += ["--seconds", 4 if mode == "quick" else 5]
        if arm == "seed":
            args += ["--recalibrate"]
    return args, env


def profiles(store):
    return {p.name: b.sha(p) for p in (store/"profiles4").glob("*.dat")}


def record(path, binding):
    if not v.completed(path):
        return None
    row = json.loads(path.read_bytes())
    if (row["binding"] != binding or row["id"] != path.stem or
            b.sha((path.parent/row["log"]).with_suffix(".memory")) != row["memory"]):
        raise ValueError(f"Trial or memory evidence changed: {path}")
    if "profiles" in row and profiles(path.parent/row["store"]) != row["profiles"]:
        raise ValueError(f"Seed changed: {path}")
    return row


def launch(folder, suite, name, arm, binding, seed):
    available = v.screen(CASES[suite][-1])
    log = folder / f"{name}-{time.time_ns()}.log"
    store = seed["store"] if arm == "hit" else log.stem+"-private"
    args, env = command(suite, arm, folder/store)
    start = time.perf_counter()
    try:
        with b.server(args, CLI.parent, log, dict(b.environment(), **env)) as proc:
            code = proc.wait(timeout=180)
            wall = 1000*(time.perf_counter()-start)
    except subprocess.TimeoutExpired:
        code, wall = "timeout", None
    row = dict(id=name, binding=binding, log=log.name, log_sha=b.sha(log),
               memory=b.sha(log.with_suffix(".memory")), exit=code, ac=b.power_source(),
               available=available, wall_ms=wall, store=store)
    if arm == "seed":
        row["profiles"] = profiles(folder/store)
    # Retain even incomplete or unparseable reports before attempting analysis.
    v.seal(folder/(name+".json"), row)


def parse(folder, row, suite, arm):
    raw = (folder/row["log"]).read_bytes().replace(b"\r\n", b"\n")
    if row["exit"] or row["ac"] != "AC":
        return "failed", {}
    if arm == "idle":
        return ("diagnostic" if raw.count(b"FOOTPRINT phase=") == 4 else "failed"), {}
    if arm == "resident":
        ids = re.findall(rb"(?m)^TOKENS \d+ ([\d ]+)$", raw)
        requests = re.findall(rb"(?m)^REQUEST .+", raw)
        ok = (len(requests) == len(ids) == 3 and len(set(ids)) == 1
              and len(ids[0].split()) == CASES[suite][2] and b"FOOTPRINT phase=unloaded" in raw)
        return ("diagnostic" if ok else "failed"), {}
    _, ctx, tokens, ram, gpu, _ = CASES[suite]
    body, report = raw.rsplit(b"\nllama.cpp b13361  ", 1)
    header, answer = body.rsplit(b"Verifying engine and resources before loading...\n", 1)
    header, report = header.decode(errors="replace"), report.decode()
    m = c.metrics(report)
    m.update(backend=report.split()[0].lower(), text=hashlib.sha256(answer).hexdigest(),
             elapsed_ms=0, reused=0, attempts=0, fallbacks=0, wall_ms=row["wall_ms"])
    if arm in fixed(suite):
        if m["backend"]+str(m["threads"]) != arm or "Retrying" in header:
            return "excluded", m
    else:
        m.update(c.metrics(re.search(r"(?m)^Optimizer .+", header)[0]))
        m["fallbacks"] = int(re.search(r"(?m)^Execution fallbacks=(\d+)", header)[1])
    if (m["peak_ws"]+m["peak_shared"] > ram*2**20 or m["peak_commit"] > ram*2**20
            or m["peak_local"]+m["peak_shared"] > gpu*2**20 or m["ac_start"] != 1 or m["ac_end"] != 1
            or gpu and not 0 < m.get("max_deciC", 0) < 800):
        return "failed", m
    if (m["fallbacks"] or m["context"] != ctx or m["input"] <= 0 or m["output"] != tokens
            or "cache=F16/F16" not in report or bool(gpu) != bool(m["offload"])
            or arm == "hit" and not m["reused"]):
        return "excluded", m
    return "complete", m


def summarize(suite, rows):
    if suite == "idle":
        return
    reference = rows.get(f"1-{fixed(suite)[0]}")
    if not reference:
        return
    groups = {}
    for name, m in rows.items():
        if (m["input"], m["text"]) != (reference["input"], reference["text"]):
            print(name, "excluded: different input count or answer")
            continue
        groups.setdefault(name.split("-")[1], []).append(m)
    for key, pick in (("generation_tok_s", max), ("wall_ms", min)):
        complete = {a: median(r[key] for r in group) for a, group in groups.items() if len(group) == 3}
        refs = [a for a in fixed(suite) if a in complete]
        if not refs:
            print(key, "no complete reference")
            continue
        best = pick(refs, key=complete.get)
        print(key, "best", best)
        for arm, value in complete.items():
            span = [r[key] for r in groups[arm]]
            regret = (1-value/complete[best]) * (100 if pick is max else -100)
            print(f"{arm} {value:.2f} [{min(span):.2f},{max(span):.2f}] regret {regret:.2f}%")


def run(a):
    folder = ROOT/"runs"/a.label/a.suite
    manifest = folder/"protocol.json"
    if not a.summary:
        gpu = CASES[a.suite][4]
        model = b.sha(v.MODELS["gpu" if gpu else "cpu"])
        if model != (b.MODEL_SHA if gpu else c.STORIES):
            raise ValueError("Unexpected model")
        files = [Path(mod.__file__) for mod in (b, c, v)] + [Path(__file__), CLI,
                 b.ROOT/"docs/benchmarks/025-plan.md"]
        if a.suite == "idle":
            files += [CLI.with_name("idle_benchmark.exe"), CLI.with_name("calibration_probe.exe")]
        folder.mkdir(parents=True, exist_ok=True)
        c.bind(manifest, dict(suite=a.suite, model=model, files={p.name:b.sha(p) for p in files},
                              windows=sys.getwindowsversion().build, host=c.digest(os.environ["COMPUTERNAME"]),
                              processor=os.environ["PROCESSOR_IDENTIFIER"], logical=os.cpu_count()))
    binding = b.sha(manifest)
    rows, seed, new, count, failed = {}, None, 0, 0, False
    schedule = list(jobs(a.suite))
    for i, arm in schedule:
        name = f"{i}-{arm}"
        path = folder/(name+".json")
        row = record(path, binding)
        if not row:
            if a.summary or failed or (a.max_new and new >= a.max_new):
                continue
            launch(folder, a.suite, name, arm, binding, seed)
            row = record(path, binding)
            new += 1
        if arm == "seed":
            seed = row
        status, metrics = parse(folder, row, a.suite, arm)
        count += 1
        print(name, status, row["exit"], round(row["wall_ms"] or 0, 1), "ms",
              *(metrics.get(k, "-") for k in ("backend", "threads", "offload", "output", "reused")))
        if status == "complete":
            rows[name] = metrics
        failed |= status == "failed"
    print(count, "of", len(schedule), "sealed,", new, "new")
    summarize(a.suite, rows)
    if failed:
        raise SystemExit("Stopped at retained failure. Inspect logs before a separate run.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=CASES)
    parser.add_argument("label")
    parser.add_argument("--max-new", type=int, default=0, choices=range(25))
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}", args.label):
        parser.error("Invalid label")
    (b.ROOT/"build/m6a").mkdir(exist_ok=True)
    v.locked(lambda: run(args))
