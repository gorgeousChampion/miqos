"""017 matched cold cache measurements. No optimizer history or external data."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

import validate as v
from regret import summary

b, c = v.b, v.c
ROOT = b.ROOT / "build/m6d1"
PROBE = ROOT / "Release/calibration_probe.exe"
MIB = 1 << 20
SUITES = ("kv-stories", "kv-qwen", "kv-long")
FORMATS = {"f16": "F16/F16", "bf16": "BF16/BF16", "q8-f16": "Q8_0/F16",
           "q8": "Q8_0/Q8_0", "q8-q4": "Q8_0/Q4_0", "q4": "Q4_0/Q4_0"}
QUESTIONS = {
    "story": "One day a small bird landed on a fence. A little girl opened her hand and the bird",
    "math": "Add 537 and 284. Write just the decimal answer without any working. The answer is",
    "single": "\nQuestion: What is the access code for the amber box? Give only the digits.\nAnswer:",
    "multi": "\nList the access codes for the amber, violet and silver boxes in that order. Digits only.\nAnswer:"
}


def jobs(suite, rounds):
    for n in range(1, rounds + 1):
        if suite == "kv-stories":
            groups = [(0, False, ["f16", "bf16"])]
        elif suite == "kv-qwen":
            groups = [(0, False, ["f16", "bf16", "q8-f16"]), (0, True, ["f16", "q8", "q8-q4", "q4"])]
        else:
            # The first eight cover the reference and most aggressive pair at all depths.
            groups = [(d, True, arms) for arms in (["f16", "q4"], ["q8", "q8-q4"]) for d in (10, 50, 90, 100)]
        for depth, flash, arms in groups:
            for pair in arms if n % 2 else reversed(arms):
                ident = f"{n:02d}-{depth:03d}-{int(flash)}-{pair}"
                yield dict(ident=ident, round=n, depth=depth, flash=flash, pair=pair)


def settings(suite):
    cpu = suite == "kv-stories"
    return dict(kind="cpu" if cpu else "gpu", ram=1536 if cpu else 8192, gpu=0 if cpu else 7000,
                minimum=2048 if cpu else 3100, context=128 if cpu else 4096, tokens=32, threads=8)


def protocol(suite, cfg):
    target = c.STORIES if not cfg["gpu"] else b.MODEL_SHA
    if b.sha(v.MODELS[cfg["kind"]]) != target:
        raise ValueError("Model digest mismatch")
    if cfg["gpu"]:
        c.PROBE = PROBE
        machine = c.machine()
    else:
        lines = subprocess.check_output([PROBE], text=True, timeout=30).splitlines()
        machine = dict(os=sys.getwindowsversion().build, masks=c.cpu_sets(),
                       cpu=[s for s in lines if s.startswith(("CPU model:", "Physical cores:", "Total RAM:",
                                                              "Logical processors:", "Core class "))])
    return dict(suite=suite, settings=cfg, model=target, probe=b.sha(PROBE), machine=machine,
                scripts=[b.sha(Path(m.__file__)) for m in (v, b, c, sys.modules[__name__])])


def arguments(cfg, job):
    gpu = cfg["gpu"]
    depth = job["depth"]
    shape = ("multi" if depth == 100 else "single") if depth else ("math" if gpu else "story")
    args = [PROBE, "run", "--details", "--task", "math" if gpu else "completion", "--context", cfg["context"],
            "--tokens", cfg["tokens"], "--ram-mib", cfg["ram"], "--prompt", QUESTIONS[shape],
            "--reserve-cores", 24-cfg["threads"], "--kv", job["pair"], "--backend", "cuda" if gpu else "cpu",
            "--engine-dir", b.ROOT/"build"/("engine-b13361-cuda" if gpu else "engine-b13361"), v.MODELS[cfg["kind"]]]
    if gpu:
        args.extend(["--gpu-mib", gpu, "--require-gpu", "--nvml"])
    env = dict(b.environment(), MIQOS_FLASH=str(int(job["flash"])), MIQOS_DEPTH=str(depth), MIQOS_QUALITY="1")
    return args, env


def accuracy(answer, depth, gpu):
    if not gpu:
        return None
    expected = [3719, 8256, 4602] if depth == 100 else [3719] if depth else [821]
    numbers = re.findall(r"\d+", answer, flags=re.ASCII)
    return numbers[:len(expected)] == list(map(str, expected))


def divergence(a, b):
    # Jensen-Shannon divergence after common coarsening, in nats.
    if len(a) != len(b) or not a:
        raise ValueError("Inconsistent probability vectors")
    return sum(p * math.log(2*p/(x+y))/2 for x, y in zip(a, b) for p in (x, y) if p)


def parse(log, job, cfg):
    raw = log.read_text(encoding="utf8", errors="replace")

    def one(pattern):
        matches = re.findall(pattern, raw, re.M)
        if len(matches) != 1:
            raise ValueError("Missing or ambiguous probe evidence: " + pattern)
        return matches[0]

    gpu = cfg["gpu"]
    ctx = cfg["context"]
    report = raw[raw.rindex("llama.cpp b13361  "):]
    stats = c.metrics(report)
    trace = c.metrics(one(r"^TRACE .*"))
    expected = FORMATS[job["pair"]]
    if (report.split()[2] != ("CUDA" if gpu else "CPU") or f"cache={expected} " not in report
            or stats["context"] != ctx or stats["allocated_ctx"] != (ctx+255)//256*256
            or stats["threads"] != cfg["threads"] or stats["gpu_cache"] != int(bool(gpu))
            or stats["offload"] != (29 if gpu else 0) or gpu and "offloaded 29/29 layers" not in raw
            or trace["batch"] != 128 or trace["micro"] != 128 or trace["mask"] or not trace["affinity"]
            or trace["flash"] != int(job["flash"])
            or one(r"flash_attn\s*=\s*(\w+)") != ("enabled" if job["flash"] else "disabled")):
        raise ValueError("Backend, context, placement or kernel changed")
    device, size = one(r"^llama_kv_cache:\s+(\w+) KV buffer size =\s+([\d.]+) MiB")
    key, k, value, val = one(r"K \((\w+)\):\s+([\d.]+) MiB, V \((\w+)\):\s+([\d.]+) MiB")
    rotations = re.findall(r"^init_rotation:\s+(\w+) rotation buffer size =\s+([\d.]+) MiB", raw, re.M)
    predicted = sum(map(int, one(r", KV (\d+) / (\d+)")))
    host, local, tables = map(int, one(r"KV rotation in buffers (\d+) / (\d+), host tables (\d+)"))
    rotation = sum(float(x) for _, x in rotations)
    if (device != ("CUDA0" if gpu else "CPU") or f"{key}/{value}" != expected.lower()
            or abs(float(size)-predicted/MIB) > .006 or abs(float(size)-float(k)-float(val)) > .016
            or any(d != device for d, _ in rotations) or abs(rotation-(host+local)/MIB) > .006):
        raise ValueError("Observed cache does not match prediction")
    ids = list(map(int, one(r"^TOKENS 0 ([\d ]+)$").split()))
    prompt, labels, nll, positions = one(r"^QUALITY prompt=([0-9a-f]{64}) labels=(\d+) nll=([\d.]+) positions=([\d,]+)$")
    mass = list(map(float, one(r"^MASS (.*)$").split()))
    answer = bytes.fromhex(one(r"^ANSWER ([0-9a-f]*)$")).decode("utf8", errors="replace")
    depth = job["depth"]
    depths = [10, 50, 90] if depth == 100 else [depth, 0, 0]
    if (len(mass) != 256 or any(p < 0 or not math.isfinite(p) for p in mass) or abs(sum(mass)-1) > 1e-7
            or int(labels) != min(16, stats["input"]-1) or not 0 <= float(nll) < 700
            or list(map(int, positions.split(","))) != [stats["input"]*d//100 for d in depths]
            or depth and stats["input"] + cfg["tokens"] != ctx
            or stats["output"] != len(ids) or not 0 < len(ids) <= cfg["tokens"]
            or min(stats[k] for k in ("prompt_ms", "first_ms", "peak_ws", "peak_commit")) <= 0
            or max(stats["peak_ws"], stats["peak_commit"]) > cfg["ram"]*MIB
            or stats["peak_local"] + stats["peak_shared"] > gpu*MIB
            or gpu and (not stats["peak_local"] or not 0 < stats["max_deciC"] < 800)
            or stats["ac_start"] != 1 or stats["ac_end"] != 1):
        raise ValueError("Invalid workload, telemetry, quality or resources")
    trigrams = list(zip(ids, ids[1:], ids[2:]))
    return dict(metrics=stats, kv_mib=float(size), key_mib=float(k), value_mib=float(val), rotation_mib=rotation,
                tables=tables, predicted=predicted, prompt=prompt, labels=int(labels), nll=float(nll),
                suffix_ppl=math.exp(float(nll)), mass=mass, positions=positions, output_hash=c.digest(ids),
                early_stop=len(ids) < cfg["tokens"], accurate=accuracy(answer, depth, gpu),
                repeated_trigrams=1-len(set(trigrams))/len(trigrams) if trigrams else None,
                cold_first_ms=trace["before_load_ms"] + stats["first_ms"])


def launch(folder, job, cfg, binding):
    free = v.screen(cfg["minimum"])
    tag = job["ident"] + "-" + str(time.time_ns())
    log = folder/(tag + ".log")
    args, env = arguments(cfg, job)
    row = dict(**job, binding=binding, log=log.name, available=free, start=time.time(), status="failed")
    start = time.perf_counter()
    try:
        with b.server(args, PROBE.parent, log, env) as proc:
            row["exit"] = proc.wait(timeout=180)
            row["wall_ms"] = round(1000*(time.perf_counter()-start), 3)
        if row["exit"] == 0:
            row.update(parse(log, job, cfg))
            row["status"] = "ok"
    except KeyboardInterrupt:
        row.update(status="interrupted", log_sha=b.sha(log) if log.exists() else None)
        v.seal(folder/(tag + ".interrupted.json"), row)
        raise
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.TimeoutExpired) as exc:
        row["error"] = str(exc)[:180]
    row.update(end_ac=b.power_source(), log_sha=b.sha(log))
    if log.with_suffix(".memory").exists():
        row["memory_sha"] = b.sha(log.with_suffix(".memory"))
    v.seal(folder/(job["ident"] + ".json"), row)
    return row


def report(folder, rows):
    counts = Counter(r["status"] for r in rows)
    good = [r for r in rows if r["status"] == "ok"]
    refs = {(r["round"], r["depth"], r["flash"]): r for r in good if r["pair"] == "f16"}
    comparisons, groups = [], {}
    for r in good:
        ref = refs.get((r["round"], r["depth"], r["flash"]))
        if not ref or r is ref:
            continue
        if any(ref[k] != r[k] for k in ("prompt", "labels", "positions")):
            raise ValueError("Comparison requires identical tokenized input")
        a, z = ref["metrics"], r["metrics"]
        limits = [m.get(k, 0) for m in (a,z) for k in ("limit_min_mW", "limit_max_mW")]
        power_match = bool(min(limits) and max(limits) <= 1.05*min(limits)) if a["offload"] else None
        comparisons.append(dict(ident=r["ident"], reference=ref["ident"], power_match=power_match,
                                kv_saved_mib=ref["kv_mib"]-r["kv_mib"], ppl_delta=r["suffix_ppl"]-ref["suffix_ppl"],
                                js_nats=divergence(ref["mass"], r["mass"]), same_tokens=r["output_hash"] == ref["output_hash"],
                                same_length=a["output"] == z["output"], accuracy=[ref["accurate"], r["accurate"]]))
    for pair, flash in sorted({(r["pair"], r["flash"]) for r in good}):
        arm = [r for r in good if (r["pair"], r["flash"]) == (pair, flash)]
        name = pair + ("-flash" if flash else "")
        groups[name] = dict(n=len(arm), correct=sum(r["accurate"] is True for r in arm),
                            graded=sum(r["accurate"] is not None for r in arm),
                            early_stops=sum(r["early_stop"] for r in arm),
                            outputs_per_depth={d: len({r["output_hash"] for r in arm if r["depth"] == d})
                                               for d in {r["depth"] for r in arm}},
                            **{k: summary([r[k] for r in arm if r[k] is not None]) for k in
                               ("kv_mib", "rotation_mib", "suffix_ppl", "repeated_trigrams", "cold_first_ms")},
                            **{k: summary([r["metrics"][k] for r in arm if k in r["metrics"]]) for k in
                               ("peak_ws", "peak_commit", "peak_local", "peak_shared", "max_deciC", "max_mW",
                                "prompt_tok_s", "generation_tok_s")})
    print(folder.name, dict(counts), len(comparisons), "paired comparisons")
    b.save(folder/"summary.json", dict(counts=counts, groups=groups, comparisons=comparisons,
                                      failure_rate=counts["failed"]/len(rows) if rows else None))


def run(args):
    left = args.max_new
    verdict = 0
    for suite in dict.fromkeys(args.suites):
        folder = ROOT/"runs"/args.run/suite
        cfg = settings(suite)
        manifest = folder/"protocol.json"
        if not args.summary:
            v.screen(cfg["minimum"])
            folder.mkdir(parents=True, exist_ok=True)
            c.bind(manifest, protocol(suite, cfg))
        binding = b.sha(manifest)
        rows = []
        try:
            for job in jobs(suite, args.rounds):
                path = folder/(job["ident"] + ".json")
                if v.completed(path):
                    row = json.loads(path.read_bytes())
                    if row["binding"] != binding or any(row[k] != x for k,x in job.items()):
                        raise ValueError("Protocol or trial changed")
                    if "memory_sha" in row and b.sha((folder/row["log"]).with_suffix(".memory")) != row["memory_sha"]:
                        raise ValueError("Process monitor evidence changed")
                elif args.summary or (args.max_new and not left):
                    continue
                else:
                    print(suite, job["ident"], flush=True)
                    row = launch(folder, job, cfg, binding)
                    left -= 1
                rows.append(row)
                if row["status"] != "ok" or row["end_ac"] != "AC":
                    verdict = 1
                    if not args.summary:
                        print("Stopped at retained result", path, row.get("error", ""))
                        return verdict
        finally:
            report(folder, rows)
        if args.max_new and not left and not args.summary:
            break
    return verdict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suites", nargs="+", choices=SUITES)
    parser.add_argument("--run", required=True)
    parser.add_argument("--rounds", type=int, choices=range(1,31), default=1)
    parser.add_argument("--max-new", type=int, default=0)
    parser.add_argument("--summary", action="store_true")
    options = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}", options.run) or options.max_new < 0:
        parser.error("Invalid run label or limit")
    (b.ROOT/"build/m6a").mkdir(parents=True, exist_ok=True)
    try:
        v.locked(lambda: sys.exit(run(options)))
    except KeyboardInterrupt:
        sys.exit(130)
