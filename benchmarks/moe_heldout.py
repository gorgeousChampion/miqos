"""021 frozen MoE validation. Run through scripts/benchmark.ps1."""
import argparse
import ctypes
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
import time

import moe_heldout_report as report
import moe
import moe_validation as parity

b, c, v = moe.b, moe.c, moe.v
ROOT = b.ROOT/"build/m6d2d"
EXE = ROOT/"Release/moe_holdout.exe"
TASKS = json.loads(Path(__file__).with_name("heldout_moe.json").read_bytes())
CAPS = {2048: ((4,12),(16,12)), 3500: ((9,7),(16,6)), 5632: ((8,8),(16,8))}
if c.digest(TASKS) != "54405ad679805109f4c297ad4a06e242be86ebe5706e3178668e6a893bdfd2ad":
    raise ValueError("Inputs differ from the frozen 021 protocol")


def jobs(rounds):
    for n in range(1, rounds+1):
        order = []
        for i, (task, *_) in enumerate(TASKS):
            order.extend([(i,5632,"full"),(i,0,"cpu")])
            for cap in CAPS:
                pair = [(i,cap,"layers"),(i,cap,"experts")]
                order.extend(pair if n % 2 else pair[::-1])
                order.extend((i,cap,a) for a in ("instant","quick","deep","lookup"))
        # Prioritize the informative smoke subset without duplicating it.
        if n == 1:
            def priority(x):
                i, cap, arm = x
                if i == 0 and arm not in ("quick","deep","lookup"):
                    return 0
                if i == 0 and cap == 3500:
                    return 1
                if i == 1 and (arm == "full" or arm == "instant" and cap < 5632):
                    return 2
                return 3
            order.sort(key=priority)
        for i, cap, arm in order:
            name = TASKS[i][0]
            yield dict(ident=f"{n:02}-{name}-{cap}-{arm}", round=n, task=name, index=i,
                       cap=cap, arm=arm, fixed=arm in ("full","cpu","experts","layers"))


def placement(job):
    if job["arm"] == "cpu":
        return 0,16
    if job["arm"] == "full":
        return 16,0
    return CAPS[job["cap"]][int(job["arm"] == "experts")]


def arguments(cfg, job, folder):
    name, prompt, count = job["arm"], TASKS[job["index"]][2], TASKS[job["index"]][1]
    cap = job["cap"]
    args = [EXE, "run", "--details", "--ram-mib", cfg["ram"], "--gpu-mib", cap,
            "--prompt", prompt, "--tokens", count, "--context", 512, cfg["model"]]
    if cap:
        args.append("--nvml")
    if job["fixed"]:
        g, n = placement(job)
        return args + ["--moe-static","--backend","cuda" if cap else "cpu","--kv","f16",
                       "--reserve-cores",cfg["machine"]["cores"]-8,
                       "--gpu-blocks",g,"--cpu-expert-blocks",n]
    mode = "instant" if name == "lookup" else name
    args += ["--moe-auto","--objective","generation","--optimize",mode]
    if name == "instant":
        return args + ["--no-history"]
    # Lookup shares only its own round's Deep store.
    store = folder/f"h{job['round']}-{job['index']}-{cap}-{'q' if name == 'quick' else 'd'}"
    return args + ["--history",store,"--requests",cfg["requests"]]


def counter(function):
    ticks = ctypes.c_longlong()
    if not function(ctypes.byref(ticks)):
        raise OSError("No Windows performance counter")
    return ticks.value


def parse(raw, job, start, freq, wall):
    def one(pattern):
        matches = re.findall(pattern, raw, re.M)
        if len(matches) != 1:
            raise ValueError("Missing or repeated " + pattern)
        return matches[0]

    task, limit, _, expected = TASKS[job["index"]]
    m = c.metrics(raw[raw.rindex("llama.cpp b13361  "):])
    direct, steps, missed, error, first, end = one(
        r"^HELD direct=([01]) compared=(\d+) mismatches=(\d+) error=([\d.eE+-]+) first=(\d+) end=(\d+)$")
    first_ms, end_ms = [(int(t)-start)*1000/freq for t in (first,end)]
    if not 0 < first_ms <= end_ms <= wall + 1:
        raise ValueError("Invalid counter ordering")
    if bool(int(direct)) != job["fixed"] or int(steps) != (0 if job["fixed"] else m["output"]):
        raise ValueError("Missing direct execution control")
    g, n, cap = m["effective_blocks"], m["cpu_prefix"], job["cap"]
    if (not 0 <= g <= 16 or not 16-g <= n <= 16 or m["requested_blocks"] != g
            or m["verified"] != 195 or m["routed_cpu"] != n*3 or m["routed_gpu"] != (16-n)*3
            or m["offload"] != (g+1 if g else 0) or bool(g) != bool(m["peak_local"])
            or m["context"] != 512 or "cache=F16/F16 " not in raw or not 1 <= m["output"] <= limit
            or m["ac_start"] != 1 or m["ac_end"] != 1 or not m["peak_ws"] or not m["peak_commit"]
            or max(m["peak_ws"], m["peak_commit"]) > 7168*moe.kv.MIB
            or m["peak_local"]+m["peak_shared"] > cap*moe.kv.MIB):
        raise ValueError("Effective configuration or resource check failed")
    if job["fixed"] and (m["threads"] != 8 or (g,n) != placement(job)):
        raise ValueError("Fixed placement changed")
    opt = {} if job["fixed"] else c.metrics(one(r"^Optimizer .+$"))
    if not job["fixed"] and "flash off" not in one(r"^Execution fallbacks=.+$"):
        raise ValueError("Unexpected kernel")
    forecasts = re.findall(r"^FORECAST interval=([\d.]+) prompt=([\d.]+) inputs=(\d+)$", raw, re.M)
    if not forecasts or not float(forecasts[-1][0]) > 0:
        raise ValueError("Missing forecast")
    values = report.logits(raw)
    if not all(map(math.isfinite, values)):
        raise ValueError("Invalid logits")
    inp, out = [list(struct.unpack(f"<{m[key]}i", bytes.fromhex(one("^"+label+" ([0-9a-f]+)$"))))
                for label,key in (("INPUT","input"),("OUTPUT","output"))]
    if (not 0 < len(inp) <= 512-limit or min(inp+out) < 0 or max(inp+out) >= len(values)
            or max(range(len(values)), key=values.__getitem__) != out[0]):
        raise ValueError("Invalid prompt, answer or first greedy ID")
    answer = bytes.fromhex(one(r"^ANSWER ([0-9a-f]*)$")).decode("utf8", errors="replace")
    return dict(metrics=m, first_ms=first_ms, end_ms=end_ms, outer_ms=wall, ids=out, input_ids=inp,
                answer=answer, early=len(out) < limit, **report.score(task, expected, answer),
                interval=float(forecasts[-1][0]), search_ms=opt.get("elapsed_ms",0),
                attempts=opt.get("attempts",0), reused=opt.get("reused",0),
                choice=f"{g}/{n}/{m['threads']}/kv{m['gpu_cache']}",
                direct_ok=int(missed)==0 and float(error)==0,
                compared=int(steps), mismatches=int(missed), max_error=float(error))


def launch(folder, cfg, job, binding):
    available = v.screen(1024)
    tag = job["ident"] + "-" + str(time.time_ns())
    log = folder/(tag+".log")
    row = dict(**job, available=available, binding=binding, status="failed", log=log.name)
    try:
        args = arguments(cfg, job, folder)
        env = b.environment()
        kernel = ctypes.windll.kernel32
        freq = counter(kernel.QueryPerformanceFrequency)
        start = counter(kernel.QueryPerformanceCounter)
        with b.server(args, EXE.parent, log, env) as proc:
            row["exit"] = proc.wait(timeout=240)
            wall = (counter(kernel.QueryPerformanceCounter)-start)*1000/freq
        if not row["exit"]:
            row.update(parse(log.read_text(encoding="utf8",errors="replace"), job, start, freq, wall))
            row["status"] = "ok"
    except KeyboardInterrupt:
        row.update(status="interrupted", log_sha=b.sha(log) if log.exists() else None)
        v.seal(folder/(tag+".interrupted.json"),row)
        raise
    except (KeyError, ValueError, OSError, RuntimeError, subprocess.TimeoutExpired, struct.error) as exc:
        row["error"] = str(exc)[:180]
    if not log.exists():
        log.touch(exist_ok=False)
    row.update(log_sha=b.sha(log), end_ac=b.power_source())
    if log.with_suffix(".memory").exists():
        row["memory_sha"] = b.sha(log.with_suffix(".memory"))
    v.seal(folder/(job["ident"]+".json"),row)
    return row


def saved(folder, job, binding):
    path = folder/(job["ident"]+".json")
    if not path.exists():
        return None
    row = json.loads(path.read_bytes())
    if (not re.fullmatch(job["ident"]+r"-\d+\.log",row["log"]) or row["binding"] != binding
            or any(row[k] != value for k,value in job.items()) or not v.completed(path)
            or "memory_sha" in row and b.sha((folder/row["log"]).with_suffix(".memory")) != row["memory_sha"]):
        raise ValueError("Incompatible or damaged evidence")
    return row


def run(a):
    folder = ROOT/"runs"/a.run/a.suite
    manifest = folder/"protocol.json"
    if not a.summary:
        if (a.ram,a.gpu,a.restricted) != (7168,5632,2048):
            raise ValueError("Use -RamMiB 7168 -GpuMiB 5632 -RestrictedMiB 2048")
        v.screen(1024)
        moe.PROBE = EXE
        cfg = moe.protocol(a)
        if cfg["sha"] != parity.MODEL or cfg["threads"] != 8:
            raise ValueError("Wrong model or insufficient CPU cores for 021")
        for k in ("tokens","prompt"):
            del cfg[k]
        cfg.update(tasks=TASKS, requests=a.requests, caps=list(CAPS), freeze="26b32a8",
                   runner=[b.sha(Path(x.__file__)) for x in (sys.modules[__name__],parity,report)])
        folder.mkdir(parents=True,exist_ok=True)
        c.bind(manifest,cfg)
    binding = b.sha(manifest)
    rows, count = [], 0
    for job in jobs(30 if a.summary else a.rounds):
        row = saved(folder,job,binding)
        if not row and not a.summary:
            if a.max_new and count >= a.max_new:
                break
            print("Starting",job["ident"],flush=True)
            row = launch(folder,cfg,job,binding)
            count += 1
        if row:
            rows.append(row)
            if not a.summary and (row["status"] != "ok" or row["end_ac"] != "AC"
                                  or row["metrics"].get("max_deciC",0) >= 800):
                print("Retained stop",row["log"],row.get("error",""))
                break
    summary = report.summarize(folder,rows)
    b.save(folder/"summary.json",summary)
    print(folder,len(rows),"records,",len(summary["failed"]),"failed,",count,"new")
    return int(bool(summary["failed"]) or any(r["end_ac"] != "AC" or
               r["metrics"].get("max_deciC",0) >= 800 for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite",choices=["moe-heldout"])
    parser.add_argument("--run",required=True)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--requests",type=int,choices=[2,10,50],default=10)
    parser.add_argument("--rounds",type=int,choices=range(1,31),default=1)
    for flag in ("ram","gpu","restricted","max-new"):
        parser.add_argument("--"+flag,type=int,default=0)
    parser.add_argument("--summary",action="store_true")
    opts = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}",opts.run) or not 0 <= opts.max_new <= 450:
        parser.error("Invalid label or limit")
    (b.ROOT/"build/m6a").mkdir(parents=True,exist_ok=True)
    try:
        v.locked(lambda: sys.exit(run(opts)))
    except KeyboardInterrupt:
        sys.exit(130)
