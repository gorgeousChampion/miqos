"""022. Matched b13361 memory trials, with existing 017 and 019 checks."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import kv
import moe
import moe_validation

b, c, v = kv.b, kv.c, kv.v
ROOT = b.ROOT/"build/m6d3"
PROBE = ROOT/"Release/calibration_probe.exe"
SUITES = ("memory-stories", "memory-qwen", "memory-olmoe")


def jobs(suite, rounds):
    arms = {"stories": (0,0)} if suite == "memory-stories" else (
        {"qwen": (28,0)} if suite == "memory-qwen" else {"layers": (8,8), "experts": (16,8), "cpu": (0,16)})
    for n in range(1, rounds+1):
        for arm, (blocks, prefix) in arms.items():
            modes = ["copy","mmap"] + (["pageable"] if blocks else [])
            for mode in (modes if n % 2 else modes[::-1]):
                yield dict(ident=f"{n:02}-{arm}-{mode}", arm=arm, round=n, mode=mode,
                           blocks=blocks, prefix=prefix, pair="f16", depth=0, flash=False)


def protocol(a):
    if not 0 < a.ram <= 7168 or not 0 <= a.gpu <= 5632 or bool(a.gpu) != (a.suite != "memory-stories"):
        raise ValueError("Provide RAM and applicable GPU ceilings within 7168 / 5632 MiB")
    if not a.model:
        raise ValueError("Provide a local model")
    model = a.model.resolve(strict=True)
    if a.suite == "memory-olmoe":
        cfg = moe.protocol(a)
        if cfg["sha"] != moe_validation.MODEL or cfg["threads"] != 8:
            raise ValueError("Expected the approved 019 model and eight usable cores")
    else:
        kind = "gpu" if a.gpu else "cpu"
        v.MODELS[kind] = model
        settings = dict(kind=kind, gpu=a.gpu, ram=a.ram, context=512 if a.gpu else 128,
                        threads=8, tokens=24)
        cfg = kv.protocol(a.suite, settings)
        cfg.update(**settings, path=str(model))
    cfg.update(runner=b.sha(Path(__file__)), protocol=22)
    return cfg


def validate(raw, job, row):
    m = row["metrics"]
    mode = job["mode"]
    mapped = mode == "mmap"
    if (not re.search(r"^MEMORY strategy="+mode+" ",raw,re.M)
            or bool(m["view_bytes"]) != mapped or bool(m["released"]) != mapped
            or mapped and (not m["mmap_supported"] or not re.search(r"CPU_Mapped\s+model buffer size",raw))
            or mode == "pageable" and (m["host_buffer_cap"] or m["cuda_output"])
            or m["locked_bytes"] or m["lock_requested"] or not m["steady_samples"]
            or m["ac_start"] != 1 or m["ac_end"] != 1 or m["output"] <= 1):
        raise ValueError("Unverified memory strategy, residency, cleanup or power state")
    if mapped and (m["view_bytes"] > m["predicted_host"] or m["valid_pages"] > m["sampled_pages"]):
        raise ValueError("Invalid mapped envelope or page counts")
    row["completion_ms"] = row["cold_first_ms"] + m["generation_ms"]
    row["buffers"] = re.findall(r"^.*(?:model|output|compute) buffer size =.*$",raw,re.M)


def preflight_refusal(job, code, text):
    # Only the named parent preflight can be skipped. Worker failures,
    # resource aborts, changed evidence and unknown exits still stop.
    return (job["mode"] == "mmap" and code == 1 and text.strip() ==
            "Unexpected error: Full model mapping exceeds live memory allowances. Use copy loading.")


def launch(folder, cfg, job, binding):
    free = v.screen(1024)
    tag = job["ident"] + "-" + str(time.time_ns())
    log = folder/(tag+".log")
    is_moe = cfg["suite"] == "memory-olmoe"
    if is_moe:
        args, cap = moe.arguments(cfg,job)
        env = dict(b.environment(),MIQOS_QUALITY="1")
    else:
        args, env = kv.arguments(cfg,job)
    args += ["--memory",job["mode"]]
    row = dict(**job,binding=binding,status="failed",available=free,log=log.name)
    try:
        started = time.perf_counter()
        with b.server(args,PROBE.parent,log,env) as proc:
            row["exit"] = proc.wait(timeout=240)
            row["outer_ms"] = (time.perf_counter()-started)*1000
        if preflight_refusal(job,row["exit"],log.read_text(encoding="utf8",errors="replace")):
            row.update(status="declined",error="Insufficient live allowance for full view")
        elif not row["exit"]:
            row.update(moe.parse(log,job,cfg,cap) if is_moe else kv.parse(log,job,cfg))
            validate(log.read_text(encoding="utf8",errors="replace"),job,row)
            row["status"] = "ok"
    except KeyboardInterrupt:
        row.update(status="interrupted", log_sha=b.sha(log) if log.exists() else None)
        v.seal(folder/(tag+".interrupted.json"),row)
        raise
    except (KeyError, ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        row["error"] = str(exc)[:180]
    if not log.exists():
        log.touch(exist_ok=False)
    row.update(log_sha=b.sha(log),end_ac=b.power_source())
    if log.with_suffix(".memory").exists():
        row["memory_sha"] = b.sha(log.with_suffix(".memory"))
    v.seal(folder/(job["ident"]+".json"),row)
    return row


def summarize(rows):
    ok = [r for r in rows if r["status"] == "ok"]
    refs = {(r["round"],r["arm"]):r for r in ok if r["mode"] == "copy"}
    groups, pairs = {}, {}
    for row in ok:
        group = row["arm"]+"/"+row["mode"]
        groups.setdefault(group,[]).append(row)
        ref = refs.get((row["round"],row["arm"]))
        if not ref or ref == row:
            continue
        x, y = row["metrics"], ref["metrics"]
        if row["prompt"] != ref["prompt"] or any(x[k] != y[k] for k in ("offload","gpu_cache","threads","input","context")):
            raise ValueError("Comparison settings changed")
        pairs[row["ident"]] = dict(same_ids=row["output_hash"] == ref["output_hash"],
            js_nats=kv.divergence(row["mass"],ref["mass"]),
            ppl_delta=row["suffix_ppl"]-ref["suffix_ppl"],
            load_delta_ms=x["load_ms"]-y["load_ms"],
            completion_delta_ms=row["completion_ms"]-ref["completion_ms"],
            decode_delta_pct=100*(x["generation_tok_s"]/y["generation_tok_s"]-1)
            if x["output"] == y["output"] else None)
    stats = {key:dict(n=len(group),
             **{k:moe.summary([r[k] for r in group]) for k in ("cold_first_ms","completion_ms","outer_ms")},
             **{k:moe.summary([r["metrics"][k] for r in group]) for k in
                ("load_ms","prompt_tok_s","generation_tok_s","peak_ws","peak_commit","peak_local",
                 "peak_shared","steady_ws","private_mean","steady_local","steady_shared","total_faults",
                 "available_min","unloaded_local","unloaded_shared")})
             for key,group in groups.items()}
    return dict(groups=stats,pairs=pairs,declined=[r["ident"] for r in rows if r["status"] == "declined"],
                failed=[r["ident"] for r in rows if r["status"] == "failed"])


def run(a):
    folder = ROOT/"runs"/a.run/a.suite
    manifest = folder/"protocol.json"
    moe.PROBE = kv.PROBE = PROBE
    if not a.summary:
        v.screen(1024)
        cfg = protocol(a)
        folder.mkdir(parents=True,exist_ok=True)
        c.bind(manifest,cfg)
    binding = b.sha(manifest)
    rows, count = [], 0
    for job in jobs(a.suite,30 if a.summary else a.rounds):
        path = folder/(job["ident"]+".json")
        if path.exists():
            row = json.loads(path.read_bytes())
            if (not re.fullmatch(job["ident"]+r"-\d+\.log",row["log"]) or row["binding"] != binding
                    or any(row[k] != value for k,value in job.items()) or not v.completed(path)
                    or "memory_sha" in row and b.sha((folder/row["log"]).with_suffix(".memory")) != row["memory_sha"]):
                raise ValueError("Trial identity or evidence changed")
        elif a.summary or a.max_new and count >= a.max_new:
            continue
        else:
            print("Starting",job["ident"],flush=True)
            row = launch(folder,cfg,job,binding)
            count += 1
        rows.append(row)
        if not a.summary and (row["status"] not in ("ok","declined") or row["end_ac"] != "AC"
                              or row.get("metrics",{}).get("max_deciC",0) >= 800):
            print("Stopped on retained result",row["log"],row.get("error",""))
            break
    summary = summarize(rows)
    b.save(folder/"summary.json",summary)
    print(folder,len(rows),"records,",count,"new,",len(summary["declined"]),"declined,",
          len(summary["failed"]),"failed")
    return int(any(r["status"] not in ("ok","declined") or r["end_ac"] != "AC" or
                   r.get("metrics",{}).get("max_deciC",0) >= 800 for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite",choices=SUITES)
    parser.add_argument("--run",required=True)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--rounds",type=int,choices=range(1,31),default=1)
    for flag in ("ram","gpu","restricted","max-new"):
        parser.add_argument("--"+flag,type=int,default=0)
    parser.add_argument("--summary",action="store_true")
    options = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}",options.run) or not 0 <= options.max_new <= 450 or options.restricted:
        parser.error("Invalid label, limit or restricted cap")
    (b.ROOT/"build/m6a").mkdir(parents=True,exist_ok=True)
    try:
        v.locked(lambda: sys.exit(run(options)))
    except KeyboardInterrupt:
        sys.exit(130)
