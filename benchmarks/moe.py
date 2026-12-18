"""019 controlled cold static MoE trials. Reuse the 6C.5 supervisor and evidence format."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

import kv
from regret import summary

b, c, v = kv.b, kv.c, kv.v
ROOT = b.ROOT / "build/m6d2b"
PROBE = ROOT / "Release/calibration_probe.exe"
PROMPT = ("The amber locker has code 3719. The blue locker has code 8256. "
          "What is the code for the amber locker? Reply with just the digits.\nAnswer:")
SUITES = ("moe", "moe-cpu", "moe-restricted", "moe-experts")


def jobs(suite, layers, rounds):
    half = layers // 2
    arms = {"full": (layers, 0), "prefix": (layers, half), "layers": (half, layers-half),
            "restricted": (None, None), "experts": (layers, layers)}
    if suite == "moe-cpu":
        arms = {"cpu": (0, layers)}
    elif suite == "moe-restricted":
        arms = {"restricted": arms["restricted"]}
    elif suite == "moe-experts":
        arms = {"experts": arms["experts"]}
    for n in range(1, rounds+1):
        for arm in list(arms)[::1 if n % 2 else -1]:
            gpu, cpu = arms[arm]
            yield dict(ident=f"{n:02}-{arm}", arm=arm, round=n, blocks=gpu, prefix=cpu)


def protocol(a):
    if not a.model or not a.ram or a.ram < 1 or a.suite != "moe-cpu" and a.gpu < 1:
        raise ValueError("Provide model and explicit positive budgets")
    if a.suite in ("moe", "moe-restricted") and not 0 < a.restricted < a.gpu:
        raise ValueError("Set a positive restricted GPU cap below the regular GPU cap")
    model = a.model.resolve(strict=True)
    meta = subprocess.check_output([PROBE, "inspect", model], timeout=30, text=True, errors="replace")
    layers = int(re.search(r"^Blocks: (\d+)$", meta, re.M)[1])
    if not 2 <= layers <= 256 or not re.search(r"^Experts per token: [1-9]\d*$", meta, re.M):
        raise ValueError("Expected a supported multi-block MoE")
    c.PROBE = PROBE
    if a.suite == "moe-cpu":
        profile = subprocess.check_output([PROBE], text=True, timeout=30)
        machine = dict(cores=int(re.search(r"Physical cores: (\d+)", profile)[1]),
                       cpu=re.search(r"CPU model: (.+)", profile)[1], os=sys.getwindowsversion().build)
    else:
        machine = c.machine()
    return dict(suite=a.suite, model=str(model), sha=b.sha(model), probe=b.sha(PROBE), layers=layers,
                threads=min(8, max(1, machine["cores"] - 1)), machine=machine, prompt=PROMPT,
                ram=a.ram, gpu=a.gpu, restricted=a.restricted, context=512, tokens=24,
                scripts=[b.sha(Path(m.__file__)) for m in (v, b, c, kv, sys.modules[__name__])])


def arguments(cfg, job):
    cuda = job["arm"] != "cpu"
    cap = cfg["restricted"] if job["arm"] == "restricted" else cfg["gpu"] if cuda else 0
    args = [PROBE, "run", "--moe-static", "--details", "--backend", "cuda" if cuda else "cpu",
            "--prompt", cfg["prompt"], "--ram-mib", cfg["ram"], "--gpu-mib", cap,
            "--reserve-cores", cfg["machine"]["cores"] - cfg["threads"], "--kv", "f16",
            "--context", cfg["context"], "--tokens", cfg["tokens"], cfg["model"]]
    if job["blocks"] is not None:
        args += ["--gpu-blocks", job["blocks"], "--cpu-expert-blocks", job["prefix"]]
    if cuda:
        args.append("--nvml")
    return args, cap


def parse(log, job, cfg, cap):
    raw = log.read_text(encoding="utf8", errors="replace")
    report = raw[raw.rindex("llama.cpp b13361  "):]
    stats = c.metrics(report)

    def one(pattern):
        matches = re.findall(pattern, raw, re.M)
        if len(matches) != 1:
            raise ValueError("Missing or ambiguous evidence " + pattern)
        return matches[0]

    trace = c.metrics(one(r"^TRACE .*"))
    n, p = stats["effective_blocks"], stats["cpu_prefix"]
    layers = cfg["layers"]
    if (report.split()[2] != ("CUDA" if cap else "CPU") or "cache=F16/F16 " not in report
            or stats["context"] != cfg["context"] or stats["threads"] != cfg["threads"]
            or stats["requested_blocks"] != n or stats["offload"] != (n+1 if cap else 0)
            or job["blocks"] is not None and (n, p) != (job["blocks"], job["prefix"])
            or stats["routed_cpu"] != p*3 or stats["routed_gpu"] != (layers-p)*3
            or not layers-n <= p <= layers or stats["router_gpu"] != n
            or stats["router_cpu"] != layers-n or not stats["verified"]
            or trace["batch"] != 128 or trace["micro"] != 128 or trace["flash"]):
        raise ValueError("Effective static configuration differs from request")
    if cap and one(r"^load_tensors: offloaded (\d+)/(\d+) layers to GPU$") != (str(n+1), str(layers+1)):
        raise ValueError("Backend layer log disagrees with tensor observations")
    host, device = map(int, one(r", KV (\d+) / (\d+)"))
    caches = re.findall(r"^llama_kv_cache:\s+(\w+) KV buffer size =\s+([\d.]+) MiB$", raw, re.M)
    measured = {"host": 0., "device": 0.}
    for name, value in caches:
        if name != "CPU" and not re.fullmatch(r"CUDA\d+", name):
            raise ValueError("Unexpected KV buffer")
        measured["host" if name == "CPU" else "device"] += float(value)
    if (not caches or abs(measured["host"] - host/kv.MIB) > .006
            or abs(measured["device"] - device/kv.MIB) > .006
            or "K (f16):" not in raw or "V (f16):" not in raw):
        raise ValueError("KV placement or size mismatch")
    prompt, count, nll = one(r"^QUALITY prompt=([0-9a-f]{64}) labels=(\d+) nll=([\d.]+) positions=0,0,0$")
    mass = list(map(float, one(r"^MASS (.*)$").split()))
    ids = list(map(int, one(r"^TOKENS 0 ([\d ]+)$").split()))
    answer = bytes.fromhex(one(r"^ANSWER ([0-9a-f]*)$")).decode("utf8", errors="replace")
    if (len(mass) != 256 or any(x < 0 or not math.isfinite(x) for x in mass) or abs(sum(mass)-1) > 1e-7
            or int(count) != min(16, stats["input"] - 1) or not 0 <= float(nll) < 700
            or not 1 < len(ids) == stats["output"] <= cfg["tokens"]
            or max(stats["peak_ws"], stats["peak_commit"]) > cfg["ram"] * kv.MIB
            or stats["peak_local"] + stats["peak_shared"] > cap * kv.MIB
            or cap and not stats["peak_local"]):
        raise ValueError("Quality, token or resource evidence invalid")
    return dict(metrics=stats, kv_mib=measured, prompt=prompt, mass=mass, output_hash=c.digest(ids),
                buffers_observed=one(r"host_buffer=(\w+) device_buffer=(\w+)"),
                early_stop=len(ids) < cfg["tokens"],
                answer=answer, correct=re.findall(r"\d+", answer, re.ASCII)[:1] == ["3719"],
                suffix_ppl=math.exp(float(nll)), cold_first_ms=trace["before_load_ms"] + stats["first_ms"],
                buffers=re.findall(r"^.*model buffer size.*$", raw, re.M),
                delta_bytes={k: stats[a]-stats[z] for k, a, z in (
                    ("host", "peak_ws", "predicted_host"), ("local", "peak_local", "predicted_local"),
                    ("shared", "peak_shared", "predicted_shared"))})


def launch(folder, job, cfg, binding):
    free = v.screen(1024)
    tag = job["ident"] + "-" + str(time.time_ns())
    log = folder / (tag + ".log")
    args, cap = arguments(cfg, job)
    row = dict(**job, binding=binding, available=free, start=time.time(), log=log.name,
               gpu_cap=cap, status="failed")
    try:
        with b.server(args, PROBE.parent, log, dict(b.environment(), MIQOS_QUALITY="1")) as proc:
            row["exit"] = proc.wait(timeout=240)
        if row["exit"] == 0:
            row.update(parse(log, job, cfg, cap))
            row["status"] = "ok"
    except KeyboardInterrupt:
        row.update(status="interrupted", log_sha=b.sha(log) if log.exists() else None)
        v.seal(folder / (tag + ".interrupted.json"), row)
        raise
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.TimeoutExpired) as exc:
        row["error"] = str(exc)[:180]
    row.update(end_ac=b.power_source(), log_sha=b.sha(log))
    if log.with_suffix(".memory").exists():
        row["memory_sha"] = b.sha(log.with_suffix(".memory"))
    v.seal(folder / (job["ident"] + ".json"), row)
    return row


def report(folder, rows):
    good = [r for r in rows if r["status"] == "ok"]
    refs = {r["round"]: r for r in good if r["arm"] == "full"}
    groups, comparisons = {}, []
    for row in good:
        ref = refs.get(row["round"])
        if ref and ref is not row:
            if ref["prompt"] != row["prompt"]:
                raise ValueError("Tokenized prompt changed")
            comparisons.append(dict(ident=row["ident"], reference=ref["ident"],
                same_tokens=ref["output_hash"] == row["output_hash"],
                js_nats=kv.divergence(ref["mass"], row["mass"]),
                suffix_ppl_delta=row["suffix_ppl"]-ref["suffix_ppl"],
                correct=[ref["correct"], row["correct"]]))
    for arm in sorted({r["arm"] for r in good}):
        group = [r for r in good if r["arm"] == arm]
        groups[arm] = dict(n=len(group), correct=sum(r["correct"] for r in group),
            early_stops=sum(r["early_stop"] for r in group),
            cold_first_ms=summary([r["cold_first_ms"] for r in group]),
            **{k: summary([r["metrics"][k] for r in group if k in r["metrics"]]) for k in
               ("load_ms", "prompt_tok_s", "generation_tok_s", "peak_ws", "peak_commit",
                "peak_local", "peak_shared", "steady_ws", "steady_commit", "steady_local", "steady_shared")})
        print(arm, len(group), "median generation tok/s", groups[arm]["generation_tok_s"][:1])
    failed = [r["ident"] for r in rows if r["status"] != "ok"]
    print(folder, len(good), "completed,", len(failed), "failed")
    b.save(folder / "summary.json", dict(groups=groups, comparisons=comparisons, failed=failed))


def run(a):
    folder = ROOT / "runs" / a.run / a.suite
    manifest = folder / "protocol.json"
    if not a.summary:
        v.screen(1024)
        folder.mkdir(parents=True, exist_ok=True)
        c.bind(manifest, protocol(a))
    cfg = json.loads(manifest.read_bytes())
    binding = b.sha(manifest)
    rows, new = [], 0
    try:
        for job in jobs(a.suite, cfg["layers"], 30 if a.summary else a.rounds):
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
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--model", type=Path)
    for option in ("ram", "gpu", "restricted", "max-new"):
        parser.add_argument("--" + option, type=int, default=0)
    parser.add_argument("--rounds", type=int, choices=range(1, 31), default=1)
    parser.add_argument("--run", required=True)
    parser.add_argument("--summary", action="store_true")
    options = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}", options.run) or not 0 <= options.max_new <= 450:
        parser.error("Invalid label or limit")
    (b.ROOT / "build/m6a").mkdir(parents=True, exist_ok=True)
    try:
        v.locked(lambda: sys.exit(run(options)))
    except KeyboardInterrupt:
        sys.exit(130)
