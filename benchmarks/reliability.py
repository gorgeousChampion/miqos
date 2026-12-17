"""Bounded development suites. One sealed record per CLI launch."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import heldout_plan as fixtures
import validate as v
from regret import summary

b, c = v.b, v.c
ROOT = b.ROOT / "build/m6c5"
CLI = ROOT / "Release/miqos.exe"
CASES = {
    # model, context, outputs, RAM, GPU, free RAM screen, search seconds, prompt
    "cpu": ("cpu", 128, 16, 1536, 0, 2048, 6, "A small robin perched on the gate and watched"),
    "gpu-small": ("cpu", 128, 16, 1536, 2048, 3100, 30, "After the picnic a red kite flew over"),
    "gpu": ("gpu", 4096, 32, 8192, 7000, 3100, 60,
            "Prove by induction that the sum of the first n odd positive integers is n squared. Derivation:"),
}


def jobs(name, rounds):
    arms = (["quick", "deep", "refusal"] if name == "cpu" else []) + ["seed", "lookup", "changed"]
    for i in range(1, rounds + 1):
        for arm in arms:
            yield f"{i:02d}-{arm}", arm


def protocol(name, settings):
    model = v.MODELS[settings[0]]
    target = fixtures.STORIES if settings[0] == "cpu" else fixtures.QWEN
    if b.sha(model) != target:
        raise ValueError("Model digest mismatch")
    if settings[4]:
        c.PROBE = CLI
        machine = c.machine()
    else:
        lines = subprocess.check_output([CLI], timeout=30, text=True).splitlines()
        machine = dict(os=sys.getwindowsversion().build, masks=c.cpu_sets(),
                       cpu=[s for s in lines if s.startswith(("CPU model:", "Physical cores:",
                                                              "Logical processors:", "Total RAM:", "Core class "))])
    return dict(suite=name, settings=list(settings), model=target, cli=b.sha(CLI), machine=machine,
                scripts=[b.sha(Path(m.__file__)) for m in (v, b, c, sys.modules[__name__])])


def arguments(settings, arm, store):
    kind, ctx, tokens, ram, gpu, _, seconds, prompt = settings
    if arm == "changed":
        prompt += " again"
    mode = "deep" if arm == "seed" else arm if arm in ("quick", "deep") else "instant"
    args = [CLI, "run", "--details", "--task", "math" if kind == "gpu" else "completion",
            "--context", ctx, "--tokens", tokens, "--ram-mib", 1 if arm == "refusal" else ram,
            "--prompt", prompt, "--objective", "balanced" if gpu else "generation",
            "--optimize", mode, "--history", store, v.MODELS[kind]]
    if gpu:
        args.extend(["--gpu-mib", gpu, "--require-gpu", "--backend", "cuda", "--nvml"])
    if mode != "instant":
        args.extend(["--seconds", seconds, "--requests", 25])
    if arm == "seed":
        args.append("--force-calibration")
    return args


def check(row, log, settings):
    text = log.read_text(encoding="utf8", errors="replace")
    arm = row["arm"]
    if arm == "refusal":
        return "ok" if (row["exit"] == 1 and "No compatible plan" in text
                        and "Verifying engine" not in text) else "failed"
    if row["exit"] != 0:
        return "failed"
    _, ctx, tokens, ram, gpu, *_ = settings
    report = re.search(r"(?m)^llama.cpp b13361  (\w+)  context=", text)
    if not report or report[1] != ("CUDA" if gpu else "CPU"):
        return "failed"
    stats = c.metrics(text[report.start():])
    opt = c.metrics(re.search(r"(?m)^Optimizer .*", text)[0])
    history = re.search(r"(?m)^History lookup=(\S+)", text)[1]
    row.update(metrics=stats, optimizer=opt, history=history,
               gates=re.findall(r"(?m)^History candidate=.* result=(\S+)", text),
               stop=re.search(r"Search ended \((.+?)\)\.", text)[1])
    if (stats["output"] != tokens or stats["context"] != ctx or stats["peak_ws"] > ram*2**20
            or stats["peak_commit"] > ram*2**20 or stats["ac_start"] != 1 or stats["ac_end"] != 1
            or stats["peak_local"] + stats["peak_shared"] > gpu*2**20
            or (gpu and not (stats["offload"] > 0 and 0 < stats["max_deciC"] < 800))
            or "Execution fallbacks=0 " not in text):
        return "failed"
    if arm == "changed":
        return "ok" if not opt["reused"] and history == "no-workload-or-policy-match" else "failed"
    if arm == "lookup":
        if opt["attempts"]:
            return "failed"
        return "ok" if opt["reused"] and "accepted" in row["gates"] else "inconclusive"
    if arm == "seed":
        return "ok" if opt["attempts"] and row.get("records") else "inconclusive"
    return "ok" if not opt["attempts"] and not opt["selected"] else "failed"


def records(store):
    return {str(p.relative_to(store)): b.sha(p) for p in store.rglob("*.dat")}


def launch(folder, ident, arm, settings, binding):
    free = v.screen(settings[5])
    tag = f"{ident}-{time.time_ns()}"
    log = folder / (tag + ".log")
    store = folder / (tag + "-private")
    if arm in ("lookup", "changed"):
        seed = json.loads((folder / (ident[:2] + "-seed.json")).read_bytes())
        store = folder / seed["store"]
        if seed.get("records") != records(store):
            raise ValueError("Seed store changed")
    row = dict(ident=ident, arm=arm, binding=binding, available=free, log=log.name, store=store.name,
               start=time.time(), status="failed")
    start = time.perf_counter()
    try:
        with b.server(arguments(settings, arm, store), CLI.parent, log, b.environment()) as proc:
            row["exit"] = proc.wait(timeout=180)
            row["wall"] = round(1000*(time.perf_counter()-start), 3)
        if arm == "seed":
            row["records"] = records(store)
        row["status"] = check(row, log, settings)
    except (KeyboardInterrupt, subprocess.TimeoutExpired) as exc:
        row["error"] = type(exc).__name__
        if isinstance(exc, KeyboardInterrupt):
            row.update(log_sha=b.sha(log), status="interrupted")
            v.seal(folder / (tag + ".interrupted.json"), row)
            raise
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        row["error"] = str(exc)[:160]
    row["end_ac"] = b.power_source()
    row["log_sha"] = b.sha(log)
    v.seal(folder / (ident + ".json"), row)
    return row


def report(folder, rows):
    counts = Counter(r["status"] for r in rows)
    stats = {}
    for arm in sorted({r["arm"] for r in rows}):
        good = [r for r in rows if r["arm"] == arm and r["status"] == "ok"]
        stats[arm] = dict(n=len(good), wall_ms=summary([r["wall"] for r in good]),
                          decode=summary([r["metrics"]["generation_tok_s"] for r in good if "metrics" in r]),
                          trials=sum(r.get("optimizer", {}).get("attempts", 0) for r in good),
                          reused=sum(r.get("optimizer", {}).get("reused", 0) for r in good))
    print(folder.name, dict(counts), "median/min/max")
    for arm, data in stats.items():
        print(" ", arm, data)
    b.save(folder/"summary.json", dict(counts=counts, arms=stats))


def run(args):
    left = args.max_new
    verdict = 0
    for name in dict.fromkeys(args.suites):
        settings = CASES[name]
        folder = ROOT/"runs"/args.run/name
        manifest = folder/"protocol.json"
        if not args.summary:
            v.screen(settings[5])
            folder.mkdir(parents=True, exist_ok=True)
            c.bind(manifest, protocol(name, settings))
        binding = b.sha(manifest)
        rows = []
        schedule = list(jobs(name, args.rounds))
        try:
            for index, (ident, arm) in enumerate(schedule, 1):
                path = folder/(ident + ".json")
                if v.completed(path):
                    row = json.loads(path.read_bytes())
                    if (row["binding"], row["ident"], row["arm"]) != (binding, ident, arm):
                        raise ValueError("Trial does not match protocol")
                elif args.summary or (args.max_new and not left):
                    continue
                else:
                    print(f"{name} {index}/{len(schedule)} {ident}", flush=True)
                    row = launch(folder, ident, arm, settings, binding)
                    print(row["status"], row.get("stop", row.get("error", "")), flush=True)
                    left -= 1
                rows.append(row)
                if row["status"] != "ok" or row["end_ac"] != "AC":
                    verdict = 1
                    if not args.summary:
                        print("Stopped at retained result", path)
                        return verdict
        finally:
            print("Verified", len(rows), "of", len(schedule), folder)
            report(folder, rows)
    return verdict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suites", nargs="+", choices=CASES)
    parser.add_argument("--run", default="smoke")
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
