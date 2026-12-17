"""015 cold validation. Run serially. No default history access."""
import argparse
import json
from pathlib import Path
import random
import re
import subprocess
import time

import heldout_plan as p
import validate as v
from validate import b, c

OUT = b.ROOT / "build/m6c4"
CLI = b.ROOT / "build/m6c3/Release/miqos.exe"
OLD = v.RELEASE / "miqos.exe"


def jobs(suite):
    rng = random.Random(p.SEED)
    for i in range(1, p.ROUNDS + 1):
        if suite == "series":
            arms = ["instant", "quick", "deep"]
            rng.shuffle(arms)
            for arm in arms:
                for j in range(1, 26):
                    yield f"{i}-{arm}-{j:02}", "tale", arm if j == 1 else (
                        "instant" if arm == "instant" else "history"), 25 if j == 1 and arm != "instant" else 1, f"{i}-{arm}"
            continue
        blocks = []
        for name, (kind, *_) in p.WORK.items():
            if ("cap" if name == "cap" else kind) != suite:
                continue
            arms = [*p.REF[suite], "instant", "quick", "deep"]
            if suite != "cap":
                arms.append("old")
            if name in ("tale", "story", "ask"):
                arms.append("seed")
            blocks.extend((name, arm) for arm in arms)
        rng.shuffle(blocks)
        for name, arm in blocks:
            ident = f"{i}-{name}-{arm}"
            n = (4096 if suite == "cpu" else 100) if arm == "seed" else 1
            yield ident, name, arm, n, ident
            if arm == "seed":
                yield f"{i}-{name}-history", name, "history", 1, ident
    if suite == "series":
        for arm in ("quick", "deep"):
            for n in (5, 10):
                yield f"horizon-{arm}-{n}", "tale", arm, n, f"horizon-{arm}-{n}"
        yield "refusal", "tale", "instant", 1, "refusal"


def command(name, arm, n, private, refusal):
    kind, prompt, ctx, tokens, ram, gpu, goal = p.WORK[name]
    args = [OLD if arm == "old" else CLI, "run", "--details", "--prompt", prompt,
            "--task", "completion" if not gpu else "math", "--context", ctx,
            "--tokens", tokens, "--ram-mib", 1 if refusal else ram, v.MODELS[kind]]
    if gpu:
        args += ["--gpu-mib", gpu, "--require-gpu", "--nvml"]
    manual = re.fullmatch(r"(cuda|vulkan|cpu)(\d+)", arm)
    if manual:
        backend, threads = manual.groups()
        engine = "engine-b13361-cuda" if backend == "cuda" else "engine-b13361"
        return args + ["--backend", backend, "--engine-dir", b.ROOT/"build"/engine,
                       "--reserve-cores", 24-int(threads)]
    mode = "deep" if arm == "seed" else "instant" if arm in ("history", "old") else arm
    args += ["--optimize", mode, "--objective", goal]
    if name == "cap":
        args += ["--backend", "cuda"]
    if mode != "instant":
        args += ["--seconds", (22 if gpu else 6) if mode == "quick" else (45 if gpu else 10)]
    if n > 1:
        args += ["--requests", n]
    return args + (["--no-history"] if arm in ("old", "instant") else ["--history", private])


def run(suite):
    folder = OUT / suite
    folder.mkdir(parents=True, exist_ok=True)
    kind = "cpu" if suite in ("cpu", "series") else "gpu"
    model = p.STORIES if kind == "cpu" else p.QWEN
    if b.sha(CLI) != p.CLI or b.sha(OLD) != p.OLD or b.sha(v.MODELS[kind]) != model:
        raise ValueError("Unexpected binary or model")
    c.bind(folder/"protocol.json", dict(plan=b.sha(Path(p.__file__)), runner=b.sha(Path(__file__)),
                                      helper=b.sha(Path(b.__file__)), model=model, suite=suite))
    count = 0
    for ident, name, arm, n, group in jobs(suite):
        path = folder/(ident + ".json")
        if v.completed(path):
            continue
        available = v.screen(5300 if suite == "cap" else 3100 if kind == "gpu" else 2048)
        start_ns = time.time_ns()
        log = folder/f"{ident}-{start_ns}.log"
        private = folder/f"{group}-{start_ns}-private"
        if arm == "history":
            source = group if suite != "series" else group + "-01"
            parent = json.loads((folder/(source+".json")).read_bytes())
            private = folder/parent["private"]
        row = dict(name=name, arm=arm, horizon=n, group=group, ident=ident, start=start_ns,
                   private=private.name, available=available, log=log.name)
        args = command(name, arm, n, private, ident == "refusal")
        start = time.perf_counter()
        try:
            with b.server(args, CLI.parent if arm != "old" else OLD.parent, log, b.environment()) as proc:
                row["exit"] = proc.wait(timeout=360)
                row["wall"] = 1000*(time.perf_counter()-start)
        except subprocess.TimeoutExpired:
            row["exit"] = "timeout"
        row.update(end_ac=b.power_source(), log_sha=b.sha(log),
                   **json.loads(log.with_suffix(".memory").read_bytes()))
        v.seal(path, row)
        count += 1
        if row["exit"] or count % (25 if suite == "series" else 5) == 0:
            print(ident, row["exit"], available, flush=True)
        if row["end_ac"] != "AC" or row["exit"] != int(ident == "refusal"):
            raise SystemExit("Inspect retained result before resuming")
    b.require_idle()
    print(suite, "complete", count, "new records", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suites", nargs="+", choices=("cpu", "gpu", "series", "cap"))
    for item in parser.parse_args().suites:
        v.locked(lambda: run(item))
