"""Run the frozen Windows 6C.2 cold matrix. No writes to the user's calibration cache."""
import argparse
import json
import msvcrt
from pathlib import Path
import random
import re
import subprocess
import time

import calibrate as c
import competitive as b
import validation_plan as plan

ROOT = b.ROOT
RELEASE = ROOT / "build/m6c1/Release"
OUT = ROOT / "build/m6c2"
MODELS = {"cpu": ROOT / "build/stories15M-q4_0.gguf",
          "gpu": Path.home() / ".ollama/models/blobs" / ("sha256-" + b.MODEL_SHA)}


def schedule(kind):
    rng = random.Random(plan.SEED)
    for i in range(1, plan.REPEATS + 1):
        prompts = plan.STORIES if kind == "cpu" else {"short": plan.SHORT}
        cases = [(shape, arm) for shape in prompts
                 for arm in (*plan.MANUAL[kind], *plan.MODES[:-1])]
        rng.shuffle(cases)
        for shape, arm in cases:
            yield i, shape, arm
            if arm == "deep":
                yield i, shape, "history"


def args_for(kind, shape, arm, history):
    cpu = kind == "cpu"
    ctx, tokens, ram, gpu, quick, deep = plan.CPU if cpu else plan.GPU
    args = ["run", "--details", "--task", "completion" if cpu else "math",
            "--context", ctx, "--ram-mib", ram, "--tokens", tokens,
            "--prompt", plan.STORIES[shape] if cpu else plan.SHORT, MODELS[kind]]
    if gpu:
        args += ["--gpu-mib", gpu, "--nvml", "--require-gpu"]
    if arm in plan.MANUAL[kind]:
        backend, threads = re.fullmatch(r"([a-z]+)(\d+)", arm).groups()
        directory = "engine-b13361-cuda" if backend == "cuda" else "engine-b13361"
        return args + ["--backend", backend, "--engine-dir", ROOT / "build" / directory,
                       "--reserve-cores", 24 - int(threads)]
    mode = "instant" if arm == "history" else arm
    args += ["--optimize", mode, "--objective", "generation" if cpu else "balanced"]
    if mode != "instant":
        args += ["--seconds", quick if arm == "quick" else deep]
    return args + (["--no-history"] if arm == "instant" else ["--history", history])


def screen(minimum):
    b.require_idle()
    available = c.headroom()
    if b.power_source() != "AC" or available < minimum:
        raise SystemExit(f"Deferred at {available} MiB, need {minimum} and AC")
    return available


def seal(path, row):
    b.save(path, dict(row, checksum=c.digest(row)))


def completed(path):
    if not path.exists():
        return False
    row = json.loads(path.read_bytes())
    if row.pop("checksum") != c.digest(row) or b.sha(path.parent / row["log"]) != row["log_sha"]:
        raise ValueError(f"Evidence changed: {path}")
    return True


def launch(kind):
    exe = RELEASE / "miqos.exe"
    folder = OUT / kind
    folder.mkdir(parents=True, exist_ok=True)
    model = b.sha(MODELS[kind])
    if model != (c.STORIES if kind == "cpu" else b.MODEL_SHA):
        raise ValueError("Unexpected model")
    protocol = dict(plan=b.sha(Path(plan.__file__)), script=b.sha(Path(__file__)),
                    cli=b.sha(exe), model=model, order=list(map(list, schedule(kind))))
    c.bind(folder / "protocol.json", protocol)
    for i, shape, arm in schedule(kind):
        name = f"{i}-{shape}-{arm}"
        path = folder / (name + ".json")
        if completed(path):
            continue
        available = screen(2048 if kind == "cpu" else 3100)
        history = folder / f"{i}-{shape}-{'deep' if arm == 'history' else arm}-private"
        if arm in ("quick", "deep") and history.exists():
            # Interrupted search data belongs only to that attempt.
            history = folder / f"{name}-{time.time_ns()}-private"
        if arm == "history":
            source = json.loads((folder / f"{i}-{shape}-deep.json").read_bytes())
            history = folder / source["history"]
        log = folder / f"{name}-{time.time_ns()}.log"
        row = dict(round=i, shape=shape, arm=arm, log=log.name, available=available,
                   start=time.time(), history=history.name if arm in ("quick", "deep", "history") else None)
        args = args_for(kind, shape, arm, history)
        start = time.perf_counter()
        try:
            with b.server([exe, *args], exe.parent, log, b.environment()) as proc:
                row["exit"] = proc.wait(timeout=360)
                row["wall_ms"] = 1000 * (time.perf_counter() - start)
        except subprocess.TimeoutExpired:
            row["exit"] = "timeout"
        row.update(end_ac=b.power_source(), log_sha=b.sha(log),
                   **json.loads(log.with_suffix(".memory").read_bytes()))
        seal(path, row)
        print(name, row["exit"], round(row.get("wall_ms", 0)), flush=True)
        if row["exit"] or row["end_ac"] != "AC":
            raise SystemExit("Review retained failure before resuming")
    b.require_idle()


def locked(run):
    with (ROOT / "build/m6a/runner.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        run()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=MODELS)
    locked(lambda: launch(p.parse_args().kind))
