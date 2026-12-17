"""Bounded 6C.1 smoke, local fixtures only. Use a new output folder per build."""
import argparse
import ctypes
import json
import msvcrt
from pathlib import Path
import re
import time

import calibrate as c
import competitive as b


def tree(proc):
    monitor = b.Monitor(proc)
    parents = monitor.processes()
    pids = {proc.pid}
    while True:
        more = {pid for pid, (ppid, _) in parents.items() if ppid in pids} - pids
        if not more:
            break
        pids.update(more)
    rows = []
    for pid in sorted(pids):
        h = monitor.open(0x1000 | 0x0400 | 0x0010, False, pid)
        if not h:
            raise RuntimeError("Missing process")
        try:
            mem = b.Memory(size=ctypes.sizeof(b.Memory))
            if not monitor.memory(h, ctypes.byref(mem), mem.size):
                raise OSError("Cannot sample process")
            rows.append(dict(parent=pid == proc.pid, executable=parents[pid][1], ws=mem.working))
        finally:
            monitor.close(h)
    return rows


def trial(exe, args, folder, label, idle):
    log = folder / f"{label}-{time.time_ns()}.log"
    env = b.environment()
    row = dict(log=log.name, power=b.power_source(), available_mib=c.headroom())
    if idle:
        env["MIQOS_IDLE"] = "1"
    start = time.perf_counter()
    with b.server([exe, *args], exe.parent, log, env) as proc:
        if idle:
            for phase in ("empty", "unloaded"):
                while "IDLE " + phase not in log.read_text(errors="replace"):
                    if proc.poll() is not None or time.perf_counter() - start > 45:
                        raise RuntimeError("Missing idle marker")
                    time.sleep(.05)
                time.sleep(2)
                row[phase] = tree(proc)
        row["exit"] = proc.wait(timeout=340)
        row["wall_ms"] = (time.perf_counter()-start)*1000
    raw = log.read_text(errors="replace")
    for prefix in ("FOOTPRINT", "Optimizer", "Execution fallbacks", "llama.cpp b13361",
                   "load_ms=", "input=", "peak_ws=", "predicted_host=", "gpu_samples="):
        for line in raw.splitlines():
            if line.startswith(prefix):
                row.setdefault("metrics", []).append(line)
    row["power_end"] = b.power_source()
    row.update(json.loads(log.with_suffix(".memory").read_bytes()))
    b.save(folder / (label + ".json"), row)
    print(label, row["exit"], round(row["wall_ms"]), "ms", flush=True)
    if row["exit"] or row["power"] != row["power_end"]:
        raise SystemExit("Inspect retained log before continuing")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=["idle", "stories", "qwen"], required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    opts = p.parse_args()
    folder = opts.out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    idle = opts.suite == "idle"
    large = opts.suite == "qwen"
    exe = b.ROOT / "build/m6c1/Release" / ("calibration_probe.exe" if idle else "miqos.exe")
    model = opts.model.resolve()
    lockfile = b.ROOT / "build/m6a/runner.lock"
    lockfile.parent.mkdir(exist_ok=True)
    with lockfile.open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        expected = b.MODEL_SHA if large else c.STORIES
        if b.sha(model) != expected:
            raise ValueError("Unexpected fixture")
        args = ["run", "--task", "math" if large else "completion",
                "--context", 4096 if large else 128, "--prompt", b.QUESTION if large else "Once upon a time",
                "--ram-mib", 8192 if large else 1536, "--details", model]
        if idle:
            cases = {"idle": ["--engine-dir", b.ROOT/"build/engine-b13361", "--tokens", 16, "--nvml"]}
        else:
            args += ["--history", folder/"history"]
            if large:
                args += ["--nvml"]
                cases = {"instant": ["--tokens", 32, "--gpu-mib", 7000],
                         "quick": ["--tokens", 32, "--gpu-mib", 7000, "--optimize", "quick", "--seconds", 22],
                         "cap": ["--tokens", 256, "--gpu-mib", 3500, "--require-gpu", "--backend", "cuda",
                                 "--optimize", "instant"]}
            else:
                args += ["--tokens", 16, "--objective", "generation"]
                cases = {"instant": [], "quick": ["--optimize", "quick", "--seconds", 6],
                         "deep": ["--optimize", "deep", "--seconds", 10], "reuse": []}
        c.bind(folder/"protocol.json", dict(executable=b.sha(exe), model=expected, suite=opts.suite,
                                           script=b.sha(Path(__file__)), power=b.power_source()))
        for label, extra in cases.items():
            path = folder / (label + ".json")
            if path.exists():
                if json.loads(path.read_bytes())["exit"]:
                    raise RuntimeError("Previous failure retained")
                continue
            b.require_idle()
            if c.headroom() < (5300 if label == "cap" else 3100 if large else 2048):
                print(label, "deferred for RAM")
                continue
            trial(exe, args + extra, folder, label, idle)
        b.require_idle()


if __name__ == "__main__":
    main()
