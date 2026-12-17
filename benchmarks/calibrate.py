"""Opt-in Windows calibration. One verified worker per trial, no runtime tuning."""
import argparse
import ctypes
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import time

import competitive as b
from resident import PROMPTS

ROOT = b.ROOT
PROBE = ROOT / "build/m6b/Release/calibration_probe.exe"
BASE = dict(backend="cuda", threads=8, gpu=7000, batch=128, micro=128,
            mask=0, flash=False, q8=False)
# One factor at a time. Include enough input to exercise microbatch splitting.
SCREEN = ("Use the following reference notes when answering.\n" +
          "Addition pairs the first term with the last term of the sequence.\n" * 9 + b.QUESTION)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def cpu_sets():
    kernel = ctypes.WinDLL("kernel32.dll", winmode=0x800)
    query = kernel.GetSystemCpuSetInformation
    size = ctypes.c_ulong()
    query(None, 0, ctypes.byref(size), None, 0)
    if not 0 < size.value <= 1024 * 1024:
        return {}
    data = ctypes.create_string_buffer(size.value)
    if not query(data, size, ctypes.byref(size), None, 0):
        return {}
    # Windows SYSTEM_CPU_SET_INFORMATION. Only pin on a single group with
    # representable masks. One logical processor per distinct physical core.
    pos, classes = 0, {}
    while pos + 20 <= size.value:
        length, kind, _, group, index, core, _, _, efficiency, flags = struct.unpack_from(
            "<IIIH6B", data, pos)
        if length < 20 or pos + length > size.value or group or index >= 32:
            return {}
        if kind == 0 and not flags & 2:
            classes.setdefault(efficiency, {}).setdefault(core, 1 << index)
        pos += length
    if len(classes) < 2:
        return {}
    return {name: list(classes[level].values())
            for name, level in (("performance", max(classes)), ("efficiency", min(classes)))}


def design(masks):
    cases = {"cuda": BASE, "partial": BASE | dict(gpu=3500), "vulkan": BASE | dict(backend="vulkan"),
             "micro64": BASE | dict(micro=64), "batch64": BASE | dict(batch=64, micro=64),
             "flash": BASE | dict(flash=True), "vulkan-q8": BASE | dict(backend="vulkan", q8=True)}
    cpu = BASE | dict(backend="cpu", gpu=0)
    for n in (4, 8):
        cases[f"cpu{n}"] = cpu | dict(threads=n)
    for name, bits in masks.items():
        if len(bits) >= 4:
            cases[name] = cpu | dict(threads=4, mask=sum(bits[:4]))
    return cases


def promote(rows):
    # Spend at most four more trials on the two quickest comparable
    # full CUDA settings. Never promote incomplete or mismatched output.
    candidates = []
    for name in ("cuda", "micro64", "batch64", "flash"):
        row = rows.get(name, {})
        baseline = rows.get("cuda", {})
        if (baseline.get("status") == row.get("status") == "ok" and row["offload"] == 29
                and row["requests"][-1]["input"] == baseline["requests"][-1]["input"]):
            candidates.append((row["requests"][-1]["total_ms"], name))
    return [name for _, name in sorted(candidates)[:2]]


def metrics(line):
    return {k: float(v) if "." in v else int(v)
            for k, v in re.findall(r"\b(\w+)=(-?\d+(?:\.\d+)?)", line)}


def parse(log, case, count, tokens):
    raw = log.read_text(encoding="utf8", errors="replace")
    requests = [metrics(line) for line in re.findall(r"(?m)^REQUEST .*", raw)]
    report = raw[raw.rindex("llama.cpp b13361  "):]
    values = metrics(report)
    trace = metrics(raw[raw.rindex("TRACE "):].splitlines()[0])
    expected = "Q8_0/F16" if case["q8"] else "F16/F16"
    if len(requests) != count or any(t["output"] != tokens or t["id"] != i
                                      for i, t in enumerate(requests)):
        raise ValueError("Incomplete request sequence or early stop")
    if values["threads"] != case["threads"] or values["allocated_ctx"] != 4096 or (
            f"cache={expected}" not in report or case["backend"].upper() != report.split()[2].upper()):
        raise ValueError("Execution differs from requested configuration")
    if case["gpu"] and (f"offloaded {values['offload']}/29" not in raw or
                         values["peak_local"] + values["peak_shared"] > case["gpu"] * b_mib):
        raise ValueError("Missing offload confirmation or excessive GPU use")
    if case["flash"] and not re.search(r"flash_attn\s*=\s*enabled", raw):
        raise ValueError("Flash Attention not confirmed")
    values.update(trace=trace, requests=requests, cache=expected)
    return values


b_mib = 1 << 20


def run_trial(model, case, prompts, tokens, cores, log):
    directory = ROOT / ("build/engine-b13361-cuda" if case["backend"] == "cuda" else "build/engine-b13361")
    if case["threads"] >= cores:
        raise ValueError("Insufficient cores after responsiveness reserve")
    args = [PROBE, "run", "--engine-dir", directory, "--task", "math", "--ram-mib", 8192,
            "--reserve-cores", cores - case["threads"], "--context", 4096, "--tokens", tokens,
            "--prompt", prompts[0], model]
    if case["gpu"]:
        args += ["--gpu-mib", case["gpu"], "--require-gpu", "--backend", case["backend"], "--nvml"]
    if case["q8"]:
        args += ["--advanced"]
    env = b.environment()
    for field in ("mask", "flash", "q8", "batch", "micro"):
        env["MIQOS_" + field.upper()] = str(int(case[field]))
    for name, prompt in zip(("SECOND", "THIRD"), prompts[1:]):
        env["MIQOS_" + name] = prompt
    start = time.perf_counter()
    with b.server(args, PROBE.parent, log, env) as proc:
        status = proc.wait(timeout=310)
        process = (time.perf_counter() - start) * 1000
    if status:
        raise RuntimeError(f"Worker failed with exit {status}, see raw log")
    row = parse(log, case, len(prompts), tokens)
    row.update(process_ms=process, harness_ms=(time.perf_counter() - start) * 1000 - process)
    return row


def machine():
    profile = subprocess.check_output([PROBE, "--nvml"], text=True, timeout=30)
    traits = [line for line in profile.splitlines() if line.startswith((
        "CPU model:", "Platform:", "Power source:", "Physical cores:", "Logical processors:",
        "Core class ", "GPU model:", "GPU deployment", "PCI address:", "Total RAM:"))]
    clocks = re.search(r"CPU max / current / limit \(MHz\): (\w+) / \w+ / (\w+)", profile)
    smi = Path(os.environ["SystemRoot"]) / "System32/nvidia-smi.exe"
    gpu = subprocess.check_output([smi, "--query-gpu=name,pci.bus_id,driver_version,compute_cap,memory.total",
                                   "--format=csv,noheader"], text=True, timeout=15).strip()
    if len(gpu.splitlines()) != 1:
        raise ValueError("6B protocol requires one NVIDIA GPU")
    return dict(windows=sys.getwindowsversion().build, hardware=traits, gpu=gpu, masks=cpu_sets(),
                cpu_max_limit=list(clocks.groups()) if clocks else None, power=b.power_source(),
                cores=int(re.search(r"Physical cores: (\d+)", profile)[1]))


def summarize(rows):
    summary = {}
    for name in sorted({r["name"] for r in rows}):
        group = [r for r in rows if r["name"] == name]
        valid = [r for r in group if r["status"] == "ok"]
        item = dict(attempts=len(group), successes=len(valid))
        if valid:
            observations = [v["requests"][-1] for v in valid]
            for field in ("total_ms", "first_ms", "decode_ms", "cpu_ms"):
                values = [r[field] for r in observations]
                item[field] = dict(median=statistics.median(values), low=min(values), high=max(values))
        summary[name] = item
    return summary


def bind(path, data):
    if path.exists():
        if json.loads(path.read_bytes()) != data:
            raise ValueError("Protocol, hardware or workload changed. Use a fresh output folder.")
    else:
        b.save(path, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mode", choices=("screen", "resident", "cap", "profile"), required=True)
    a = parser.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    trials = out / "trials"
    trials.mkdir(exist_ok=True)
    with (ROOT / "build/m6a/runner.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if b.sha(a.model) != b.MODEL_SHA:
            raise ValueError("Unexpected model identity")
        b.require_idle()
        platform = machine()
        cases = design(platform["masks"])
        prompts, tokens, rounds = {
            "screen": ([SCREEN, SCREEN], 32, 1),
            "resident": (PROMPTS, 256, 2),
            "cap": ([b.QUESTION], 256, 2),
            "profile": ([b.QUESTION], 32, 3),
        }[a.mode]
        if a.mode != "screen":
            cases = {"partial": BASE | dict(gpu=3500, threads=platform["cores"] - 1)} if a.mode == "cap" else {
                "cuda": BASE | dict(threads=platform["cores"] - 1 if a.mode == "profile" else 8)}
        protocol = dict(machine=platform, mode=a.mode, model=b.MODEL_SHA, architecture="qwen2",
                        quantization="Q4_K_M", backend="llama.cpp b13361", ctx=4096,
                        prompt_hashes=[digest(p) for p in prompts], tokens=tokens, cases=cases,
                        runner=b.sha(Path(__file__)), helper=b.sha(Path(b.__file__)), probe=b.sha(PROBE))
        bind(out / "protocol.json", protocol)
        rows = {}

        def measure(name, n):
            case = cases[name]
            ident = f"{n}-{name}"
            path = trials / f"{ident}.json"
            if path.exists():
                return json.loads(path.read_bytes())
            b.require_idle()
            if any(exe.lower() == PROBE.name.lower() for _, exe in b.Monitor(None).processes().values()):
                raise RuntimeError("Another calibration probe is running")
            if b.power_source() != platform["power"]:
                raise RuntimeError("Power source changed. Resume under original conditions.")
            log = trials / f"{ident}-{time.time_ns()}.log"
            row = dict(name=name, trial=n, config=case, protocol=digest(protocol), log=log.name,
                       power_start=b.power_source(), started=time.time())
            try:
                row.update(run_trial(a.model.resolve(), case, prompts, tokens, platform["cores"], log))
                row["power_end"] = b.power_source()
                if row["power_end"] != row["power_start"]:
                    raise RuntimeError("Power transition")
                point = {key: row.get(key) for key in ("offload", "gpu_cache", "cache", "limit_mW")}
                row.update(status="ok", key=digest([protocol, case, point]))
            except (RuntimeError, KeyError, OSError, ValueError, subprocess.SubprocessError) as exc:
                row.update(status="failed", error=str(exc)[:300])
            b.save(path, row)
            print(ident, row["status"], row.get("error", ""), flush=True)
            return row

        for n in range(rounds):
            for name in cases:
                rows[n, name] = measure(name, n)
        if a.mode == "screen":
            picks = promote({name: rows[0, name] for name in cases})
            for n in (1, 2):
                for name in (picks[::-1] if n == 1 else picks):
                    rows[n, name] = measure(name, n)
        b.save(out / "summary.json", summarize(list(rows.values())))
        if any(row["status"] != "ok" for row in rows.values()):
            raise SystemExit("Failures retained in trials/. Inspect logs before using results.")


if __name__ == "__main__":
    main()
