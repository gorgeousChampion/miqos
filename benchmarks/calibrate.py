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
import resident
from resident import PROMPTS, idle_sample

ROOT = b.ROOT
PROBE = ROOT / "build/m6b2/Release/calibration_probe.exe"
STORIES = "6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04"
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
    cases = {"cuda": BASE, "partial": BASE | dict(gpu=5000), "vulkan": BASE | dict(backend="vulkan"),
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
                and baseline["offload"] == 29 and row["point"] == baseline["point"]
                and row["point"]["limit_mW"] and row["point"]["thermal"]
                and equivalent(row, baseline)):
            candidates.append((row["requests"][-1]["total_ms"], name))
    return [name for _, name in sorted(candidates)[:2]]


def metrics(line):
    return {k: float(v) if "." in v else int(v)
            for k, v in re.findall(r"\b(\w+)=(-?\d+(?:\.\d+)?)", line)}


def equivalent(row, baseline):
    reference = baseline["requests"][-1]
    return all((r["input"], r["output_sha256"]) == (reference["input"], reference["output_sha256"])
               for trial in (row, baseline) for r in trial["requests"])


def parse(log, case, inputs, tokens, ctx=4096):
    raw = log.read_text(encoding="utf8", errors="replace")
    requests = [metrics(line) for line in re.findall(r"(?m)^REQUEST .*", raw)]
    report = raw[raw.rindex("llama.cpp b13361  "):]
    values = metrics(report)
    trace = metrics(raw[raw.rindex("TRACE "):].splitlines()[0])
    expected = "Q8_0/F16" if case["q8"] else "F16/F16"
    sequences = re.findall(r"(?m)^TOKENS (\d+) ([\d ]+)$", raw)
    if len(requests) != len(inputs) or len(sequences) != len(inputs):
        raise ValueError("Incomplete request sequence")
    for i, (t, (index, ids)) in enumerate(zip(requests, sequences)):
        ids = list(map(int, ids.split()))
        if (t["output"] != tokens or t["id"] != i or int(index) != i or len(ids) != tokens
                or t["input"] != inputs[i] or min(t[k] for k in (
                    "prompt_ms", "decode_ms", "first_ms", "total_ms")) <= 0):
            raise ValueError("Invalid timings, token counts or early stop")
        t.update(output_sha256=digest(ids), prompt_tok_s=1000*t["input"]/t["prompt_ms"],
                 generation_tok_s=1000*(tokens-1)/t["decode_ms"])
    if values["input"] != inputs[-1] or values["output"] != tokens:
        raise ValueError("Incomplete request sequence or early stop")
    if values["threads"] != case["threads"] or values["allocated_ctx"] != (ctx + 255)//256*256 or (
            f"cache={expected}" not in report or case["backend"].upper() != report.split()[2].upper()):
        raise ValueError("Execution differs from requested configuration")
    if (any(trace[k] != case[k] for k in ("mask", "flash", "batch", "micro"))
            or not trace["affinity"] or case["mask"] and trace["affinity"] != case["mask"]):
        raise ValueError("Invalid affinity or probe configuration")
    if case["gpu"] and (f"offloaded {values['offload']}/29 layers" not in raw or
                         values["peak_local"] + values["peak_shared"] > case["gpu"] * b_mib):
        raise ValueError("Missing offload confirmation or excessive GPU use")
    if re.findall(r"flash_attn\s*=\s*(\w+)", raw) != ["enabled" if case["flash"] else "disabled"]:
        raise ValueError("Flash Attention not confirmed")
    observed = re.findall(r"K \((\w+)\):.*V \((\w+)\):", raw)
    devices = re.findall(r"(\w+) KV buffer size", raw)
    wanted = ["CPU"]
    if values["gpu_cache"]:
        wanted = [dict(cuda="CUDA", vulkan="Vulkan")[case["backend"]]]
        if values["offload"] < 29:
            wanted.append("CPU")
    if (observed != [tuple(expected.lower().split("/"))]
            or sorted(re.sub(r"\d+$", "", d) for d in devices) != sorted(wanted)):
        raise ValueError("KV precision or placement unconfirmed")
    if case["backend"] == "cpu" and values["offload"] or (
            case["gpu"] == 7000 and (values["offload"] != 29 or not values["gpu_cache"])) or (
            case["gpu"] in (3500, 5000) and not 1 < values["offload"] < 29):
        raise ValueError("Unexpected layer placement")
    values.update(trace=trace, requests=requests, cache=expected)
    return values


b_mib = 1 << 20


def run_trial(model, case, prompts, tokens, cores, log, inputs, ctx, idle):
    directory = ROOT / ("build/engine-b13361-cuda" if case["backend"] == "cuda" else "build/engine-b13361")
    if case["threads"] >= cores:
        raise ValueError("Insufficient cores after responsiveness reserve")
    args = [PROBE, "run", "--engine-dir", directory, "--task", "completion" if ctx == 128 else "math",
            "--ram-mib", 8192, "--reserve-cores", cores - case["threads"], "--context", ctx, "--tokens", tokens,
            "--prompt", prompts[0], model]
    if case["gpu"]:
        args += ["--gpu-mib", case["gpu"], "--require-gpu", "--backend", case["backend"], "--nvml"]
    if case["q8"]:
        args += ["--advanced"]
    env = b.environment()
    windows = {}
    if idle:
        env["MIQOS_IDLE"] = "1"
    for field in ("mask", "flash", "q8", "batch", "micro"):
        env["MIQOS_" + field.upper()] = str(int(case[field]))
    for name, prompt in zip(("SECOND", "THIRD"), prompts[1:]):
        env["MIQOS_" + name] = prompt
    start = time.perf_counter()
    with b.server(args, PROBE.parent, log, env) as proc:
        if idle:
            for label, marker in (("empty", "IDLE empty"), ("loaded", "REQUEST id=2"), ("unloaded", "IDLE unloaded")):
                while marker not in log.read_text(encoding="utf8", errors="replace"):
                    if proc.poll() is not None or time.perf_counter() - start > 310:
                        raise RuntimeError("Missing idle window")
                    time.sleep(.05)
                windows[label] = idle_sample(proc)
                if windows[label]["elapsed_ms"] > 3700:
                    raise RuntimeError("Idle sample overran window")
        status = proc.wait(timeout=310)
        process = (time.perf_counter() - start) * 1000
    if status:
        raise RuntimeError(f"Worker failed with exit {status}, see raw log")
    row = parse(log, case, inputs, tokens, ctx)
    if idle:
        row["idle"] = windows
    row.update(process_ms=process, harness_ms=(time.perf_counter() - start) * 1000 - process)
    return row


def machine():
    profile = subprocess.check_output([PROBE, "--nvml"], text=True, timeout=30)
    traits = [line for line in profile.splitlines() if line.startswith((
        "CPU model:", "Platform:", "Power source:", "Physical cores:", "Logical processors:",
        "Core class ", "GPU model:", "GPU deployment", "PCI address:", "Total RAM:",
        "Max memory bandwidth", "Adapter LUID:", "Device ID:", "Vendor ID:"))]
    clocks = re.search(r"CPU max / current / limit \(MHz\): (\w+) / \w+ / (\w+)", profile)
    smi = Path(os.environ["SystemRoot"]) / "System32/nvidia-smi.exe"
    gpu = subprocess.check_output([smi, "--query-gpu=name,pci.bus_id,driver_version,compute_cap,memory.total",
                                   "--format=csv,noheader"], text=True, timeout=15).strip()
    if len(gpu.splitlines()) != 1:
        raise ValueError("6B protocol requires one NVIDIA GPU")
    return dict(windows=sys.getwindowsversion().build, hardware=traits, gpu=gpu, masks=cpu_sets(),
                cpu_max_limit=list(clocks.groups()) if clocks else None, power=b.power_source(),
                cores=int(re.search(r"Physical cores: (\d+)", profile)[1]))


def point(row):
    result = {k: row.get(k) for k in ("offload", "gpu_cache", "cache", "limit_mW",
                                      "limit_min_mW", "limit_max_mW", "power_start")}
    temp = row.get("max_deciC")
    result["thermal"] = ("<70C" if temp < 700 else "70-79C" if temp < 800 else ">=80C") if temp else None
    return result


def summarize(rows):
    groups = {}
    for row in rows:
        if row["status"] == "ok":
            groups.setdefault(row["key"], []).append(row)
    output = []
    for key, group in groups.items():
        first = group[0]
        # Cold results include load. Keep each resident prompt separate.
        item = dict(key=key, name=first["name"], config=first["config"], point=first["point"],
                    trials=len(group), protocol=first["protocol"], requests=[],
                    peaks={k: max(r[k] for r in group) for k in ("peak_ws", "peak_commit", "peak_local", "peak_shared")})
        for i, requests in enumerate(zip(*(r["requests"] for r in group))):
            stats = dict(index=i, resident=i > 0, input=requests[0]["input"], output=requests[0]["output"],
                         outputs=sorted({r["output_sha256"] for r in requests}))
            for field in ("total_ms", "first_ms", "prompt_ms", "prompt_tok_s", "decode_ms",
                          "generation_tok_s", "cpu_ms"):
                values = [r[field] for r in requests]
                stats[field] = dict(median=statistics.median(values), low=min(values), high=max(values))
            item["requests"].append(stats)
        output.append(item)
    return dict(schema=2, groups=output, outcomes={f"{r['trial']}-{r['name']}": r["status"] for r in rows})


def headroom():
    # MEMORYSTATUSEX, byte counts. Screening only, never authorizes a load.
    info = (ctypes.c_uint64 * 8)()
    info[0] = ctypes.sizeof(info)
    if not ctypes.WinDLL("kernel32.dll", winmode=0x800).GlobalMemoryStatusEx(info):
        raise OSError("Cannot check memory pressure")
    return info[2] // b_mib


def minimum(case, fixture):
    if fixture:
        return 2048
    return {0: 7400, 3500: 5300, 5000: 3800, 7000: 3100}[case["gpu"]]


def restore(path, protocol, name, n):
    row = json.loads(path.read_bytes())
    if (row.pop("checksum", None) != digest(row) or row["name"] != name or row["trial"] != n
            or row["protocol"] != digest(protocol) or row["config"] != protocol["cases"][name]
            or not re.fullmatch(re.escape(path.stem) + r"-\d+\.log", row["log"])
            or row.get("log_sha256") != b.sha(path.with_name(row["log"]))):
        raise ValueError("Changed or incompatible trial evidence")
    if row["status"] == "ok":
        observed = parse(path.with_name(row["log"]), row["config"], protocol["inputs"],
                         protocol["tokens"], protocol["ctx"])
        if (any(row[k] != v for k, v in observed.items()) or row["point"] != point(row)
                or row["key"] != digest([protocol, row["config"], row["point"]])):
            raise ValueError("Trial disagrees with worker evidence")
    return row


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
    parser.add_argument("--mode", choices=("screen", "resident", "cap", "profile", "cores"), required=True)
    parser.add_argument("--limit", type=int, choices=range(1, 16), default=15,
                        help="Maximum new trials this invocation")
    a = parser.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    trials = out / "trials"
    trials.mkdir(exist_ok=True)
    lock_path = ROOT / "build/m6a/runner.lock"
    lock_path.parent.mkdir(exist_ok=True)
    with lock_path.open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        fixture = a.mode == "cores"
        expected = STORIES if fixture else b.MODEL_SHA
        if b.sha(a.model) != expected:
            raise ValueError("Unexpected model identity")
        b.require_idle()
        platform = machine()
        cases = design(platform["masks"])
        prompts, inputs, tokens, rounds = {
            "screen": ([SCREEN, SCREEN], [180, 180], 32, 1),
            "cores": (["Once upon a time"] * 2, [5, 5], 16, 3),
            "resident": (PROMPTS, [46, 1931, 45], 256, 1),
            "cap": ([b.QUESTION], [46], 256, 2),
            "profile": ([b.QUESTION], [46], 32, 3),
        }[a.mode]
        if fixture:
            cases = {k: v for k, v in cases.items() if not v["gpu"]}
        elif a.mode != "screen":
            cases = {"partial": BASE | dict(gpu=3500, threads=platform["cores"] - 1)} if a.mode == "cap" else {
                "cuda": BASE | dict(threads=platform["cores"] - 1 if a.mode == "profile" else 8)}
        ctx = 128 if fixture else 4096
        protocol = dict(schema=2, machine=platform, mode=a.mode, model=expected, inputs=inputs,
                        architecture="llama" if fixture else "qwen2", quantization="Q4_0" if fixture else "Q4_K_M",
                        task="completion" if fixture else "math", backend="llama.cpp b13361", ctx=ctx,
                        ram_mib=8192, sequences=1, rounds=rounds, resident=b.sha(Path(resident.__file__)),
                        prompt_hashes=[digest(p) for p in prompts], tokens=tokens, cases=cases,
                        runner=b.sha(Path(__file__)), helper=b.sha(Path(b.__file__)), probe=b.sha(PROBE))
        bind(out / "protocol.json", protocol)
        rows, deferred = {}, {}
        remaining = a.limit

        def save_summary():
            b.save(out / "summary.json", summarize(rows.values()) | dict(deferred=deferred))

        def measure(name, n):
            nonlocal remaining
            case = cases[name]
            ident = f"{n}-{name}"
            path = trials / f"{ident}.json"
            if path.exists():
                return restore(path, protocol, name, n)
            if not remaining:
                deferred[ident] = "Invocation limit"
                return None
            b.require_idle()
            if any(exe.lower() == PROBE.name.lower() for _, exe in b.Monitor(None).processes().values()):
                raise RuntimeError("Another calibration probe is running")
            if not platform["power"] or b.power_source() != platform["power"]:
                raise RuntimeError("Power source changed. Resume under original conditions.")
            available = headroom()
            if available < minimum(case, fixture):
                deferred[ident] = f"Available {available} MiB below {minimum(case, fixture)} MiB screen"
                return None
            remaining -= 1
            log = trials / f"{ident}-{time.time_ns()}.log"
            row = dict(name=name, trial=n, config=case, protocol=digest(protocol), log=log.name,
                       power_start=platform["power"], started=time.time(), available_mib=available)
            try:
                row.update(run_trial(a.model.resolve(), case, prompts, tokens, platform["cores"], log,
                                     inputs, ctx, a.mode == "resident"))
                row["power_end"] = b.power_source()
                ac = int(row["power_start"] == "AC")
                if row["power_end"] != row["power_start"] or row["ac_start"] != ac or row["ac_end"] != ac:
                    raise RuntimeError("Power transition")
                if row.get("max_deciC", 0) >= 800:
                    raise RuntimeError("Calibration temperature stop")
                row.update(status="ok", point=point(row), key=digest([protocol, case, point(row)]))
            except (RuntimeError, KeyError, OSError, ValueError, subprocess.SubprocessError) as exc:
                row.update(status="failed", error=str(exc)[:300])
            if log.exists():
                row["log_sha256"] = b.sha(log)
            b.save(path, row | dict(checksum=digest(row)))
            print(ident, row["status"], row.get("error", ""), flush=True)
            return row

        def collect(n, names):
            for name in names:
                row = measure(name, n)
                if row is not None:
                    rows[n, name] = row
                save_summary()
                if row and row["status"] != "ok":
                    raise SystemExit("Stopped after failure. Inspect retained evidence before a new run.")

        for n in range(rounds):
            collect(n, cases if n % 2 == 0 else reversed(cases))
        if a.mode == "screen":
            initial = {name: rows[0, name] for name in cases if (0, name) in rows}
            if all(k in initial for k in ("cuda", "micro64", "batch64", "flash")):
                picks = promote(initial)
                collect(1, reversed(picks))
                collect(2, picks)
        if deferred:
            print(f"{len(deferred)} deferred, see summary.json. Resume with the same folder.")


if __name__ == "__main__":
    main()
