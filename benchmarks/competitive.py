"""Resumable, sequential Windows inference benchmark. Python 3.12 stdlib only."""
import argparse
import ctypes
import hashlib
import http.client
import json
import msvcrt
import os
import pathlib
import re
import shutil
import secrets
import socket
import statistics
import subprocess
import sys
import threading
import time
import zipfile
from ctypes import wintypes as win
from contextlib import contextmanager

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL_SHA = "7e03cee8c65b9ebf9ca14ddb010aca27b6b18e6c70f2779e94e7451d9529c091"
TAG = "miqos-benchmark-qwen"
ARCHIVES = {
    "vulkan": {"llama-b13361-bin-win-vulkan-x64.zip":
               "987b5fc2058fdbefac6cd17eeafb3cc64304ecb3a9a829ea9f1f3b88ed7467e4"},
    "cuda": {"llama-b13361-bin-win-cuda-12.4-x64.zip":
             "2e7c914a805d3230218f4eafb3cbadb3d62e185f06378931d0ba040c6fbd7b44",
             "cudart-llama-bin-win-cuda-12.4-x64.zip":
             "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"},
}
CONTEXT = 4096
OUTPUT = 256
# The first revision exited immediately on a transient child after Ollama
# teardown. The grace period below runs between trials. Earlier records
# retain their original protocol SHA and remain comparable.
COMPATIBLE_PREDECESSORS = {
    "5f50e170b85576125edb8169c856371afc5711580f95afe3f80e039cfd6cb24b",
    "9abe3ad47cb5b4133fe995f0572adeae33f15d06538f51ccde516e20a58c4b6f",
}
# No personal prompt data. ASCII also keeps Windows command-line encoding simple.
QUESTION = ("Explain how to derive the sum of all integers from 1 to 100. "
            "Then prove the general formula for 1 through n, give two worked "
            "examples, and discuss common errors in detail. Begin your derivation:")
PROMPTS = {
    "short": QUESTION,
    "long": ("Reference table. Each row lists an identifier, a triangular number, "
             "and an unrelated observation. Use the table as examples.\n"
             + "".join(f"Row {i}: T({i}) = {i*(i+1)//2}. "
                       "A consecutive sequence grows one term at a time.\n" for i in range(72))
             + QUESTION),
}
# Each case uses a fresh process. The paired controlled cases use eight
# threads. Miqos automatic placement still obeys its live resource policy.
CASES = {
    "ollama-default": ("ollama", "auto"),
    "ollama-controlled-full": ("ollama", "full"),
    "ollama-controlled-partial": ("ollama", "partial"),
    "direct-cuda-full": ("cuda", "full"),
    "direct-cuda-partial": ("cuda", "partial"),
    "direct-vulkan-full": ("vulkan", "full"),
    "direct-vulkan-partial": ("vulkan", "partial"),
    "miqos-cuda-full": ("miqos", "full"),
    "miqos-cuda-partial": ("miqos", "partial"),
    "miqos-vulkan-full": ("miqos", "full"),
    "miqos-vulkan-partial": ("miqos", "partial"),
    "miqos-reference-full": ("miqos", "full"),
    "miqos-reference-partial": ("miqos", "partial"),
}
NO_WINDOW = 0x08000000


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, obj):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def verify_engine(source, dest, backend):
    """Extract exact reviewed members, compare existing files byte for byte."""
    dest.mkdir(parents=True, exist_ok=True)
    expected = {}
    for name, digest in ARCHIVES[backend].items():
        archive = source / name
        if sha(archive) != digest:
            raise ValueError(f"Archive digest mismatch: {name}")
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                item = info.filename
                if "/" in item or "\\" in item:
                    continue
                if not item.lower().endswith(".dll") and item != "llama-server.exe":
                    continue
                target = dest / item
                with zf.open(info) as member:
                    h = hashlib.file_digest(member, "sha256").hexdigest()
                if item in expected and expected[item] != h:
                    raise ValueError(f"Conflicting archive members: {item}")
                expected[item] = h
                if not target.exists():
                    with zf.open(info) as member, target.open("xb") as out:
                        shutil.copyfileobj(member, out)
                if sha(target) != h:
                    raise ValueError(f"Binary digest mismatch: {target}")
    for target in dest.iterdir():
        if target.name not in expected:
            raise ValueError(f"Unexpected file in direct engine folder: {target}")
    return dest / "llama-server.exe", expected


def request(port, endpoint, data=None, stream=False, key=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    start = time.perf_counter()
    try:
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        conn.request("POST" if data is not None else "GET", endpoint,
                     json.dumps(data).encode() if data is not None else None, headers)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{endpoint}: HTTP {response.status} {response.read(400)!r}")
        if not stream:
            return json.load(response)
        first = None
        last = {}
        for line in response:
            if line.startswith(b"data:"):
                line = line[5:].strip()
            if not line.strip() or line.strip() == b"[DONE]":
                continue
            item = json.loads(line)
            if "error" in item:
                raise RuntimeError(str(item["error"])[:400])
            if first is None and (item.get("content") or item.get("response") or item.get("thinking")):
                first = 1000 * (time.perf_counter() - start)
            last = item
        return last, first, 1000 * (time.perf_counter() - start)
    finally:
        conn.close()


def ready(proc, port, endpoint, key=None):
    deadline = time.monotonic() + 150
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Engine exited during startup with {proc.returncode}")
        try:
            return request(port, endpoint, key=key)
        except (OSError, RuntimeError):
            time.sleep(0.08)
    raise TimeoutError(f"{endpoint} did not become ready")


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def environment():
    keys = ("SystemRoot", "TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA",
            "HOMEDRIVE", "HOMEPATH", "PROGRAMDATA")
    env = {k: os.environ[k] for k in keys if k in os.environ}
    env["PATH"] = str(pathlib.Path(env["SystemRoot"]) / "System32")
    return env


def stop_process(proc):
    # Target only the process tree started by this trial.
    if proc.poll() is None:
        subprocess.run([os.path.join(os.environ["SystemRoot"], "System32", "taskkill.exe"),
                        "/PID", str(proc.pid), "/T", "/F"],
                       check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       creationflags=NO_WINDOW, timeout=15)
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)


@contextmanager
def server(args, directory, log, env):
    with log.open("xb", buffering=0) as file:
        with subprocess.Popen([str(a) for a in args], cwd=directory, env=env,
                              stdin=subprocess.DEVNULL, stdout=file, stderr=file,
                              creationflags=NO_WINDOW) as proc:
            monitor = Monitor(proc)
            thread = threading.Thread(target=monitor.loop, daemon=True)
            thread.start()
            try:
                yield proc
            finally:
                stop_process(proc)
                monitor.finished.set()
                thread.join()
                save(log.with_suffix(".memory"), {"process_tree_peak_ws": monitor.peak or None,
                                                  "memory_samples": monitor.samples})


def setup_model(port, store, model):
    blob = store / "blobs" / f"sha256-{MODEL_SHA}"
    blob.parent.mkdir(parents=True, exist_ok=True)
    if not blob.exists():
        # The workspace sandbox may deny hard links to a protected volume.
        # A verified private copy gives Ollama its own writable model store.
        temp = blob.with_suffix(".part")
        with model.open("rb") as source, temp.open("xb") as dest:
            shutil.copyfileobj(source, dest, length=1024 * 1024)
        if sha(temp) != MODEL_SHA:
            raise ValueError("Copied model failed SHA-256 verification")
        os.replace(temp, blob)
    def candidates():
        for directory in ("manifests", "manifests-v2"):
            yield from (store / directory).glob(f"**/{TAG}/latest")

    manifests = list(candidates())
    if not manifests:
        response = request(port, "/api/create", {
            "model": TAG, "files": {"model.gguf": f"sha256:{MODEL_SHA}"}, "stream": False,
        })
        if response.get("status") != "success":
            raise RuntimeError("Isolated model creation failed")
        manifests = list(candidates())
    if len(manifests) != 1:
        raise ValueError("Isolated manifest not found or ambiguous")
    manifest = json.loads(manifests[0].read_bytes())
    model_blobs = [layer.get("digest") for layer in manifest["layers"]
                   if layer.get("mediaType") == "application/vnd.ollama.image.model"]
    if model_blobs != [f"sha256:{MODEL_SHA}"]:
        raise ValueError(f"Ollama manifest references unexpected model: {model_blobs}")
    return hashlib.sha256(manifests[0].read_bytes()).hexdigest()


def seconds_ms(result, key):
    return result[key] / 1_000_000 if result.get(key) is not None else None


def ollama_trial(options, work, log, prompt, placement):
    port = free_port()
    env = environment()
    store = work / "ollama-models"
    home = work / "ollama-home"
    home.mkdir(parents=True, exist_ok=True)
    env.update(OLLAMA_HOST=f"127.0.0.1:{port}", OLLAMA_MODELS=str(store),
               OLLAMA_NO_CLOUD="1", USERPROFILE=str(home), HOME=str(home),
               HOMEDRIVE=home.drive, HOMEPATH=str(home)[len(home.drive):])
    if placement != "auto":
        env.update(OLLAMA_KV_CACHE_TYPE="f16", OLLAMA_FLASH_ATTENTION="false",
                   OLLAMA_NUM_PARALLEL="1")
    with server([options.ollama, "serve"], options.ollama.parent, log, env) as proc:
        version = ready(proc, port, "/api/version")["version"]
        identity = setup_model(port, store, options.model)
        generate = {"model": TAG, "options": {"num_predict": OUTPUT}}
        if placement != "auto":
            generate.update(raw=True)
            generate["options"].update(
                num_ctx=CONTEXT, num_batch=128, num_thread=8, temperature=0,
                seed=42, repeat_penalty=1.0, num_gpu=29 if placement == "full" else 21)
        # Load without a prompt, then send the first actual prompt against
        # the resident model. The fresh server has no reusable prompt state.
        start = time.perf_counter()
        warm = request(port, "/api/generate", generate | {"stream": False, "keep_alive": "10m"})
        ready_ms = 1000 * (time.perf_counter() - start)
        result, first, wall = request(port, "/api/generate", generate | {
            "prompt": prompt, "stream": True, "keep_alive": "0",
        }, stream=True)
        if not result.get("done"):
            raise RuntimeError("Missing Ollama completion record")
        row = {"version": version, "manifest_sha256": identity,
               "load_ms": seconds_ms(warm, "load_duration"), "ready_ms": ready_ms,
               "warm_first_ms": first, "request_ms": wall,
               "engine_total_ms": seconds_ms(result, "total_duration"),
               "prompt_ms": seconds_ms(result, "prompt_eval_duration"),
               "generation_ms": seconds_ms(result, "eval_duration"),
               "input": result.get("prompt_eval_count"), "output": result.get("eval_count"),
               "stop_reason": result.get("done_reason"),
               "requested_threads": generate["options"].get("num_thread"),
               "requested_offload": generate["options"].get("num_gpu"),
               "requested_ctx": generate["options"].get("num_ctx")}
    return row


def direct_trial(options, exe, log, prompt, placement, device):
    port = free_port()
    layers = "29" if placement == "full" else "21"
    key = secrets.token_hex(24)
    args = [exe, "--host", "127.0.0.1", "--port", str(port),
            "--model", options.model, "--ctx-size", str(CONTEXT), "--parallel", "1",
            "--threads", "8", "--threads-batch", "8", "--batch-size", "128", "--ubatch-size", "128",
            "--device", device, "--split-mode", "none", "--gpu-layers", layers,
            "--cache-type-k", "f16", "--cache-type-v", "f16", "--flash-attn", "off",
            "--load-mode", "none", "--no-warmup", "--fit", "off", "--no-ui", "--api-key", key,
            "--no-repack", "--no-op-offload", "--no-context-shift", "--log-verbosity", "4"]
    if placement == "partial":
        args += ["--no-kv-offload"]
    start = time.perf_counter()
    with server(args, exe.parent, log, environment()) as proc:
        ready(proc, port, "/health", key=key)
        ready_ms = 1000 * (time.perf_counter() - start)
        result, first, wall = request(port, "/completion", {
            "prompt": prompt, "stream": True, "cache_prompt": False, "n_predict": OUTPUT,
            "temperature": 0, "seed": 42, "repeat_penalty": 1.0,
        }, stream=True, key=key)
        timings = result["timings"]
        row = {"version": "b13361", "ready_ms": ready_ms,
               "warm_first_ms": first, "request_ms": wall, "prompt_ms": timings["prompt_ms"],
               "generation_ms": timings["predicted_ms"], "input": timings["prompt_n"],
               "output": timings["predicted_n"], "stop_reason": result.get("stop_type"),
               "prompt_tok_s_engine": timings.get("prompt_per_second"),
               "generation_tok_s_engine": timings.get("predicted_per_second"),
               "requested_threads": 8, "requested_offload": int(layers), "requested_ctx": CONTEXT}
    return row


def miqos_trial(options, case, log, prompt, placement):
    backend = "cuda" if "cuda" in case else "vulkan"
    directory = options.cuda_dir if backend == "cuda" else options.vulkan_dir
    args = [options.miqos, "run", "--engine-dir", directory, "--backend", backend,
            "--task", "math", "--context", str(CONTEXT), "--tokens", str(OUTPUT),
            "--ram-mib", "8192", "--gpu-mib", "7000" if placement == "full" else "3500",
            "--require-gpu", "--nvml", "--prompt", prompt, options.model]
    if "reference" in case:
        args += ["--reserve-cores", "16"]
    start = time.perf_counter()
    with server(args, options.miqos.parent, log, environment()) as proc:
        code = proc.wait(timeout=240)
        if code:
            raise RuntimeError(f"Miqos exited with {code}")
    wall = 1000 * (time.perf_counter() - start)
    raw = log.read_text(encoding="utf-8", errors="replace")
    report = raw[raw.rindex("llama.cpp b13361  "):]
    row = {}
    for key, num in re.findall(r"\b(\w+)=(-?[0-9]+(?:\.[0-9]+)?)", report):
        row[key] = float(num) if "." in num else int(num)
    row.update(version="b13361", application_ms=wall,
               warm_first_ms=row["first_ms"] - row["load_ms"] - row["context_ms"],
               observed_offload=row["offload"], observed_threads=row["threads"],
               observed_ctx=row["allocated_ctx"],
               observed_device="CUDA" if "cuda" in case else "Vulkan")
    return row


def observed(log):
    text = log.read_text(encoding="utf-8", errors="replace")
    found = {}
    for pattern, key in (
        (r"offloaded (\d+)/(\d+) layers", "observed_offload"),
        (r"(?:layers\.offload|layers_offloaded)=(\d+)", "observed_offload"),
        (r"n_threads\s*=\s*(\d+)", "observed_threads"),
        (r"n_ctx(?:_slot)?\s*=\s*(\d+)", "observed_ctx"),
        (r"load time\s*=\s*([0-9.]+)\s*ms", "engine_logged_load_ms"),
    ):
        matches = list(re.finditer(pattern, text))
        if matches:
            found[key] = float(matches[-1][1]) if key.endswith("_ms") else int(matches[-1][1])
    def model_timestamp(event):
        match = re.search(r"(?m)^(\d+)\.(\d+)\.(\d+)\.\d+ .*load_model: " + event, text)
        if match:
            minute, second, millis = map(int, match.groups())
            return 60000 * minute + 1000 * second + millis
        return None
    load, setup = model_timestamp("loading model"), model_timestamp("initializing, n_slots")
    if load is not None and setup is not None and setup > load:
        found["load_and_context_ms"] = setup - load
    match = re.search(r"using device (CUDA\d+|Vulkan\d+).*?(?:\(([\da-f:]+\.[0-7])\))?", text)
    if match:
        found["observed_device"] = match[1]
    # Preserve raw logs for settings that the engine does not expose here.
    return found


def power_source():
    f = ctypes.WinDLL("kernel32.dll", winmode=0x800).GetSystemPowerStatus
    status = (ctypes.c_ubyte * 12)()
    return {0: "battery", 1: "AC"}.get(status[0]) if f(ctypes.byref(status)) else None


class ProcessEntry(ctypes.Structure):
    _fields_ = [("size", win.DWORD), ("uses", win.DWORD), ("pid", win.DWORD),
                ("heap", ctypes.c_size_t), ("module", win.DWORD), ("threads", win.DWORD),
                ("parent", win.DWORD), ("priority", win.LONG), ("flags", win.DWORD),
                ("name", win.WCHAR * 260)]


class Memory(ctypes.Structure):
    _fields_ = [("size", win.DWORD), ("faults", win.DWORD), ("peak", ctypes.c_size_t),
                ("working", ctypes.c_size_t), ("unused", ctypes.c_size_t * 6)]


class Monitor:
    def __init__(self, proc):
        self.proc = proc
        self.finished = threading.Event()
        self.peak = 0
        self.samples = 0
        dll = ctypes.WinDLL("kernel32.dll", use_last_error=True, winmode=0x800)
        self.snapshot = dll.CreateToolhelp32Snapshot
        self.snapshot.argtypes, self.snapshot.restype = [win.DWORD, win.DWORD], win.HANDLE
        self.first = dll.Process32FirstW
        self.next = dll.Process32NextW
        for function in (self.first, self.next):
            function.argtypes = [win.HANDLE, ctypes.POINTER(ProcessEntry)]
        self.open = dll.OpenProcess
        self.open.argtypes, self.open.restype = [win.DWORD, win.BOOL, win.DWORD], win.HANDLE
        self.close = dll.CloseHandle
        self.close.argtypes = [win.HANDLE]
        self.memory = dll.K32GetProcessMemoryInfo
        self.memory.argtypes = [win.HANDLE, ctypes.POINTER(Memory), win.DWORD]

    def processes(self):
        snapshot = self.snapshot(2, 0)
        if snapshot == ctypes.c_void_p(-1).value:
            raise OSError("Cannot enumerate process tree")
        entry = ProcessEntry(size=ctypes.sizeof(ProcessEntry))
        parents = {}
        try:
            more = self.first(snapshot, ctypes.byref(entry))
            while more:
                parents[entry.pid] = (entry.parent, entry.name)
                more = self.next(snapshot, ctypes.byref(entry))
        finally:
            self.close(snapshot)
        return parents

    def sample(self):
        try:
            parents = self.processes()
        except OSError:
            return
        pids = {self.proc.pid}
        while True:
            children = {pid for pid, (parent, _) in parents.items() if parent in pids}
            if children <= pids:
                break
            pids.update(children)
        total = 0
        for pid in pids:
            handle = self.open(0x1000 | 0x0400 | 0x0010, False, pid)
            if handle:
                try:
                    counters = Memory(size=ctypes.sizeof(Memory))
                    if self.memory(handle, ctypes.byref(counters), counters.size):
                        total += counters.working
                finally:
                    self.close(handle)
        if total:
            self.samples += 1
            self.peak = max(self.peak, total)

    def loop(self):
        while not self.finished.is_set():
            self.sample()
            self.finished.wait(0.2)


@contextmanager
def telemetry(log):
    path = pathlib.Path(os.environ["SystemRoot"]) / "System32/nvidia-smi.exe"
    raw = log.with_suffix(".gpu")
    if not path.exists():
        yield {}
        return
    with raw.open("xb") as f:
        command = [str(path), "-i", "00000000:01:00.0",
                   "--query-gpu=timestamp,memory.used,power.draw,temperature.gpu,power.limit,clocks.gr",
                   "--format=csv,noheader,nounits", "--loop-ms=250"]
        with subprocess.Popen(command, stdout=f, stderr=subprocess.DEVNULL,
                              creationflags=NO_WINDOW) as proc:
            result = {}
            try:
                yield result
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=10)
                samples = [line.split(", ") for line in raw.read_text(errors="replace").splitlines()]
                for index, field in enumerate(("device_peak_used_mib", "peak_power_w", "peak_temp_c",
                                              "power_limit_w", "peak_clock_mhz"), 1):
                    values = [float(s[index]) for s in samples if len(s) == 6
                              and re.fullmatch(r"[0-9.]+", s[index])]
                    if values:
                        result[field] = max(values)


def summarize(out):
    rows = [json.loads(path.read_text()) for path in sorted((out / "trials").glob("*.json"))]
    grouped = {}
    for row in rows:
        if row["round"] > 0:
            grouped.setdefault((row["case"], row["workload"]), []).append(row)
    summary = []
    for (case, workload), trials in grouped.items():
        successes = [row for row in trials if row["status"] == "ok"]
        comparable = [row for row in successes if row["output"] == OUTPUT]
        group = {"case": case, "workload": workload, "successes": len(successes),
                 "full_length": len(comparable), "failures": len(trials) - len(successes),
                 "input_counts": sorted({row["input"] for row in successes})}
        for field in ("load_ms", "load_and_context_ms", "ready_ms", "warm_first_ms", "request_ms", "application_ms",
                      "prompt_tok_s", "generation_tok_s", "peak_ws", "process_tree_peak_ws",
                      "peak_local", "device_peak_used_mib",
                      "peak_power_w", "peak_temp_c"):
            values = [row[field] for row in comparable if row.get(field) is not None]
            if values:
                group[field] = {"median": statistics.median(values), "min": min(values), "max": max(values),
                                "stdev": statistics.stdev(values) if len(values) > 1 else None}
        summary.append(group)
    save(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=pathlib.Path)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    parser.add_argument("--miqos", type=pathlib.Path, default=ROOT / "build/m6a/Release/miqos.exe")
    parser.add_argument("--vulkan-dir", type=pathlib.Path, default=ROOT / "build/engine-b13361")
    parser.add_argument("--cuda-dir", type=pathlib.Path, default=ROOT / "build/engine-b13361-cuda")
    parser.add_argument("--ollama", type=pathlib.Path)
    parser.add_argument("--ollama-work", type=pathlib.Path, default=ROOT / "build/m6a")
    parser.add_argument("--case", action="append", choices=CASES)
    parser.add_argument("--workload", action="append", choices=PROMPTS)
    parser.add_argument("--repeats", type=int, default=5, choices=range(1, 11))
    parser.add_argument("--summary-only", action="store_true")
    options = parser.parse_args()
    for field in ("model", "out", "miqos", "vulkan_dir", "cuda_dir", "ollama", "ollama_work"):
        if getattr(options, field):
            setattr(options, field, getattr(options, field).resolve())
    if options.summary_only:
        for row in summarize(options.out):
            print(row["case"], row["workload"], f"{row['full_length']} complete, {row['failures']} failed")
        return
    if sha(options.model) != MODEL_SHA:
        raise ValueError("Model identity mismatch")
    options.out.mkdir(parents=True, exist_ok=True)
    # Use a shared lock across output folders, so two runs cannot compete.
    lock_dir = ROOT / "build/m6a"
    lock_dir.mkdir(parents=True, exist_ok=True)
    run_lock = (lock_dir / "runner.lock").open("a+b")
    run_lock.seek(0)
    msvcrt.locking(run_lock.fileno(), msvcrt.LK_NBLCK, 1)
    trials = options.out / "trials"
    trials.mkdir(exist_ok=True)
    selected = options.case or list(CASES)
    workloads = options.workload or list(PROMPTS)
    if all((trials / f"{round_number:02d}-{workload}-{case}.json").exists()
           for round_number in range(options.repeats + 1)
           for workload in workloads for case in selected):
        summarize(options.out)
        run_lock.close()
        print("All requested trials are already recorded.")
        return
    inputs = {"protocol_sha256": sha(pathlib.Path(__file__)), "model_sha256": MODEL_SHA,
               "executables": {}, "direct": {}, "platform": sys.getwindowsversion().build,
               "gpu": subprocess.run(
                   [str(pathlib.Path(os.environ["SystemRoot"]) / "System32/nvidia-smi.exe"),
                    "--query-gpu=name,driver_version,pci.bus_id,compute_cap,memory.total", "--format=csv,noheader"],
                   check=True, text=True, capture_output=True, timeout=15, creationflags=NO_WINDOW
               ).stdout.strip()}
    isolated = options.ollama_work / "ollama-models" / "blobs" / f"sha256-{MODEL_SHA}"
    if any(CASES[case][0] == "ollama" for case in selected) and isolated.exists():
        if sha(isolated) != MODEL_SHA:
            raise ValueError("Isolated model blob differs from verified GGUF")
    direct = {}
    for case in selected:
        engine, _ = CASES[case]
        if engine in direct:
            continue
        if engine in ("cuda", "vulkan"):
            exe, digests = verify_engine(getattr(options, f"{engine}_dir"),
                                         options.out / f"direct-{engine}", engine)
            inputs["direct"][engine] = digests
            listing = subprocess.run([str(exe), "--list-devices"], cwd=exe.parent, env=environment(),
                                     text=True, capture_output=True, timeout=30, check=True)
            (options.out / f"{engine}-devices-{time.time_ns()}.log").write_text(
                listing.stdout + listing.stderr, encoding="utf-8")
            device = re.findall(r"^\s*(\w+\d+):.*NVIDIA", listing.stdout + listing.stderr, re.MULTILINE)
            if len(device) != 1:
                raise ValueError(f"Cannot identify the single NVIDIA {engine} device")
            direct[engine] = exe, device[0]
        elif engine not in inputs["executables"]:
            target = getattr(options, engine)
            if target is None:
                raise ValueError(f"Explicit --{engine} path required")
            inputs["executables"][engine] = sha(target)
    config = options.out / "protocol.json"
    if config.exists():
        saved = json.loads(config.read_text())
        if saved != inputs:
            predecessor = saved.get("protocol_sha256")
            equivalent = inputs | {"protocol_sha256": predecessor}
            if predecessor not in COMPATIBLE_PREDECESSORS or saved != equivalent:
                raise ValueError("Benchmark inputs changed. Use a different output directory.")
            revision = options.out / "protocol-teardown.json"
            if not revision.exists():
                save(revision, {"predecessor": predecessor,
                                "protocol_sha256": inputs["protocol_sha256"],
                                "change": "Allow transient process teardown between trials."})
    if not config.exists():
        save(config, inputs)

    for round_number in range(options.repeats + 1):
        cases = selected if round_number % 2 else selected[::-1]
        for workload in (workloads if round_number % 2 else workloads[::-1]):
            for case in cases:
                engine, placement = CASES[case]
                ident = f"{round_number:02d}-{workload}-{case}"
                path = trials / f"{ident}.json"
                if path.exists():
                    continue
                require_idle()
                log = trials / f"{ident}-{time.time_ns()}.log"
                row = {"case": case, "workload": workload, "round": round_number,
                       "log": log.name, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "power_start": power_source(), "protocol_sha256": inputs["protocol_sha256"]}
                start = time.perf_counter()
                try:
                    prompt = PROMPTS[workload]
                    with telemetry(log) as readings:
                        if engine == "ollama":
                            row.update(ollama_trial(options, options.ollama_work, log, prompt, placement))
                        elif engine == "miqos":
                            row.update(miqos_trial(options, case, log, prompt, placement))
                        else:
                            exe, device = direct[engine]
                            row.update(direct_trial(options, exe, log, prompt, placement, device))
                    row.update(readings)
                    row.update(observed(log))
                    if log.with_suffix(".memory").exists():
                        row.update(json.loads(log.with_suffix(".memory").read_text()))
                    for kind, count in (("prompt", "input"), ("generation", "output")):
                        duration = row.get(kind + "_ms")
                        if duration and row.get(count) and kind + "_tok_s" not in row:
                            row[kind + "_tok_s"] = row[count] * 1000 / duration
                    row["status"] = "ok"
                except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
                    row.update(status="failed", reason=str(error)[:500])
                row.setdefault("application_ms", 1000 * (time.perf_counter() - start))
                row["power_end"] = power_source()
                save(path, row)
                print(f"{ident} {row['status']}", flush=True)
    summarize(options.out)
    run_lock.close()


def require_idle():
    monitor = Monitor(None)
    engines = {"ollama.exe", "llama-server.exe", "llama-cli.exe", "miqos.exe"}
    deadline = time.monotonic() + 10
    while True:
        names = {name for _, name in monitor.processes().values() if name.lower() in engines}
        if not names:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Existing inference processes: {', '.join(sorted(names))}. "
                               "Resume when those processes have exited.")
        time.sleep(0.2)


if __name__ == "__main__":
    main()
