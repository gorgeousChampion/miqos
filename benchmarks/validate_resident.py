"""Frozen 6C.2 resident comparisons. No optimizer, calibration import or user service."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import random
import re
import secrets
import subprocess
import time

import calibrate as c
import competitive as b
from resident import evidence, ms
from validate import MODELS, OUT, RELEASE, completed, locked, plan, screen, seal

MODEL = MODELS["gpu"]
FOLDER = OUT / "resident"
PROBE = RELEASE / "calibration_probe.exe"
PROMPTS = (plan.WARMUP, plan.LONG, plan.SHORT)
N = plan.RESIDENT_TOKENS


def stream(port, endpoint, body, key):
    # As in competitive.request, but hash all emitted text for cross-server checks.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
    digest = hashlib.sha256()
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    first = None
    start = time.perf_counter()
    try:
        conn.request("POST", endpoint, json.dumps(body), headers)
        reply = conn.getresponse()
        if reply.status != 200:
            raise RuntimeError(f"HTTP {reply.status}")
        for line in reply:
            line = line.removeprefix(b"data:").strip()
            if not line or line == b"[DONE]":
                continue
            item = json.loads(line)
            if "error" in item:
                raise RuntimeError("Server generation failed")
            text = item.get("content" if key else "response") or ""
            if text:
                if first is None:
                    first = ms(start)
                digest.update(text.encode())
            if item.get("stop" if key else "done"):
                t = item["timings"] if key else item
                return dict(first_ms=first, total_ms=ms(start), text_sha=digest.hexdigest(),
                            input=t.get("prompt_n" if key else "prompt_eval_count"),
                            output=t.get("predicted_n" if key else "eval_count"),
                            cached=t.get("cache_n"), stop=item.get("stop_type" if key else "done_reason"),
                            prompt_ms=t["prompt_ms"] if key else b.seconds_ms(t, "prompt_eval_duration"),
                            decode_ms=t["predicted_ms"] if key else b.seconds_ms(t, "eval_duration"))
        raise RuntimeError("Missing final event")
    finally:
        conn.close()


def server(case, row, log, exe, device):
    port, env = b.free_port(), b.environment()
    key = secrets.token_hex(24) if device else None
    if device:
        args = [exe, "--host", "127.0.0.1", "--port", port, "--model", MODEL, "-c", 4096,
                "-np", 1, "-t", 8, "-tb", 8, "-b", 128, "-ub", 128, "--device", device,
                "--split-mode", "none", "-ngl", 29, "--cache-type-k", "f16", "--cache-type-v", "f16",
                "--flash-attn", "off", "--load-mode", "none", "--no-warmup", "--fit", "off",
                "--no-ui", "--api-key", key, "--no-repack", "--no-op-offload",
                "--no-context-shift", "--log-verbosity", 4]
        endpoint = "/completion"
        data = dict(cache_prompt=False, n_predict=N, temperature=0, seed=42, repeat_penalty=1.0)
    else:
        home = FOLDER / "home"
        home.mkdir(exist_ok=True)
        store = b.ROOT / "build/m6a/ollama-models"
        env.update(OLLAMA_HOST=f"127.0.0.1:{port}", OLLAMA_MODELS=str(store), OLLAMA_NO_CLOUD="1",
                   OLLAMA_NOPRUNE="1", USERPROFILE=str(home), HOME=str(home),
                   HOMEDRIVE=home.drive, HOMEPATH=str(home)[len(home.drive):])
        args = [exe, "serve"]
        endpoint = "/api/generate"
        data = dict(model=b.TAG, options=dict(num_predict=N), keep_alive="10m")
        if case == "controlled":
            env.update(OLLAMA_FLASH_ATTENTION="false", OLLAMA_NUM_PARALLEL="1", OLLAMA_KV_CACHE_TYPE="f16")
            data.update(raw=True)
            data["options"].update(num_ctx=4096, num_batch=128, num_thread=8, temperature=0,
                                   seed=42, repeat_penalty=1.0, num_gpu=29)
    with b.telemetry(log) as gpu:
        start = time.perf_counter()
        with b.server(args, exe.parent, log, env) as proc:
            row["spawn_ms"] = ms(start)
            info = b.ready(proc, port, "/health" if device else "/api/version", key)
            row["ready_ms"] = ms(start)
            if not device:
                row["version"] = info["version"]
                row["manifest"] = b.setup_model(port, store, MODEL)
                load = time.perf_counter()
                result = b.request(port, endpoint, data | {"stream": False})
                row["preload_ms"] = ms(load)
                row["load_ms"] = b.seconds_ms(result, "load_duration")
                row["loaded"] = b.request(port, "/api/ps")["models"]
            row["requests"] = []
            for i, prompt in enumerate(PROMPTS):
                entry = stream(port, endpoint, data | {"prompt": prompt, "stream": True}, key)
                b.save(log.with_suffix(f".request{i}"), entry)
                row["requests"].append(entry)
            if not device:
                b.request(port, endpoint, dict(model=b.TAG, keep_alive=0, stream=False))
        row["process_ms"] = ms(start)
    row.update(gpu)
    row.update(evidence(log))


def probe(case, row, log):
    config = c.BASE | plan.RESIDENT[case]
    backend = config["backend"]
    directory = b.ROOT / "build" / ("engine-b13361-cuda" if backend == "cuda" else "engine-b13361")
    args = [PROBE, "run", "--engine-dir", directory, "--task", "math", "--backend", backend,
            "--ram-mib", 8192, "--gpu-mib", config["gpu"], "--require-gpu", "--nvml",
            "--reserve-cores", 16, "--context", 4096, "--tokens", N, "--prompt", PROMPTS[0], MODEL]
    if config["q8"]:
        args.append("--advanced")
    env = b.environment()
    for field in ("mask", "flash", "q8", "batch", "micro"):
        env["MIQOS_" + field.upper()] = str(int(config[field]))
    env.update(MIQOS_SECOND=PROMPTS[1], MIQOS_THIRD=PROMPTS[2])
    start = time.perf_counter()
    with b.server(args, PROBE.parent, log, env) as proc:
        if proc.wait(timeout=320):
            raise RuntimeError("Probe failed")
        row["process_ms"] = ms(start)
    # Raw REQUEST records are flushed as each request completes. Collect counts
    # here and compare independently across arms at analysis time.
    raw = log.read_text(encoding="utf8", errors="replace")
    inputs = list(map(int, re.findall(r"(?m)^REQUEST id=\d+ input=(\d+)", raw)))
    if len(inputs) != 3:
        raise ValueError("Missing request")
    row.update(c.parse(log, config, inputs, N))


def setup():
    ollama = Path(os.environ["LOCALAPPDATA"]) / "Programs/Ollama/ollama.exe"
    store = b.ROOT / "build/m6a/ollama-models/blobs"
    if b.sha(MODEL) != b.MODEL_SHA or b.sha(store / ("sha256-" + b.MODEL_SHA)) != b.MODEL_SHA:
        raise ValueError("Unexpected fixture")
    servers = {case: (ollama, None) for case in ("controlled", "default")}
    inputs = dict(ollama=b.sha(ollama), probe=b.sha(PROBE), plan=b.sha(Path(plan.__file__)),
                  script=b.sha(Path(__file__)), model=b.MODEL_SHA, machine=c.machine())
    if inputs["machine"]["cores"] != 24 or inputs["machine"]["power"] != "AC":
        raise ValueError("Check hardware and AC")
    for backend in ("cuda", "vulkan"):
        source = b.ROOT / "build" / ("engine-b13361-cuda" if backend == "cuda" else "engine-b13361")
        case = "direct-" + backend
        exe, inputs[case] = b.verify_engine(source, b.ROOT / "build/m6a/matrix" / case, backend)
        listing = subprocess.run([exe, "--list-devices"], cwd=exe.parent, env=b.environment(),
                                 text=True, capture_output=True, timeout=30, check=True)
        matches = re.findall(r"^\s*(\w+\d+):.*NVIDIA", listing.stdout + listing.stderr, re.MULTILINE)
        if len(matches) != 1:
            raise ValueError("Ambiguous GPU")
        servers[case] = (exe, matches[0])
    c.bind(FOLDER / "protocol.json", inputs)
    return servers


def run():
    FOLDER.mkdir(parents=True, exist_ok=True)
    screen(3100)
    c.PROBE = PROBE
    servers = setup()
    rng = random.Random(plan.SEED)
    for i in range(1, plan.REPEATS + 1):
        cases = [*plan.RESIDENT, *plan.SERVERS]
        rng.shuffle(cases)
        for case in cases:
            path = FOLDER / f"{i}-{case}.json"
            if completed(path):
                continue
            try:
                available = screen(3800 if case == "split" else 3100)
            except SystemExit:
                if case != "split":
                    raise
                print("Split deferred", flush=True)
                continue
            log = FOLDER / f"{path.stem}-{time.time_ns()}.log"
            row = dict(case=case, round=i, available=available, log=log.name, start=time.time())
            try:
                if case in servers:
                    server(case, row, log, *servers[case])
                else:
                    probe(case, row, log)
                row["status"] = "ok"
            except (RuntimeError, ValueError, OSError, KeyError, subprocess.SubprocessError) as e:
                row.update(status="failed", error=str(e)[:150])
            row.update(end_ac=b.power_source(), log_sha=b.sha(log),
                       **json.loads(log.with_suffix(".memory").read_bytes()))
            seal(path, row)
            print(path.stem, row.get("error", row["status"]), flush=True)
            if row["status"] != "ok" or row["end_ac"] != "AC":
                raise SystemExit("Review evidence before resuming")
    b.require_idle()


if __name__ == "__main__":
    locked(run)
