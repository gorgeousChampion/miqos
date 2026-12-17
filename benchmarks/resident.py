"""6B server lifecycle probes. Same local model, archive trust roots and lock as 6A."""
import argparse
import json
import msvcrt
import os
from pathlib import Path
import re
import secrets
import subprocess
import time

import competitive as b

CASES = ("controlled", "direct", "default", "flash")
# No common leading token on raw requests. Check evaluated counts and logs too.
PROMPTS = [b.QUESTION, b.PROMPTS["long"], b.QUESTION.replace("Explain", "Show")]


def evidence(log):
    text = log.read_text(encoding="utf8", errors="replace")
    values = b.observed(log)
    for name, pattern in {
        "batch": r"n_batch\s*=\s*(\d+)", "microbatch": r"n_ubatch\s*=\s*(\d+)",
        "flash": r"flash_attn\s*=\s*(\w+)", "cache": r"K \((\w+)\):.*V \((\w+)\):",
        "kv_device": r"(\w+) KV buffer size", "runner_load_s": r"started in ([\d.]+) seconds",
        "cached": r"cached n_tokens = (\d+)", "decode_windows": r"tg_3s =\s*([\d.]+)",
    }.items():
        values[name] = re.findall(pattern, text)
    return values


def ms(start):
    return round(1000 * (time.perf_counter() - start), 3)


def idle_sample(proc):
    """One second to settle, ten process-tree working sets 200 ms apart."""
    time.sleep(1)
    monitor = b.Monitor(proc)
    samples = []
    start = time.perf_counter()
    for _ in range(10):
        monitor.peak = 0
        monitor.sample()
        if not monitor.peak or proc.poll() is not None:
            raise RuntimeError("Idle process measurement unavailable")
        samples.append(monitor.peak)
        time.sleep(.2)
    smi = Path(os.environ["SystemRoot"]) / "System32/nvidia-smi.exe"
    used = subprocess.check_output([smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                   text=True, timeout=10)
    return dict(tree_ws=samples, device_used_mib=int(used.strip()), elapsed_ms=ms(start))


def trial(case, exe, model, out, ident, idle=False):
    root = out / ident
    log = out / f"{ident}-{time.time_ns()}.log"
    port, key, env = b.free_port(), None, b.environment()
    direct = case == "direct"
    if direct:
        key = secrets.token_hex(24)
        args = [exe, "--host", "127.0.0.1", "--port", port, "--model", model,
                "-c", 4096, "-np", 1, "-t", 8, "-tb", 8, "-b", 128, "-ub", 128,
                "--device", "CUDA0", "--split-mode", "none", "-ngl", 29,
                "--cache-type-k", "f16", "--cache-type-v", "f16", "--flash-attn", "off",
                "--load-mode", "none", "--no-warmup", "--fit", "off", "--no-ui", "--api-key", key,
                "--no-repack", "--no-op-offload", "--no-context-shift", "--log-verbosity", 4]
        endpoint = "/completion"
        data = dict(cache_prompt=False, n_predict=256, temperature=0, seed=42, repeat_penalty=1.0)
    else:
        home = out / "home"
        home.mkdir(exist_ok=True)
        store = b.ROOT / "build/m6a/ollama-models"
        env.update(OLLAMA_HOST=f"127.0.0.1:{port}", OLLAMA_MODELS=str(store),
                   OLLAMA_NO_CLOUD="1", OLLAMA_NOPRUNE="1", USERPROFILE=str(home), HOME=str(home),
                   HOMEDRIVE=home.drive, HOMEPATH=str(home)[len(home.drive):])
        args = [exe, "serve"]
        endpoint = "/api/generate"
        data = dict(model=b.TAG, options=dict(num_predict=256), keep_alive="10m")
        if case != "default":
            env.update(OLLAMA_FLASH_ATTENTION=str(case == "flash").lower(),
                       OLLAMA_NUM_PARALLEL="1", OLLAMA_KV_CACHE_TYPE="f16")
            data.update(raw=True)
            data["options"].update(num_ctx=4096, num_batch=128, num_thread=8,
                                   temperature=0, seed=42, repeat_penalty=1.0, num_gpu=29)

    row = dict(case=case, log=log.name, power=b.power_source(), started=time.time())
    start = time.perf_counter()
    try:
        with b.telemetry(log) as gpu:
            launch = time.perf_counter()
            with b.server(args, exe.parent, log, env) as proc:
                row["spawn_ms"] = ms(launch)
                b.ready(proc, port, "/health" if direct else "/api/version", key)
                row["ready_ms"] = ms(launch)
                if not direct:
                    row["manifest"] = b.setup_model(port, store, model)
                    if idle:
                        row["empty"] = idle_sample(proc)
                    preload = time.perf_counter()
                    b.request(port, endpoint, data | {"stream": False})
                    row["preload_ms"] = ms(preload)
                row["to_loaded_ms"] = ms(launch)
                resident_requests = 0
                for i, prompt in enumerate(PROMPTS):
                    path = out / f"{ident}-{i}.json"
                    if path.exists():
                        raise RuntimeError("Interrupted session. Use a fresh folder to preserve request history.")
                    result, first, wall = b.request(port, endpoint, data | {
                        "prompt": prompt, "stream": True}, True, key)
                    t = result["timings"] if direct else result
                    if not direct and not result.get("done"):
                        raise RuntimeError("Missing final event")
                    entry = dict(log=log.name, index=i, prior_requests=resident_requests,
                                 first_ms=first, wall_ms=wall,
                                 input=t["prompt_n" if direct else "prompt_eval_count"],
                                 output=t["predicted_n" if direct else "eval_count"],
                                 prompt_ms=t["prompt_ms"] if direct else b.seconds_ms(t, "prompt_eval_duration"),
                                 decode_ms=t["predicted_ms"] if direct else b.seconds_ms(t, "eval_duration"),
                                 cached=t.get("cache_n"), engine_ms=b.seconds_ms(t, "total_duration"),
                                 first_request_ms=ms(launch) if i == 0 else None)
                    b.save(path, entry)
                    resident_requests += 1
                if idle:
                    if len(b.request(port, "/api/ps")["models"]) != 1:
                        raise RuntimeError("Expected one resident model")
                    row["loaded"] = idle_sample(proc)
                end = time.perf_counter()
                if not direct:
                    b.request(port, endpoint, {"model": b.TAG, "keep_alive": 0, "stream": False})
                row["unload_request_ms"] = ms(end)
                if idle:
                    deadline = time.monotonic() + 15
                    while b.request(port, "/api/ps")["models"]:
                        if time.monotonic() >= deadline:
                            raise RuntimeError("Unload timed out")
                        time.sleep(.1)
                    row["empty_list_ms"] = ms(end)
                    row["unloaded"] = idle_sample(proc)
                    end = time.perf_counter()
            row["shutdown_ms"] = ms(end)
            row["process_ms"] = ms(launch)
        row.update(gpu)
        row.update(evidence(log))
        if idle:
            b.require_idle()
            row["exited"] = True
        row["status"] = "ok"
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.SubprocessError) as e:
        row.update(status="failed", error=str(e)[:300])
    row.update(total_ms=ms(start), power_end=b.power_source())
    b.save(root.with_suffix(".json"), row)
    print(ident, row["status"], row.get("error", ""), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--idle", action="store_true", help="One controlled Ollama session with idle samples")
    for name in ("model", "out", "ollama"):
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = b.ROOT / "build/m6a"
    with (work / "runner.lock").open("r+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        manifest = json.loads((work / "matrix/protocol.json").read_bytes())
        if b.sha(a.ollama) != manifest["executables"]["ollama"]:
            raise ValueError("Ollama changed since 6A")
        for model in (a.model, work / "ollama-models/blobs" / ("sha256-" + b.MODEL_SHA)):
            if b.sha(model) != b.MODEL_SHA:
                raise ValueError("GGUF changed")
        direct, hashes = None, {}
        if not a.idle:
            direct, hashes = b.verify_engine(b.ROOT / "build/engine-b13361-cuda",
                                             out / "direct-cuda", "cuda")
        config = dict(model=b.MODEL_SHA, direct=hashes, ollama=b.sha(a.ollama),
                      runner=b.sha(Path(__file__)), helpers=b.sha(Path(b.__file__)))
        path = out / "protocol.json"
        if path.exists() and json.loads(path.read_bytes()) != config:
            raise ValueError("Changed protocol, use a new directory")
        if not path.exists():
            b.save(path, config)
        for n, cases in enumerate((("controlled",),) if a.idle else (CASES, CASES[::-1])):
            for case in cases:
                ident = f"{n}-{case}"
                if not (out / (ident + ".json")).exists():
                    b.require_idle()
                    trial(case, direct if case == "direct" else a.ollama.resolve(), a.model.resolve(), out, ident, a.idle)
                if json.loads((out / (ident + ".json")).read_bytes())["status"] != "ok":
                    raise SystemExit("Failure retained. Inspect session log.")


if __name__ == "__main__":
    main()
