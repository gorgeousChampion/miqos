"""015. Reuse the 013 isolated server setup and stream hashing, with fresh requests."""
import json
import os
from pathlib import Path
import random
import re
import secrets
import subprocess
import time

import validate_resident as vr
from heldout import CLI, OUT, b, c, p, v
from resident import evidence, idle_sample, ms

FOLDER = OUT / "resident"
PROBE = CLI.parent/"calibration_probe.exe"
PROMPTS = (p.WARM, p.DOC, p.ASK)


def idle_window(proc, log, marker):
    start = time.monotonic()
    while marker not in log.read_text(errors="replace"):
        if proc.poll() is not None or time.monotonic() - start > 310:
            raise RuntimeError("Missing idle marker")
        time.sleep(.04)
    result = idle_sample(proc)
    if result["elapsed_ms"] > 3800:
        raise RuntimeError("Idle window overrun")
    return result


def worker(row, log, idle):
    case = row["case"]
    backend, threads = re.fullmatch(r"([a-z]+)(\d+)", case).groups()
    config = c.BASE | dict(backend=backend, threads=int(threads))
    engine = "engine-b13361-cuda" if backend == "cuda" else "engine-b13361"
    args = [PROBE, "run", "--engine-dir", b.ROOT/"build"/engine, "--task", "math",
            "--backend", backend, "--ram-mib", 8192, "--gpu-mib", 7000, "--require-gpu", "--nvml",
            "--reserve-cores", 24-int(threads), "--context", 4096, "--tokens", p.RESIDENT_OUTPUT,
            "--prompt", PROMPTS[0], vr.MODEL]
    env = b.environment()
    env.update(MIQOS_SECOND=PROMPTS[1], MIQOS_THIRD=PROMPTS[2])
    if idle:
        env["MIQOS_IDLE"] = "1"
    start = time.perf_counter()
    with b.server(args, PROBE.parent, log, env) as proc:
        if idle:
            for phase, marker in (("empty", "IDLE empty"), ("loaded_idle", "REQUEST id=2"),
                                  ("unloaded", "IDLE unloaded")):
                row[phase] = idle_window(proc, log, marker)
        if proc.wait(timeout=320):
            raise RuntimeError("Probe failure")
        row["process_ms"] = ms(start)
    raw = log.read_text(errors="replace")
    counts = list(map(int, re.findall(r"(?m)^REQUEST id=\d+ input=(\d+)", raw)))
    if len(counts) != 3:
        raise ValueError("Missing request")
    row.update(c.parse(log, config, counts, p.RESIDENT_OUTPUT))
    row["loaded_ms"] = row["trace"]["before_load_ms"] + row["load_ms"] + row["context_ms"]


def server(row, log, idle, exe, device):
    port, env = b.free_port(), b.environment()
    key = secrets.token_hex(24) if device else None
    if device:
        args = [exe, "--host", "127.0.0.1", "--port", port, "--model", vr.MODEL, "-c", 4096,
                "-np", 1, "-t", 8, "-tb", 8, "-b", 128, "-ub", 128, "--device", device,
                "--split-mode", "none", "-ngl", 29, "--cache-type-k", "f16", "--cache-type-v", "f16",
                "--flash-attn", "off", "--load-mode", "none", "--no-warmup", "--fit", "off",
                "--no-ui", "--api-key", key, "--no-repack", "--no-op-offload",
                "--no-context-shift", "--log-verbosity", 4]
        endpoint = "/completion"
        data = dict(cache_prompt=False, n_predict=p.RESIDENT_OUTPUT, temperature=0, seed=42, repeat_penalty=1.0)
    else:
        store, home = b.ROOT/"build/m6a/ollama-models", FOLDER/"home"
        home.mkdir(exist_ok=True)
        env.update(OLLAMA_HOST=f"127.0.0.1:{port}", OLLAMA_MODELS=str(store), OLLAMA_NO_CLOUD="1",
                   OLLAMA_NOPRUNE="1", USERPROFILE=str(home), HOME=str(home),
                   HOMEDRIVE=home.drive, HOMEPATH=str(home)[len(home.drive):])
        args, endpoint = [exe, "serve"], "/api/generate"
        data = dict(model=b.TAG, options=dict(num_predict=p.RESIDENT_OUTPUT), keep_alive="10m")
        if row["case"] == "controlled":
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
                if info["version"] != "0.40.21":
                    raise ValueError("Ollama version changed")
                row["manifest"] = b.setup_model(port, store, vr.MODEL)
                load = time.perf_counter()
                b.request(port, endpoint, data | {"stream": False})
                row["preload_ms"] = ms(load)
                row["loaded"] = b.request(port, "/api/ps")["models"]
            row["loaded_ms"] = ms(start)
            row["requests"] = []
            for index, prompt in enumerate(PROMPTS):
                entry = vr.stream(port, endpoint, data | {"prompt": prompt, "stream": True}, key)
                b.save(log.with_suffix(f".request{index}"), entry)
                row["requests"].append(entry)
            row["through_last_ms"] = ms(start)
            if idle:
                row["loaded_idle"] = idle_sample(proc)
            if not device:
                unload = time.perf_counter()
                b.request(port, endpoint, dict(model=b.TAG, keep_alive=0, stream=False))
                while b.request(port, "/api/ps")["models"]:
                    if ms(unload) > 15000:
                        raise RuntimeError("Model unload timeout")
                    time.sleep(.1)
                row["unload_ms"] = ms(unload)
                if idle:
                    row["unloaded"] = idle_sample(proc)
        row["process_ms"] = ms(start)
    row.update(gpu)
    row.update(evidence(log))


def run():
    FOLDER.mkdir(parents=True, exist_ok=True)
    v.screen(3100)
    if b.sha(PROBE) != p.PROBE or b.sha(vr.MODEL) != p.QWEN:
        raise ValueError("Unrecognized probe or weights")
    # Scope the 013 setup to this process and a separate evidence tree.
    vr.FOLDER, vr.PROBE, c.PROBE, vr.plan = FOLDER, PROBE, PROBE, p
    engines = vr.setup()
    c.bind(FOLDER/"runner.json", dict(script=b.sha(Path(__file__)), helper=b.sha(Path(b.__file__))))
    rng = random.Random(p.SEED)
    for i in range(1, p.ROUNDS+1):
        cases = [*p.SERVERS, *p.PROBES]
        rng.shuffle(cases)
        for case in cases:
            path = FOLDER/f"{i}-{case}.json"
            if v.completed(path):
                continue
            available = v.screen(3100)
            log = FOLDER/f"{path.stem}-{time.time_ns()}.log"
            row = dict(case=case, round=i, log=log.name, start=time.time(), available=available)
            try:
                if case in engines:
                    server(row, log, i == 1, *engines[case])
                else:
                    worker(row, log, i == 1)
                b.require_idle()
                row.update(status="ok", exited=True)
            except (RuntimeError, ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
                row.update(status="failed", error=str(exc)[:150])
            row.update(end_ac=b.power_source(), log_sha=b.sha(log),
                       **json.loads(log.with_suffix(".memory").read_bytes()))
            v.seal(path, row)
            print(path.stem, row.get("error", row["status"]), flush=True)
            if row["status"] != "ok" or row["end_ac"] != "AC":
                raise SystemExit("Review retained evidence before resuming")


if __name__ == "__main__":
    v.locked(run)
