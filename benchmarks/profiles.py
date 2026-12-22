"""024. Local Windows startup and profile diagnostics. One pass per label."""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import validate as v

b, c = v.b, v.c
root = b.ROOT / "build/m6e"
cli = root / "Release/miqos.exe"
probe = cli.with_name("calibration_probe.exe")
old = b.ROOT / "build/m6d4/Release/miqos.exe"


def jobs(folder):
    for label, exe in (("before", old), ("after", cli)):
        for n in range(3):
            yield f"{label}-{n}", [exe] + (["--details"] if exe == cli else []), {}
        yield label + "-live", [exe, "--live"], {}
        yield label + "-vendor", [exe, "--nvml"] + (["--details"] if exe == cli else []), {}
    story = [cli, "run", "--prompt", "Once upon a time", "--context", 128, "--tokens", 16,
             "--task", "completion", "--history", folder/"store", "--ram-mib", 1536, "--details", v.MODELS["cpu"]]
    yield "seed", story + ["--optimize", "deep", "--recalibrate", "--seconds", 5], {}
    yield "reuse", story + ["--optimize", "instant"], {}
    yield "qwen-check", [cli, "run", "--profile-check", "--details", "--history", folder/"store",
                         "--prompt", "Compute 17 plus 25.", "--task", "math", "--context", 512,
                         "--tokens", 8, "--ram-mib", 7168, "--gpu-mib", 5632, "--require-gpu",
                         "--backend", "cuda", v.MODELS["gpu"]], {}
    yield "vulkan", [probe,"run","--backend","vulkan","--require-gpu","--engine-dir",b.ROOT/"build/engine-b13361",
                     "--prompt","Once upon a time","--context",128,"--tokens",8,"--task","completion",
                     "--ram-mib",3072,"--gpu-mib",1536,"--details",v.MODELS["cpu"]], {"MIQOS_SECOND":"Once upon a time"}
    yield "post-exit", [cli, "--live"], {}


def run(a):
    folder = root/"runs"/a.run
    manifest = folder/"protocol.json"
    if not a.summary:
        if b.sha(v.MODELS["cpu"]) != c.STORIES:
            raise ValueError("Unexpected Stories model")
        folder.mkdir(exist_ok=True, parents=True)
        c.bind(manifest,dict(version=24, binaries=[b.sha(x) for x in (old,cli,probe,Path(__file__))],
                             windows=sys.getwindowsversion().build, qwen=b.MODEL_SHA))
    binding = b.sha(manifest)
    new = 0
    for name, args, env in jobs(folder):
        result = folder/(name+".json")
        if v.completed(result):
            row = json.loads(result.read_bytes())
            if row["binding"] != binding or b.sha((folder/row["log"]).with_suffix(".memory")) != row["memory_sha"]:
                raise ValueError("Evidence changed")
        elif a.summary or a.max_new and new >= a.max_new:
            continue
        else:
            v.screen(2048)
            log = folder/(name+f"-{time.time_ns()}.log")
            start = time.perf_counter()
            with b.server(args, root, log, dict(b.environment(),**env)) as proc:
                code = proc.wait(timeout=120)
                wall = (time.perf_counter()-start)*1000
            raw = log.read_text(encoding="utf8",errors="replace")
            row = dict(binding=binding, log=log.name, log_sha=b.sha(log), exit=code, wall_ms=wall,
                       memory_sha=b.sha(log.with_suffix(".memory")), ac=b.power_source())
            if name in ("seed","reuse","qwen-check","vulkan"):
                row["metrics"] = c.metrics(raw)
            v.seal(result,row)
            new += 1
        print(name, row["exit"], round(row["wall_ms"],2),"ms")
        if not a.summary and (row["exit"] or row["ac"] != "AC" or row.get("metrics",{}).get("max_deciC",0)>=800):
            raise SystemExit("Stopped at retained result " + row["log"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite",choices=["profiles"])
    p.add_argument("--run",required=True)
    p.add_argument("--rounds",type=int,choices=[1])
    p.add_argument("--max-new",type=int,default=0)
    p.add_argument("--summary",action="store_true")
    a = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}",a.run) or not 0 <= a.max_new <= 450:
        p.error("Invalid label or count")
    (b.ROOT/"build/m6a").mkdir(exist_ok=True)
    v.locked(lambda: run(a))
