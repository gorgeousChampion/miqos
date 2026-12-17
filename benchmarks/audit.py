"""Read-only analysis of 6A evidence and 6B resident probes."""
import argparse
import datetime
import json
from pathlib import Path
import re
import statistics

import competitive as b
from resident import CASES, evidence


def historical(trials):
    failures, settings, timing = [], {}, {}
    for path in sorted(trials.glob("*.json")):
        r = json.loads(path.read_bytes())
        name = r["case"]
        log = trials / r["log"]
        if name == "miqos-cuda-partial":
            raw = log.read_text(encoding="utf8")
            peaks = re.search(r"WS=(\d+) private=(\d+) local=(\d+) shared=(\d+)", raw)
            failures.append(dict(id=path.stem, status=r["status"], peaks_mib=[
                int(x) / (1 << 20) for x in peaks.groups()], prediction=re.search("Estimated RAM .*", raw)[0]))
        if not name.startswith("ollama"):
            continue
        ev = evidence(log)
        key = tuple(str(ev.get(k)) for k in ("observed_device", "observed_threads", "observed_ctx",
                    "observed_offload", "batch", "microbatch", "flash", "cache", "kv_device"))
        by_case = settings.setdefault(name, {})
        by_case[str(key)] = by_case.get(str(key), 0) + 1
        if r["round"] > 0:
            timing.setdefault(name, []).append([
                r["application_ms"] - r["ready_ms"] - r["request_ms"],
                r["request_ms"] - r["engine_total_ms"],
                r["warm_first_ms"] - r["prompt_ms"]])
    return dict(failures=failures, settings=settings,
                residual_ms={k: list(map(statistics.median, zip(*v))) for k, v in timing.items()})


def resident(folder):
    for case in CASES:
        for i in range(2):
            ident = f"{i}-{case}"
            path = folder / (ident + ".json")
            if not path.exists():
                continue
            s = json.loads(path.read_bytes())
            if s["status"] != "ok":
                yield dict(id=ident, error=s["error"])
                continue
            req = [json.loads((folder / f"{ident}-{j}.json").read_bytes()) for j in range(3)]
            if any(r["log"] != s["log"] or r["prior_requests"] != j for j, r in enumerate(req)):
                raise ValueError("Interrupted sequence, do not mix sessions")
            raw = (folder / s["log"]).read_text(encoding="utf8", errors="replace")
            cached = re.findall(r"new prompt,.*?\n.*?cached n_tokens = (\d+)", raw)
            low_clock = []
            start = s["started"] + (req[0]["first_request_ms"] - req[0]["wall_ms"]) / 1000
            for line in (folder / s["log"]).with_suffix(".gpu").read_text().splitlines():
                fields = line.split(", ")
                if len(fields) == 6 and fields[-1].isdigit():
                    ts = datetime.datetime.strptime(fields[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
                    if start <= ts < start + req[0]["first_ms"] / 1000:
                        low_clock.append(int(fields[-1]) < 500)
            yield dict(id=ident, spawn=s["spawn_ms"], init=s["ready_ms"] - s.get("load_and_context_ms", 0),
                       load=s.get("load_and_context_ms", s.get("preload_ms")),
                       shutdown=s["shutdown_ms"], harness=s["total_ms"] - s["process_ms"],
                       cached=cached, inputs=[r["input"] for r in req], outputs=[r["output"] for r in req],
                       first_low_clock_samples=[sum(low_clock), len(low_clock)],
                       requests=[[round(r[k], 2) for k in ("prompt_ms", "first_ms", "decode_ms", "wall_ms")]
                                 for r in req])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=b.ROOT / "build/m6a/matrix")
    parser.add_argument("--resident", type=Path, default=b.ROOT / "build/m6b/resident")
    a = parser.parse_args()
    print(json.dumps(dict(historical=historical(a.matrix / "trials"), resident=list(resident(a.resident))),
                     indent=2))
