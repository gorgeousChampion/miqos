"""015 resident session analysis. Keep native formatting and divergent answers separate."""
from collections import defaultdict
import json
import re
from statistics import median

import resident_report as rr
from heldout import OUT, b, p, v
from regret import summary

FOLDER = OUT/"resident"


def probe_stream(log):
    text = log.read_bytes().replace(b"\r\n", b"\n").split(
        b"Verifying engine and resources before loading...\n", 1)[1]
    body, marker, _ = text.partition(b"\nTOKENS 0 ")
    chunks = re.split(rb"\nREQUEST id=\d+ [^\n]*\n", body)
    if not marker or len(chunks) != 4:
        raise ValueError("Missing probe stream boundaries")
    return b"".join(chunks)


def probe_groups(sessions):
    # REQUEST timing can precede the last bytes of *any* request. Restore
    # a split only with identical token hashes, identical complete bytes,
    # and independent confirmation of all three digests by a raw server.
    groups = defaultdict(list)
    independent = set()
    for s in sessions:
        if s["case"] in p.PROBES:
            key = tuple(q["output_sha256"] for q in s["requests"])
            groups[key].append(s)
        elif rr.server_config(s) == "confirmed":
            independent.add(tuple(q["text_sha"] for q in s["requests"]))
    results = {}
    for group in groups.values():
        streams = {probe_stream(FOLDER/s["log"]) for s in group}
        splits = {tuple(rr.probe_outputs(FOLDER/s["log"])) for s in group}
        if len(streams) != 1:
            raise ValueError("Different bytes for identical token sequences")
        if len(splits) > 1:
            splits &= independent
        if len(splits) != 1:
            raise ValueError("Ambiguous response boundaries")
        for s in group:
            results[s["log"]] = next(iter(splits))
    return results


def extract(session, probes=None):
    s = session
    case = s["case"]
    worker = case in p.PROBES
    path = FOLDER/s["log"]
    if worker:
        digests = probes[s["log"]]
        prefix = [0] * 3
        config = "confirmed"  # trace and settings checked in calibrate.parse
    else:
        digests = [r["text_sha"] for r in s["requests"]]
        prefix = rr.prefix_counts(path)
        config = rr.server_config(s)
    if len(s["requests"]) != 3:
        raise ValueError("Missing requests")
    for i, r in enumerate(s["requests"]):
        if not worker and r != json.loads(path.with_suffix(f".request{i}").read_bytes()):
            raise ValueError("Session disagrees with request")
        ok = (s["end_ac"] == "AC" and s["exited"] and r["output"] == p.RESIDENT_OUTPUT
              and all(r.get(k) and r[k] > 0 for k in ("first_ms", "total_ms", "prompt_ms", "decode_ms", "input"))
              and (s.get("max_deciC", 0) < 800 and s.get("peak_temp_c", 0) < 80))
        native = case == "default"
        clean = prefix[i] == 0 and r.get("cached") in (None, 0)
        valid = bool(ok and (native or (clean and config == "confirmed")))
        yield dict(case=case, index=i, group="native" if native else digests[i], text=digests[i],
                   valid=valid, prefix=prefix[i], clean=clean, config=config, count=r["input"],
                   first=r["first_ms"], total=r["total_ms"], token_sha=r.get("output_sha256"),
                   prefill=1000*r["input"]/r["prompt_ms"] if valid and clean else None,
                   rate=1000*(r["output"]-1)/r["decode_ms"] if valid else None)


def analyze():
    sessions, failures, requests = [], [], []
    outputs, groups = {}, defaultdict(list)
    for case in (*p.PROBES, *p.SERVERS):
        for i in range(1, p.ROUNDS+1):
            path = FOLDER/f"{i}-{case}.json"
            if not v.completed(path):
                failures.append([path.stem, "missing"])
                continue
            s = json.loads(path.read_bytes())
            if (s["case"], s["round"]) != (case, i):
                raise ValueError("Session identity mismatch")
            if s["status"] != "ok":
                failures.append([path.stem, s["error"]])
                continue
            sessions.append(s)
    probes = probe_groups(sessions)
    for s in sessions:
        for r in extract(s, probes):
            requests.append(dict(round=s["round"], **r))
            if r["token_sha"] and outputs.setdefault(r["token_sha"], r["text"]) != r["text"]:
                raise ValueError("Inconsistent stream for identical token IDs")
            if r["valid"]:
                groups[(s["case"], r["index"], r["count"], r["group"], r["prefix"])].append(r)
    stats, startup = [], {}
    for (case, index, count, group, prefix), sample in groups.items():
        stats.append(dict(case=case, prompt=("warm", "ledger", "ask")[index], count=count,
                          group=group, prefix=prefix, n=len(sample),
                          **{k: summary([r[k] for r in sample if r[k] is not None])
                             for k in ("first", "total", "prefill", "rate")}))
    for case in (*p.PROBES, *p.SERVERS):
        data = [s for s in sessions if s["case"] == case]
        regular = [s for s in data if s["round"] != 1]
        def phases(s):
            return [s["loaded_ms"], *[r["total_ms"] for r in s["requests"]]]
        # Probe warm-up total already includes model loading and context setup.
        def through_last(s):
            first, warmup, ledger, ask = phases(s)
            return (s["trace"]["before_load_ms"] + warmup + ledger + ask
                    if case in p.PROBES else s["through_last_ms"])
        startup[case] = dict(loaded=summary([s["loaded_ms"] for s in regular]),
                             cumulative=summary([through_last(s) for s in regular]),
                             tree_mib=summary([s["process_tree_peak_ws"]/2**20 for s in data
                                               if s.get("process_tree_peak_ws")]))
        for s in data:
            for k in ("loaded_idle", "unloaded"):
                if k in s:
                    startup[case][k] = [median(s[k]["tree_ws"])/2**20, s[k]["device_used_mib"]]
    return dict(sessions=sessions, requests=requests, failures=failures, summary=stats, startup=startup)


if __name__ == "__main__":
    d = analyze()
    b.save(OUT/"sessions-final.json", d)
    print("Sessions", len(d["sessions"]), "failed/missing", len(d["failures"]),
          "ineligible requests", sum(not r["valid"] for r in d["requests"]))
    for r in d["summary"]:
        if r["prompt"] != "warm":
            print(r["case"], r["prompt"], r["n"], r["group"][:7], r["count"], r["prefix"],
                  r["rate"], *(round(r[k][0], 1) if r[k] else "-" for k in ("first", "prefill", "total")))
