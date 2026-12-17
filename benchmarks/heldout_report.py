"""Offline analysis for 015. Preserve missing, failed and unmatched observations."""
from collections import Counter, defaultdict
import hashlib
import json
import re
from statistics import median

from heldout import OUT, b, c, jobs, p, v
from regret import regret, summary


def read(path):
    if not v.completed(path):
        return None
    r = json.loads(path.read_bytes())
    r["status"] = "failure"
    if r["ident"] == "refusal":
        text = (path.parent/r["log"]).read_bytes()
        if r["exit"] == 1 and b"No compatible plan" in text and b"Verifying engine" not in text:
            r["status"] = "safe refusal"
        return r
    if r["exit"]:
        return r
    text = (path.parent/r["log"]).read_bytes().replace(b"\r\n", b"\n")
    body, tail = text.rsplit(b"\nllama.cpp b13361  ", 1)
    header, answer = body.rsplit(b"Verifying engine and resources before loading...\n", 1)
    header, tail = header.decode(errors="replace"), tail.decode()
    backend = tail.split()[0].lower()
    r.update(c.metrics(tail), backend=backend, digest=hashlib.sha256(answer).hexdigest(),
             elapsed_ms=0, reused=0, attempts=0, fallbacks=0)
    arm, name = r["arm"], r["name"]
    kind, _, ctx, tokens, ram, gpu, _ = p.WORK[name]
    if arm in (*p.TARGET, "seed", "old"):
        r.update(c.metrics(re.search(r"(?m)^Optimizer .+", header)[0]))
        r["stop"] = re.search(r"Search ended \((.+)\)\.", header)[1]
        line = re.search(r"(?m)^Execution fallbacks=(\d+) llama.cpp (.+)", header)
        r["fallbacks"], r["config"] = int(line[1]), line[2].split(", LUID")[0]
        if not r["config"].lower().startswith(f"{backend}, {r['threads']} thread"):
            return r
    elif backend+str(r["threads"]) != arm:
        return r
    r["net"] = r["wall"] - r["elapsed_ms"]
    r["worker"] = r["first_ms"] + r["generation_ms"]
    r["combined"] = r["peak_local"] + r["peak_shared"]
    r["strict"] = not gpu or (0 < r.get("max_deciC", 0) < 700 and
                              70000 <= r.get("limit_min_mW", 0) <= r.get("limit_max_mW", 0) <= 80000)
    placement = (backend == "cuda" and 1 < r["offload"] < 29 if name == "cap" else
                 r["offload"] == (29 if gpu else 0) and r["gpu_cache"] == int(bool(gpu)))
    if not (placement and r["context"] == ctx and r["allocated_ctx"] == (ctx+255)//256*256 and
            r["output"] == tokens and r["input"] > 0 and "cache=F16/F16" in tail and
            r["ac_start"] == r["ac_end"] == 1 and r["end_ac"] == "AC" and
            r["combined"] <= gpu*2**20 and r["peak_ws"] <= ram*2**20 and
            (not gpu or 0 < r.get("max_deciC", 0) < 800) and r["net"] > 0):
        r["status"] = "excluded"
    else:
        r["status"] = "eligible"
    return r


def compare(groups, references, strict=False):
    data = {arm: [r for r in rows if not strict or r["strict"]] for arm, rows in groups.items()}
    metrics = ("generation_tok_s", "wall", "net", "worker", "elapsed_ms", "first_ms",
               "prompt_tok_s", "load_ms", "peak_ws", "combined", "attempts", "reused",
               "peak_commit", "peak_local", "peak_shared", "available")
    table = {}
    for arm, rows in data.items():
        table[arm] = dict(n=len(rows), **{m: summary([r[m] for r in rows]) for m in metrics},
                          settings=Counter(r.get("config", arm) for r in rows))
    valid = [a for a in references if len(data.get(a, [])) == p.ROUNDS]
    if valid:
        for metric in metrics[:4]:
            rate = metric == "generation_tok_s"
            def value(key):
                return median(r[metric] for r in data[key])
            ref = (max if rate else min)(valid, key=value)
            for arm, rows in data.items():
                if len(rows) == p.ROUNDS:
                    table[arm][metric+"_vs"] = [ref, regret(value(arm), value(ref), rate)]
    return table


def amortization(tables, cumulative):
    measured, projections = {}, {}
    for mode in ("instant", "quick", "deep"):
        blocks = [v for k, v in cumulative.items() if k.endswith("-"+mode)]
        measured[mode] = [summary(list(column)) for column in zip(*blocks)]
    for name, arms in tables.items():
        if not all(arms.get(k, {}).get("n") == p.ROUNDS for k in ("instant", "seed", "history")):
            continue
        base, seed, hit = (arms[k]["wall"] for k in ("instant", "seed", "history"))
        projections[name] = dict(seeded=[seed[0]+(n-1)*hit[0] for n in (1, 5, 10, 25)],
                                 instant=[n*base[0] for n in (1, 5, 10, 25)],
                                 saving_separated=hit[2] < .95*base[1])
    return dict(measured=measured, projections=projections)


def analyze():
    rows, missing, tables, strict, anchors = [], [], {}, {}, {}
    for suite in ("cpu", "gpu", "cap", "series"):
        for ident, name, arm, n, group in jobs(suite):
            r = read(OUT/suite/(ident+".json"))
            if not r:
                missing.append([suite, ident])
                continue
            if (r["ident"], r["arm"], r["name"], r["horizon"], r["group"]) != (ident, arm, name, n, group):
                raise ValueError("Trial identity mismatch")
            rows.append(dict(suite=suite, **r))
    for name, (kind, *_) in p.WORK.items():
        data = [r for r in rows if r["name"] == name and r["suite"] != "series"]
        refs = p.REF["cap" if name == "cap" else kind]
        anchor = {(r["input"], r["digest"]) for r in data
                  if r["status"] == "eligible" and r["arm"] == refs[0]}
        if len(anchor) != 1:
            continue
        anchors[name] = next(iter(anchor))
        groups = defaultdict(list)
        for r in data:
            if r["status"] != "eligible":
                continue
            if (r["input"], r["digest"]) != anchors[name]:
                r["status"] = "different"
                continue
            r["status"] = "matched"
            key = "miss" if r["arm"] == "history" and not r["reused"] else r["arm"]
            groups[key].append(r)
        tables[name] = compare(groups, refs)
        strict[name] = compare(groups, refs, True)
    distribution = {}
    for arm, target in p.TARGET.items():
        sample = [t[arm] for t in tables.values() if "generation_tok_s_vs" in t.get(arm, {})]
        results = [row["generation_tok_s_vs"][1] for row in sample]
        distribution[arm] = dict(n=len(results), passes=sum(r <= target for r in results),
                                 range=summary(results), wall=summary([row["wall_vs"][1] for row in sample]))
    series = defaultdict(list)
    for r in rows:
        if r["suite"] == "series" and r["status"] == "eligible":
            r["status"] = "matched" if (r["input"], r["digest"]) == anchors.get("tale") else "different"
            if r["status"] == "matched":
                series[r["group"]].append(r["wall"])
    cumulative = {k: [round(sum(vals[:n]), 3) for n in (1,5,10,25)] for k, vals in series.items() if len(vals) == 25}
    return dict(rows=rows, missing=missing, tables=tables, strict=strict, targets=distribution,
                cumulative=cumulative, amortization=amortization(tables, cumulative))


if __name__ == "__main__":
    d = analyze()
    b.save(OUT/"cold-final.json", d)
    print(Counter((r["suite"], r["status"]) for r in d["rows"]), "missing", len(d["missing"]))
    for name, table in d["tables"].items():
        for k in (*p.TARGET, "old", "miss"):
            a = table.get(k, {})
            if "wall_vs" in a:
                print(name, k, *(round(a[m][0], 2) for m in ("generation_tok_s", "wall")),
                      *(round(a[m+"_vs"][1], 2) for m in ("generation_tok_s", "wall", "net", "worker")))
    print(d["targets"])
