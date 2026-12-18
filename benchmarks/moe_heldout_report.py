"""Frozen 021 scoring and paired, within-workload comparisons."""
from collections import Counter, defaultdict
import re
import struct

import moe
import moe_validation as parity


def score(task, target, answer):
    text = answer.strip()
    first = text.splitlines()[0].lower() if text else ""
    words = re.findall(r"\w+", text.lower())
    head = re.findall(r"\w+", first)
    endings = len(re.findall(r"[.!?]+(?=\s|$)", text))
    compliant = text == target
    slots = []
    if task == "fact":
        content = bool(head and head[0] in ("seven", "7"))
    elif task == "positions":
        expected = target.split(", ")
        found = [w for w in head if w in expected]
        slots = [found[i:i+1] == [w] for i, w in enumerate(expected)]
        content = found == expected
    elif task == "format":
        content = head[:1] == ["lantern"]
    elif task == "math":
        content = re.findall(r"-?\d+", first)[:1] == ["15"]
    elif task == "long":
        content = {"lighthouse", "lamp", "radio", "storm"}.issubset(words)
        compliant = endings >= 3
    elif task == "chat":
        content = "friday" in words and ("noon" in words or bool(re.search(r"\b12\s*pm\b", text.lower())))
        compliant = endings == 1 and text.endswith((".", "!", "?"))
    else:
        raise ValueError("Unknown task")
    grams = Counter(zip(words, words[1:], words[2:], words[3:]))
    return dict(content=content, compliant=compliant, slots=slots,
                degenerate=not text or max(grams.values(), default=0) >= 3)


def logits(raw):
    matches = re.findall(r"^LOGITS ([0-9a-f]+)$", raw, re.M)
    if len(matches) != 1 or not 40 <= len(matches[0]) <= 65536*8 or len(matches[0]) % 8:
        raise ValueError("Invalid logit vector")
    return list(struct.unpack("<%df" % (len(matches[0])//8), bytes.fromhex(matches[0])))


def passing(row, gate):
    if gate == "raw":
        return True
    return (row["direct_ok"] and row["content"] and not row["degenerate"]
            and (gate != "strict" or row["compliant"]))


def rate(row):
    return row["metrics"].get("generation_tok_s", 0)


def regret(row, peers, gate):
    if not passing(row, gate):
        return "quality failure"
    runs = [rate(r) for r in peers if r != row and passing(r, gate) and rate(r) > 0
            and r["metrics"]["output"] == row["metrics"]["output"]]
    if not runs or rate(row) <= 0:
        return None
    return round(100*(1-rate(row)/max(rate(row), max(runs))), 3)


def compare(row, ref, first, other):
    if row["input_ids"] != ref["input_ids"]:
        raise ValueError("Prompt token mismatch")
    x, y = row["ids"], ref["ids"]
    diff = next((i for i, (a,b) in enumerate(zip(x,y)) if a != b),
                None if x == y else min(len(x),len(y)))
    return dict(**parity.compare(first, other), first_difference=diff,
                content_delta=int(row["content"])-int(ref["content"]),
                compliance_delta=int(row["compliant"])-int(ref["compliant"]))


def summarize(folder, rows):
    cells, groups = defaultdict(list), defaultdict(list)
    failed = []
    for row in rows:
        if row["status"] != "ok":
            failed.append(row["ident"])
            continue
        cells[row["round"], row["task"]].append(row)
        groups[row["task"],row["cap"],row["arm"]].append(row)

    def load(row):
        return logits((folder/row["log"]).read_text(encoding="utf8", errors="replace"))

    comparisons = {}
    for cell in cells.values():
        full = next((r for r in cell if r["arm"] == "full"), None)
        cpu = next((r for r in cell if r["arm"] == "cpu"), None)
        anchor = load(full) if full else None
        for row in cell:
            d = comparisons[row["ident"]] = {}
            if full and row is not full:
                d["vs_full"] = compare(row, full, load(row), anchor)
            if cpu and row is not cpu and rate(cpu) and rate(row) and row["metrics"]["output"] == cpu["metrics"]["output"]:
                pred = cpu["interval"]/row["interval"]
                actual = rate(row)/rate(cpu)
                d.update(predicted_ratio=pred, observed_ratio=actual, ratio_error_pct=100*(pred/actual-1))
            if row["fixed"]:
                continue
            peers = [r for r in cell if (r["cap"] in (0, row["cap"]) and
                     (r["fixed"] or r["arm"] == "instant"))]
            d["regret_pct"] = {g: regret(row, peers, g) for g in ("raw","semantic","strict")}
            equal = [r for r in peers if r["metrics"]["output"] == row["metrics"]["output"] and rate(r)]
            if equal and rate(row):
                d["faster_than_prediction"] = [r["arm"] for r in equal
                    if r["interval"] > row["interval"] and rate(r) > rate(row)]
                d["best_observed"] = max(equal, key=rate)["arm"]
            cold = next((r for r in peers if r["arm"] == "instant"), None)
            if cold and cold != row and row["metrics"]["output"] == cold["metrics"]["output"]:
                d["extra_ms"] = row["end_ms"] - cold["end_ms"]
                d["extra_search_ms"] = row["search_ms"] - cold["search_ms"]

    stats = {}
    for key, group in groups.items():
        counts = {k: sum(r[k] for r in group) for k in
                  ("content","compliant","degenerate","direct_ok","early","attempts","reused")}
        stats["/".join(map(str,key))] = dict(n=len(group), **counts,
            placements=dict(Counter(r["choice"] for r in group)),
            **{k: moe.summary([r[k] for r in group]) for k in
               ("first_ms","end_ms","outer_ms","search_ms")},
            **{k: moe.summary([r["metrics"][k] for r in group if k in r["metrics"]]) for k in
               ("generation_tok_s","prompt_tok_s","peak_ws","peak_commit","peak_local","peak_shared")})
    return dict(groups=stats, comparisons=comparisons, failed=failed)
