"""Offline checks on the 015 protocol and scoring. No model execution."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import heldout_report as h
import heldout_sessions as sessions
from heldout import command, jobs, p


class HeldOut(unittest.TestCase):
    def test_design_and_isolation(self):
        for suite, count in (("cpu", 54), ("gpu", 48), ("series", 230), ("cap", 15)):
            entries = list(jobs(suite))
            self.assertEqual(entries, list(jobs(suite)))
            self.assertEqual(len(set(e[0] for e in entries)), count)
            owners = {}
            for ident, name, arm, horizon, group in entries:
                if arm in ("instant", "old"):
                    self.assertIn("--no-history", command(name, arm, horizon, group, False))
                    continue
                if arm == "history":
                    self.assertEqual(owners[group], name)
                else:
                    self.assertNotIn(group, owners)
                    owners[group] = name
            if suite != "series":
                counts = Counter((e[1], e[2]) for e in entries)
                self.assertEqual(set(counts.values()), {p.ROUNDS})

    def test_complete_manual_arms_only(self):
        def rows(rate, wall, n=3):
            row = dict(generation_tok_s=rate, wall=wall, net=wall, worker=wall, elapsed_ms=0,
                       first_ms=1, prompt_tok_s=20, load_ms=1, peak_ws=1, combined=0, attempts=0,
                       reused=0, peak_commit=2, peak_local=0, peak_shared=0, available=8192)
            return [dict(row, strict=i != 1) for i in range(n)]
        groups = dict(cpu4=rows(100, 25), cpu8=rows(90, 20), cpu23=rows(200, 1, 2),
                      instant=rows(110, 30), history=rows(115, 19, 1))
        refs = p.REF["cpu"]
        table = h.compare(groups, refs)
        self.assertAlmostEqual(table["instant"]["generation_tok_s_vs"][1], -10)
        self.assertEqual(table["instant"]["wall_vs"], ["cpu8", 50])
        self.assertNotIn("wall_vs", table["history"])
        self.assertNotIn("wall_vs", h.compare(groups, refs, True)["instant"])

    def test_seed_paid_once(self):
        table = {"tale": {k: dict(n=3, wall=[value]*3)
                          for k, value in (("seed", 100), ("instant", 20), ("history", 15))}}
        projection = h.amortization(table, {})["projections"]["tale"]
        self.assertEqual(projection["seeded"], [100, 160, 235, 460])
        self.assertEqual(projection["instant"], [20, 100, 200, 500])
        self.assertTrue(projection["saving_separated"])

    def test_resident_separation(self):
        request = dict(input=23, output=80, first_ms=10, total_ms=1010,
                       prompt_ms=10, decode_ms=1000, text_sha="answer", cached=0)
        row = dict(case="controlled", log="test.log", end_ac="AC", exited=True,
                   requests=[request]*3, observed_offload=29, observed_ctx=4096,
                   observed_threads=8, observed_device="CUDA0", kv_device=["CUDA0"],
                   batch=["128"], microbatch=["128"], flash=["disabled"], cache=[["f16", "f16"]])
        with TemporaryDirectory() as folder, patch.object(sessions, "FOLDER", Path(folder)):
            log = Path(folder)/row["log"]
            log.write_text("".join(f"task {i} | cached n_tokens = {n}\n"
                                   for i, n in enumerate([0, 0, 23])))
            for i in range(3):
                log.with_suffix(f".request{i}").write_text(json.dumps(request))
            warm, ledger, ask = sessions.extract(row)
            self.assertEqual(ledger["rate"], 79)
            self.assertFalse(ask["valid"])
            self.assertFalse(any(q["valid"] for q in sessions.extract(dict(row, observed_threads=4))))
            native = list(sessions.extract(dict(row, case="default")))[2]
            self.assertEqual(native["group"], "native")
            self.assertIsNone(native["prefill"])
            self.assertFalse(any(q["valid"] for q in sessions.extract(dict(row, peak_temp_c=80))))
            log.with_suffix(".request1").write_text("{}")
            with self.assertRaises(ValueError):
                list(sessions.extract(row))

    def test_delayed_probe_bytes_require_corroboration(self):
        with TemporaryDirectory() as folder, patch.object(sessions, "FOLDER", Path(folder)):
            def log(name, first, second):
                (Path(folder)/name).write_text(
                    "Verifying engine and resources before loading...\n"
                    f"{first}\nREQUEST id=0 x\n{second}\nREQUEST id=1 x\n"
                    "z\nREQUEST id=2 x\n\nTOKENS 0 x")
            log("a", "xy", "w")
            log("b", "x", "yw")
            rows = [dict(case="cuda8", log=name, requests=[dict(output_sha256=k) for k in "abc"])
                    for name in "ab"]
            with self.assertRaises(ValueError):
                sessions.probe_groups(rows)
            hashes = sessions.rr.probe_outputs(Path(folder)/"a")
            rows.append(dict(case="controlled", requests=[dict(text_sha=h) for h in hashes]))
            with patch.object(sessions.rr, "server_config", return_value="confirmed"):
                self.assertEqual(sessions.probe_groups(rows)["b"], tuple(hashes))
                log("b", "x", "yd")
                with self.assertRaises(ValueError):
                    sessions.probe_groups(rows)


if __name__ == "__main__":
    unittest.main()
