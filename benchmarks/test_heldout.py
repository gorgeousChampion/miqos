"""Offline checks on the 015 protocol and scoring. No model execution."""
from collections import Counter
import unittest

import heldout_report as h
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


if __name__ == "__main__":
    unittest.main()
