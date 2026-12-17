"""Offline tests for the frozen validation harness. No engine or GPU activity."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import hashlib
from unittest.mock import patch

import regret
import resident_report as rr
import validate as v


class Validation(unittest.TestCase):
    def test_regret_sign_and_denominator(self):
        self.assertAlmostEqual(regret.regret(12, 10, True), -20)
        self.assertAlmostEqual(regret.regret(12, 10, False), 20)
        self.assertAlmostEqual(regret.regret(8, 10, False), -20)
        with self.assertRaises(ValueError):
            regret.regret(1, 0, True)

    def test_recovery_requires_clear_saving(self):
        old = [10, 11, 12]
        self.assertEqual(regret.break_even(13, [5, 6, 7], old), 3)
        for new in ([9, 8, 9.5], [7, 8, 12], [1, 2], [15, 16, 17]):
            self.assertIsNone(regret.break_even(10, new, old))

    def test_coverage_and_lifetimes(self):
        for kind, count in (("cpu", 42), ("gpu", 18)):
            order = list(v.schedule(kind))
            self.assertEqual(len(set(order)), count)
            self.assertEqual(order, list(v.schedule(kind)))
            self.assertEqual(len(order), count)
            for n, (i, shape, arm) in enumerate(order):
                args = v.args_for(kind, shape, arm, Path("private"))
                if arm in v.plan.MANUAL[kind]:
                    for arg in ("--backend", "--engine-dir", "--reserve-cores"):
                        self.assertIn(arg, args)
                    for arg in ("--history", "--objective", "--optimize"):
                        self.assertNotIn(arg, args)
                else:
                    self.assertNotIn("--backend", args)
                    self.assertEqual("--no-history" in args, arm == "instant")
                    self.assertEqual("--history" in args, arm != "instant")
                    if arm == "history":
                        self.assertEqual(order[n-1], (i, shape, "deep"))
                        self.assertEqual(args[args.index("--optimize")+1], "instant")

    def test_reject_changed_evidence(self):
        with TemporaryDirectory() as temp:
            log = Path(temp) / "x.log"
            log.write_bytes(b"first")
            path = log.with_suffix(".json")
            v.seal(path, dict(log=log.name, log_sha=v.b.sha(log)))
            self.assertTrue(v.completed(path))
            log.write_bytes(b"other")
            with self.assertRaises(ValueError):
                v.completed(path)

    def test_prefill_progress_is_not_prefix_reuse(self):
        with TemporaryDirectory() as temp:
            log = Path(temp) / "server.log"
            log.write_text("task 0 | cached n_tokens = 0\ntask 10 | cached n_tokens = 23\n"
                           "task 10 | cached n_tokens = 535\ntask 20 | cached n_tokens = 23\n")
            self.assertEqual(rr.prefix_counts(log), [0, 23, 23])

    def test_worker_tail_after_final_timing(self):
        with TemporaryDirectory() as temp:
            log = Path(temp) / "probe.log"
            log.write_bytes(b"Verifying engine and resources before loading...\r\n"
                            b"one\nREQUEST id=0 x\nlong\nREQUEST id=1 x\n"
                            b"sum\nREQUEST id=2 x\n of\nTOKENS 0 1 2 3\n")
            self.assertEqual(rr.probe_outputs(log)[2], hashlib.sha256(b"sum of").hexdigest())

    @patch.object(rr, "prefix_counts", return_value=[0, 0, 0])
    def test_resident_cache_and_lengths(self, prefixes):
        q = dict(first_ms=2, total_ms=10, input=4, output=96, decode_ms=8, prompt_ms=1,
                 text_sha="dummy", cached=0)
        row = dict(case="default", round=1, end_ac="AC", log="unused", cached=["0"]*3,
                   requests=[q, dict(q, cached=5), dict(q, output=95)])
        requests = list(rr.extract(row))
        self.assertEqual([r["valid"] for r in requests], [True, False, False])
        self.assertEqual(requests[0]["rate"], 95000/8)
        self.assertEqual(requests[0]["config"], "native")
        prefixes.return_value = [None] * 3
        self.assertFalse(any(r["valid"] for r in rr.extract(row)))


if __name__ == "__main__":
    unittest.main()
