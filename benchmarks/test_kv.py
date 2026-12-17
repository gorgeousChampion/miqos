"""Offline checks for the 017 runner."""
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import math
import unittest
from unittest.mock import patch

import kv


class CacheSuite(unittest.TestCase):
    def test_protocol(self):
        for name, count in zip(kv.SUITES, (2, 7, 16)):
            jobs = list(kv.jobs(name, 2))
            self.assertEqual(len({j["ident"] for j in jobs}), 2*count)
            for j in jobs:
                self.assertTrue(any(x["pair"] == "f16" and all(
                    x[k] == j[k] for k in ("depth", "round", "flash")) for x in jobs))
        self.assertEqual({j["depth"] for j in kv.jobs("kv-long", 1)}, {10, 50, 90, 100})

    def test_scoring(self):
        self.assertTrue(kv.accuracy("The result is 821.", 0, True))
        self.assertFalse(kv.accuracy("537 plus 284", 0, True))
        self.assertFalse(kv.accuracy("8256 3719 4602", 100, True))
        self.assertTrue(kv.accuracy("3719, 8256 and 4602", 100, True))
        self.assertIsNone(kv.accuracy("Once", 0, False))
        self.assertEqual(kv.divergence([.25,.75], [.25,.75]), 0)
        self.assertAlmostEqual(kv.divergence([0,1], [1,0]), math.log(2))
        with self.assertRaises(ValueError):
            kv.divergence([1], [0,1])

    def test_interrupted_launch(self):
        @contextmanager
        def interrupt(args, cwd, log, env):
            log.write_bytes(b"partial")
            raise KeyboardInterrupt
            yield

        with TemporaryDirectory() as tmp, patch.object(kv.v, "screen", return_value=4096), \
                patch.object(kv.b, "server", interrupt):
            job = next(kv.jobs("kv-stories", 1))
            with self.assertRaises(KeyboardInterrupt):
                kv.launch(Path(tmp), job, kv.settings("kv-stories"), "binding")
            self.assertFalse((Path(tmp)/(job["ident"]+".json")).exists())
            self.assertTrue(kv.v.completed(next(Path(tmp).glob("*.interrupted.json"))))

    def test_resume_and_failure(self):
        args = SimpleNamespace(max_new=1, suites=["kv-stories"], run="unit", rounds=1, summary=False)
        seen = []

        def launch(folder, job, cfg, binding):
            seen.append(job["ident"])
            log = folder/(job["ident"] + ".log")
            log.write_bytes(b"negative")
            row = dict(**job, binding=binding, log=log.name, log_sha=kv.b.sha(log), status="failed", end_ac="AC")
            kv.v.seal(folder/(job["ident"]+".json"), row)
            return row

        with TemporaryDirectory() as tmp, patch.object(kv, "ROOT", Path(tmp)), \
                patch.object(kv.v, "screen"), patch.object(kv, "launch", launch), \
                patch.object(kv, "protocol", return_value={"fixture": 1}) as protocol, redirect_stdout(StringIO()):
            self.assertEqual(kv.run(args), 1)
            self.assertEqual(kv.run(args), 1)
            self.assertEqual(len(seen), 1)
            folder = Path(tmp)/"runs/unit/kv-stories"
            self.assertEqual(json.loads((folder/"summary.json").read_text())["failure_rate"], 1)
            protocol.return_value = {"fixture": 2}
            with self.assertRaises(ValueError):
                kv.run(args)
            args.summary = True
            (folder/(seen[0]+".log")).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                kv.run(args)
