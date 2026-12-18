"""Offline tests of 019 trial identity, cancellation and comparison. No engine."""
import argparse
import contextlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import moe


class RunnerTest(unittest.TestCase):
    def test_matrix(self):
        jobs = list(moe.jobs("moe", 16, 2))
        self.assertEqual(len(jobs), 10)
        self.assertEqual([j["arm"] for j in jobs[:5]], [j["arm"] for j in reversed(jobs[5:])])
        cfg = dict(model="a b.gguf", prompt="fixed", machine=dict(cores=24), threads=8,
                   ram=7168, gpu=5632, restricted=3200, context=512, tokens=24)
        for j in jobs[:5]:
            args, cap = moe.arguments(cfg, j)
            self.assertIn("--moe-static", args)
            self.assertEqual(args[args.index("--prompt")+1], "fixed")
            self.assertEqual(cap, 3200 if j["arm"] == "restricted" else 5632)
            self.assertEqual("--gpu-blocks" in args, j["arm"] != "restricted")

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(moe, "ROOT", Path(tmp)):
            folder = Path(tmp)/"runs/test/moe-cpu"
            folder.mkdir(parents=True)
            protocol = folder/"protocol.json"
            moe.c.bind(protocol, dict(layers=2))
            job = next(moe.jobs("moe-cpu", 2, 1))
            log = folder/"01-cpu-123.log"
            log.write_text("record")
            row = dict(**job, binding=moe.b.sha(protocol), status="failed", log=log.name,
                       log_sha=moe.b.sha(log))
            moe.v.seal(folder/"01-cpu.json", row)
            options = argparse.Namespace(run="test", suite="moe-cpu", summary=True)
            with patch.object(moe, "launch", side_effect=AssertionError("duplicate launch")):
                self.assertEqual(moe.run(options), 1)
                log.write_text("changed")
                with self.assertRaises(ValueError):
                    moe.run(options)

    def test_cancel(self):
        @contextlib.contextmanager
        def interrupted(args, directory, log, env):
            log.write_text("partial")
            raise KeyboardInterrupt
            yield

        with tempfile.TemporaryDirectory() as tmp, patch.object(moe.b, "server", interrupted), \
                patch.object(moe.v, "screen", return_value=2048), \
                patch.object(moe, "arguments", return_value=([], 0)):
            folder = Path(tmp)
            job = next(moe.jobs("moe-cpu", 2, 1))
            with self.assertRaises(KeyboardInterrupt):
                moe.launch(folder, job, {}, "test")
            self.assertFalse((folder/"01-cpu.json").exists())
            record, = folder.glob("*.interrupted.json")
            self.assertEqual(json.loads(record.read_bytes())["status"], "interrupted")


if __name__ == "__main__":
    unittest.main()
