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
import moe_validation as val


class RunnerTest(unittest.TestCase):
    def test_parity(self):
        logits = [1., 3., 2., -1000., 0., 4.]
        same = val.compare(logits, [z + 100 for z in logits])
        self.assertEqual(same["common_top5"], 5)
        self.assertAlmostEqual(same["js_nats"], 0)
        self.assertGreater(val.compare(logits, logits[::-1])["js_nats"], 0)
        for invalid in ([], [1.], [float("nan")] * 6):
            with self.assertRaises(ValueError):
                val.compare(logits, invalid)
        x = ([1], [2, 3], [list(range(8))], logits, [], {})
        y = ([1], [2, 4], [list(range(1, 9))], logits, [], {})
        delta = val.comparison(x, y)
        self.assertEqual(delta["first_difference"], 1)
        self.assertEqual(delta["route_overlap"], 7/8)
        with self.assertRaises(ValueError):
            val.comparison(x, ([0], *y[1:]))

    def test_020_resume(self):
        cfg = dict(layers=16, suite="moe-auto", caps=[5632,3500,2048], requests=1)
        with tempfile.TemporaryDirectory() as tmp, patch.object(val, "ROOT", Path(tmp)), \
                patch.object(val.v, "screen", return_value=2048):
            folder = Path(tmp)/"runs/resume/moe-auto"
            folder.mkdir(parents=True)
            manifest = folder/"protocol.json"
            val.c.bind(manifest, cfg)
            first, second, *_ = val.jobs(cfg, 1)
            self.assertEqual((first["cap"], second["cap"]), (5632, 3500))
            log = folder/(first["ident"] + "-123.log")
            log.write_text("completed")
            row = dict(**first, binding=val.b.sha(manifest), status="ok", end_ac="AC",
                       log=log.name, log_sha=val.b.sha(log), strict=False, correct=False,
                       metrics=dict(generation_tok_s=1, effective_blocks=16, cpu_prefix=0,
                                    threads=8, gpu_cache=1))
            val.v.seal(folder/(first["ident"] + ".json"), row)
            options = argparse.Namespace(run="resume", suite="moe-auto", summary=True)
            with patch.object(val, "launch", side_effect=AssertionError("duplicate launch")):
                self.assertEqual(val.run(options), 0)
                log.write_text("changed")
                with self.assertRaises(ValueError):
                    val.run(options)
            cfg.update(ram=7168, context=512, tokens=24, model="test")
            @contextlib.contextmanager
            def cancel(args, directory, path, env):
                path.write_text("partial")
                raise KeyboardInterrupt
                yield
            with patch.object(val.b, "server", cancel), self.assertRaises(KeyboardInterrupt):
                val.launch(folder, second, cfg, "binding")
            self.assertFalse((folder/(second["ident"] + ".json")).exists())
            self.assertEqual(len(list(folder.glob("*.interrupted.json"))), 1)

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
