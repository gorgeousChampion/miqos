"""Offline policy tests, no hardware probing, engine or model needed."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import calibrate as c
import resident


class CalibrationTest(unittest.TestCase):
    def test_resume_and_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "protocol.json"
            base = dict(machine="mobile", gpu="driver-A", power="AC", model="qwen",
                        backend="b13361", prompt="math", cache="fp16", threads=8)
            c.bind(path, base)
            stamp = path.stat().st_mtime_ns
            c.bind(path, dict(reversed(list(base.items()))))
            self.assertEqual(path.stat().st_mtime_ns, stamp)
            for k in base:
                other = base | {k: "changed"}
                with self.assertRaises(ValueError):
                    c.bind(path, other)
                self.assertNotEqual(c.digest(base), c.digest(other))
            self.assertEqual(json.loads(path.read_bytes()), base)

    def test_bounded_design(self):
        self.assertNotIn("performance", c.design({}))
        plan = c.design(dict(performance=[1, 4, 16, 64], efficiency=[128, 256, 512, 1024]))
        self.assertLessEqual(len(plan), 11)
        self.assertEqual(plan["performance"]["mask"], 85)
        self.assertEqual(plan["efficiency"]["mask"], 1920)
        self.assertTrue(all(0 < x["micro"] <= x["batch"] <= 128 for x in plan.values()))

    def test_adaptive_exclusions(self):
        def case(t, n=46):
            return dict(status="ok", offload=29, point=dict(limit_mW=80000, thermal="<70C"),
                        requests=[dict(total_ms=t, input=n, output_sha256="same")])
        rows = dict(cuda=case(10), micro64=case(1, 1), batch64=case(12), flash=case(6))
        self.assertEqual(c.promote(rows), ["flash", "cuda"])
        rows["flash"]["point"]["limit_mW"] = 55000
        self.assertEqual(c.promote(rows), ["cuda", "batch64"])
        rows["flash"] = case(6)
        rows["flash"]["requests"][0]["output_sha256"] = "changed"
        self.assertEqual(c.promote(rows), ["cuda", "batch64"])
        rows["flash"]["status"] = "failed"
        self.assertEqual(c.promote(rows), ["cuda", "batch64"])
        rows["cuda"]["status"] = "failed"
        self.assertFalse(c.promote(rows))

    def test_pressure_and_failure_stop(self):
        # No live worker, power queries or actual benchmark lock.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "build").mkdir()
            model = root / "fixture"
            model.write_bytes(b"test")
            args = ["calibrate", "--model", str(model), "--mode", "cap", "--out", str(root)]
            platform = dict(cores=24, power="AC", masks={})
            with (patch.object(c, "ROOT", root), patch.object(c, "PROBE", model),
                  patch.object(c.b, "MODEL_SHA", c.b.sha(model)), patch.object(sys, "argv", args),
                  patch.object(c.b, "require_idle"), patch.object(c.b, "power_source", return_value="AC"),
                  patch.object(c, "machine", return_value=platform), patch.object(c.b, "Monitor") as monitor,
                  patch.object(c, "headroom", return_value=4700) as ram, patch.object(c, "run_trial") as run):
                monitor.return_value.processes.return_value = {}
                c.main()
                self.assertEqual(len(json.loads((root / "summary.json").read_bytes())["deferred"]), 2)
                run.assert_not_called()
                ram.return_value = 6000

                def failure(*arguments):
                    arguments[5].write_text("Guard tripped")
                    raise RuntimeError("Pressure")

                run.side_effect = failure
                for _ in range(2):
                    with self.assertRaises(SystemExit):
                        c.main()
                run.assert_called_once()
                self.assertEqual(len(list((root / "trials").glob("*.json"))), 1)

    def test_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "log"
            sample = ("offloaded 29/29 layers\nflash_attn = enabled\n"
                      "CUDA0 KV buffer size = 224 MiB\nK (f16): 112 MiB, V (f16): 112 MiB\n"
                      "REQUEST id=0 input=46 output=3 first_ms=100 prompt_ms=32 decode_ms=10 total_ms=110 cpu_ms=26\n"
                      "TOKENS 0 19 23 72\n"
                      "TRACE batch=128 micro=128 flash=1 mask=85 affinity=85\n"
                      "llama.cpp b13361  CUDA allocated_ctx=4096 threads=8 offload=29 "
                      "cache=F16/F16 gpu_cache=1 input=46 output=3 peak_local=4000000000 peak_shared=100000000\n")
            path.write_text(sample)
            self.assertEqual(resident.evidence(path)["observed_offload"], 29)
            case = c.BASE | dict(flash=True, mask=85)
            observed = c.parse(path, case, [46], 3)
            self.assertEqual(observed["requests"][0]["generation_tok_s"], 200)
            for old, new in (("enabled", "disabled"), ("output=3", "output=13"),
                             ("input=46", "input=47"), ("19 23 72", "19 23"), ("micro=128", "micro=64"),
                             ("affinity=85", "affinity=86"), ("CUDA0 KV", "CPU KV"), ("K (f16)", "K (q8_0)"),
                             ("threads=8", "threads=7"), ("F16/F16", "Q8_0/F16"),
                             ("4000000000", "8000000000"), ("offloaded 29", "offloaded 15")):
                path.write_text(sample.replace(old, new))
                with self.subTest(old=old), self.assertRaises(ValueError):
                    c.parse(path, case, [46], 3)

            path = Path(tmp) / "0-cuda-123.log"
            path.write_text(sample)
            trial = Path(tmp) / "0-cuda.json"
            protocol = dict(inputs=[46], tokens=3, cases=dict(cuda=case), ctx=4096)
            row = dict(observed, protocol=c.digest(protocol), config=case, status="ok", name="cuda",
                       trial=0, log=path.name, log_sha256=c.b.sha(path), peak_ws=1, peak_commit=2)
            row.update(point=c.point(row), key=c.digest([protocol, case, c.point(row)]))
            c.b.save(trial, row | dict(checksum=c.digest(row)))
            self.assertEqual(c.restore(trial, protocol, "cuda", 0), row)
            with self.assertRaises(ValueError):
                c.restore(trial, protocol | dict(driver="new"), "cuda", 0)
            path.write_text(sample + "edited")
            with self.assertRaises(ValueError):
                c.restore(trial, protocol, "cuda", 0)
            path.write_text(sample)
            altered = row | dict(threads=66)
            c.b.save(trial, altered | dict(checksum=c.digest(altered)))
            with self.assertRaises(ValueError):
                c.restore(trial, protocol, "cuda", 0)
            other = row | dict(limit_mW=50000)
            other.update(point=c.point(other), key=c.digest([protocol, case, c.point(other)]))
            self.assertEqual(len(c.summarize([row, other])["groups"]), 2)


if __name__ == "__main__":
    unittest.main()
