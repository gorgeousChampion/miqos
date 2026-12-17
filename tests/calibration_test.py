"""Offline policy tests, no hardware probing, engine or model needed."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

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
            return dict(status="ok", offload=29, requests=[dict(total_ms=t, input=n)])
        rows = dict(cuda=case(10), micro64=case(1, 1), batch64=case(12), flash=case(6))
        self.assertEqual(c.promote(rows), ["flash", "cuda"])
        rows["flash"]["status"] = "failed"
        self.assertEqual(c.promote(rows), ["cuda", "batch64"])
        rows["cuda"]["status"] = "failed"
        self.assertFalse(c.promote(rows))

    def test_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "log"
            sample = ("offloaded 29/29 layers\nflash_attn = enabled\n"
                      "REQUEST id=0 input=46 output=32 first_ms=100\n"
                      "TRACE batch=128 micro=128\n"
                      "llama.cpp b13361  CUDA allocated_ctx=4096 threads=8 offload=29 "
                      "cache=F16/F16 peak_local=4000000000 peak_shared=100000000\n")
            path.write_text(sample)
            self.assertEqual(resident.evidence(path)["observed_offload"], 29)
            case = c.BASE | dict(flash=True)
            self.assertEqual(c.parse(path, case, 1, 32)["requests"][0]["input"], 46)
            for old, new in (("enabled", "disabled"), ("output=32", "output=13"),
                             ("threads=8", "threads=7"), ("F16/F16", "Q8_0/F16"),
                             ("4000000000", "8000000000"), ("offloaded 29", "offloaded 15")):
                path.write_text(sample.replace(old, new))
                with self.assertRaises(ValueError):
                    c.parse(path, case, 1, 32)


if __name__ == "__main__":
    unittest.main()
