import tempfile
import unittest
from pathlib import Path
import readiness as r


class Readiness(unittest.TestCase):
    def test_schedule(self):
        for suite in r.CASES:
            jobs = list(r.jobs(suite))
            self.assertEqual(len(jobs), {"cpu": 24, "idle": 2}.get(suite, 18))
            self.assertEqual(len(set(jobs)), len(jobs))
            for index, (i, arm) in enumerate(jobs):
                args, _ = r.command(suite, arm, Path("private"))
                if arm == "hit":
                    self.assertEqual(jobs[index-1], (i, "seed"))
                if arm == "idle":
                    continue
                self.assertLessEqual(args[args.index("--ram-mib")+1], 7168)
                if "--gpu-mib" in args:
                    self.assertLessEqual(args[args.index("--gpu-mib")+1], 5632)
                    self.assertIn("--require-gpu", args)
                if "--optimize" in args:
                    self.assertIn("--history", args)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"1-seed.json"
            log = root/"trace.log"
            memory = log.with_suffix(".memory")
            profile = root/"private/profiles4/test.dat"
            profile.parent.mkdir(parents=True)
            for p in (log, memory, profile):
                p.write_bytes(b"original")
            self.assertIsNone(r.record(path, "protocol"))
            r.v.seal(path, dict(binding="protocol", id=path.stem, log=log.name,
                     log_sha=r.b.sha(log), memory=r.b.sha(memory), exit=1,
                     profiles=r.profiles(root/"private"), store="private"))
            self.assertEqual(r.record(path, "protocol")["exit"], 1)
            with self.assertRaises(ValueError):
                r.record(path, "wrong")
            for p in (log, memory, profile):
                p.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    r.record(path, "protocol")
                p.write_bytes(b"original")


if __name__ == "__main__":
    unittest.main()
