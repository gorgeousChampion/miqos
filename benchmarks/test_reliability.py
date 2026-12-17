"""Offline 016 workflow checks. No model or engine required."""
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import reliability as r


class Reliability(unittest.TestCase):
    def test_resume_and_integrity(self):
        args = SimpleNamespace(max_new=1, suites=["cpu"], run="unit", rounds=1, summary=False)
        launched = []

        def launch(folder, ident, arm, settings, binding):
            launched.append(ident)
            log = folder/(ident+".log")
            log.write_bytes(b"fixture")
            row = dict(ident=ident, arm=arm, binding=binding, log=log.name, log_sha=r.b.sha(log),
                       status="ok", end_ac="AC", wall=3)
            r.v.seal(folder/(ident+".json"), row)
            return row

        with TemporaryDirectory() as folder, patch.object(r, "ROOT", Path(folder)), \
                patch.object(r.v, "screen"), patch.object(r, "launch", launch), \
                patch.object(r, "protocol", return_value={"model": "fixture"}) as protocol, \
                redirect_stdout(StringIO()):
            self.assertEqual(r.run(args), 0)
            self.assertEqual(r.run(args), 0)
            self.assertEqual(launched, ["01-quick", "01-deep"])
            protocol.return_value = {"model": "different"}
            with self.assertRaises(ValueError):
                r.run(args)
            args.summary = True
            self.assertEqual(r.run(args), 0)
            log = Path(folder)/"runs/unit/cpu/01-quick.log"
            log.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                r.run(args)
            self.assertEqual(len(launched), 2)

    def test_interrupted_attempt_is_preserved_but_not_complete(self):
        @contextmanager
        def interrupt(args, cwd, log, env):
            log.write_bytes(b"interrupted")
            yield SimpleNamespace(wait=lambda timeout: self.cancel())

        with TemporaryDirectory() as temp, patch.object(r.v, "screen", return_value=4000), \
                patch.object(r.b, "server", interrupt):
            folder = Path(temp)
            with self.assertRaises(KeyboardInterrupt):
                r.launch(folder, "01-seed", "seed", r.CASES["cpu"], "protocol")
            self.assertFalse(r.v.completed(folder/"01-seed.json"))
            self.assertTrue(r.v.completed(next(folder.glob("*.interrupted.json"))))

    @staticmethod
    def cancel():
        raise KeyboardInterrupt

    def test_missing_or_changed_seed(self):
        with TemporaryDirectory() as temp, patch.object(r.v, "screen", return_value=4000):
            folder = Path(temp)
            seed = folder/"01-seed.json"
            r.b.save(seed, dict(store="private", records={"one.dat": "missing"}))
            with self.assertRaisesRegex(ValueError, "Seed store changed"):
                r.launch(folder, "01-lookup", "lookup", r.CASES["gpu"], "protocol")


if __name__ == "__main__":
    unittest.main()
