"""021 protocol, quality gates and offline evidence tests."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
import moe_heldout as h
from moe_heldout_report import score, compare, regret


class Holdout(unittest.TestCase):
    def test_order(self):
        jobs = list(h.jobs(2))
        self.assertEqual(len({j["ident"] for j in jobs}), 240)
        self.assertEqual([j["arm"] for j in jobs[11:14]], ["quick","deep","lookup"])
        self.assertEqual([j["cap"] for j in jobs[14:17]], [5632,2048,3500])
        self.assertEqual(h.placement(jobs[2]), (4,12))
        cfg = dict(model="x",ram=7168,requests=10,machine=dict(cores=24))
        args = [h.arguments(cfg,j,Path("isolated")) for j in jobs[11:14]]
        histories = [x[x.index("--history")+1] for x in args]
        self.assertEqual(histories[1],histories[2])
        self.assertNotEqual(histories[0],histories[1])
        self.assertNotIn("--force-calibration",str(args))
        self.assertTrue(all(x[x.index("--requests")+1] == 10 for x in args))

    def test_scores(self):
        for name, _, _, target in h.TASKS[:4]:
            self.assertTrue(score(name,target,target)["compliant"])
            result = score(name,target,target+"\nI repeat")
            self.assertTrue(result["content"])
            self.assertFalse(result["compliant"])
        self.assertFalse(score("math","15","-15")["content"])
        self.assertTrue(score("fact","seven","7")["content"])
        self.assertEqual(score("positions","chalk, thread, wax","Chalk, wax, thread")["slots"],
                         [True, False, False])
        self.assertTrue(score("chat","","See you Friday at noon!")["content"])
        self.assertFalse(score("chat","","Friday at noon. Okay?")["compliant"])
        self.assertTrue(score("long","","Lighthouse lamp. Radio! Storm?")["compliant"])
        self.assertTrue(score("long","","one two three four "*3)["degenerate"])
        self.assertTrue(score("long","","")["degenerate"])

    def test_gates(self):
        row = dict(direct_ok=True,content=True,compliant=False,degenerate=False,
                   input_ids=[1,2],ids=[3,4],metrics=dict(output=2,generation_tok_s=60))
        alt = dict(row,ids=[3,5],metrics=dict(output=2,generation_tok_s=80))
        self.assertEqual(regret(row,[alt],"semantic"),25)
        self.assertEqual(regret(row,[alt],"strict"),"quality failure")
        self.assertIsNone(regret(row,[dict(alt,direct_ok=False)],"semantic"))
        self.assertIsNone(regret(row,[dict(alt,metrics=dict(output=1))],"raw"))
        logits = [4.,1.,5.,2.,1.]
        self.assertEqual(compare(row,alt,logits,logits)["first_difference"],1)
        with self.assertRaises(ValueError):
            compare(row,dict(alt,input_ids=[0]),logits,logits)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            job = next(h.jobs(1))
            log = folder/(job["ident"]+"-1.log")
            log.write_text("data")
            row = dict(**job,log=log.name,log_sha=h.b.sha(log),binding="abc")
            h.v.seal(folder/(job["ident"]+".json"),row)
            self.assertEqual(h.saved(folder,job,"abc")["arm"],"full")
            with self.assertRaises(ValueError):
                h.saved(folder,job,"different")
            log.write_text("corrupt")
            with self.assertRaises(ValueError):
                h.saved(folder,job,"abc")


if __name__ == "__main__":
    unittest.main()
