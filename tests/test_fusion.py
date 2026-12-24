"""Synthetic workflow tests. No solver, subprocess, network or external assets required."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.io import load,ROOT,write
from fusion.protocol import topology,normalize,experiment,nominal,identity,TURNS
from fusion.engine import Engine
from tools.fusion_driver import main


SPLIT=load(ROOT/"examples/study17/allocation.json")["panels"]["17"]


def plan(shots):
    return dict(shots=shots,split=deepcopy(SPLIT),control="direct",controls=["measured","replay"],turns=list(TURNS))


class Fake:
    def __init__(self):
        self.calls=[]
        self.jobs=[]
        self.sealed=False

    def measure(self,label,jobs):
        assert not self.sealed
        self.jobs+=jobs
        records=[]
        for j in jobs:
            ep=j["episode"]
            val=j["model"]["stiffness"]
            r=dict(episode=ep,id=j["id"],coverage=1.,error=None,invalid=[],score=val/30,accepted=False)
            records.append(dict(row=r,feedback=dict(episode=ep,score=r["score"],presses=[dict(attempt=1)])))
        return records

    def ask(self,kind,turn,packets):
        assert not self.sealed
        self.calls.append(deepcopy(packets))
        answers={}
        for name,p in packets.items():
            base=(2000 if kind=="master" else 1100)+100*int(name[-1])+10*turn
            models=[dict(nominal(),stiffness=base+n) for n in range(p["count"])]
            answers[name]=dict(models=models,rationale="Hypothesis",evidence=dict(base="Friction",cap="Mass",drive="Stroke"))
        return answers

    def close_agents(self):
        pass

    def lesson(self,name,lesson):
        pass

    def freeze(self,result):
        assert not self.sealed
        self.sealed=True

    def test(self,jobs):
        assert self.sealed
        return jobs


class HierarchicalTest(unittest.TestCase):
    def test_one_is_the_owner(self):
        engine=Fake()
        f,jobs=experiment(engine,plan([1]))
        self.assertEqual(f["graph"]["masters"],{})
        self.assertEqual([list(x) for x in engine.calls],[["expert-1"],["expert-1"]])
        self.assertEqual(f["folds"]["1"]["owner"],"expert-1")
        self.assertEqual(f["folds"]["1"]["model"]["stiffness"],1220)
        self.assertEqual({j["episode"] for j in engine.jobs},{161})
        self.assertEqual([j["episode"] for j in jobs if j["control"]=="direct"],SPLIT["order"][1:])
        self.assertEqual(len(engine.jobs),4)

    def test_two_never_sees_three(self):
        engine=Fake()
        f,jobs=experiment(engine,plan([2]))
        self.assertEqual(set(f["graph"]["masters"]),{"master-2"})
        self.assertEqual(len(f["graph"]["experts"]),2)
        self.assertEqual({j["episode"] for j in engine.jobs},{161,159})
        self.assertEqual(jobs[0]["episode"],173)
        self.assertEqual(len([j for j in jobs if j["control"]=="direct"]),8)

    def test_three_is_three_plus_one(self):
        engine=Fake()
        f,jobs=experiment(engine,plan([3]))
        self.assertEqual(list(f["graph"]["masters"]),["master-3"])
        self.assertEqual(list(f["folds"]),["3"])
        self.assertEqual(len([j for j in jobs if j["control"]=="direct"]),7)

    def test_all_budgets_scope_and_feedback(self):
        engine=Fake()
        f,jobs=experiment(engine,plan([1,2,3]))
        self.assertEqual(len(jobs),38)
        self.assertEqual([len(g) for g in engine.calls],[3,3,2,2])
        self.assertEqual(len({(j["episode"],identity(j["model"])) for j in engine.jobs}),len(engine.jobs))
        for group in engine.calls:
            for name,packet in group.items():
                i=int(name[-1])
                expected=SPLIT["order"][:i] if name.startswith("master") else [SPLIT["order"][i-1]]
                self.assertEqual(packet["episodes"],expected)
                self.assertEqual(len(packet["previous"]),packet["round"]-1)
                for trial in packet["trials"]:
                    self.assertEqual([x["episode"] for x in trial["episodes"]],expected)
                if packet["role"]=="master":
                    memories=packet["independent_experiences"]
                    self.assertEqual([x["episodes"][0] for x in memories],expected)
                    for m in memories:
                        self.assertEqual(len(m["trials"]),4)
                        self.assertTrue(all(t["episodes"][0]["presses"] for t in m["trials"]))
                        self.assertIn(m["winner"],[t["model"] for t in packet["trials"]])
                else:
                    self.assertNotIn("independent_experiences",packet)
        for k,d in f["folds"].items():
            group=[j for j in jobs if j["id"].startswith("test-k"+k+"-")]
            self.assertEqual([j["episode"] for j in group],SPLIT["splits"][k]["test"])
            self.assertTrue(all(j["model"]==d["model"] for j in group))
            self.assertTrue(all(len(r)==int(k) for r in d["calibration_ids"]))

    def test_no_reuse_of_master_results(self):
        one,_=experiment(Fake(),plan([1]))
        two,_=experiment(Fake(),plan([2]))
        three,_=experiment(Fake(),plan([3]))
        all_folds,_=experiment(Fake(),plan([1,2,3]))
        for k,separate in enumerate([one,two,three],1):
            self.assertEqual(separate["folds"][str(k)]["model"],all_folds["folds"][str(k)]["model"])

    def test_validation(self):
        for bad in ([],[0],[2,1],[1,1],[4]):
            with self.assertRaises(ValueError):
                topology(bad,SPLIT["order"])
        for bad in [dict(nominal(),stiffness=1050),dict(nominal(),base_mu=100),
                    dict(nominal(),threshold_mm=1),{"base_mass":.1},dict(nominal(),damping=True)]:
            with self.assertRaises(ValueError):
                normalize(dict(models=[bad],rationale="a",evidence=dict(base="b",cap="c",drive="d")),1,[nominal()])

    def test_double_thread_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            engine=Engine(Path(d),plan([1]))
            def call(who,p):
                return {},dict(thread_digest=str(p["round"]),turn_digest=str(p["round"]))
            with patch.object(engine,"conversation",side_effect=call):
                engine.ask("expert",1,{"expert-1":dict(episodes=[161],round=1)})
                with self.assertRaisesRegex(ValueError,"thread"):
                    engine.ask("expert",2,{"expert-1":dict(episodes=[161],round=2)})

    def test_no_test_before_freeze(self):
        with tempfile.TemporaryDirectory() as d:
            engine=Engine(Path(d),plan([1]))
            with self.assertRaisesRegex(ValueError,"freeze"):
                engine.test([])

    def test_cli_single_plan(self):
        import contextlib,io,json
        with patch("subprocess.Popen",side_effect=AssertionError("Unexpected subprocess")),contextlib.redirect_stdout(io.StringIO()) as out:
            main(["plan","--out",str(ROOT/"examples/study17"),"--shots","1"])
            self.assertEqual(json.loads(out.getvalue())["graph"]["masters"],{})


if __name__=="__main__":
    unittest.main()
