"""Object continuity, evidence integrity, and negative controls on the frozen traces."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.io import ROOT, digest, load
from v13 import graph
from v13 import graph_contacts as contacts
from v13 import graph_observation as obs


def pair(a,b,start,end,kind="between_objects",index=0):
    return dict(id=index,a=a,b=b,start=start,end=end,peak_frame=start,kind=kind)


class GraphRules(unittest.TestCase):
    def test_interval_weights_and_gaps(self):
        imp=np.zeros((7,9,9))
        imp[[1,2,4],0,2]=[.3,.2,.8]
        imp+=imp.transpose(0,2,1).copy()
        edges=contacts.extract(5,None,imp,16)
        self.assertEqual(len(edges),2)
        self.assertEqual(edges[0]["active_samples"],2)
        self.assertAlmostEqual(edges[0]["impulse_Ns"],.5)
        self.assertEqual(edges[1]["start"],.25)
        self.assertTrue(contacts.overlap(edges[0],1,1))
        self.assertFalse(contacts.overlap(edges[0],0,0))
        imp[2,0,2]=0
        with self.assertRaises(ValueError):contacts.extract(5,None,imp,16)

    def test_no_phantom_chains(self):
        edges=[pair("left_0","car",10,11,"robot"),
               pair("car","box",12,18,index=1),pair("box","table",0,20,"table",2)]
        self.assertEqual([x["path"] for x in contacts.chains(edges)],[["left_0","car","box"]])
        # An earlier object impact cannot be attributed to this later finger.
        edges[1]=pair("car","box",7,8,index=1)
        self.assertEqual(contacts.chains(edges),[])
        edges[1]=pair("car","box",20,27,index=1)
        self.assertEqual(contacts.chains(edges),[])

    def test_temporal_dependency_and_no_state_reuse(self):
        g=dict(objects={"toy":{},"box":{},"mug":{},"car":{}},stages=[dict(id="a"),dict(id="b")],
               edges=[pair("box","mug",1,8),pair("car","box",10,16),pair("mug","toy",6,8)])
        x=graph.invalidate(g,["car"])
        self.assertEqual(x["affected_objects"],["box","car"])
        self.assertEqual(x["restart_frame"],0)
        self.assertEqual(x["stages"],["a","b"])
        self.assertTrue(x["full_replay"])
        self.assertEqual(set(graph.invalidate(g,["solver"])["affected_objects"]),set(g["objects"]))
        with self.assertRaises(ValueError):graph.invalidate(g,["unregistered"])

    def test_no_coverage_from_two_boundaries_or_sparse_middle(self):
        self.assertFalse(obs._support([1,30],0,30,set())["adequate"])
        self.assertFalse(obs._support([*range(9),*range(23,31)],0,30,set())["adequate"])
        self.assertFalse(obs._support([*range(31)],0,30,set(range(31)))["adequate"])
        self.assertTrue(obs._support([*range(31)],0,30,set(range(0,31,6)))["adequate"])

    def test_flex_invariant_to_rigid_translation(self):
        p=np.zeros((4,9,7));p[:,:,6]=1.
        p[:,8,0]=.2
        p[:,:,:3]+=np.arange(4)[:,None,None]
        span,angle=graph._flex(p,list(range(9)))
        np.testing.assert_allclose(span,200.)
        np.testing.assert_allclose(angle,0.)
        p[2,5,3]=1.
        p[2,5,6]=0.
        self.assertAlmostEqual(graph._flex(p,list(range(9)))[1][2,4],180.)

    def test_incomplete_task39_contacts(self):
        imp=np.zeros((2,41,41))
        imp[1,3,8]=imp[1,8,3]=1.
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            f=folder/"contacts.csv"
            f.write_text("frame,step,i,j,impulse_Ns\n")
            with self.assertRaises(ValueError):contacts.extract(39,folder,imp,8)
            f.write_text("frame,step,i,j,impulse_Ns\n1,3,3,8,1.0\n")
            self.assertEqual(contacts.extract(39,folder,imp,8)[0]["start"],.5)


TRACES=ROOT/"outputs/quality12"
@unittest.skipUnless(all((TRACES/f"run03-{e}/runs/strict-ep{e}/quality.json").is_file()
                         for e in (99,487,157,159)), "Needs complete v12 traces")
class FrozenEpisodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data={}
        for ep in (99,487,157,159):
            run=TRACES/f"run03-{ep}/runs/strict-ep{ep}"
            env=load(run/"environment.json")
            report=load(run/"quality.json")
            visual=load(run.parents[1]/f"tracks/{ep}.json")
            inputs=[report["task"],ep,env,run,report,visual]
            cls.data[ep]=(inputs,graph.evaluate(*inputs))

    def test_repeated_miss_and_lift_share_one_object(self):
        g=self.data[487][1]
        watch=g["objects"]["yellow_band_watch"]
        self.assertEqual(watch["actions"],["yellow_left_miss","yellow_left"])
        first,last=[r for r in g["events"] if r["object"]=="yellow_band_watch"]
        self.assertEqual(first["expected"],"failed")
        self.assertEqual(last["expected"],"transport")
        self.assertEqual(first["model_sha256"],last["model_sha256"])
        self.assertEqual(last["previous"],first["stage"])
        self.assertEqual(len(watch["history"]),14)
        self.assertIn("flex",watch["history"][0])
        self.assertEqual(first["status"],"fail")
        self.assertEqual(first["phases"][2]["status"],"unknown")
        self.assertEqual(last["phases"][-1]["id"],"settle")
        self.assertTrue(any(v["kind"]=="table" and v["hz"]==30 for v in g["edges"]))
        self.assertTrue(any(v["kind"]=="between_objects" and v["hz"]==240 for v in g["edges"]))
        self.assertFalse(any(set((v["a"],v["b"]))=={"blue_bin","orange_bin"} for v in g["edges"]))

    def test_partial_witnesses_and_temporal_integrity(self):
        g=self.data[99][1]
        self.assertEqual(g["first_failure"]["stage"],"rack_grasp")
        key="phase/rack/rack_grasp/close"
        self.assertIn(key,g["protected"])
        self.assertNotIn("phase/rack/rack_grasp/lift",g["protected"])
        h=deepcopy(g)
        h["protected"].remove(key)
        self.assertEqual(graph.regressions(g,h),[key])
        h["stages"][0]["end"]-=1
        with self.assertRaises(ValueError):graph.regressions(g,h)
        for row,next_row in zip(g["objects"]["white_mug"]["history"],g["objects"]["white_mug"]["history"][1:]):
            self.assertEqual(row["after"],next_row["before"])

    def test_unknown_intervals_are_preserved(self):
        for ep,num in ((159,10),(157,18)):
            inputs,g=self.data[ep]
            self.assertEqual(len(g["events"]),num)
            self.assertTrue(all(e["status"]=="pass" for e in g["events"]))
            self.assertEqual(g["status"],"unknown")
            self.assertTrue(g["coverage_gaps"])
            self.assertIsNone(g["first_failure"])
            t,e,env,run,raw,visual=inputs
            with patch.object(obs,"_source",side_effect=FileNotFoundError):
                revised=obs.refine(t,e,run,visual,raw)
            self.assertEqual(revised["gates"],raw["gates"])
            self.assertNotIn("reobservation",raw)
            self.assertEqual(digest(raw),revised["reobservation"]["original_sha256"])

    def test_reject_missing_object_or_mismatched_trace(self):
        t,e,env,run,raw,visual=self.data[99][0]
        bad=deepcopy(raw)
        bad["gates"]["tracking"]["rows"].pop()
        with self.assertRaises(ValueError):graph.evaluate(t,e,env,run,bad,visual)
        bad=deepcopy(raw)
        bad["gates"]["tracking"]["rows"][0]["metrics"]["origin_start_mm"][0]+=1.
        with self.assertRaises(ValueError):graph.evaluate(t,e,env,run,bad,visual)
        with self.assertRaises(ValueError):graph.evaluate(t,e,env,run,raw,dict(visual,episode=77))


if __name__=="__main__":unittest.main()

