"""Negative controls for the stage, source, selection and feedback boundaries."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

from v12 import quality as q, video, tracking as t, driver
from v11 import priors, registration
from v11.worker import adapter


def base():
    return dict(status="pass",accepted=True,strict_verified=True,score=.9,failed=[])


def group(state="pass"):
    return {k:dict(status=state,rows=[dict(stage="act",object="rack",start=0,end=12,
                                          metrics={},reason="measured",source="frame zero",status=state)])
            for k in q.ORDER}


class TestSceneReview(unittest.TestCase):
    def test_no_crf_override(self):
        gates=group()
        self.assertTrue(q.apply(base(),q.summarize(gates))["accepted"])
        for key in q.ORDER:
            for status in ("unknown","fail"):
                g=deepcopy(gates)
                g[key]["status"]=g[key]["rows"][0]["status"]=status
                result=q.apply(base(),q.summarize(g))
                self.assertEqual(result["score"],.9)
                self.assertFalse(result["accepted"])
                self.assertEqual(result["status"],"provisional")
                self.assertIn("scene."+key+"."+status,result["failed"])

    def test_step_excursion_is_not_endpoint(self):
        p=np.zeros((17,7))
        p[:,6]=1
        p[11,0]=.031
        p[11,3]=1
        p[11,6]=0
        m=t.motion(p,0,16,8)
        self.assertEqual(m["max_excursion_mm"],31.)
        self.assertEqual(m["path_mm"],62.)
        self.assertEqual(m["max_rotation_deg"],180.)
        self.assertEqual(m["peak_frame"],11/8)
        self.assertFalse(m["delta_mm"].any())

    def test_complete_inclusive_intervals(self):
        windows=[dict(id="a",start=4,end=9,object="A"),
                 dict(id="b",start=7,end=12,object="B"),
                 dict(id="c",start=15,end=17,object="A")]
        cut=t.timeline(windows,19)
        self.assertEqual(set().union(*(set(range(w["start"],w["end"]+1)) for w in cut)),set(range(19)))
        self.assertEqual(t.role(windows[0],"B",windows),"concurrent")
        self.assertEqual(t.role(windows[2],"B",windows),"previous")
        self.assertEqual(t.role(windows[0],"blue_bin",windows),"container")
        with self.assertRaises(ValueError):t.timeline(windows+windows[:1],19)
        with self.assertRaises(ValueError):t.timeline(windows,17)

    def test_incomplete_matrix_and_inventory(self):
        windows=[dict(id="act",start=0,end=12,object="rack")]
        g=group()
        def fill(k,ids):
            g[k]["rows"]=[dict(g[k]["rows"][0],object=obj) for obj in ids]
        for k in ("initial","settled","tracking"):fill(k,t.names(5))
        for k in ("inventory","collision"):
            fill(k,t.names(5)+["left_finger_0","right_finger_0","right_finger_1","left_finger_1","table"])
        q.validate(5,dict(windows=windows),g,13)
        for k in q.ORDER:
            z=deepcopy(g)
            z[k]["rows"].pop()
            with self.assertRaises(ValueError):q.validate(5,dict(windows=windows),z,13)
        z=deepcopy(g)
        z["tracking"]["rows"][-1]["end"]=11
        with self.assertRaises(ValueError):q.validate(5,dict(windows=windows),z,13)

    def test_contact_membership(self):
        self.assertEqual(t.groups(17)["left"],[0,3])
        self.assertEqual(t.groups(17)["left_card"],[10])
        self.assertEqual(t.groups(39)["red_band_watch"],[6]+list(range(23,31)))
        self.assertEqual(t.groups(5)["right_1"],[6])

    def test_protect_a_passing_row(self):
        a=group("pass")
        a["initial"]["status"]=a["initial"]["rows"][0]["status"]="fail"
        early=q.apply(base(),q.summarize(a))
        b=group("pass")
        b["tracking"]["status"]=b["tracking"]["rows"][0]["status"]="unknown"
        later=q.apply(dict(base(),score=.9999),q.summarize(b))
        i,lost=driver.guarded_choice([[early],[later]])
        self.assertEqual(i,0)
        self.assertEqual(lost[0]["lost"],[["tracking/act/rack"]])
        self.assertEqual(driver.guarded_choice([[early],[later],[q.apply(base(),q.summarize(group()))]])[0],2)

    def test_frozen_both_deterministic_and_agent(self):
        c=adapter(17).case(159)
        p=registration.extend(priors.catalogue(c,{}),c["windows"])
        m=priors.default(p)
        proposed=dict(m,stiffness=m["stiffness"]+1,table_mm=1)
        driver.restrict_seed(p,proposed)
        self.assertEqual(proposed,dict(m,table_mm=1))
        question=dict(best=dict(model=m,trials=["a"]),priors=p)
        next_question=driver.constrain(question,{"a":dict(passed_prerequisites=0)})
        self.assertFalse(p["parameters"]["stiffness"]["locked"])
        with self.assertRaises(ValueError):
            priors.validate(next_question["priors"],dict(m,stiffness=m["stiffness"]+1))
        priors.validate(next_question["priors"],dict(m,table_mm=2))

    def test_feature_match_and_ambiguity(self):
        x=np.random.default_rng(14).integers(0,256,(33,33,3),dtype=np.uint8)
        self.assertEqual(video.match(x[10:19,15:24],x)[:2],[3,-2])
        y=np.zeros_like(x)
        self.assertIsNone(video.match(y[:9,:9],y))
        y[10:19,3:12]=y[10:19,18:27]=x[:9,:9]
        self.assertIsNone(video.match(x[:9,:9],y))

    def test_coverage_and_absolute_position(self):
        p=np.zeros((61,3))
        cam=SimpleNamespace(project=lambda x:x[:,:2])
        def result(frames,shift=0,anchor=0):
            track=dict(reference=anchor,reference_uv_px=[[0,0]],samples=[[i,shift,0,1,1] for i in frames])
            return video.residual(cam,track,p,np.arange(61),0,60)["status"]
        self.assertEqual(result([52,58,59]),"unknown")
        self.assertEqual(result([52,58,59],shift=9),"fail")
        self.assertEqual(result([0,60]),"unknown")
        self.assertEqual(result(range(0,61,6)),"pass")
        p[:,0]=27
        self.assertEqual(result(range(6,61,6),anchor=6),"fail")


if __name__=="__main__":unittest.main()
