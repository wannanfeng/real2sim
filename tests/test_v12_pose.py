"""Frame zero is an observation, not the proposed solver layout."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

from experiments.io import ROOT, load
from v12 import pose
from v12.pose_sources import Camera, support, sources


def fixture():
    cam = Camera(np.array([[300.,0.,320.],[0.,300.,180.],[0.,0.,1.]]),
                 [-.05,.05,.0006,-.0001,-.02], np.diag([1.,-1.,-1.]),[-500.,300.,900.])
    cams = {name:cam for name in ["overhead","wrist_left","wrist_right"]}
    env = dict(layout=[[450.,300.,0.,0.],[600.,300.,0.,0.],[750.,300.,0.,0.]],table_mm=0.)
    marks = []
    for name,(x,y,z,_) in zip(pose.NAMES[5],env["layout"],strict=True):
        uv, feature = cam.project([[x,y,30.],[x+60.,y,30.]])
        marks.append(dict(name=name,uv=uv,local_z=30.,source="independent fixture",
                          features=[[60.,0.,30.]],feature_uv=[feature],wrist=("wrist_left",uv)))
    planes = {side:dict(n=500,fraction=.95,mad_mm=.5,median_mm=0.) for side in ("left","right")}
    return env,(cams,marks,{},planes,[])


class ResetEvidence(unittest.TestCase):
    def test_projection_and_depth(self):
        camera = fixture()[1][0]["overhead"]
        xyz = np.array([[150.,300.,0.],[610.,120.,10.],[933.,553.,100.]])
        np.testing.assert_allclose(camera.plane(camera.project(xyz),xyz[:,2]),xyz,atol=1e-7)
        with self.assertRaises(ValueError):
            camera.project([500.,500.,901.])
        self.assertEqual(support(camera,np.zeros((360,640)))["n"],0)
        self.assertAlmostEqual(support(camera,np.full((360,640),897.))["median_mm"],3.)

    def test_signed_position_orientation_and_changed_wrist(self):
        env, evidence = fixture()
        with patch.object(pose,"sources",return_value=evidence):
            a = pose.evaluate(5,99,env)
            self.assertEqual(a["status"],"pass")
            env["layout"][1][0] += 21.
            env["layout"][2][3] = -25.
            b = pose.evaluate(5,99,env)
            self.assertEqual(b["source_digest"],a["source_digest"])
            self.assertEqual([row["status"] for row in b["rows"]],["pass","fail","fail"])
            self.assertAlmostEqual(b["rows"][1]["metrics"]["residual_xy_mm"][0],21.)
            self.assertAlmostEqual(b["rows"][2]["metrics"]["yaw_error_deg"],25.)
            evidence[1][0]["wrist"] = ("wrist_left",[0.,0.])
            c = pose.evaluate(5,99,env)
            self.assertEqual(c["rows"][0]["status"],"fail")
            self.assertNotEqual(c["source_digest"],a["source_digest"])

    def test_conflicting_depth_and_missing_landmark_cannot_pass(self):
        env, evidence = fixture()
        with patch.object(pose,"sources",return_value=evidence):
            evidence[3]["right"]["median_mm"] = 14.
            a = pose.evaluate(5,99,env)
            self.assertEqual(a["status"],"unknown")
            self.assertEqual(a["calibration"]["disagreement_mm"],14.)
            evidence[3]["right"]["median_mm"] = 0.
            evidence[4].append("unavailable")
            self.assertEqual(pose.evaluate(5,99,env)["status"],"unknown")
            evidence[1].pop()
            b = pose.evaluate(5,99,env)
            self.assertEqual(b["status"],"unknown")
            self.assertEqual(len(b["rows"]),3)

    def test_actual_settled_frame_is_rechecked(self):
        env,evidence = fixture()
        with TemporaryDirectory() as folder, patch.object(pose,"sources",return_value=evidence):
            path = Path(folder)
            self.assertEqual(pose.evaluate(5,99,env,path)["status"],"unknown")
            frames = np.zeros((2,7,7))
            frames[0,:,6] = 1.
            frames[0,:3,:3] = np.asarray(env["layout"])[:,:3]*.001
            frames[1] = np.nan  # A later frame cannot influence this gate.
            frames[0,2,0] += .026
            np.savez(path/"states.npz",pose=frames)
            report = pose.evaluate(5,99,env,path)
            self.assertEqual(report["phase"],"settled")
            self.assertEqual(report["rows"][2]["status"],"fail")
            self.assertAlmostEqual(report["rows"][2]["metrics"]["settle_xy_mm"],26.)

    def test_unknown_adapter_and_invalid_episode(self):
        self.assertEqual(pose.evaluate(3,0,{})["status"],"unknown")
        self.assertEqual(pose.evaluate(39,999,{})["status"],"unknown")


@unittest.skipUnless((ROOT/"outputs/rebuild11/release/task05-99/runs/strict-ep99/states.npz").exists(),
                     "Source workspace required")
class Regression(unittest.TestCase):
    def test_recorded_resets_rejected_and_sources_reused(self):
        for task,ep,n in [(5,99,3),(39,487,11),(17,159,5),(17,157,5)]:
            key = f"{task:02d}-{ep}"
            path = ROOT/"outputs/rebuild11/release"/("task"+key)/"runs"/f"strict-ep{ep}"
            env = load(path/"environment.json")
            pre = pose.evaluate(task,ep,env)
            report = pose.evaluate(task,ep,env,path)
            self.assertEqual(report["status"],"fail")
            self.assertEqual(report["source_digest"],pre["source_digest"])
            self.assertEqual(len(report["rows"]),n)
            self.assertEqual(len(report["frame_sha256"]),5)
            self.assertEqual(report["calibration"]["status"],"unknown")
            if task==5:
                mug = report["rows"][2]["metrics"]
                self.assertLess(mug["overhead_px"],3.)
                self.assertGreater(mug["wrist_px"],50.)
            if task==39:
                self.assertGreater(report["rows"][8]["metrics"]["overhead_xy_mm"],12.)
                self.assertEqual(report["rows"][5]["status"],"unknown")
            edited = copy.deepcopy(env)
            edited["layout"][0][0] += 50.
            self.assertEqual(pose.evaluate(task,ep,edited)["source_digest"],pre["source_digest"])

    def test_every_registered_recording_has_first_frame_evidence(self):
        from v11.evidence import TASKS
        for task,episodes in TASKS.items():
            for ep in episodes:
                _,marks,frames,_,missing = sources(task,ep)
                self.assertEqual(missing,[])
                self.assertEqual(len(frames),5)
                self.assertEqual([m["name"] for m in marks],pose.NAMES[task])
                if ep==486:
                    self.assertIsNone(marks[7]["uv"])
