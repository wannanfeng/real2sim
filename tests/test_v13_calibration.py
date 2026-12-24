"""Calibration must have observable support and use only frame zero."""
from copy import deepcopy
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.io import ROOT, load, digest
from v11 import environment
from v12 import pose
from v12.pose_sources import Camera
from v13 import calibration as cal, calib_planes as plane


def camera():
    return Camera([[300.,0.,320.],[0.,300.,180.],[0.,0.,1.]],
                  np.zeros(5),np.diag([1.,-1.,-1.]),[-500.,300.,900.])


class PlaneFit(unittest.TestCase):
    def test_spatial_holdout(self):
        cam=camera()
        rng=np.random.default_rng(513)
        cloud=rng.uniform([100.,100.,0.],[800.,510.,0.],(2800,3))
        cloud[:,2]=(cloud[:,0]-500)*.025-(cloud[:,1]-300)*.015+11.5+rng.normal(0,.2,len(cloud))
        cloud[:230,2]+=29.
        m=plane.plane(cam,cloud[:1800],4.)
        corrected=plane.corrected(cam,m)
        verified=plane.check_depth(cam,corrected,cloud[1800:],4.)
        self.assertLess(verified["corrected_median_mm"],.5)
        self.assertGreater(verified["raw_median_mm"],5.)
        # A separate observation which contradicts the fitted calibration fails.
        with self.assertRaises(ValueError):
            plane.check_depth(cam,corrected,cloud[1800:]+[0,0,12.],4.)

    def test_in_plane_gauge_stays_fixed(self):
        cam=camera()
        train,hold=plane.clouds(cam,np.full((360,640),895,dtype=np.uint16))
        m=plane.plane(cam,train,0.)
        alt=plane.corrected(cam,m)
        np.testing.assert_allclose(alt.r,cam.r,atol=1.e-7)
        np.testing.assert_allclose(alt.eye,cam.eye-[0.,0.,5.],atol=1.e-7)
        self.assertEqual(plane.check_depth(cam,alt,hold,0.)["corrected_median_mm"],0.)

    def test_missing_spatial_information(self):
        cam=camera()
        with self.assertRaises(ValueError):
            plane.plane(cam,np.ones((900,3)),0.)
        with self.assertRaises(ValueError):
            plane.desk(cam,np.zeros((360,640,3)),15.)
        for x in ([.15,0,0],[np.nan,0,0]):
            with self.assertRaises(ValueError):
                plane.corrected(cam,dict(rotation_rad=x,translation_mm=[0.,0.,0.]))
        with self.assertRaises(ValueError):
            plane.corrected(cam,dict(rotation_rad=[0.,0.,0.],translation_mm=[0.,0.,54.]))

    def test_correction_transfers_in_local_camera_coordinates(self):
        cam=camera()
        q=Rotation.from_rotvec([.6,-.1,.2]).as_matrix()
        cam2=Camera(cam.k,cam.d,cam.r@q.T,-cam.r@cam.eye)
        changes=dict(rotation_rad=[.01,0.,0.],translation_mm=[0.,3.,4.])
        a,b=plane.corrected(cam,changes),plane.corrected(cam2,changes)
        np.testing.assert_allclose(q@a.eye,b.eye,atol=1.e-9)
        np.testing.assert_allclose(a.r@q.T,b.r,atol=1.e-9)

    def test_incompatible_records(self):
        with self.assertRaises(ValueError):cal.combine([])
        with self.assertRaises(ValueError):cal.combine([dict(task=17),dict(task=5)])
        with self.assertRaises(ValueError):cal.combine([dict(task=5,episode=99)]*2)


HERE=ROOT/"outputs/quality12"


@unittest.skipUnless((HERE/"run03-159/runs/strict-ep159/states.npz").exists(),
                     "Requires original recordings and solved traces")
class SourceRegression(unittest.TestCase):
    def run_data(self,ep):
        path=HERE/f"run03-{ep}/runs/strict-ep{ep}"
        return path,load(path/"environment.json")

    def test_recovery_preserves_raw_rejections(self):
        for task,ep in ((17,159),(17,157),(5,99),(39,487)):
            path,env=self.run_data(ep)
            snapshot=digest(env)
            decision=cal.fit(task,ep,env)
            self.assertTrue(decision["validated"])
            for item in decision["validation"].values():
                self.assertLess(item["corrected_median_mm"],item["raw_median_mm"])
            proposals=cal.propose(task,ep,env,decision)
            self.assertTrue(proposals)
            for candidate in proposals:
                environment.validate(task,ep,candidate)
                self.assertEqual(candidate["model"],env["model"])
                self.assertEqual([r[2] for r in candidate["layout"]],[r[2] for r in env["layout"]])
                # The selected reset cannot change how calibration is fitted.
                self.assertEqual(cal.fit(task,ep,candidate),decision)
            self.assertEqual(digest(env),snapshot)
            alt=cal.evaluate(task,ep,proposals[0],decision)
            self.assertEqual(alt["calibration"]["raw"]["status"],"unknown")
            self.assertEqual(alt["calibration"]["status"],"pass")
            self.assertEqual(alt["limits"],pose.LIMITS)
            if task==17:
                self.assertEqual(alt["status"],"pass")
                self.assertEqual(proposals[0]["layout"][3:],env["layout"][3:])
            if task==5:
                self.assertEqual(alt["rows"][1]["status"],"fail")
            if task==39:
                self.assertEqual(alt["rows"][0]["status"],"unknown")
            self.assertEqual(cal.evaluate(task,ep,env,decision,path)["status"],"fail")

    def test_corrupted_manifest_is_rejected(self):
        _,env=self.run_data(159)
        m=cal.fit(17,159,env)
        for corrupt in [None,dict(status="unknown"),deepcopy(m),dict(m,source_sha256="changed")]:
            if isinstance(corrupt,dict) and corrupt==m:
                corrupt["transforms"]["wrist_right"]["translation_mm"][1]+=.01
            self.assertEqual(cal.propose(17,159,env,corrupt),[])
            raw=cal.evaluate(17,159,env,corrupt)
            self.assertFalse(raw["registration_applied"])
            self.assertEqual(raw["rows"],pose.evaluate(17,159,env)["rows"])

    def test_static_transfer(self):
        _,a=self.run_data(159)
        _,b=self.run_data(157)
        x=cal.fit(17,159,a)
        y=cal.fit(17,157,b)
        self.assertEqual(cal.combine([x,y]),cal.combine([y,x]))
        model=cal.combine([x])
        h=digest(model)
        cand=cal.propose(17,157,b,model)
        self.assertTrue(cand)
        review=cal.evaluate(17,157,cand[0],model)
        self.assertTrue(review["registration_applied"])
        self.assertEqual(digest(model),h)
        self.assertNotEqual(review["source_digest"],x["source_sha256"])
        edited=deepcopy(model)
        edited["transforms"]["wrist_right"]["rotation_rad"][1]=.01
        self.assertFalse(cal.evaluate(17,157,b,edited)["registration_applied"])


if __name__=="__main__":unittest.main()
