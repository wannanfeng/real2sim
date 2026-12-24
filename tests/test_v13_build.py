"""Independent checks of the bounded construction operators."""
import os
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import ConvexHull

from experiments.io import ROOT,load
from v11 import strict,watch,scene
from v13 import build
from v13 import build_geometry as geom


class Construction(unittest.TestCase):
    def test_whitelist(self):
        for task in (5,17,39):
            for settings in ({},{"geometry":"precision"}):
                self.assertEqual(build.validate(task,settings),settings)
        for task,entry in ((17,{"flex":"lug_damping_low"}),(39,{"flex":False}),
                           (5,{"scale":1.01}),(5,{"geometry":"bigger_fingers"}),
                           (39,{"rest_offset":.001}),(39,{"trajectory":[]}),
                           (39,{"solver":{}}),(39,{"frame":129}), (17,[])):
            with self.assertRaises(ValueError):build.validate(task,entry)

    def test_real_inference_required_before_flex_fit(self):
        wrist="red_band_watch"
        evidence=dict(collision=dict(rows=[dict(status="fail",metrics=dict(cooked_max_mm=1.2,cooked_limit_mm=.5))]),
            interaction=dict(rows=[dict(object=wrist,metrics=dict(carry=dict(dual_fraction=0.,peak_clearance_mm=61.)))]),
            tracking=dict(rows=[dict(object=wrist,metrics=dict(checks=[
                      dict(test="strap end link span mm",status="fail")]))]))
        self.assertEqual(build.variants(39,487,evidence),[{"geometry":"precision"}])
        evidence["interaction"]["rows"][0]["metrics"]["carry"]["dual_fraction"]=1.
        self.assertEqual({x["flex"] for x in build.variants(39,486,{"gates":evidence}) if "flex" in x},set(build.FLEX))

    def test_metadata_and_hull_equivalence(self):
        p=np.array([[x,y,z] for x in (-.014,.017) for y in (-.011,.02) for z in (0.,.008)],"f4")
        p=np.concatenate([p,np.array([[.025,.009,.002]],"f4")])
        t=ConvexHull(p).simplices
        h=geom.fingerprint(p,t)
        for i in range(6):
            a,b=geom._order(p,t,i)
            self.assertEqual(geom.fingerprint(a,b),h)
        with self.assertRaises(ValueError):geom.fingerprint(p,t+999)
        self.assertNotEqual(h,geom.fingerprint(p*1.01,t))
        self.assertNotEqual(h,geom.fingerprint(p,t[:,::-1]))
        for level in range(4):
            parts=geom.split(p,level)
            self.assertEqual(len(parts),2**level)
            self.assertAlmostEqual(sum(ConvexHull(v).volume for v in parts)/ConvexHull(p).volume,1.,places=5)
            self.assertLess(geom.support_error(np.vstack(parts),p)*1000,.0002)

    def test_exception_unwinds(self):
        target=watch.settings
        original=strict.motion
        with TemporaryDirectory() as dest:
            with self.assertRaisesRegex(RuntimeError,"abort"):
                with build.apply(39,487,Path(dest),dict(geometry="precision",flex="lug_damping_low")):
                    self.assertIsNot(watch.settings,target)
                    self.assertIsNot(strict.motion,original)
                    raise RuntimeError("abort")
        self.assertIs(watch.settings,target)
        self.assertIs(strict.motion,original)

    def test_damping_is_local_and_shared(self):
        model={k:v["default"] for k,v in watch.parameters().items()}
        base=watch.settings(model)
        for setting,factor in build.FLEX.items():
            with build._flex({"flex":setting}):
                out=watch.settings(model)
                self.assertEqual(out,dict(base,lug_damp=base["lug_damp"]*factor))
        self.assertEqual(watch.settings(model),base)

    def test_baseline_noop(self):
        with TemporaryDirectory() as dest:
            with build.apply(17,159,Path(dest),{}):pass
            self.assertFalse(list(Path(dest).iterdir()))
            self.assertTrue(build.readback(17,159,Path(dest),{})["verified"])
            with self.assertRaises(FileNotFoundError):build.readback(17,159,Path(dest),{"geometry":"precision"})


class AssetControls(unittest.TestCase):
    base=ROOT/"outputs/upgrade13/build"

    @unittest.skipUnless((base/"press1/build-receipt.json").exists(),"Requires complete local v13 capture")
    def test_partition_and_readback(self):
        from pxr import Usd,UsdGeom
        run=self.base/"press1"
        recipe={"geometry":"precision"}
        data=build.readback(17,159,run,recipe)
        self.assertEqual(data["geometry"]["convex_count"],68)
        with self.assertRaises(ValueError):build.readback(17,157,run,recipe)
        st=Usd.Stage.Open(str(run/"construction.usdc"))
        rec=load(run/build.RECEIPT)["records"]
        cooks=load(run/"asset-cooked.json")["meshes"]
        p=st.GetPrimAtPath(next(k for k in rec if "/D00/" in k))
        st.SetEditTarget(st.GetSessionLayer())
        prim=UsdGeom.Mesh(p)
        try:
            a=np.asarray(prim.GetPointsAttr().Get()).copy()
            a[0,0]+=.002
            prim.GetPointsAttr().Set(a)
            with self.assertRaises(ValueError):geom.verify(17,st,rec,cooks)
        finally:st.GetSessionLayer().Clear()

    @unittest.skipUnless((base/"watch1/build-receipt.json").exists(),"Requires complete local v13 capture")
    def test_flex_live(self):
        run=self.base/"watch1"
        settings={"geometry":"precision","flex":"lug_damping_low"}
        read=build.readback(39,487,run,settings)
        self.assertEqual(len(read["flex"]["analog_lug_damping_Nms_rad"]),4)
        with self.assertRaises(ValueError):
            build.readback(39,487,run,{**settings,"flex":"lug_damping_high"})
        self.assertEqual(read["geometry"]["partitions"],{str(k):8 for k in range(5)})


if __name__=="__main__":unittest.main()
