"""Negative controls for source-locked passive strap repair."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import unittest

import numpy as np

from experiments.io import ROOT, load, write, sha
from v11 import watch
from v13 import flexible as f


RUN = ROOT/"outputs/quality12/run03-487/runs/strict-ep487"
PARAMS = dict(strap_limit_deg=66., strap_drag=1.3, lug_limit=137., black_lug=dict(lug_limit=74.9273428))
LENGTHS = np.array([[25.8]*5+[25.9]*3, [25.4]*5+[77.5/3]*3, [25.4]*5+[77.5/3]*3])


def observation(clearance=65., dual=.94, folded="fail", near=False):
    obj = "red_band_watch"
    return dict(gates=dict(interaction=dict(rows=[dict(object=obj,metrics=dict(
        carry=dict(peak_clearance_mm=clearance,dual_fraction=dual)))]),
        tracking=dict(rows=[dict(object=obj, metrics=dict(checks=[
            dict(test="strap end link span mm", status=folded)]))])),
        flex_sensitivity={obj:dict(near_limit_substeps={"curvature_buckle":int(near)})})


class PassiveAlternatives(unittest.TestCase):
    def test_only_one_known_family(self):
        for setting in f.SETTINGS:
            self.assertEqual(f.validate(39,setting), setting)
            with self.assertRaises(ValueError):
                f.validate(17,setting)
        for item in (1, {}, [], "", "velocity_target", "script", "hinge_23"):
            with self.assertRaises(ValueError):
                f.validate(39,item)
        for k in (5,17,39):
            self.assertIsNone(f.validate(k,None))

    def test_total_stops_and_both_watches(self):
        nominal, damp=f.profiles(None,LENGTHS,PARAMS)
        for setting in f.SETTINGS[:2]:
            limit,loss=f.profiles(setting,LENGTHS,PARAMS)
            self.assertFalse(np.array_equal(limit,nominal))
            np.testing.assert_array_equal(limit[1],limit[2])
            np.testing.assert_array_equal(limit[0],nominal[0])
            np.testing.assert_array_equal(limit[:,f.LUG],nominal[:,f.LUG])
            np.testing.assert_allclose(limit.sum(axis=1),nominal.sum(axis=1))
            np.testing.assert_array_equal(loss,damp)
        stops,_=f.profiles("curvature_buckle",LENGTHS,PARAMS)
        self.assertLess(stops[1,-1],stops[1,-2])

    def test_positive_passive_drag(self):
        nominal,damp=f.profiles(None,LENGTHS,PARAMS)
        limits,loss=f.profiles("distributed_drag",LENGTHS,PARAMS)
        np.testing.assert_array_equal(limits,nominal)
        np.testing.assert_allclose(loss.sum(axis=1),damp.sum(axis=1))
        self.assertGreater(loss[1,-1],loss[1,-2])
        np.testing.assert_array_equal(loss[1],loss[2])
        np.testing.assert_array_equal(loss[0],damp[0])
        self.assertTrue((loss>0).all())

    def test_structure_requires_supported_carry_and_observed_failure(self):
        self.assertEqual(f.variants(39,487,observation()),["distributed_drag"])
        self.assertEqual(f.variants(39,487,observation(near=True)),["distributed_drag","curvature_buckle"])
        for sample in (observation(dual=.0),observation(clearance=5.),observation(folded="unknown"),
                       observation(folded="pass")):
            self.assertFalse(f.variants(39,487,sample))
        self.assertFalse(f.variants(5,99,observation()))

    def test_bad_source_dimensions(self):
        for lengths in ([1,2],np.zeros_like(LENGTHS),np.full_like(LENGTHS,np.nan)):
            with self.assertRaises(ValueError):
                f.profiles("curvature_buckle",lengths,PARAMS)

    @unittest.skipUnless(watch.WHEEL.exists(),"Requires pinned vendor files")
    def test_sdk_dimensions(self):
        np.testing.assert_allclose(f.dimensions(), LENGTHS, atol=1e-6, rtol=0)

    @unittest.skipUnless(watch.WHEEL.exists() and (RUN/"substeps.npz").exists(),"Requires archived watch replay")
    def test_analog_stop_insensitive(self):
        for obj,record in f.sensitivity(39,487,RUN).items():
            self.assertIn(obj, f.ANALOG)
            self.assertEqual(max(record["near_limit_substeps"].values()),0)
            self.assertLess(max(record["internal_peak_deg"]),10.)

    @unittest.skipUnless(watch.WHEEL.exists() and (RUN/"construction.usdc").exists() and find_spec("pxr"),
                         "Requires archived watch USD")
    def test_active_stop_tamper(self):
        from pxr import Usd
        self.assertTrue(f.readback(39,487,RUN,None)["verified"])
        with TemporaryDirectory() as temp:
            temp=Path(temp)
            stage=temp/"construction.usdc"
            shutil.copyfile(RUN/stage.name,stage)
            usd=Usd.Stage.Open(str(stage))
            prim=usd.GetPrimAtPath("/World/E000/Bend26")
            prim.GetAttribute("physics:upperLimit").Set(62.)
            usd.GetRootLayer().Save()
            with self.assertRaisesRegex(ValueError,"Unexpected stop"):
                f.readback(39,487,temp,None)
            with self.assertRaises(ValueError):
                f.readback(39,487,temp,"distributed_drag")
            write(temp/f.RECEIPT, dict(task=39,episode=487,setting="distributed_drag",stage=sha(stage),sdk=f.src.SDK))
            with self.assertRaisesRegex(ValueError,"Unexpected stop"):
                f.readback(39,487,temp,"distributed_drag")


if __name__=="__main__":
    unittest.main()
