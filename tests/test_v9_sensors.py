"""Deterministic multimodal extraction checks. No external data or subprocesses."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from experiments.io import sha
from v9 import sensors


def recording(n=4):
    z={k:np.zeros((n,14)) for k in "qave"}
    z["t"]=np.arange(n)/30
    z["e"][:,8]=[1.,2.,4.,2.]
    z["v"][1,7]=1.
    z["a"][0,7]=.1
    return z


class SensorChecks(unittest.TestCase):
    def test_bad_window(self):
        for a,b in [(-1,3),(0,4),(3,2)]:
            with self.assertRaises(ValueError):
                sensors._window(dict(start=a,end=b,arm="left"),4)

    def test_raw_peaks_follow_timestamps_and_side(self):
        t=np.asarray([.001,.017,.035,.054,.076,.1])
        raw={k:np.zeros((len(t),7)) for k in ["velocity","effort","position"]}
        raw["timestamp"]=t
        raw["effort"][3,1]=8
        raw["velocity"][1,2]=-3.
        q=sensors._features(recording(),"right",(0,1,3),raw)
        self.assertEqual(q["effort"]["peak_frame"],2)
        self.assertEqual(q["raw"]["effort_peak_s"],.054)
        self.assertAlmostEqual(q["raw"]["peak_shift_ms"],-12.667,places=3)
        self.assertEqual(q["raw"]["max_abs_rad_s"],3)
        self.assertEqual(q["velocity"]["max_abs_rad_s"],1.)
        self.assertGreater(q["action"]["tracking_rms_rad"],0)
        left=sensors._features(recording(),"left",(0,1,3),None)
        self.assertEqual(left["velocity"]["speed_rms_rad_s"],0)
        self.assertNotIn("raw",left)

    def test_depth_void_is_unknown(self):
        frames={i:np.full((360,640),100+i,dtype=np.uint16) for i in range(3)}
        self.assertEqual(sensors._depth_features(frames,[0,1,2])["anchor_mm"],101)
        frames[0][:]=0
        self.assertEqual(sensors._depth_features(frames,[0,1,2]),{})

    def test_pixels_are_unsigned_and_occluded_caps_abstain(self):
        images={i:np.full((360,640,3),n,dtype=np.uint8) for i,n in enumerate([255,0,255])}
        x=sensors._image_features(images,[0,1,2],True)
        self.assertEqual(x["approach_mad_rgb8"],255.)
        self.assertEqual(x["endpoint_change_pct"],0.)
        images[0][216:236,234:254]=[50,200,50]
        images[2][216:236,236:256]=[50,200,50]
        shift=sensors._cap_shift(images,[0,1,2],0)
        self.assertEqual(shift["cap_dx_px"],2.)
        self.assertEqual(shift["cap_valid_samples"],2)
        images[2][:]=255
        self.assertNotIn("cap_dx_px",sensors._cap_shift(images,[0,1,2],0))

    def test_changed_shard_rejected(self):
        with TemporaryDirectory() as folder:
            f=Path(folder)/"source"
            f.write_bytes(b"ok")
            expected=sha(f)
            self.assertEqual(sensors._checked(f,expected),f)
            f.write_bytes(b"modified")
            with self.assertRaises(ValueError):
                sensors._checked(f,expected)

    def test_records_cover_absent_streams(self):
        z=recording()
        w=dict(id="A",object="mug",start=0,end=3,arm="right")
        case=dict(task=5,episode=99,windows=[w])
        empty=({"wrist_right_left":{},"wrist_right_depth":{},"topdown_left":{}},{},{})
        with (patch.object(sensors,"_parquet",return_value=None),
              patch.object(sensors,"_index",return_value={}),
              patch.object(sensors,"_verify_signals",return_value=(z,{"length":4},{})),
              patch.object(sensors,"_raw",return_value=("missing",None)),
              patch.object(sensors,"_images",return_value=empty)):
            data=sensors.extract(case)
            self.assertEqual(data,sensors.extract(case))
            json.dumps(data,allow_nan=False)
            records=data["records"]
            self.assertEqual(len({r["id"] for r in records}),8)
            self.assertEqual([r["modality"] for r in records if r["status"]=="missing"],
                             ["raw","rgb","wrist","depth"])
            for r in records:
                if r["status"]=="missing":
                    self.assertTrue(r["reason"])
                    self.assertEqual(r["values"],{})
            with self.assertRaises(ValueError):
                sensors.extract(dict(case,windows=[w,w]))


if __name__=="__main__":
    unittest.main()
