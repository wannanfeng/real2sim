"""CPU-only checks of the watch proposal scope and physical evidence extraction."""
import copy
import unittest

import numpy as np

from experiments.io import EXAMPLES,load
from v9.watch import case,settings,parameters,source,_probes


class WatchTest(unittest.TestCase):
    def setUp(self):
        self.model={k:v["default"] for k,v in parameters().items()}

    def test_registered_inputs(self):
        for ep,n,stream in [(487,12,"replay"),(486,6,"measured")]:
            info=case(ep)
            self.assertEqual(info["stream"],stream)
            self.assertEqual(len(info["windows"]),n)
            self.assertEqual(info["fixed"]["analog_watch_total_g"],47.268)
            self.assertEqual(info["fixed"]["digital_watch_total_g"],51.9494)
        with self.assertRaises(ValueError):
            case(485)

    def test_never_tune_the_robot_or_layout(self):
        nominal=settings(self.model)
        for key,x in [("digital_k",True),("analog_d",-1.),("layout",0),("grip_mu",.9),
                      ("angular_damping",2.),("analog_k",float("nan"))]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                settings(dict(self.model,**{key:x}))
        changed=settings(dict(self.model,analog_k=.009))
        self.assertEqual([k for k in changed if changed[k]!=nominal[k]],["strap_k_Nm_per_rad"])
        self.assertEqual(changed["strap_k_Nm_per_rad"],[self.model["digital_k"],.009,.009])

    def test_hold_does_not_replace_shape_or_retention(self):
        # The pose series below is synthetic. It tests the retention predicate independently
        # from the real archived contact records; it is never used as simulation evidence.
        ep=487
        ann=load(source(ep)/"annotations.json")
        log=load(EXAMPLES/"regression.json")
        data=next(r["data"] for r in log["observations"] if r["id"]=="39-487-housing_4")
        records=data["diagnostics"]["grasps"]
        q=np.zeros(((ann["frames"]-1)*8+1,39,7)); q[:,:,6]=1.
        q[:,5:8,2]=.05
        q[:,15:,2]=.05
        def evaluate():
            probes,d=_probes(ep,ann,records,data,q)
            self.assertEqual(len(probes),len({p["id"] for p in probes}))
            return {p["id"]:p for p in probes}
        d=evaluate()
        self.assertGreater(d["yellow_left_end_span"]["value"],50)
        self.assertEqual(d["yellow_left_bin_retention"]["value"],1.)
        self.assertEqual(d["yellow_left_opposed_normals"]["value"],1.)
        self.assertNotIn("yellow_left_miss_bin_retention",d)
        self.assertLess(d["yellow_left_miss_false_lift"]["value"],20)
        q[-21,38,0]=.4
        damaged=evaluate()
        self.assertLess(damaged["yellow_left_bin_retention"]["value"],1.)
        self.assertEqual(damaged["red_right_bin_retention"]["value"],1.)
        self.assertEqual(damaged.keys(),d.keys())

    def test_wrong_watch_and_missing_normals(self):
        ep=486
        ann=load(source(ep)/"annotations.json")
        log=load(EXAMPLES/"regression.json")
        data=next(r["data"] for r in log["observations"] if r["id"]=="39-486-leader_original")
        records=copy.deepcopy(data["diagnostics"]["grasps"])
        for record in records:
            if record["id"]=="yellow_right":
                record["opposed_normal_fraction"]=None
        q=np.zeros(((ann["frames"]-1)*8+1,39,7)); q[:,:,6]=1.
        probes,details=_probes(ep,ann,records,data,q)
        d={p["id"]:p for p in probes}
        self.assertIsNone(d["yellow_right_opposed_normals"]["value"])
        self.assertGreater(d["yellow_right_wrong_pinch_ms"]["value"],3000.)
        self.assertNotIn("yellow_right_end_span",d)


if __name__=="__main__":
    unittest.main()
