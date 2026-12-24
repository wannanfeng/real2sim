"""Task 05 frozen-review regressions. No API or GPU use."""
import importlib.util
import unittest
import numpy as np

from experiments.metric import score, response
from v9 import hang


class BoundsTest(unittest.TestCase):
    def test_reject_outgoing_controls(self):
        with self.assertRaises(ValueError):
            hang.case(100)
        for field, value in [("offset",.1), ("mug_mass",0), ("mug_mu",True), ("rack_mass",float("nan"))]:
            model={k:v[0] for k,v in hang.PARAMS.items()}
            model[field]=value
            with self.assertRaises(ValueError):
                hang._params(model)


@unittest.skipUnless((hang.HOME/"outputs/final/substeps.npz").exists() and importlib.util.find_spec("scipy"),
                     "Full recorded Task 05 traces and SciPy are required")
class ArchiveTest(unittest.TestCase):
    def test_final_physical_and_dynamic_measurements(self):
        case=hang.case(99)
        model={k:v["default"] for k,v in case["parameters"].items()}
        result=hang.measure(99,hang.HOME/"outputs/final",model)
        self.assertTrue(score(result["spec"],result["data"])["accepted"])
        self.assertEqual([s["id"] for s in case["windows"]],[s["id"] for s in result["spec"]["stages"]])
        probes=result["probes"]
        self.assertEqual(len(probes),len({p["id"] for p in probes}))
        failures={p["id"] for p in probes if not response(p,p["value"])["within"]}
        self.assertEqual(failures,{"disk_center","disk_excursion"})
        self.assertAlmostEqual(result["diagnostics"]["rack"]["yaw_sim_deg"],-14.09487,places=3)
        self.assertAlmostEqual(result["diagnostics"]["white_mug"]["sim_span_px"][1],13.6064,places=3)
        self.assertTrue(result["diagnostics"]["pink_mug"]["sustained_through_hold"])

    def test_legacy_stopped_swing_and_late_pink_motion(self):
        with hang._modules():
            for name,expected in [("prior/final",{"rack_turn_deg","swing_span_2","swing_cycles"}),
                                  ("outputs/q20",{"pink_rest_u","pink_rest_v"})]:
                with np.load(hang.HOME/name/"states.npz",allow_pickle=False) as s:
                    probes=hang._probes(hang._optical(s["pose"]))
                failed={p["id"] for p in probes if not response(p,p["value"])["within"]}
                self.assertTrue(expected.issubset(failed),failed)


if __name__=="__main__":
    unittest.main()
