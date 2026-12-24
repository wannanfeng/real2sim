"""Controls for immutability, per-role access, cross-replay and numerical rollback."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

from experiments.io import load,ROOT,write
from v13 import lab,selection,advisor,manager,construction,operators,solver,cli
from v11.worker import adapter
from v11 import priors


def fake():
    return {"row":{"episode":159,"verdict":dict(status="provisional",score=.35,crf_only_accepted=False,accepted=False)},
        "graph":dict(version=1,objects={"left":{}},stages=[],task=17,episode=159,frames=100,
                     visual_sha256="source",protected=["phase/left/touch"]),
        "review":{"summary":dict(counts={"interaction":{"pass":0},"tracking":{"pass":0},
                       "settled":{},"initial":{},"collision":{}},protected=[],registration_loss=1.,passed_event_prefix=0,
                       passed_prerequisites=0),
               "gates":dict(collision={"rows":[dict(object="left",status="fail",metrics={"cooked_max_mm":2.})]},
                            interaction={"rows":[dict(metrics={},object="left",status="fail")]})},
        "probe":dict(status="fail",same_clock=dict(hz=240,status="pass",objects={"o":dict(status="pass")}),
                     fixtures={"objects":dict(o=dict(status="pass"))},
                     convergence=[dict(hz=480,objects={"o":dict(status="fail",position_peak_mm=20.)})])}


class RepairTests(unittest.TestCase):
    def test_target_specific_promotion(self):
        a=fake();b=deepcopy(a)
        b["review"]["summary"]["registration_loss"]=.75
        result=selection.compare("owner",["a"],["b"],dict(a=a,b=b),"sweep")
        self.assertTrue(result["promoted"])
        b["graph"]["protected"]=[]
        result=selection.compare("owner",["a"],["b"],dict(a=a,b=b),"sweep")
        self.assertFalse(result["promoted"])
        self.assertIn("b/phase/left/touch",result["regressions"])

    def test_cross_regression(self):
        a=fake();b=deepcopy(a);c=deepcopy(a)
        b["review"]["summary"]["registration_loss"]=.50
        c["review"]["summary"]["registration_loss"]=1.50
        self.assertFalse(selection.compare("master",["a","a"],["b","c"],dict(a=a,b=b,c=c),"sweep")["promoted"])

    def test_contact_and_solver_cannot_win_on_crf(self):
        a=fake();b=deepcopy(a)
        b["row"]["verdict"]["score"]=.95
        for reason in ("solver","contact_pose","geometry","combined"):
            self.assertFalse(selection.compare("owner",["a"],["b"],dict(a=a,b=b),reason)["promoted"])

    def test_no_evidence_loss(self):
        a=fake();b=deepcopy(a)
        b["review"]["gates"]["collision"]["rows"][0]["metrics"]={}
        self.assertTrue(selection.regressions(a,b))

    def test_solver_recipe_is_bounded(self):
        self.assertEqual(solver.validate(17,dict(iteration_factor=2)),[64,8])
        for settings in ({"iteration_factor":2.},{"iteration_factor":True},{"substeps":3},{"trajectory":[0]}):
            with self.assertRaises(ValueError):solver.validate(17,settings)
        for invalid in ({"solver":{},"build":{},"q":[]},{"solver":{},"build":{"scale":1.1}},
                        {"solver":{},"build":{"flex":"lug_damping_low"},"flexible":"distributed_drag"}):
            with self.assertRaises(ValueError):construction.validate(39,invalid)
        for factors in ([1],[3],[4,2],[2.,4],[False]):self.assertRaises(ValueError,solver.validate_factors,factors)

    def test_solver_peak_includes_midstep(self):
        p=np.zeros((50,12,7));p[:,:,6]=1.
        q=p.copy();q[3,3,1]=.025
        self.assertEqual(solver.difference(17,p,q)["objects"]["left"]["status"],"fail")
        self.assertEqual(solver.difference(17,p,p)["status"],"pass")

    def test_advisor_cannot_inject_scene_state(self):
        q=dict(choices=[dict(id="0")])
        a=dict(choice="0",evidence="Real frame 90",prediction="Smaller wrist error",rollback="Missing contact")
        self.assertEqual(advisor.validate(q,a),0)
        for alt in (dict(a,choice="1"),dict(a,pose=[1]),dict(a,evidence="")):
            with self.assertRaises(ValueError):advisor.validate(q,alt)

    def test_frozen_rule_keeps_calibration_residuals(self):
        model=priors.default(adapter(17).case(159))
        env=lab.reset(17,159,model)
        env["layout"][0][0]+=2.5
        env["table_mm"]=3.
        c=lab.configuration(env)
        w=manager.freeze_rule(17,159,c)
        self.assertTrue(manager.identical(manager.transfer(17,159,w),c))
        other=manager.transfer(17,157,w)
        self.assertEqual(other["environment"]["layout"][0][0],lab.reset(17,157,model)["layout"][0][0]+2.5)
        self.assertEqual(other["environment"]["table_mm"],3.)
        self.assertEqual(manager.world(other),manager.world(c))
        self.assertNotIn("layout",w)

    def test_test_rows_cannot_enter_repair(self):
        controller=lab.Lab(Path("."),dict(task=17,calibration=[159]),None)
        with self.assertRaises(ValueError):controller.plan_trial("x",157,"calibration","agent","update",{})
        with self.assertRaises(ValueError):controller.plan_trial("x",157,"test","agent","update",{})
        controller.lock="frozen"
        with self.assertRaises(ValueError):controller.plan_trial("x",159,"calibration","agent","update",{})

    def test_changed_resume_registration_refused(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            write(root/"protocol.json",dict(version=cli.VERSION))
            write(root/"registration.json",dict(protocol="mismatch"))
            with self.assertRaises(ValueError):cli.verify_protocol(root)

    def test_no_damping_for_missing_pinch(self):
        q=fake()
        for k in ("initial","inventory","settled"):
            q["review"]["gates"][k]={"status":"pass","rows":[]}
        q["probe"]["status"]="pass"
        self.assertEqual(list(operators.response_options(39,487,{},q,{})),[])


if __name__=="__main__":unittest.main()
