"""Contact-localization controls. All synthetic measurements are out of any study."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock,patch
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.io import write
from v11 import strict
from v13 import solver
from v16 import flight,explore,sweep,trace,manager,entry

class ArmSignals(TestCase):
    def test_gap_and_effort_infer_load_before_minimum(self):
        g=np.array([36.,36.,36.,33.,30.,27.,24.,21.,19.,18.,18.4,18.5,18.5])
        force=np.full(len(g),.05)
        force[8:]=1.
        a=flight.closure(g,force,np.gradient(g),(3,len(g)-1))
        self.assertEqual(a['load'],8)
        self.assertEqual(a['onset'],3)
        self.assertEqual(a['signal'],'load and aperture')
        b=flight.closure(g,np.zeros_like(g),np.gradient(g),(3,len(g)-1))
        self.assertEqual(b['signal'],'aperture only')

    def test_effort_without_closure_cannot_claim_a_grasp(self):
        g=np.array([25.,25.,25.,25.,25.])
        a=flight.closure(g,np.arange(5.)*10.,np.zeros(5),(1,4))
        self.assertEqual(a['signal'],'unresolved')
        with self.assertRaises(ValueError):flight.closure(g,g,g,(1,5))
        with self.assertRaises(ValueError):flight.closure(g,g[:-1],g,(1,4))

    def test_two_different_rotations_and_a_translation(self):
        a=np.tile(np.eye(4),(3,1,1))
        a[:,:3,:3]=Rotation.from_euler('z',[179.,-179.,-159.],degrees=True).as_matrix()
        a[1:,0,3]=.014
        out=flight.chart(np.array([20.,18.,18.]),a)
        np.testing.assert_allclose(out['rotation_deg'],[0.,2.,20.],atol=1e-10)
        np.testing.assert_allclose(out['translation_mm'],[0.,14.,0.])
        np.testing.assert_allclose(out['delta_aperture_mm'],[0.,-2.,0.])

    def test_pose_difference_invariant_to_quaternion_sign(self):
        d=trace.pose_delta(np.array([0,0,0,0,0,0,1.]),np.array([0,.003,.004,0,0,0,-1.]))
        self.assertAlmostEqual(d['shift_mm'],5.)
        self.assertAlmostEqual(d['rise_mm'],4.)
        self.assertAlmostEqual(d['rotation_deg'],0.)

    def test_shape_clock(self):
        self.assertIsNone(trace.first(np.zeros(10),240))
        self.assertAlmostEqual(trace.first(np.r_[np.zeros(4),.1],240),.5)

class RegistrationPhysics(TestCase):
    def test_separate_convex_pieces_keep_the_cavity_open(self):
        cube=np.indices((2,2,2)).reshape(3,-1).T.astype(float)-.5
        m=np.tile(np.eye(4),(2,1,1))
        pieces=[cube+[-6.,0,0],cube+[6.,0,0]]
        with patch.object(sweep,'pad',return_value=cube):
            d=sweep.clearance(pieces,m,np.array([[0.,0.,0.],[5.,0.,0.],[6.,0.,0.]]),0)
        np.testing.assert_allclose(d[0],[5.,5.],atol=1e-10)
        np.testing.assert_allclose(d[1],[0.,0.],atol=1e-10)
        self.assertTrue(np.all(d[2]<0))

    def test_early_interference_and_unilateral_contact_are_costly(self):
        z=np.zeros((4,3,2))
        z[0,1,0]=-8.
        z[-2:,2,1]=6.
        measured=sweep.cost(np.arange(4),z,dict(load=2,arrest=2))
        self.assertLess(measured[0],measured[1])
        self.assertLess(measured[0],measured[2])
        with self.assertRaises(ValueError):sweep.cost(np.arange(4),z,dict(load=5,arrest=6))

    def test_no_unexcited_or_missed_lift_as_a_valid_parent(self):
        p=Mock(events=[dict(object=0,onset=3,load=4,peak_rise_mm=60.)])
        env=dict(layout=[[11.,22.,3.,4.]],table_mm=0.)
        x=np.zeros((15,3,1,7));x[...,6]=1.
        x[6:9,0,0,2]=.05
        x[6:9,2,0,2]=.05
        x[2,2,0,0]=.045
        accepted,data=explore.advance(p,0,[dict(environment=env)]*3,x,env)
        self.assertEqual([v['eligible'] for v in data],[True,False,False])
        self.assertEqual(len(accepted),1)

    def test_repeated_object_only_reopens_its_own_initial_pose(self):
        stages=[dict(object='A',status='pass'),dict(object='A',status='fail'),dict(object='B',status='pass')]
        with patch.dict(explore.pose.NAMES,{321:['A','B']}):
            self.assertEqual(explore.target_set(321,stages,{0:{},1:{}}),[0])
            self.assertEqual(explore.target_set(321,stages,{1:{}}),[])

    def test_no_training_after_freeze_or_from_another_episode(self):
        obj=Mock(p=dict(roles={'model':[4]},calibration=[4]))
        obj.lab.lock=None
        manager.permitted(obj,'model',4)
        with self.assertRaises(ValueError):manager.permitted(obj,'model',5)
        obj.lab.lock='closed'
        with self.assertRaises(ValueError):manager.permitted(obj,'model',4)

    def test_prefix_rejects_action_clock_and_candidate_substitution(self):
        plan=Mock(q=np.ones((20,14)))
        x=dict(environment={'layout':[]},scale=0.)
        a=dict(source=strict.signature(plan.q),last=12,isolated=False,candidates=[x['environment']],scale=[0.])
        manager.confirm_prefix(a,[x],plan,12)
        for change in [dict(source='other'),dict(last=10),dict(candidates=[]),dict(scale=[1.]),dict(isolated=True)]:
            with self.assertRaises(ValueError):manager.confirm_prefix(dict(a,**change),[x],plan,12)

    def test_second_rate_pose_checks(self):
        with TemporaryDirectory() as folder:
            d=Path(folder)
            x=np.zeros((6,7,7),dtype='f4');x[:,:,6]=1.
            np.savez(d/'screen.npz',pose=x[:,None])
            np.savez(d/'finer.npz',pose=x,hz=960)
            write(d/'paired.json',dict(rate=960,fk=[0.,0.],pads=[0.,0.],comparison=solver.difference(5,x.astype(float),x.astype(float))))
            self.assertEqual(manager.paired(5,d)[0]['status'],'pass')
            x[3,1,1]=.1
            np.savez(d/'finer.npz',pose=x,hz=960)
            with self.assertRaises(ValueError):manager.paired(5,d)
            np.savez(d/'finer.npz',pose=x,hz=480)
            with self.assertRaises(ValueError):manager.paired(5,d)

    def test_version_and_single_owner_controls(self):
        for extra,version in [([],entry.VERSION),(['--v15-2'],'EvidenceReplay-15.2')]:
            v=StringIO()
            with redirect_stdout(v):entry.dispatch(['plan','--task','39',*extra])
            report=json.loads(v.getvalue())
            self.assertEqual(report['policy']['version'],version)
            self.assertEqual(len(report['roles']),1)
