"""CPU checks with no simulator or external recording required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from ar2s import scene,registration,source,diagnostics,station,calibrate
from pipeline import amend


class Boundary(unittest.TestCase):
    def test_vendor_pin_and_public_gains(self):
        self.assertEqual(source.vendor()['license'],'MIT')
        self.assertEqual(station.profile()['vendor_joint_parameters']['kp'][0],80.)

    def test_no_fallback(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            p=root/'bad.txt'
            p.write_text('x')
            with self.assertRaises(ValueError):
                source.verified(root,'bad.txt',{})
            with self.assertRaises(ValueError):
                source.verified(root,'bad.txt',{'bad.txt':'0'*64})
        with self.assertRaises(ValueError):
            scene.prototype('new_object',{})

    def test_control_integrity(self):
        a=np.zeros((3,14),'f4')
        a[1,5]=.1
        repeated=np.repeat(a[:,None,:],20,1)
        r=diagnostics.signal_check(a,a,repeated,600)
        self.assertEqual(r['substeps_checked'],60)
        with self.assertRaises(ValueError):
            diagnostics.signal_check(a,np.roll(a,1,axis=0),repeated,600)
        repeated[1,13,6]=.001
        with self.assertRaises(ValueError):
            diagnostics.signal_check(a,a,repeated,600)

    def test_calibration_is_shared(self):
        u=np.zeros((5,14))
        v=u.copy()
        v[:,[1,2,3,8,9,10]]=.1
        g=calibrate.estimate(u-.4*v,u,v)
        np.testing.assert_allclose(g,[1.,.96,.96,.92,1,1,1,1])
        with self.assertRaises(ValueError):
            calibrate.estimate(u,u,u)

    def test_no_dynamic_overrides(self):
        world=dict(table=[1.,.5],objects={'pink_mug':dict(scene.prototype('pink_mug',{}),pose=[0.,0.,0.,0.])})
        for k,v in [('action',1),('q0',0),('trajectory',[1,2]),('mu',float('nan')),('pose',[[0.]*4]*4),
                    ('mass',-1.),('wall',.15)]:
            with self.assertRaises(ValueError):
                amend(world,{'pink_mug':{k:v}})
        updated=amend(world,{'pink_mug':{'mass':.1,'wall':.002}})
        self.assertEqual(updated['objects']['pink_mug']['mass'],.1)
        self.assertNotEqual(updated,world)

    def test_one_projection_per_point(self):
        view=dict(K=[[310,0,300],[0,305,185],[0,0,1]],R=np.diag([1.,-1.,-1.]),t=[-.5,.5,1],
                  distortion=[-.01,.001,.0001,.0002,0.])
        p=np.array([[.1,.2,.05],[.7,.3,.04]])
        np.testing.assert_allclose(registration.unproject(view,registration.project(view,p),p[:,2]),p)

    def test_no_time_dependent_scenes(self):
        for ep,(corners,marks) in registration.CLICKS.items():
            self.assertEqual(len(corners),4)
            self.assertTrue(all(len(p)==4 and np.isfinite(p).all() for p in marks.values()))

    def test_unknown_ep_needs_separate_f0(self):
        with self.assertRaisesRegex(ValueError,'annotation file'):
            registration.fit({'episode':-1})
