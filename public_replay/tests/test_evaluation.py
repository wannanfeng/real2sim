"""Small counterexamples for the public evaluator. No asset or solver required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ar2s.eval_data import Contacts, closures, world
from ar2s.eval_goals import clearance, containment, extent, longest, threaded
from ar2s.eval_process import edges, grasp_check
from ar2s.evaluation import WEIGHTS, aggregate, reference_evidence, score


def pose(x=0.,y=0.,z=0.,yaw=0.):
    return np.r_[x,y,z,Rotation.from_euler('z',yaw).as_quat()]


class Geometry(unittest.TestCase):
    def test_finite_pin_must_pass_through_opening(self):
        arc=np.array([[.034,0,.02],[.060,0,.02],[.060,0,.060],[.034,0,.060]])
        a=np.array([[x,-.030,.04] for x in (.047,.033,.047,.058)])
        b=a.copy()
        b[:,1]=.03
        b[2,1]=-.001
        valid,_,_=threaded(a,b,arc,.035,.004,.004)
        self.assertEqual(valid.tolist(),[True,False,False,False])

    def test_moving_bin_and_offset_collider(self):
        tray=pose(.54,.21,.03,np.pi/2)
        point=world(tray,[.08,0,.01])
        body=pose(*point,np.pi/2)
        s=dict(form='box',size=[.02,.01,.004],quat=[0.,0.,0.,1.],pos=[0,0,0])
        o=dict(sx=.2,sy=.1,sz=.06,wall=.004)
        self.assertGreater(clearance(tray,body,s,o),0.)
        s['pos']=[.02,0,0]
        self.assertLess(clearance(tray,body,s,o),-10.)

    def test_every_strap_link(self):
        k='red_band_watch'
        tray='yellow_bin'
        labels=['tray',k+'_root']+[k+'_'+s+str(i) for s in 'LR' for i in range(5)]
        prop={x:[dict(form='box',size=[.01,.01,.003],pos=[0.,0.,.01],quat=[0.,0.,0.,1.])]
              for x in labels}
        ctx=SimpleNamespace(labels=labels,contacts=SimpleNamespace(prop=prop),
                            steps=np.tile(pose(),(2,12,1)),root=lambda n:int(n==k),
                            cfg={tray:dict(sx=.22,sy=.16,sz=.08,wall=.004)},ids={k:list(range(1,12))})
        self.assertTrue(containment(ctx,k,tray,slice(None))[0])
        prop[labels[-1]][0]['pos'][0]=.11
        self.assertFalse(containment(ctx,k,tray,slice(None))[0])
        ctx.ids[k].pop()
        self.assertIsNone(containment(ctx,k,tray,slice(None))[0])

    def test_cylinder_projection(self):
        R=Rotation.from_euler('x',np.pi/2).as_matrix()
        np.testing.assert_allclose(extent('round',[.01,.06],R),[.01,.03,.01],atol=1e-7)


class Events(unittest.TestCase):
    def test_no_rebound_suppression(self):
        down,up=edges([0,2.71,3.,.7,2.9,.8,2.5])
        self.assertEqual(down,[1,4])
        self.assertEqual(up,[3,5])
        self.assertEqual(longest(np.array([False,True,True,False,True])),2)

    def test_incomplete_public_anchors(self):
        meta={'goal':{k:{'values':[{'value':v}]} for k,v in
                      [('count_first','middle'),('count_second','left'),('n_first','1'),('n_second','1')]}}
        events=[{'object':k} for k in ['middle_button','confirm_button','left_button']]
        result=reference_evidence(SimpleNamespace(t=17,meta=meta),events,['incomplete_press_reference'])
        self.assertFalse(result['complete'])
        self.assertIn('warning',result)
        self.assertEqual(len(result['instructed']),4)
        self.assertEqual(len(result['extracted']),3)

    def test_measured_miss_must_also_close_in_sim(self):
        k='yellow_band_watch'
        n=50
        gap=np.tile([92.,92.],(n,1))
        gap[8:32,0]=2.5
        self.assertEqual(closures(gap[:,0]),[(8,32)])
        c=np.zeros((n,4))
        c[10:18,0]=1
        contacts=SimpleNamespace(pads={k:c},hands=lambda name:c.any(axis=1),
                                 match=lambda *args,**kwargs:c[:,:2]>0)
        ctx=SimpleNamespace(measured_gap=gap,gap=gap.copy(),steps=np.tile(pose(),(n,1,1)),hz=30,
                            root=lambda _:0,span=lambda a,b:slice(a,b+1),contacts=contacts)
        w=dict(start=8,end=38,open_frame=32,object=k,arm='left',kind='miss')
        self.assertTrue(grasp_check(ctx,w)['passed'])
        ctx.gap[8:32,0]=31.
        result=grasp_check(ctx,w)
        self.assertFalse(result['passed'])
        self.assertIn('closure_reached',result['failed'])
        self.assertIn('loaded_gap',result['failed'])

    def test_strap_contacts_do_not_prove_case_grasp(self):
        k='red_band_watch'
        bodies=[k+'_root',k+'_R0']
        paths=['/World/Props/'+x+'/piece' for x in bodies]
        info=dict(labels=bodies,shapes=[dict(path=p) for p in paths],objects={k:[0,1]})
        with TemporaryDirectory() as f:
            np.savez(Path(f)/'contacts.npz',step=np.array([1,1]),
                     a=['/World/E000/D00/pad',paths[1]],b=[paths[0],'/World/E000/D01/pad'],
                     impulse=[.01,.01])
            c=Contacts(Path(f),info,3)
            self.assertTrue(c.match('robot',k,arm=0)[1].all())
            self.assertFalse(c.match('robot',k,body_y=bodies[0],arm=0)[1].all())
            self.assertFalse(c.match('robot',k,arm=1).any())


class Score(unittest.TestCase):
    def test_missing_is_not_perfect(self):
        self.assertIsNone(aggregate([None]))
        full={k:1. for k in WEIGHTS}
        self.assertLess(score(full,True,False,False)['value'],.5)
        self.assertLess(score(full,False,False,True)['value'],.5)
        self.assertLess(score(full,True,True,True)['value'],1.)
        self.assertLess(aggregate([1.]*9+[0.]),.8)
        self.assertEqual(score({k:None for k in WEIGHTS},False,False,False)['value'],0.)
