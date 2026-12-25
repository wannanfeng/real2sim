"""Scientific protocol tests independent of Isaac and the experiment archive."""
import unittest
from copy import deepcopy
import numpy as np
from ar2s import robot,study,integrity,register_press,identify_loss


def fake_trace(loaded=False):
    u=np.zeros((2,14),np.float32)
    u[1,0]=.07
    q=np.zeros(14)
    ctrl=robot.Control()
    stream=robot.Controller(q,600,ctrl)
    at=np.zeros((2,20,14),'f4')
    feedback=np.zeros((2,20,2))
    pads=np.zeros((2,20,4,7),'f4')
    pads[:,:,1::2,0]=.0054
    pads[:,:,:,-1]=1
    for i,row in enumerate(u):
        for j in range(20):
            at[i,j]=stream.advance(row,np.zeros(2))
    drive=np.zeros((2,20,16),'f4')
    drive[:,:,0]=at[:,:,0]
    w=dict(target=at,pads=pads,feedback=feedback,gravity=np.zeros_like(drive),drive=drive)
    z=dict(target=at[:,-1].copy(),robot=pads[:,-1].copy(),velocity=np.zeros_like(u))
    if loaded:
        w['omega2']=np.zeros((2,20,2),'f4')
    return u,q,ctrl,w,z


class Protocol(unittest.TestCase):
    def test_servo_saturation(self):
        start=np.ones(14)
        closed=np.zeros(14)
        a=robot.Controller(start)
        b=robot.Controller(start,control=robot.Control(jaw_anti_windup=False))
        for _ in range(600):
            a.advance(closed,[.79,.79])
            b.advance(closed)
        self.assertAlmostEqual(a.target[6],.79-32./12500/robot.TRAVEL)
        self.assertEqual(b.target[6],0.)
        self.assertTrue(np.array_equal(a.raw,b.raw))
        self.assertLess(a.target[6],.79)

    def test_drive_tamper(self):
        u,q,c,w,z=fake_trace()
        self.assertEqual(integrity.verify_motors(u,q,c,w,z)['setpoints'],640)
        for k in ['drive','target','feedback']:
            damaged=deepcopy(w)
            damaged[k][0,7,0]+=.007
            with self.assertRaises(ValueError):
                integrity.verify_motors(u,q,c,damaged,z)

    def test_extra_damping_needs_solved_state(self):
        u,q,c,w,z=fake_trace(True)
        integrity.verify_motors(u,q,c,w,z,True)
        w['omega2'][1,0,1]=1.
        with self.assertRaises(ValueError):
            integrity.verify_motors(u,q,c,w,z,True)

    def test_passivity(self):
        for g in [-12.,-5.,0.,4.,20.]:
            for v in [-2.,0.,.8]:
                self.assertLessEqual(robot.viscous_loss(g,v)*v,0)
                self.assertLessEqual(abs(robot.viscous_loss(g,v)),6*abs(v))
        self.assertAlmostEqual(robot.viscous_loss(5,.4),-.6)

    def test_identification_fails_without_excitation(self):
        self.assertRaises(ValueError,identify_loss.fit,[])
        result=identify_loss.fit([dict(b=1.5,feature=.25,positive=4,negative=5)])
        self.assertAlmostEqual(result['estimate'],6.)

    def test_no_averaging_away_a_broken_stage(self):
        trial=dict(preserved=['stage.first'],accepted=False,task_success=False,passed=1,goals=1,score=.2)
        loss=dict(trial,preserved=['stage.second','stage.third'],passed=2,score=.4)
        progress=dict(loss,preserved=['stage.first','stage.second'])
        winner,history=study.select({'000':trial,'001':loss,'002':progress})
        self.assertEqual(history['001'],'000')
        self.assertEqual(winner,'002')

    def test_mechanics_omit_pose_and_type(self):
        cfg=dict(objects=dict(item=dict(kind='tray',pose=[.2,.3,0,.001],mass=.5,mu=.4)))
        expected={'item':dict(mass=.5,mu=.4)}
        self.assertEqual(study.mechanics(cfg),expected)
        cfg['objects']['item']['pose'][0]=.4
        self.assertEqual(study.mechanics(cfg),expected)

    def test_ambiguous_rgb_fails_closed(self):
        rgb=np.zeros((128,128,3))
        with self.assertRaises(ValueError):
            register_press.locate(rgb,64,64,32,lambda r,g,b:r>2,30)
        rgb[54:65,60:71,0]=20
        self.assertEqual(register_press.locate(rgb,64,64,32,lambda r,g,b:r>2,30),[65.,59.])

    def test_effort_doublet(self):
        from ar2s.press_review import rebound
        self.assertEqual(rebound([54,53,42,39]),0.)
        self.assertEqual(rebound([38,37,42,39,36]),5.)
        with self.assertRaises(ValueError):
            rebound([1.,np.nan])
