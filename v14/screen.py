"""Batched candidate search. Never used as a final rollout or acceptance proof."""
import numpy as np
from unittest.mock import patch
from experiments.io import load,write
from v11 import strict,press,environment,priors
from multidemo.press_data import digit_factory
from . import geometry

def run(ep,out,settings):
    candidates=settings["candidates"]
    n=len(candidates)
    if not 1<=n<=24:raise ValueError("Bad batch size")
    digits=press.setup(ep)
    import press_env as e
    from pxr import UsdPhysics as P
    from common import strokes
    case=press.case(ep)
    par=load(press.CORE/'world.json')
    for env in candidates:
        environment.validate(17,ep,env)
        priors.validate(priors.catalogue(case),env['model'])
    params=[dict(par,**env['model']) for env in candidates]
    e.digits=digit_factory(digits)
    def wrist(self,k,par):
        P.RigidBodyAPI(self.st.GetPrimAtPath(self.prefix+f'D{6+k:02d}')).CreateKinematicEnabledAttr(True)
    body0=e.Shape.body
    def body(self,name,m,*args,**kwargs):
        if name=='Floor':
            m=m.copy()
            m[2,3]+=candidates[self.i]['table_mm']*.001
        result=body0(self,name,m,*args,**kwargs)
        if name in ('D00','D01','D02','D10','D11'):
            # Suppress table telemetry for the proposal stage only. No contact is disabled.
            from pxr import PhysxSchema as X
            self.st.GetPrimAtPath(self.path).RemoveAPI(X.PhysxContactReportAPI)
        return result
    layouts=[np.asarray(env["layout"])+[0.,0.,env["table_mm"],0.] for env in candidates]
    q=strict.source(case['obs'])
    _,x=strict.kinematics(q,8,par['offset'])
    write(out/'inputs.json',dict(source=strict.signature(q),candidates=candidates))
    with geometry.apply(e),patch.object(e.Shape,'wrist',wrist),patch.object(e.Shape,'body',body):
        b=e.Batch(layouts,np.repeat(x[:1],n,axis=0),params)
        try:
            idx=np.ascontiguousarray(b.order.reshape(n,-1)[:,6:10].ravel(),dtype='uint32')
            t=np.zeros((len(b.order),7),'f4')
            t[:,6]=1.
            checkpoints=np.zeros(len(x),bool)
            for w in case['windows']:
                a=w["end"]*8
                checkpoints[max(0,a-32):a+33]=True
            pulses=np.zeros((len(x),n,3,2))
            poses=[b.read()[:,:6].copy()]
            for tick,z in enumerate(x[1:],1):
                links=np.broadcast_to(z,(n,*z.shape))
                pads=links[:,:4].copy()
                pads[:,:,:3]+=b.offset[:,None,:]
                t[idx]=pads.reshape(-1,7)
                b.body.set_kinematic_targets(t,idx)
                b.step(links)
                if not checkpoints[tick]:
                    poses.append(b.read()[:,:6].copy())
                    continue
                rows,pts=b.sim.get_contact_report()[:2]
                for contact in rows:
                    if not contact.num_contact_data:continue
                    lane,u=b.lookup[contact.collider0]
                    other,v=b.lookup[contact.collider1]
                    if other!=lane:raise ValueError("Nonisolated screening cells")
                    if u>v:u,v=v,u
                    if not (3<=u<=5 and 6<=v<=9):continue
                    for m in range(contact.contact_data_offset,contact.contact_data_offset+contact.num_contact_data):
                        dx,dy,dz=pts[m].impulse
                        impulse=(dx*dx+dy*dy+dz*dz)**.5
                        if impulse>1e-7:pulses[tick,lane,u-3,(v-6)//2]+=impulse
                poses.append(b.read()[:,:6].copy())
            p=np.stack(poses).astype(float)
            stroke=strokes(p)
            np.savez_compressed(out/"screen.npz",stroke=stroke,contact_mask=checkpoints,impulses=pulses,xyz=p[:,:,:3,:3])
        finally:b.close()
