"""Measured-state search. No trial can be accepted on the basis of this module."""
from contextlib import contextmanager,ExitStack
from unittest.mock import patch
from experiments.io import load,write,sha
from v11 import strict,environment,priors
from v12 import assets
from v14 import cooking
import numpy as np
from . import geometry

@contextmanager
def engine(task,mod,ep):
    with ExitStack() as ctx:
        if task==17:
            from multidemo.press_data import digit_factory
            digits=mod.setup(ep)
            import press_env as e
            ctx.enter_context(patch.object(e,'digits',digit_factory(digits)))
            params=lambda model:dict(load(mod.CORE/'world.json'),**model)
        elif task==5:
            ctx.enter_context(mod._modules())
            import world as e
            params=mod._params
        elif task==39:
            mod.setup()
            import env39 as e
            from experiments.case_parts import split_geometry
            ctx.enter_context(patch.object(e,'Core',split_geometry(e,load(mod.source(ep)/'inertia.json'),slabs=4)))
            params=mod.settings
        else:raise ValueError('No grasp adapter')
        yield e,params

def run(task,mod,ep,out,settings):
    if settings.get("asset_only"):
        from .cooking import diagnose
        mod.setup()
        return diagnose(out)
    if task==17 and not settings.get("isolated"):
        from v14 import screen as panel
        with patch.object(panel.geometry,'apply',lambda e:geometry.apply(task,e)):
            return panel.run(ep,out,settings)
    case=mod.case(ep)
    candidates=settings['candidates']
    n=len(candidates)
    if not 1<=n<=18:raise ValueError('Invalid batch size')
    first=strict.FINGERS[task]
    sub=strict.STEPS[task]
    for env in candidates:
        environment.validate(task,ep,env)
        priors.validate(priors.catalogue(case),env['model'])
    from pxr import UsdPhysics as P
    q=strict.source(case['obs'])
    last=settings.get('end',len(q)-1)
    if type(last)!=int or not 0<=last<len(q):raise ValueError("Invalid screen prefix")
    if settings.get('isolated') and n!=1:raise ValueError('Only one scene per isolated check')
    scale=settings.get('scale',[0.]*n)
    if type(scale)!=list or len(scale)!=n:raise ValueError('Material vector mismatch')
    write(out/'inputs.json',dict(source=strict.signature(q),candidates=candidates,last=last,scale=scale,
        isolated=bool(settings.get('isolated'))))
    with engine(task,mod,ep) as (e,params):
        body0=e.Shape.body
        def body(self,name,m,*args,**kwargs):
            if name=='Floor':
                m=m.copy()
                m[2,3]+=candidates[self.i]['table_mm']*.001
            return body0(self,name,m,*args,**kwargs)
        def wrist(self,k,par):
            P.RigidBodyAPI(self.st.GetPrimAtPath(self.prefix+f'D{first+k:02d}')).CreateKinematicEnabledAttr(True)
        layouts=[np.asarray(env['layout'])+[0.,0.,env['table_mm'],0.] for env in candidates]
        pars=[params(env['model']) for env in candidates]
        _,x=strict.kinematics(q[:last+1],sub,pars[0]['offset'])
        inspect=settings.get('inspect',False)
        with geometry.apply(task,e,scale),patch.object(e.Shape,'wrist',wrist),patch.object(e.Shape,'body',body):
            b=e.Batch(layouts,np.repeat(x[:1],n,axis=0),pars,out/'construction.usdc' if inspect else None)
            try:
                if inspect:
                    write(out/'environment.json',candidates[0])
                    meshes=cooking.capture(b.st,b.sid.ToLongInt(),out)
                    write(out/assets.COOK,dict(meshes=meshes,construction_sha256=sha(out/'construction.usdc'),mass_kg=b.body.get_masses()[b.order].reshape(-1),task=task,episode=ep))
                idx=np.ascontiguousarray(b.order.reshape(n,-1)[:,first:first+4].ravel(),dtype='uint32')
                targets=np.zeros((len(b.order),7),'f4')
                targets[:,6]=1.
                p=[b.read().copy()]
                for step,z in enumerate(x[1:],1):
                    links=np.broadcast_to(z,(n,*z.shape))
                    pads=links[:,:4].copy()
                    pads[:,:,:3]+=b.offset[:,None,:]
                    targets[idx]=pads.reshape(-1,7)
                    b.body.set_kinematic_targets(targets,idx)
                    b.step(links)
                    if step%sub==0:p.append(b.read().copy())
                np.savez_compressed(out/'screen.npz',pose=np.stack(p))
            finally:b.close()
