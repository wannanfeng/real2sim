from pathlib import Path
from experiments.io import load,write,sha,plain,digest

def implementation():
    base=Path(__file__).resolve().parent
    return {"cook-plan.json":sha(base/"cook-plan.json")}|{p.name:sha(p) for p in sorted(base.glob('*.py')) if p.stem.startswith(('construction','geometry','screen','cooking','contact','adapters','audit','sweep','worker'))}

from v11 import strict,environment,priors
from v12 import assets
from v13 import solver
from v14 import cooking
from . import adapters,audit
from unittest.mock import patch

BUILD={'geometry':'sdk-partition-yam-v1'}
DEFAULT={'build':BUILD,'solver':{}}

def validate(task,recipe):
    if (task not in strict.FINGERS or type(recipe)!=dict or set(recipe)!={'build','solver'} or not isinstance(recipe['build'],dict) or set(recipe['build'])-{'geometry','pad_scale'} or recipe['build'].get('geometry')!=BUILD['geometry'] or type(recipe['build'].get('pad_scale',0)) not in (int,float) or recipe['build'].get('pad_scale',0) not in (0,.5,1.,2.,4.)):
        raise ValueError('Only source-derived construction and registered solver budgets are allowed')
    solver.validate(task,recipe['solver'])

def measure(task,mod,ep,run,env,recipe):
    validate(task,recipe)
    with adapters.measurement(task),audit.registered(task,ep,run,env):
        return strict.measure(task,mod,ep,run,env['model'])

def readback(task,ep,run,recipe):
    validate(task,recipe)
    if not (run/'finger-rays.json').exists():raise ValueError('No measured active finger surfaces')
    data=solver.readback(task,run,recipe['solver'])
    from pxr import Usd,UsdPhysics as P
    import numpy as np
    st=Usd.Stage.Open(str(run/'construction.usdc'))
    k=float(recipe['build'].get('pad_scale',0.))
    p=load(run/('recipe.json' if task==39 else 'config.json'))['params']
    stiffness=k*float(p['pad_spring'])
    damping=float(2*np.sqrt(stiffness*.034))
    marked=set()
    for collider in st.Traverse():
        if not collider.HasAPI(P.CollisionAPI):continue
        participant=collider.GetParent().GetName()
        finger=participant in {f'D{strict.FINGERS[task]+j:02d}' for j in range(4)}
        mat,=collider.GetRelationship('material:binding:physics').GetTargets()
        material=st.GetPrimAtPath(mat)
        for key,ref in [('Stiffness',stiffness),('Damping',damping)]:
            attr=material.GetAttribute('physxMaterial:compliantContact'+key)
            if not np.isclose(float(attr.Get() or 0.) if attr else 0.,ref if finger else 0.,rtol=1e-5):
                raise ValueError('Unverified pressure law '+participant+' '+key)
        acc=material.GetAttribute('physxMaterial:compliantContactAccelerationSpring')
        if acc and acc.Get():raise ValueError('Unregistered acceleration-based contact')
        if finger:marked.add(participant)
    if len(marked)!=4:raise ValueError('Expected four pads')
    return dict(data,pad_spring_N_m=stiffness,pad_damping_Ns_m=damping,mode='passive' if k else 'rigid')

def solve(task,mod,ep,out,env,recipe):
    validate(task,recipe)
    environment.validate(task,ep,env)
    priors.validate(priors.catalogue(mod.case(ep)),env['model'])
    write(out/'environment.json',env)
    write(out/'construction.json',recipe)
    with patch.object(assets,'capture',cooking.capture),assets.capture_run(task,ep,out),solver.apply(task,recipe['solver']),adapters.construct(task,ep,out,recipe['build'].get('pad_scale',0.)):
        mod.solve(ep,out,env['model'])
    write(out/'active.json',readback(task,ep,out,recipe))
    return measure(task,mod,ep,out,env,recipe)
