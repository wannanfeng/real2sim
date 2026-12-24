"""Preserve each probe from start to finish and generate alternate commands outside the physics model."""
from base20 import *
from motion20 import commands
import copy
def variants():
    rec=load(HERE/'recipe.json')
    grip=dict(preload_mm=rec['preload_mm'])
    move=copy.deepcopy(rec);move['ik']['0']=move['ik']['0'][:2];move['ik']['1']=[]
    transfer=copy.deepcopy(rec);transfer['ik']['0']=transfer['ik']['0'][:2]
    return {'raw':('direct',None),'state':('measured',None),'grip':('replay',grip),
            'push':('replay',move),'pass':('replay',transfer),'final':('replay',rec)}
def controls():
    par=load(HERE/'world.json')
    return {'soft':('replay',dict(par,angular_stiffness=par['angular_stiffness']*.10)),
            'stiff':('replay',dict(par,angular_stiffness=par['angular_stiffness']*2.)),
            'skip':('skip',par),'open':('open',par)}
def sequence():
    q0,a=commands();t=np.linspace(0,1,91)[1:,None];v=t**3*(10-15*t+6*t*t)
    return np.vstack([a,a[-1]+v*(q0-a[-1]),np.tile(q0,(18,1))])
def reference(root):
    from simulate20 import solve
    for name,(mode,params) in controls().items():
        solve(root/name,mode,params=params)
    for name,(mode,recipe) in variants().items():
        if name=='final':continue
        solve(root/name,mode,recipe=recipe)
    solve(root/'home','home',custom=sequence())
