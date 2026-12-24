"""Offline demonstration mapping. No object states as outputs."""
from base39 import *
from policy17 import adjust
from arm21 import forward,drive,LIMITS
def targets(cfg):
    d=obs(); q=d['q']; a=d['a'][:-1].copy()
    if cfg.get('mode')!='action':
        if cfg.get('mode')=='follower':a=q[1:].copy()
        else:
            ix=[i for i in range(14) if i%7!=6]
            a[:,ix]=q[1:,ix]
    if 'preload_mm' in cfg:
        # Reduce excess compression in a passive position servo using measured opening.
        sel=[6,13];pre=cfg['preload_mm']
        g=q[1:,sel]
        a[:,sel]=np.maximum(d['a'][:-1,sel],g-pre/93.9)
        if cfg.get('release_at_state',False):a[:,sel]=np.minimum(a[:,sel],g)
    for side,knots in cfg.get('robot',[]):adjust(a,side,knots)
    return q[0],a

def back_home(commands,q0,n=105):
    """Return only after the recorded frames, as a separate labeled extension."""
    u=np.linspace(0,1,n+1)[1:,None];s=u**3*(10-15*u+6*u*u)
    return np.concatenate([commands,commands[-1]+s*(q0-commands[-1])])
