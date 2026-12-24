"""Measured robot-only forward pass. All coordinates are metric and share the original clock."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.io import plain,sha
from v11 import strict
from v11.worker import adapter
from v15 import windows

def norm(x):
    return np.linalg.norm(x,axis=-1)

def excursion(rot):
    angular=Rotation.from_matrix(rot)
    return np.rad2deg((angular[0].inv()*angular).magnitude())

def closure(gap,effort,velocity,bounds):
    """Find a load-compatible jaw slowdown. The load signal is not a force sensor."""
    a,b=bounds
    if not 0<=a<=b<len(gap):raise ValueError('Bad acquisition bounds')
    if any(x.shape!=gap.shape or not np.isfinite(x).all() for x in [gap,effort,velocity]):
        raise ValueError('Missing or invalid jaw samples')
    lo=max(0,a-12)
    g=gap[lo:b+1]
    tail=float(np.median(g[-min(4,len(g)):]))
    dg=np.diff(g,prepend=g[0])
    speed=max(.5,float(-np.min(dg)))
    # Use the last closure into the plateau. Earlier false starts are retained
    # in the approach sweep, including a second descent on a partially open hand.
    closing=np.flatnonzero(dg<-.24*speed)
    if not len(closing):return dict(onset=a,load=b,arrest=b,signal='unresolved',gap_mm=tail)
    k=closing[-1]
    active=np.flatnonzero(dg[:k+1]<-.24*speed)
    run=np.flatnonzero(np.diff(active)>3)
    start=int(active[run[-1]+1] if len(run) else active[0])
    lim=max(1.,.66*speed)
    arrest=next((i for i in range(max(start,k-3),len(g)) if abs(g[i]-tail)<=lim and
                 (i==len(g)-1 or abs(dg[i+1])<.54*speed)),int(k))
    prior=np.abs(effort[max(0,lo+start-15):max(0,lo+arrest-4)])
    ref=float(np.median(prior)) if len(prior) else 0.
    mad=float(np.median(abs(prior-ref))) if len(prior) else 0.
    gate=ref+max(.12,3.*mad)
    region=range(max(start,arrest-4),min(len(g),arrest+3))
    evidence=[i for i in region if abs(effort[lo+i])>gate and abs(g[i]-tail)<=1.6*speed]
    load=evidence[0] if evidence else arrest
    return dict(onset=lo+start,load=int(lo+load),arrest=int(lo+arrest),gap_mm=tail,
                signal='load and aperture' if evidence else 'aperture only',load_threshold=gate,
                load_sample=float(effort[lo+load]),velocity_at_arrest=float(velocity[lo+arrest]))

def chart(gap,pose):
    """One row per recorded interval, including simultaneous rotation and closure."""
    r=Rotation.from_matrix(pose[:,:3,:3])
    translation=norm(np.diff(pose[:,:3,3],axis=0))*1000.
    angle=np.rad2deg((r[:-1].inv()*r[1:]).magnitude())
    return dict(translation_mm=np.r_[0.,translation],rotation_deg=np.r_[0.,angle],
                aperture_mm=gap,delta_aperture_mm=np.diff(gap,prepend=gap[0]))

@dataclass
class Replay:
    q:np.ndarray
    transforms:np.ndarray
    travel:float
    channels:list
    events:list
    source:str
    def summary(self):
        return plain(dict(clock_hz=30,frames=len(self.q),arms=['left','right'],source=self.source,
                          command_sha256=strict.signature(self.q),events=self.events,
                          usage='Empty workspace. Measured FK and gripper evidence define search windows only.'))

@lru_cache(maxsize=8)
def replay(task,ep):
    source=adapter(task).case(ep)['obs']
    q,mat,travel=windows.measurement(task,ep)
    if mat.shape!=(len(q),20,4,4) or not np.isfinite(mat).all():raise ValueError('Missing robot transforms')
    with np.load(source,allow_pickle=False) as z:
        packed={k:z[k].astype(float) for k in ('q','a','v','e')}
    if any(x.shape!=q.shape or not np.isfinite(x).all() for x in packed.values()) or not np.array_equal(q,packed['q']):
        raise ValueError('Wrong telemetry clock')
    arms=[]
    for j in range(2):
        pair=mat[:,2*j:2*j+2]
        gap=2000.*travel*q[:,7*j+6]
        if not np.allclose(norm(pair[:,1,:3,3]-pair[:,0,:3,3])*1000-5.4,gap,rtol=0,atol=.01):
            raise ValueError('Measured jaw spacing and FK disagree')
        tip=pair[:,0].copy()
        tip[:,:3,3]=pair[:,:,:3,3].mean(1)+.013*tip[:,:3,2]
        ch=chart(gap,tip)
        ch.update(tip_mm=tip[:,:3,3]*1000.,axis=tip[:,:3,0],approach=tip[:,:3,2])
        arms.append(ch)
    rec=[]
    for w in windows.events(task,ep):
        i=w.arm*7+6
        arm=arms[w.arm]
        if w.expect=='press':
            f=w.close[1]
            data=dict(load=f,arrest=f,onset=w.close[0],signal='registered press peak',gap_mm=arm['aperture_mm'][f])
        else:
            data=closure(arm['aperture_mm'],packed['e'][:,i],packed['v'][:,i],w.close)
        k=data['load']
        end=min(len(q)-1,(w.carry or w.close)[1])
        span=slice(min(k,end),end+1)
        data.update(name=w.name,object=w.obj,part=w.part,expect=w.expect,arm=w.arm,
            tip_mm=arm['tip_mm'][k],jaw_axis=arm['axis'][k],approach_axis=arm['approach'][k],
            arm_travel_mm=np.sum(arm['translation_mm'][min(k,end)+1:end+1]),
            yaw_free_rotation_deg=float(np.max(excursion(mat[span,2*w.arm,:3,:3]))),
            peak_rise_mm=float(np.max(arm['tip_mm'][span,2])-arm['tip_mm'][min(k,end),2]),
            measured_gap_mm=arm['aperture_mm'][k],command_gap_mm=2000.*travel*packed['a'][k,i],
            measured_arms_mm=[x['tip_mm'][k] for x in arms])
        rec.append(plain(data))
    return Replay(q,mat,travel,arms,rec,sha(source))
