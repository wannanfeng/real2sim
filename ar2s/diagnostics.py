"""Audit an action replay against the independent recorded response."""
from pathlib import Path
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from . import yam,robot
from .source import load,sha,vendor
from .station import profile


def signal_check(source,rows,inputs,hz):
    if (rows.shape!=source.shape or rows.dtype!=source.dtype or source.dtype!=np.float32
            or not np.array_equal(source,rows)):
        raise ValueError('Wrong source values, length, type or order')
    if (inputs.dtype!=rows.dtype or hz%30 or hz<30 or
            not np.array_equal(inputs,np.repeat(source[:,None,:],hz//30,axis=1))):
        raise ValueError('Modified input within a control interval')
    return dict(rows=len(rows),channels=14,changed_rows=0,substeps_checked=len(rows)*hz//30,
                source_sha256=hashlib.sha256(source.tobytes()).hexdigest())


def state_errors(real,sim,touching):
    # Both sets of FK are expressed in the same base, avoiding a base fit to the errors.
    tips=[yam.robot(z,[[0.,0.,0.],[0.,0.,0.]])[2] for z in (real,sim)]
    stats={}
    for j,arm in enumerate(('left','right')):
        s=slice(j*7,j*7+6)
        observed,solved=[x[arm] for x in tips]
        error=np.linalg.norm(observed[:,:3,3]-solved[:,:3,3],axis=-1)*1000
        degrees=np.rad2deg((Rotation.from_matrix(observed[:,:3,:3]).inv()*
                             Rotation.from_matrix(solved[:,:3,:3])).magnitude())
        gap=2000*robot.TRAVEL*np.abs(real[:,7*j+6]-sim[:,7*j+6])
        unloaded=~touching[:,j]
        stats[arm]=dict(tip_p95_mm=np.percentile(error,95),tip_peak_mm=error.max(),
                       worst_frame=int(error.argmax()),axis_angle_p95_deg=np.percentile(degrees,95),
                       jaw_p95_mm=np.percentile(gap,95),joint_rms_rad=np.sqrt(np.mean((real[:,s]-sim[:,s])**2)),
                       frames_without_pad_load=int(unloaded.sum()),
                       no_pad_contact_tip_p95_mm=np.percentile(error[unloaded],95) if unloaded.any() else None,
                       before_first_pad_contact_mm=np.percentile(error[:np.argmax(touching[:,j])],95)
                        if touching[:,j].any() and np.argmax(touching[:,j])>0 else None)
    return stats


def presses(meta,cfg,state,labels):
    def field(k):
        return next(iter(meta['goal'][k]['values'][0].values()))
    expected=[field('count_first')]*int(field('n_first'))+['confirm']+[field('count_second')]*int(field('n_second'))+['confirm']
    actual=[]
    levels={}
    for key in ('left','middle','confirm'):
        name=key+'_button'
        body=state[:,labels.index(name+'_root')]
        cap=state[:,labels.index(name+'_cap')]
        travel=-1000*np.sum((cap[:,:3]-body[:,:3])*Rotation.from_quat(body[:,3:]).as_matrix()[:,:,2],axis=1)
        down=False
        levels[key]=dict(max_mm=travel.max(),release_mm=travel[-1])
        for k,x in enumerate(travel):
            if not down and x>=2.7:
                actual.append((k,key))
                down=True
            elif down and x<=.8:
                down=False
    actual.sort()
    order=[key for _,key in actual]
    return dict(kind='simulated switch edges',goal=expected,observed=order,
                matched=order==expected and all(z['release_mm']<=.8 for z in levels.values()),
                levels=levels,scope='Local 2.7/0.8 mm hysteresis. No real switch-state annotations.')


def evaluate(data,run):
    meta=load(data/'episode.json')
    info=load(run/'construction.json')
    with np.load(data/'observed.npz',allow_pickle=False) as src:
        source,real=src['action'],src['q']
    with np.load(run/'states.npz',allow_pickle=False) as z, np.load(run/'steps.npz',allow_pickle=False) as w:
        hz=int(w['hz'])
        verify=signal_check(source,z['commands'],w['inputs'],hz)
        if meta['action_sha256']!=verify['source_sha256']:
            raise ValueError('Input digest mismatch')
        q,pose,steps=z['q'],z['pose'],w['pose']
        if not np.array_equal(pose,steps[:,-1]) or not np.isfinite(q).all() or not np.isfinite(steps).all():
            raise ValueError('Inconsistent states')
        if np.max(np.abs(z['fingers'][:,::2]-z['fingers'][:,1::2]))>.0002:
            raise ValueError('Slide coupling error')
    if info['profile']!=profile() or info['station']['q0']!=real[0].tolist():
        raise ValueError('Unregistered station or reset')
    labels=info['labels']
    hits=np.zeros((len(source)*hz//30,4,len(labels)),bool)
    with np.load(run/'contacts.npz',allow_pickle=False) as records:
        for k,a,b in zip(records['step'],records['a'],records['b']):
            if '/E000/D' in b:
                a,b=b,a
            if '/E000/D' in a and b.split('/')[-2] in labels:
                i=int(a.split('/')[-2][1:])
                hits[k,i,labels.index(b.split('/')[-2])]=True
    touching=hits.reshape(len(real),hz//30,2,2,len(labels)).any(axis=(1,3,4))
    errors=state_errors(real,q,touching)
    summary={}
    for name,ids in info['objects'].items():
        contact=hits[:,:,ids].any(axis=2).reshape(len(hits),2,2)
        pair=contact.all(axis=2)
        z=pose[:,ids[0],2]
        d=np.linalg.norm(pose[:,ids[0],:3]-pose[:1,ids[0],:3],axis=1)
        summary[name]=dict(dual_contact_s=pair.sum(axis=0)/hz,peak_origin_rise_mm=1000*(z.max()-z[0]),
                           max_3d_displacement_mm=1000*d.max(),terminal_origin_m=pose[-1,ids[0],:3])
    goal=presses(meta,info['configuration'],steps.reshape(-1,len(labels),7),labels) if meta['task']==17 else None
    return dict(task=meta['task'],episode=meta['episode'],input=verify,tracking=errors,objects=summary,
                press_diagnostic=goal,
                scope='Tracking diagnostics only. See verdict.json for acceptance and CRF. '
                      'No pad contact refers to the simulator only. The real hardware may still be in contact.')


def pins():
    root=Path(__file__).resolve().parent
    return {p.name:sha(p) for p in sorted(root.glob('*')) if p.suffix in ('.py','.json')}
