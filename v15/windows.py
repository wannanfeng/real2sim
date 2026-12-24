"""Translate registered sensor windows to one physically meaningful event vocabulary."""
from dataclasses import dataclass,asdict
from functools import lru_cache
from contextlib import nullcontext
import numpy as np
from experiments.io import load,plain,digest,sha
from v11 import hang,press,strict,watch
from v11.worker import adapter
from v12 import tracking
from v13.contact import _source
from v14.geometry import fingers

@dataclass(frozen=True)
class Window:
    name:str
    obj:int
    arm:int
    part:str
    close:tuple
    carry:tuple
    release:tuple
    expect:str
    container:int|None=None

@lru_cache(maxsize=16)
def events(task,ep):
    case=adapter(task).case(ep)
    windows=case['windows']
    result=[]
    if task==39:
        ann=load(watch.source(ep)/'annotations.json')
        bins={**ann['other_target_bins'],**ann['target_bins']}
        for w,a in zip(windows,ann['events'],strict=True):
            if w['id']!=a['id'] or w['object']!=watch.NAMES[a['object']]:raise ValueError('Unaligned attempt')
            i=a['object']
            result.append(Window(a['id'],i,a['side'],a['expected_part'],tuple(a['close']),tuple(a['carry'] or ()),
                tuple(a['release']),'miss' if a['outcome']=='failed' else 'transport',bins.get(str(i))))
    elif task==5:
        # Registered closure and release labels from v12.interaction.mugs.
        by={(w['object'],w['id'].split('_')[-1]):w for w in windows}
        for i,(load_frame,end,release) in enumerate([(123,210,(227,244)),(426,529,(574,600)),(735,843,(913,936))]):
            grasp=by[hang.NAMES[i],'grasp']
            result.append(Window(grasp['id'],i,int(grasp['arm']=='right'),'wall' if i else 'post',
                (grasp['start'],load_frame),(load_frame,end),release,'transport'))
    elif task==17:
        for w in windows:
            p=w['peak_frame']
            result.append(Window(w['id'],w['button'],int(w['arm']=='right'),'cap',
                (w['start'],p),(),(p,w['end']),'press'))
    else:raise ValueError('Missing event adapter')
    return tuple(result)

@lru_cache(maxsize=12)
def measurement(task,ep):
    case=adapter(task).case(ep)
    with (hang._modules() if task==5 else nullcontext()):
        q,m,_,travel=_source(task,ep,case)
    if not np.array_equal(q,strict.source(case['obs'])):raise ValueError('Mismatched state')
    return q,m,travel

def first_closures(task,ep):
    q,m,travel=measurement(task,ep)
    seen=set()
    result={}
    for w in events(task,ep):
        if w.obj in seen:continue
        seen.add(w.obj)
        # A later recovery is a constraint on the dynamic response, never a fresh reset.
        if w.expect!='transport' or w.part not in ('wall','post','body','case'):continue
        lo,hi=w.close
        j=w.arm
        gap=q[lo:hi+1,j*7+6]*2000.*travel
        frame=lo+int(np.argmin(gap))
        mid=m[frame,2*j:2*j+2,:3,3].mean(0)*1000.
        r=m[frame,2*j,:3,:3]
        axis=r[:2,0]/max(1.e-8,np.linalg.norm(r[:2,0]))
        tip=fingers()[j*2][0][:,2].max()*1000.
        surface=mid+r[:,2]*(float(tip)-1.)
        result[w.obj]=dict(window=w,frame=frame,center=mid,tip=surface,axis=axis,
            tangent=np.array([-axis[1],axis[0]]),gap=float(gap.min()),inspection_width_mm=float(travel*2000.))
    return result

def evidence(task,ep):
    case=adapter(task).case(ep)
    q,m,travel=measurement(task,ep)
    records=[]
    with np.load(case['obs'],allow_pickle=False) as z:
        for w in events(task,ep):
            a,b=w.close
            if not 0<=a<=b<len(q):raise ValueError('Invalid window')
            ix=slice(7*w.arm,7*w.arm+7)
            obs=q[a:b+1,ix]
            readings={}
            for key in ['a','v','e']:
                if key not in z:continue
                data=z[key][a:b+1,ix].astype(float)
                if not np.isfinite(data).all():raise ValueError('Non-finite telemetry')
                readings[key]=dict(rms=np.sqrt(np.mean(data**2,axis=0)),
                    end=data[-1],peak_frame=(np.argmax(np.abs(data),axis=0)+a))
                if key=='a' and data.shape==obs.shape:
                    readings[key]['follower_rms']=np.sqrt(np.mean((data-obs)**2,axis=0))
            records.append(dict(window=asdict(w),min_gap_mm=obs[:,6].min()*2000.*travel,readings=readings))
    return plain(dict(task=task,episode=ep,source=sha(case['obs']),state=strict.signature(q),attempts=records,
        fields={'a':'recorded command','v':'velocity','e':'effort'},driver='observation.state',
        use='Auxiliary channels document closure quality and timing. No channel modifies motion.'))
