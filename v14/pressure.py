"""Bound the common support using the locked pad sweep and all load intervals."""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from experiments.io import load,plain,digest,sha
from v11 import strict,press,priors,fit_press,environment
from v12 import pose,asset_geometry
from v13 import calibration,support_search
from . import geometry

@lru_cache(maxsize=1)
def dome():
    # Upper external skin of the same compound submitted to PhysX.
    triangles=asset_geometry.surface([x.astype(float)*1000 for x,_ in geometry.parts(3)])
    box=np.array([[-40.,-40.,20.],[40.,40.,42.]])
    upper=asset_geometry._raster(triangles,2,box,400)[1].reshape(400,400)
    return upper

def clearances(v,xy):
    if not len(v):return np.full(len(xy),80.)
    # Select support candidates with a power distance, then score the actual skin.
    cloud=v.copy()
    cloud[:,2]=np.sqrt(2.*77.*(cloud[:,2]-cloud[:,2].min()))
    ids=cKDTree(cloud).query(np.c_[xy,np.zeros(len(xy))],k=min(12,len(v)))[1].reshape(len(xy),-1)
    best=v[ids]
    px=((best[:,:,:2]-xy[:,None]+40.)*5.).astype(int)
    z=dome()[px[:,:,1].clip(0,399),px[:,:,0].clip(0,399)]
    return np.minimum(80.,(best[:,:,2]-z).min(1))

def cloud(f,pts,center,side):
    acc=[]
    for i in range(side*2,side*2+2):
        for mat in f[:,i]:
            tr=mat[:3,3]*1000.-np.r_[center,0.]
            if tr[2]>78 or np.linalg.norm(tr[:2])>125:continue
            z=pts[i]@mat[:3,:3].T+tr
            z=z[(z[:,2]<56.)&(np.abs(z[:,:2]).max(axis=1)<53.)]
            if len(z):acc.append(z)
    return np.vstack(acc) if acc else np.empty((0,3))

@lru_cache(maxsize=12)
def scan(ep):
    press.setup(ep)
    from arm21 import forward
    case=press.case(ep)
    q=strict.interpolate(strict.source(case['obs']),8)
    frames=np.concatenate([forward(q[j:j+512],case['fixed']['offset'])[1][:,:4] for j in range(0,len(q),512)])
    tips=[]
    for v,_ in geometry.fingers():
        v=v.astype(float)*1000
        v=v[v[:,2]>0]
        v=v[np.argsort(-v[:,2])]
        tips.append(v[np.unique(np.round(v/1.2),axis=0,return_index=True)[1]])
    g=fit_press._grid(.5)
    layout=np.array(environment.baseline(17,ep))
    out=[]
    for row in case['windows']:
        lo,hi,peak,k=row['start'],row['end'],row['peak_frame'],row['button']
        side=int(row['arm']=='right')
        def sample(a,b,step=1):
            f=frames[max(a,lo)*8:min(hi*8+1,b*8+1):step]
            return clearances(cloud(f,tips,layout[k,:2],side),g)
        out.append([sample(peak-6,peak+6,4),sample(lo,peak-7,8),sample(peak+7,hi,8),
                    sample(hi-1,hi,4)])
    return case,layout,g,np.asarray(out)

def hypotheses(ep,config,prior,number=18):
    case,base,g,gaps=scan(ep)
    fit=config['calibration']
    cams,levels,_=calibration._resolve(17,ep,fit)
    marks=calibration.sources(17,ep)[1]
    ids=np.array([w['button'] for w in case['windows']])
    fixed=case['fixed']
    env=config['environment']
    model=deepcopy(env["model"])
    # Use the force analogue as a common prior, never as a measured coefficient.
    if model==priors.default(prior):
        for key,value in fit_press.SPRING.items():
            if not prior['parameters'][key]['locked']:model[key]=value
    try:priors.validate(prior,model)
    except ValueError:model=deepcopy(env["model"])
    bank=[]
    for h in np.arange(.5,fit_press.HEIGHT_MM+.01,.125):
        if pose._plane(levels,h)['status']!='pass':continue
        scores=[]
        for i in range(3):
            good=support_search._feasible(cams,marks,base,i,h,g)
            if not good.any():break
            hits=ids==i
            if hits.any():
                near,early,late,last=(h-gaps[hits]).transpose(1,0,2)
                lower=(fixed['threshold_mm']+.12-near).clip(0).max(0)
                over=(near-fixed['stroke_mm']+.35).clip(0).max(0)
                held=(last+.04).clip(0).max(0)
                stray=(np.maximum(early,late)-.12).clip(0)
                loss=lower**2+over**2+held**2+.07*stray.max(0)**2+.001*np.mean((near-3.6)**2,0)
            else:loss=np.zeros(len(g))
            scores.append(np.where(good,loss+.000045*(g*g).sum(1),np.inf))
        if len(scores)==3:
            values=np.vstack(scores)
            bank.append((float(values.min(1).sum()),float(h),values))
    if not bank:return []
    # Diversity is measured in the most constrained asset's reset parameters.
    bank.sort(key=lambda r:r[0])
    order=sorted(range(3),key=lambda k:-(ids==k).sum())
    primary=order[0]
    selections=[]
    for _,h,cost in bank:
        x=cost[primary]
        for idx in np.argsort(x)[:36]:
            choose=cost.argmin(1)
            choose[primary]=idx
            if np.isfinite(x[idx]):
                selections.append((float(cost[np.arange(3),choose].sum()),h,choose))
    result=[]
    for distance in (2.1,1.,.4):
        for value,h,choice in sorted(selections,key=lambda x:x[0]):
            offsets=g[choice]
            test=np.r_[offsets[primary],h*4]
            if any(np.linalg.norm(test-v[0])<distance for v in result):continue
            e=deepcopy(env)
            e.update(layout=base.tolist(),table_mm=h,model=model,
                     evidence='F0 camera support and joint sweep against the submitted shell. Common material prior and separate approach, load and release intervals.')
            for i in range(3):e['layout'][i][:2]=(base[i,:2]+offsets[i]).round(5).tolist()
            if calibration.evaluate(17,ep,e,fit)['status']!='pass':continue
            result.append((test,plain(e)))
            if len(result)>=number:break
        if len(result)>=number:break
    return [e for _,e in result]

def assess(ep,folder):
    """Separate repeated contact, target travel, relaxation and off-peak interference."""
    case=press.case(ep)
    cfg=case['fixed']
    windows=case['windows']
    data=load(folder/'inputs.json')
    if data['source']!=strict.signature(strict.source(case['obs'])):raise ValueError("Invalid sweep motion")
    with np.load(folder/'screen.npz',allow_pickle=False) as file:
        stroke,xyz,mask,pulse=(file[k] for k in ('stroke','xyz','contact_mask','impulses'))
    if not all(np.isfinite(z).all() for z in (stroke,xyz,pulse)):raise ValueError("Broken screen")
    results=[]
    for j,env in enumerate(data['candidates']):
        x=stroke[:,j]
        drift=(np.linalg.norm(xyz[:,j]-xyz[:1,j],axis=-1)*1000.).max(0)
        loss=0.
        observations=[]
        previous=None
        for w in windows:
            k=w['button']
            a=max(0,(w['start']-1)*8+1)
            b=w['end']*8
            target=w['peak_frame']*8
            seg=x[a:b+1,k]
            peak=float(seg.max())
            margin=min(peak-cfg['threshold_mm'],cfg['stroke_mm']-peak)
            early=max(0.,float(x[a:max(a,target-64),k].max(initial=0.))-.023)
            release=abs(float(x[b,k]))
            gap=None
            if previous and previous['button']==k and previous['end']+1==w['start']:
                mid=previous['end']*8
                ix=np.arange(mid-32,mid+33)
                if not mask[ix].all():raise ValueError('Unmeasured candidate transition')
                touching=(pulse[ix,j,k,:].sum(-1)>1e-6)
                gap=int(np.diff(np.r_[-1,np.flatnonzero(touching),len(ix)]).max()-1)
                loss+=int(gap<12)*3.+.01*max(0,16-gap)
            loss+=3*(margin<0)+3*(release>cfg['release_mm'])+min(2.,max(0.,.15-margin)**2*5)
            loss+=min(1.,early*2.)+.2*release**2
            observations.append(dict(stage=w['id'],object=w['object'],k=k,peak=peak,end=release,
                early=early,free_before=gap,margin=margin))
            previous=w
        loss+=sum(min(5.,.05*min(d,3.)**2+max(0.,d-2.)**2) for d in drift)
        results.append(dict(environment=env,loss=float(loss),index=j,windows=observations,drift_mm=drift))
    return plain(sorted(results,key=lambda r:r['loss']))

def refine(ep,config,prior,ranked,n=18):
    """Use response errors to re-evaluate new stationary hypotheses, never a trajectory."""
    proposals=[]
    base=np.array(environment.baseline(17,ep))
    fit=config['calibration']
    for parent in ranked[:3]:
        windows=parent['windows']
        lo=min(w['peak'] for w in windows)
        upper=max(w['peak'] for w in windows)
        target=press.case(ep)['fixed']

        active=max(windows,key=lambda w:max(-w['margin'],w['end'],w['early'],float(w['free_before'] is not None and w['free_before']<12)))
        k=active['k'] if parent['loss']>.5 else min(windows,key=lambda q:q['margin'])['k']
        e=parent['environment']
        change=min(target['threshold_mm']+.08-lo,target['stroke_mm']-.2-upper)
        if active['free_before'] is not None and active['free_before']<12:
            change=max(change,-max(.055,active['end']+.03))
        change=np.clip(change,-.6,.6)
        # One-millimetre axial and diagonal neighbours resolve initial
        # edge grazing independently of the vertical press reserve.
        for dx,dy,extra in [(-1,-.5,.025),(1,-.5,.025),(-1,0,.025),(0,-1,0),(0,1,0),(1,0,0),
                            (0,0,0),(-.5,0,-.04),(0,0,-.08),(0,0,.09)]:
            p=deepcopy(e)
            p['table_mm']=round(e['table_mm']+float(change)+extra,3)
            p['layout'][k][0]+=dx
            p['layout'][k][1]+=dy
            p['evidence']='Common support update from minimum trigger margin, independent contact gaps and F0-visible reset bounds.'
            if np.linalg.norm(np.array(p['layout'][k][:2])-base[k,:2])>fit_press.RADIUS_MM:continue
            if calibration.evaluate(17,ep,p,fit)['status']!='pass':continue
            proposals.append((parent['index'],p))
    # Round robin over different loss minima.
    groups={}
    for key,p in proposals:groups.setdefault(key,[]).append(p)
    result=[]
    seen={digest([r['environment']['layout'],r['environment']['table_mm']]) for r in ranked}
    for i in range(10):
        for group in groups.values():
            if i>=len(group):continue
            p=group[i];key=digest([p['layout'],p['table_mm']])
            if key in seen:continue
            seen.add(key);result.append(p)
            if len(result)==n:return result
    return result

def redistribute(ep,config,ranked,number=18):
    """Correct signed errors independently per asset, retaining a single tabletop."""
    case,base,g,gaps=scan(ep)
    fit=config['calibration']
    cams,levels,_=calibration._resolve(17,ep,fit)
    marks=calibration.sources(17,ep)[1]
    ids=np.asarray([w['button'] for w in case['windows']])
    fixed=case['fixed']
    tree=cKDTree(g)
    options=[]
    for row in ranked[:4]:
        old=row['environment']
        oldh=old['table_mm']
        offsets=np.asarray(old['layout'])[:3,:2]-base[:3,:2]
        _,indices=tree.query(offsets)
        oldg=gaps[np.arange(len(ids)),:,indices[ids]]
        observed=np.array([a['peak'] for a in row['windows']])
        observed_end=np.array([a['end'] for a in row['windows']])
        for dh in (0.,-.125,.125,-.375,.375,-.75,.75):
            h=round(oldh+dh,4)
            if pose._plane(levels,h)['status']!='pass':continue
            updated=deepcopy(old)
            updated['table_mm']=h
            updated['evidence']='Signed per-event PhysX residuals transported across nearby static poses using only changes in measured pad clearance. One layout for the entire recording.'
            losses=[]
            for k in range(3):
                use=ids==k
                if not use.any():continue
                ok=support_search._feasible(cams,marks,base,k,h,g)
                if not ok.any():break
                delta=oldg[use,:,None]-gaps[use]+dh
                peaks=observed[use,None]+delta[:,0]
                last=observed_end[use,None]+delta[:,3]
                under=(fixed['threshold_mm']+.16-peaks).clip(0)
                over=(peaks-fixed['stroke_mm']+.25).clip(0)
                dwell=(last-.2).clip(0)
                lost=((peaks<fixed['threshold_mm'])|(peaks>fixed['stroke_mm'])|(last>fixed['release_mm'])).sum(0)
                distance=np.linalg.norm(g-offsets[k],axis=1)
                cost=lost+np.mean(under**2+over**2+dwell**2,0)+.0008*distance**2
                ix=int(np.argmin(np.where(ok,cost,np.inf)))
                updated['layout'][k][:2]=(base[k,:2]+g[ix]).round(5).tolist()
                losses.append(float(cost[ix]))
            else:
                if calibration.evaluate(17,ep,updated,fit)['status']=='pass':
                    options.append((sum(losses)+.1*abs(dh),updated))
    seen={digest([r['environment']['layout'],r['environment']['table_mm']]) for r in ranked}
    result=[]
    for _,o in sorted(options,key=lambda x:x[0]):
        tag=digest([o['layout'],o['table_mm']])
        if tag not in seen:result.append(o);seen.add(tag)
    return result[:number]
