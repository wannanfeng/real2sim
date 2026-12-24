"""Calibration-only operator over first contacts, repeated actions and collateral motion."""
from functools import lru_cache
from copy import deepcopy
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.io import load,plain,digest
from v11 import environment,hang,strict
from v12 import pose,interaction,tracking
from v13 import calibration
from . import windows

@lru_cache(maxsize=8)
def shell(task,i):
    if task==5:
        with hang._modules():
            from common import mesh
            v,t,c,s=mesh(i)
            return v[t[s[t[:,0]]==(1 if i==0 else 0)]]
    raise ValueError("No registered thin section")

def section(tri,z):
    a=tri.reshape(-1,3)
    b=np.roll(tri,1,1).reshape(-1,3)
    mask=(a[:,2]<z)&(b[:,2]>=z)
    a,b=a[mask],b[mask]
    if len(a)<3:raise ValueError('No local section at the recorded grip')
    return a+(b-a)*((z-a[:,2])/(b[:,2]-a[:,2]))[:,None]

def constrain(point,origin,mark,cam,h):
    """Project a candidate into the intersection of source XY and overhead disks."""
    xy=np.asarray(point,dtype=float)
    z=h+origin[2]+mark['local_z']
    ref=cam.plane(np.asarray(mark['uv']),z)[0,:2] if mark.get('uv') is not None else np.array(origin[:2])
    for _ in range(3):
        for center,radius in ((np.array(origin[:2]),19.9),(ref,11.8)):
            v=xy-center
            xy=center+v*min(1.,radius/max(1.e-8,np.linalg.norm(v)))
        if mark.get('uv') is not None:
            err=np.linalg.norm(cam.project(np.r_[xy,z])[0]-mark['uv'])
            if err>3.95:xy=ref+(xy-ref)*(3.9/err)
    return xy

def estimate(task,ep,config,h,fraction=1.,side_shift=0.,angle=0.,axis_shift=0.):
    """Fit stationary frames only, using FK and F0 before the first relevant action."""
    cams,levels,_=calibration._resolve(task,ep,config['calibration'])
    base=environment.baseline(task,ep)
    marks=calibration.sources(task,ep)[1]
    if pose._plane(levels,h)['status']!='pass':raise ValueError('Height outside camera support')
    e=deepcopy(config['environment'])
    e['table_mm']=float(h)
    registered=calibration._register(task,cams,marks,base,e['layout'],h)
    seen=windows.first_closures(task,ep)
    for i,j in seen.items():
        row=base[i]
        part=j['window'].part
        direction=j['axis']
        target=j['tip'][:2].copy()
        delta=np.array(row[:2])-target
        if part=='wall':
            xyz=section(shell(task,i),float(j['tip'][2]-h))
            radius=np.median(np.linalg.norm(xyz[:,:2],axis=1))
            sign=1 if delta@direction>=0 else -1
            normal=sign*direction
            # The target is the near wall, not the center of the whole cup.
            aim=normal+delta/max(1.e-6,np.linalg.norm(delta))
            target+=radius*aim/max(1.e-6,np.linalg.norm(aim))
        elif part!='post':
            target=.5*(target+j['center'][:2])
        target+=side_shift*j['tangent']+axis_shift*direction
        blended=row[:2]+fraction*(target-row[:2])
        xy=constrain(blended,row,marks[i],cams['overhead'],h)
        e['layout'][i][:2]=np.round(xy,5).tolist()
        if marks[i].get('missing'):continue
        # Prefer a yaw that never loses the independent overhead landmark.
        if part in ('post','wall','case'):
            options=[row[3],registered[i][3],row[3]+angle,registered[i][3]+angle]
            def loss(yaw):
                rot=Rotation.from_euler('z',yaw,degrees=True).as_matrix()
                diag=pose._metrics(marks[i],cams,np.r_[xy,h+row[2]],rot,i,None)
                return max(0.,diag.get('feature_px',0.)-5.8)**2+max(0.,diag.get('yaw_error_deg',0.)-9.5)**2+.015*(yaw-row[3]-angle)**2
            e['layout'][i][3]=float(min(options,key=loss))
    e['evidence']='F0 support and projected centroids constrained by the first measured pad closure. Later attempts constrain outcomes only.'
    return environment.validate(task,ep,e)

def proposals(task,ep,c):
    if not c['calibration'].get('validated'):return []
    cams,levels,fit=calibration._resolve(task,ep,c['calibration'])
    heights=[float(z) for z in np.arange(0.,environment.LIMITS[task][1]+.01,.25) if pose._plane(levels,z)['status']=='pass']
    if not heights:return []
    upper=max(heights)
    zref=min(heights,key=lambda x:abs(x-fit['desk']['height_mm']))
    aimed=windows.first_closures(task,ep)
    # A vertical grip at a support tip cannot engage if that tip stays fully below the pads.
    high=[x['tip'][2]-shell(task,i)[:,:,2].max() for i,x in aimed.items() if x['window'].part=='post']
    levels=sorted(set([min(heights,key=lambda z:abs(z-upper*.95)),upper] if high else [min(heights),zref,upper*.6]))
    if high:levels=levels[::-1]
    options=[]
    for h in levels:
        for fraction,side,yaw,scale in [(1.,0.,0.,0.),(.8,0.,2.,2.),(.45,0.,0.,1.),(.9,-4.,3.,0.),(.8,0.,0.,0.),(1.,4.,-3.,2.)]:
            env=estimate(task,ep,c,h,fraction,side,yaw)
            options.append(dict(environment=env,scale=scale))
    return options

def delta_score(poses,hand,event):
    """Framewise transport proxy used only to shortlist trials, never as contact proof."""
    k=event.obj
    lo,hi=event.carry or event.close
    x=poses[lo:hi+1,k]
    pos=1000*x[:,:3]
    before=poses[max(0,event.close[0]-1),k,:3]*1000
    lift=float((pos[:,2]-before[2]).max())
    if event.expect=='miss':
        return dict(lift_mm=lift,credit=float(lift<20.),loss=float(max(0.,lift-20.)/20.))
    row=hand[lo:hi+1,2*event.arm:2*event.arm+2]
    axis=row[:,0,:3,:3]
    mid=row[:,:,:3,3].mean(1)*1000.
    rel=np.einsum('ji,jik->jk',pos-mid,axis)
    drift=float(np.percentile(np.linalg.norm(rel-rel[:1],axis=1),95))
    rotation=Rotation.from_matrix(axis).inv()*Rotation.from_quat(x[:,3:])
    angle=float(np.degrees(np.percentile((rotation[0].inv()*rotation).magnitude(),95)))
    rise=float((mid[:,2]-mid[0,2]).max())
    loss=min(4.,abs(lift-rise)/max(20.,rise)) + min(2.,drift/25.) + min(1.,angle/30.)
    supported=lift>min(25.,max(10.,.45*rise)) and drift<15. and angle<25.
    return dict(lift_mm=lift,tcp_rise_mm=rise,relative_p95_mm=drift,relative_p95_deg=angle,credit=float(supported),loss=float(loss))

def assess(task,ep,folder,configs):
    source=load(folder/'inputs.json')
    q,m,_=windows.measurement(task,ep)
    if source['source']!=strict.signature(q) or source['last']!=len(q)-1:raise ValueError('Unexpected screen clock')
    with np.load(folder/'screen.npz',allow_pickle=False) as data:
        p=data['pose'].astype(float)
    if p.shape!=(len(q),len(configs),strict.BODIES[task],7) or not np.isfinite(p).all():raise ValueError('Incomplete search bank')
    out=[]
    events=windows.events(task,ep)
    for j,c in enumerate(configs):
        a=p[:,j]
        windows_seen={}
        objects={}
        loss=0.
        for w in events:
            d=delta_score(a,m,w)
            if w.container is not None and not any(x.obj==w.obj and x.close[0]>w.close[0] for x in events):
                inside=interaction.inside_bin(a[-10:],w.obj,int(w.container))
                d['retained']=float(np.mean(inside))
                d['loss']+=2.*(1.-d['retained'])
            before=a[:max(1,w.close[0]-6),w.obj,:3]
            if str(w.obj) not in objects:
                disturbance=float(np.linalg.norm(before-before[0],axis=1).max()*1000.)
                d.update(early_motion_mm=disturbance)
                d['loss']+=min(2.,max(0.,disturbance-6.)/10.)
            windows_seen[w.name]=d
            d['loss']+=2.*(1.-d['credit'])
            objects[str(w.obj)]=objects.get(str(w.obj),0.)+d['loss']
        loss=sum(objects.values())
        if task==5:
            from threading05 import threading
            for i,peg in enumerate((1,5),1):
                status=threading(a,i)['threaded'][:,peg-1]
                loss+=3.*(1.-status[-15:].mean())
            anchor=a[345,0]
            err=np.linalg.norm(anchor[:2]*1000-[588.,312.])
            yaw=Rotation.from_quat(anchor[3:]).as_euler('xyz',degrees=True)[2]
            score=min(3.,err/20.)+min(2.,abs((yaw-190.+180.)%360.-180.)/10.)
            loss+=score
            objects['0']+=score
        else:
            for i in range(8,11):
                loss+=min(6.,max(0.,np.linalg.norm(a[:,i,:2]-a[:1,i,:2],axis=1).max()*1000.-20.)/20.)
        overflow=max(0.,float(np.max(abs(a[:,:,:3])))-1.75)
        loss+=min(100.,overflow*10.)
        out.append(dict(candidate=c,index=j,loss=float(loss),windows=windows_seen,object_loss=objects,overflow_m=overflow))
    return plain(sorted(out,key=lambda r:r['loss']))

def refine(task,ep,config,rows,n=12):
    """Pool compatible initial transforms, then perturb in observed closure coordinates."""
    from scipy.stats import qmc
    if not rows:return []
    cams,levels,_=calibration._resolve(task,ep,config['calibration'])
    marks=calibration.sources(task,ep)[1]
    base=environment.baseline(task,ep)
    anchors=windows.first_closures(task,ep)
    keys={str(k) for k in anchors}
    if not keys:return []
    seen={digest([r['candidate']['environment']['layout'],r['candidate']['environment']['table_mm'],r['candidate']['scale']]) for r in rows}
    out=[]
    for j,point in enumerate(qmc.Halton(3*len(anchors)+1,scramble=False).random(n*3+1)[1:]):
        parent=rows[(j%3 if len(rows)>=3 else 0)]
        c=deepcopy(parent['candidate'])
        e=c['environment']
        h=e['table_mm']
        if j>=6:
            h=round(float(h+point[-1]-.5),4)
            if pose._plane(levels,h)['status']!='pass':continue
        e['table_mm']=h
        for z,(i,anchor) in enumerate(anchors.items()):
            obj=str(i)
            feasible=[r for r in rows if r['candidate']['environment']['model']==e['model']]
            # One loss includes every later attempt on this object.
            def cost(r):
                proposal=r['candidate']
                return r['object_loss'][obj]+.18*abs(h-proposal['environment']['table_mm'])+.4*(proposal['scale']!=c['scale'])
            winner=min(feasible,key=cost)
            line=deepcopy(winner['candidate']['environment']['layout'][i])
            if j>=3 and parent['object_loss'][obj]>.8:
                a,b,yaw=point[z*3:z*3+3]*2.-1.
                change=anchor['axis']*(a*2.)+anchor['tangent']*(b*3.5)
                line[:2]=constrain(line[:2]+change,base[i],marks[i],cams['overhead'],h).round(5).tolist()
                if 'features' in marks[i] or 'ends' in marks[i]:line[3]=round(float(line[3]+yaw*3),5)
            e['layout'][i]=line
        e['evidence']='Pool first-contact origins only. Repeated contacts share an object score. Retest all interactions, supports and neighboring assets in one uninterrupted replay.'
        key=digest([e['layout'],h,c['scale']])
        if key in seen:continue
        try:environment.validate(task,ep,e)
        except ValueError:continue
        out.append(c)
        seen.add(key)
        if len(out)>=n:break
    return out
