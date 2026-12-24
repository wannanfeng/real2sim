"""Use contactable surfaces, measured closure and natural settling to seed a full scene."""
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
from v12 import pose
from v15 import windows
from v15.guarded.registration import losses,token
from .locate import height_grid

def target_set(task,records,book):
    """Keep all verified targets still. A failed subsequent interaction reopens the first pose."""
    by_name={name:[] for name in pose.NAMES[task]}
    for x in records:by_name[x['object']].append(x['status'])
    return [i for i in book if 'fail' in by_name[pose.NAMES[task][i]]]

def prefix(task,ep,guard,plan,book,targets):
    if not targets:return [],None
    target=targets[0]
    event=next(x for x in plan.events if x['object']==target)
    window=next(w for w in windows.events(task,ep) if w.name==event['name'])
    # Release plus at most 3.5 seconds of settling. A new object's approach
    # sets a tighter upper limit. This job always starts at frame zero.
    end=min(len(plan.q)-1,window.release[1]+105)
    later=[x['onset'] for x in plan.events if x['onset']>window.release[1]]
    if later:end=min(end,min(later)-1)
    grid=height_grid(guard)
    h0=guard.orig['table_mm']
    group=book[target]['heights']
    # A terminal tip above the highest point needs a supported higher surface.
    high=event['tip_mm'][2]>book[target]['top_mm']
    if high:
        ordered=[v for v in grid if v>h0]+[h0]+[v for v in grid if v<h0]
    else:
        ordered=sorted(grid,key=lambda h:abs(h-h0))
    options=[]
    for h in ordered:
        if h not in group:continue
        for row in group[h]['candidates'][:4]:
            e=deepcopy(guard.orig)
            e['layout'][target]=row['line']
            e['table_mm']=h
            e['evidence']='Measured jaw slowdown and swept surface bounds at camera-supported desk heights.'
            if losses(guard.nominal,guard.read(e)):continue
            options.append(dict(environment=e,scale=0.))
            if len(options)>=18:return options,end
    return options,end

def advance(plan,index,proposals,poses,reference):
    """Reject a missed lift, excessive rest tilt or an ejection before expanding the search."""
    event=next(x for x in plan.events if x['object']==index)
    sensor_rise=event['peak_rise_mm']
    if poses.ndim!=4 or poses.shape[1]!=len(proposals) or not np.isfinite(poses).all():
        raise ValueError('Invalid early simulation')
    rows=[]
    ref=reference['layout'][index][:2]
    for j,opt in enumerate(proposals):
        a=poses[:,j,index].astype(float)
        pos=a[:,:3]*1000.
        z=pos[:,2]-pos[0,2]
        approach=np.linalg.norm(pos[:max(1,event['onset'])]-pos[0],axis=1).max()
        m=Rotation.from_quat(a[:,3:]).as_matrix()
        tilt=float(np.rad2deg(np.arccos(m[-1,2,2].clip(-1.,1.))))
        early=float(np.rad2deg(np.arccos(m[0,2,2].clip(-1.,1.))))
        if sensor_rise<10.:continue
        peak=float(z.max())
        rest=float(z[-1])
        if len(z)<10:continue
        drift=float(np.linalg.norm(pos[-1]-pos[-10]))
        rest_required=any(x['object']==index and x['load']>event['load'] for x in plan.events)
        # A subsequent grasp requires a reachable rest. A held or suspended
        # target can end above its initial support.
        ok=(peak>=min(25.,.45*sensor_rise) and approach<12. and tilt<=early+10.
            and drift<5. and (not rest_required or abs(rest)<=10.))
        e=opt['environment']
        rows.append(dict(index=j,eligible=bool(ok),rise_mm=peak,final_z_delta_mm=rest,tilt_deg=tilt,
            shift_before_closure_mm=float(approach),post_release_motion_mm=drift,
            height_change=abs(e['table_mm']-reference['table_mm']),
            initial_xy_change=float(np.linalg.norm(np.asarray(e['layout'][index][:2])-ref))))
    good=sorted((r for r in rows if r['eligible']),key=lambda r:(r['height_change'],r['initial_xy_change'],r['index']))
    return [proposals[r['index']] for r in good[:3]],rows

def expand(guard,book,targets,parents,n=18):
    """One low-discrepancy sample per scene. A later action cannot add a reset."""
    if not parents:return []
    if len(targets)==1:return parents
    out=[];states=set()
    first=targets[0]
    events=list(book)
    dims=len(book)*2
    points=qmc.Halton(dims,scramble=False).random(n*3+1)[1:]
    for j,z in enumerate(points):
        c=deepcopy(parents[j%len(parents)])
        e=c['environment']
        for k,i in enumerate(v for v in events if v!=first):
            if i not in targets:continue
            section=book[i]
            choices=section['heights'][e['table_mm']]['candidates']
            if not choices:continue
            line=choices[int(z[2*k]*min(4,len(choices)))]['line']
            # Thin walls require the fingertips to straddle a local section.
            # Only partial displacement is necessary on a large solid.
            lower=.8 if section['part']=='wall' else .55
            weight=lower+(1.-lower)*z[2*k+1]
            base=e['layout'][i]
            base[:2]=(np.asarray(base[:2])*(1-weight)+weight*np.asarray(line[:2])).round(5).tolist()
            base[3]=line[3]
        e['evidence']='Measured approach and first-load geometry with one supported height, a physical prefix and protected first-frame evidence.'
        if token(c) in states or losses(guard.nominal,guard.read(e)):continue
        states.add(token(c));out.append(c)
        if len(out)==n:break
    return out
