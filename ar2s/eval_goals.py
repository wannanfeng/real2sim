"""Geometry tests use the colliders in the trial, in moving support frames."""
import numpy as np
from scipy.spatial.transform import Rotation

from .eval_data import CUPS, FIGURES, PEPPERS, STAND, WATCHES, field, relative, require, rot, world


def longest(mask):
    edge=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return int((edge[1::2]-edge[::2]).max(initial=0))


def tilt(p):
    return np.rad2deg(np.arccos(np.clip(rot(p)[...,2,2],-1.,1.)))


def displacement(p):
    return 1000*np.linalg.norm(p[...,:3]-p[:1,...,:3],axis=-1)


def outcome(obj,checks,**measures):
    unknown=[k for k,v in checks.items() if v is None]
    failed=[k for k,v in checks.items() if v is not None and not v]
    return dict(object=obj,checks=checks,failed=failed,missing=unknown,
                passed=not (failed or unknown),measures=measures)


def extent(form,size,R):
    """Exact half width of the projected primitive on each support axis."""
    if form=='box':
        return np.abs(R)@(np.asarray(size)*.5)
    if form=='ball':
        return np.broadcast_to(float(size),R.shape[:-1])
    require(form=='round','Unknown primitive')
    radius,h=size
    z=np.abs(R[...,2])
    return radius*np.sqrt(np.maximum(0.,1.-z*z))+z*h*.5


def clearance(frame,body,s,o):
    """Positive means fully inside laterally and above the inner floor.

    A protruding top is allowed only when the shape center is below the rim.
    """
    center=relative(frame,world(body,s['pos']))
    axes=rot(frame).swapaxes(-1,-2)@rot(body)@Rotation.from_quat(s['quat']).as_matrix()
    half=extent(s['form'],s['size'],axes)
    walls=np.array([o['sx'],o['sy']])*.5-o['wall']
    side=(walls-np.abs(center[...,:2])-half[...,:2]).min(axis=-1)
    floor=center[...,2]-half[...,2]-o['wall']
    rim=o['sz']-center[...,2]
    return np.minimum.reduce([side,floor,rim])*1000


def assigned_bins(ctx):
    categories={'toy peppers':PEPPERS,'figurines':FIGURES,'watches':WATCHES}
    result={}
    for side,k in zip(('left','middle','right'),('blue_bin','orange_bin','yellow_bin')):
        for name in categories[field(ctx.meta,side+'_category')]:
            result[name]=k
    require(set(result)==set(PEPPERS+FIGURES+WATCHES),'Invalid categories')
    return result


def containment(ctx,name,tray,region):
    """Require evidence for the entire assembly, including all strap links."""
    frame=ctx.steps[region,ctx.root(tray)]
    parts={}
    if name in WATCHES:
        required={name+'_'+side+str(i) for side in 'LR' for i in range(5)}
        if not required.issubset({ctx.labels[i] for i in ctx.ids[name]}):
            return None,{}
    for i in ctx.ids[name]:
        label=ctx.labels[i]
        shapes=ctx.contacts.prop[label]
        if not shapes:
            return None,{}
        margin=np.minimum.reduce([clearance(frame,ctx.steps[region,i],s,ctx.cfg[tray]) for s in shapes])
        parts[label]=float(margin.min())
    return min(parts.values())>=-1.,parts


def contact(ctx,x,y):
    return ctx.contacts.pairs[tuple(sorted((x,y)))]>0


def after_release(ctx,name):
    return int(np.flatnonzero(ctx.contacts.hands(name)).max(initial=-1))+1


def supported(ctx,x,y,others):
    """Simultaneous support graph. Sleeping bodies can lack late reports."""
    if ctx.contacts.scope!='all':
        return None
    begin=after_release(ctx,x)
    if begin>=len(ctx.steps):
        return False
    reached={x:np.ones(len(ctx.steps)-begin,bool)}
    for _ in range(len(others)+1):
        for u in list(reached):
            for v in [*others,y]:
                if u==v or v==x:
                    continue
                reached[v]=reached.get(v,False)|(reached[u]&contact(ctx,u,v)[begin:])
        if reached[y].any():
            return True
    return False


def sorting(ctx):
    tail=slice(ctx.start_tail,None)
    where=assigned_bins(ctx)
    c=ctx.contacts
    results=[]
    for name,tray in where.items():
        inside,margins=containment(ctx,name,tray,tail)
        frame=ctx.steps[tail,ctx.root(tray)]
        center=relative(frame,ctx.steps[tail,ctx.root(name),:3])
        drift=displacement(center).max()
        others=[k for k in where if k!=name and where[k]==tray]
        upright=tilt(frame).max()
        checks=dict(all_colliders_retained=inside,bin_upright=upright<10.,
                    released=not c.hands(name)[tail].any(),resting=drift<=8.,
                    support_chain=supported(ctx,name,tray,others),
                    off_table=not contact(ctx,name,'table')[tail].any() if c.scope=='all' else None)
        results.append(outcome(name,checks,bin=tray,bin_tilt_deg=upright,
                               relative_root_drift_mm=drift,member_worst_clearance_mm=margins,
                               final_local_root_mm=center[-1]*1000))
    return results


def threaded(a,b,arc,radius,rod,peg):
    """Finite peg vs closed handle aperture in the local XZ section.

    arc is a centerline ordered from one wall attachment to the other.
    Centerline crossing alone would incorrectly admit a solid handle.
    """
    d=b-a
    u=np.divide(-a[...,1],d[...,1],out=np.zeros_like(a[...,1]),where=np.abs(d[...,1])>1e-9)
    xy=(a+u[...,None]*d)[...,[0,2]]
    poly=np.asarray(arc)[:,[0,2]]
    # Odd/even ray crossings with half-open edges.
    x,z=xy[...,0,None],xy[...,1,None]
    lo=np.vstack([poly,poly[0]])
    base,edge=lo[:-1],np.diff(lo,axis=0)
    rise=edge[:,1]
    t=np.divide(z-base[:,1],rise,out=np.zeros_like(z-base[:,1]),where=np.abs(rise)>1e-12)
    crossings=((base[:,1]>z)!=(lo[1:,1]>z))&(x<base[:,0]+edge[:,0]*t)
    inside=(crossings.sum(axis=-1)%2)==1
    edge=edge[:-1]
    delta=xy[...,None,:]-base[:-1]
    along=(delta*edge).sum(axis=-1)/np.maximum((edge*edge).sum(axis=-1),1e-12)
    dist=np.linalg.norm(delta-edge*np.clip(along,0.,1.)[...,None],axis=-1).min(axis=-1)
    gap=np.minimum(dist-rod/2.,xy[...,0]-radius)-peg
    depth=np.minimum(u,1.-u)*np.linalg.norm(d,axis=-1)
    return inside&(gap>=-.001)&(depth>.001),gap*1000,depth*1000


def peg_status(ctx,name,num,indices):
    """Reconstruct the actual manufactured aperture from logged components."""
    pieces=ctx.contacts.prop
    pins=[p for p in pieces[STAND+'_root'] if p.get('part')==f'peg_{num}']
    rods=[p for p in pieces[name+'_root'] if p.get('part')=='handle']
    if len(pins)!=1 or len(rods)<3:
        return None
    pin=pins[0]
    require(pin['form']=='round','Peg must be cylindrical')
    axis=Rotation.from_quat(pin['quat']).as_matrix()[:,2]*pin['size'][1]/2.
    rack=ctx.steps[indices,ctx.root(STAND)]
    mug=ctx.steps[indices,ctx.root(name)]
    a,b=[relative(mug,world(rack,pin['pos']+sign*axis)) for sign in (-1,1)]
    axes=Rotation.from_quat([p['quat'] for p in rods]).as_matrix()[:,:,2]
    endpoints=axes*np.array([p['size'][2] for p in rods])[:,None]/2.
    centers=np.array([p['pos'] for p in rods])
    start,end=centers-endpoints,centers+endpoints
    require(np.linalg.norm(start[1:]-end[:-1],axis=1).max()<.001 and
            np.max(np.abs(centers[:,1]))<1e-5,'Unexpected handle topology')
    arc=np.vstack([start[0],(start[1:]+end[:-1])/2,end[-1]])
    return threaded(a,b,arc,ctx.cfg[name]['radius'],max(p['size'][0] for p in rods),pin['size'][0])


def mug_number(ctx,name):
    return int(field(ctx.meta,'peg_'+name.split('_')[0]))


def hanging(ctx):
    tail=slice(ctx.start_tail,None)
    c=ctx.contacts
    rack=ctx.steps[:,ctx.root(STAND)]
    upright=tilt(rack).max()
    drift=displacement(rack[tail]).max()
    results=[outcome(STAND,dict(upright=upright<15.,resting=drift<=5.,
                free=not c.hands(STAND)[tail].any(),
                on_table=supported(ctx,STAND,'table',[])),
                peak_tilt_deg=upright,drift_mm=drift)]
    for name in CUPS:
        peg=mug_number(ctx,name)
        result=peg_status(ctx,name,peg,tail)
        grasp_free=not c.hands(name)[tail].any()
        support=None
        details={}
        if result is not None:
            thread,gap,depth=result
            details.update(aperture_margin_mm=gap.min(),insertion_mm=depth.min(),
                           retained_fraction=thread.mean())
            if c.scope=='all':
                hits=c.match(STAND,name,part_x=f'peg_{peg}',part_y='handle')
                support=hits[after_release(ctx,name):].any()
                details.update(support_substeps=int(hits[after_release(ctx,name):].sum()))
        item=ctx.steps[tail,ctx.root(name)]
        d=displacement(relative(rack[tail],item[:,:3])).max()
        checks=dict(assigned_peg=bool(result[0].all()) if result is not None else None,
                    peg_handle_contact=support,free=grasp_free,
                    off_table=not contact(ctx,name,'table')[tail].any() if c.scope=='all' else None,
                    relative_drift=d<=15.)
        results.append(outcome(name,checks,peg=peg,relative_root_drift_mm=d,**details))
    return results
