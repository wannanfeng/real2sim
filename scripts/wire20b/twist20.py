"""Substep audit of a physically solved trace. Never imported by World."""
from base20 import *
from inspect20 import angles
from liner20 import geometry
import itertools
def aperture(origin,rot,slot):
    # Clip an oriented prong box against the 3 planes of the straight and bevelled slot.
    # Each wall is affine within a layer, so extrema occur at surviving vertices or edge cuts.
    side=slot['side']
    xyz=np.array(list(itertools.product([side*6.35-.75,side*6.35+.75],[-3.,3.],[20.,35.6])))
    v=origin[:,None]+xyz@rot.transpose(0,2,1)
    edges=np.asarray([(i,j)for i,j in itertools.combinations(range(8),2)if i^j in (1,2,4)])
    src=v[:,edges[:,0]];delta=v[:,edges[:,1]]-src
    cuts=[v];masks=[(v[:,:,2]>=-7.9)&(v[:,:,2]<=15)]
    for plane in [-7.9,14.1,15.]:
        along=np.divide(plane-src[:,:,2],delta[:,:,2],where=np.abs(delta[:,:,2])>1.e-10,out=np.full(src.shape[:2],-1.))
        cuts.append(src+along[:,:,None]*delta);masks.append((along>=0)&(along<=1))
    xyz=np.concatenate(cuts,axis=1);ok=np.concatenate(masks,axis=1)
    w=np.clip((xyz[:,:,2:3]-14.1)/.9,0,1)
    bound=slot['wall']+w*(slot['entry']-slot['wall'])
    excess=np.maximum(bound[:,:,:2]-xyz[:,:,:2],xyz[:,:,:2]-bound[:,:,2:])
    return np.where(ok,excess.max(2),-np.inf).max(1)
def collisions(folder,z,l):
    rigid=np.zeros(l);soft=np.zeros(l);leaves={};body=np.zeros(l)
    if 'part_hits' in z:
        hits=z['part_hits'];names=load(folder/'collision.json')['part_names']
        idx=hits[:,0].astype(int)
        leaf=np.array([x.startswith('leaf_')for x in names])[hits[:,1].astype(int)]
        for m,depth in [(leaf,soft),(~leaf,rigid)]:
            np.maximum.at(depth,idx[m],-1.e3*hits[m,7])
        for ix in np.unique(hits[leaf,1].astype(int)):
            a=hits[(hits[:,1]==ix)&(hits[:,6]>1.e-7)]
            if len(a):
                leaves[names[ix]]=dict(first=a[0,0]/8,last=a[-1,0]/8,peak_mm=float(-a[:,7].min()*1e3),
                    samples=len(np.unique(a[:,0])),sum_point_impulse_norms_Ns=a[:,6].sum())
        np.add.at(body,idx,hits[:,6])
    else:
        h=z['contacts'];hits=h[(h[:,1]+h[:,2]==1)]
        np.maximum.at(rigid,hits[:,0].astype(int),-1.e3*hits[:,9])
        np.add.at(body,hits[:,0].astype(int),np.linalg.norm(hits[:,6:9],axis=1))
    return rigid,soft,leaves,body
def audit(folder,z,p,sm,save=False):
    from metrics20 import write_csv
    # All rows after first crossing, even if either blade later leaves the socket.
    start=np.flatnonzero((sm['depth'].min(1)>0)&(abs(sm['origin'][:,:2]).max(1)<6)&(sm['axis']<20)&(sm['nearest']==3))
    if len(start)==0 or start[0]>=len(p)-8:
        return dict(passed=False,entered=None,failures=['no_two_pin_entry'])
    a=int(start[0]);n=np.arange(a,len(p));rot=sm['relative'][a:];slot=geometry()[2]
    yaw=np.rad2deg(np.unwrap(np.arctan2(-rot[:,0,0],rot[:,1,0])))
    origin=sm['origin'][a:]+[SLOTS[2],0.,15.]
    centers=np.stack([(s['wall'][:2]+s['wall'][2:])/2 for s in slot])
    offset=sm['tips'][a:,:,:2]+[SLOTS[2],0.]-centers
    mid=offset.mean(1);xy=np.linalg.norm(offset,axis=2)
    wall=np.stack([aperture(origin,rot,s)for s in slot],axis=1)
    wall_max=np.maximum(wall,0).max(1)
    # A withdrawn adapter may fall outside the strip. Its projection to an infinite third slot
    # no longer measures penetration. Keep all substeps, including loss of depth and the fall.
    vicinity=(np.linalg.norm(mid,axis=1)<6)&(sm['nearest'][a:]==3)&(sm['axis'][a:]<20)
    wall_max=np.where(vicinity,wall_max,0.)
    rigid,soft,leaves,body=collisions(folder,z,len(p))
    depth=sm['depth'][a:];gap=sm['seat_min'][a:];upper=sm['seat_max'][a:]
    v=mesh(1)[0];v=v[abs(v[:,2]-20)<.01]
    surface=(v@rot[:,2,:].T).min(0)+origin[:,2]-15.
    delta=np.linalg.norm(mid-mid[0],axis=1)
    tilt=sm['axis'][a:]
    xyz=p[a:,0,:2].astype(float)*1000
    travel=xyz-xyz[:1]
    index=np.searchsorted(n,595*8)
    slide=travel[min(index,len(n)-1)]
    peak8=np.max(abs(yaw[8:]-yaw[:-8]))
    startseat=np.flatnonzero((depth.min(1)>=14)&(upper<.2))
    k=int(startseat[0])if len(startseat)else len(n)-1
    seating=n[k]/8 if len(startseat)else None
    held_depth=depth[k:].min()
    checks=dict(complete_trace=len(n)>8 and a<589*8 and len(p)>=693*8+1,
        yaw_abs=abs(yaw).max()<=2.,yaw_range=np.ptp(yaw)<=2.,yaw_end=abs(yaw[-1])<=1.,
        yaw_per_frame=peak8<=.5,tips=xy.max()<=1.,center=delta.max()<=1.,
        seated=seating is not None and seating<=595,retained=held_depth>=14. and depth.min()>0,
        wall_penetration=wall_max.max()<=.2,rigid_contact=rigid.max()<=.2,
        seat_overlap=min(gap[vicinity].min(),surface[vicinity].min())>=-.2,seat_gap=upper[k:].max()<=.5,
        tilt=tilt.max()<=2.,slide=bool((slide>0).all() and np.linalg.norm(slide)>=10),
        leaf_compression=soft.max()<=.30)
    if load(folder/'config.json')['params'].get('liner',{}).get('k_N_m',0):
        checks['four_contacts']=set(leaves)=={f'leaf_3_{i}_{j}'for i in [-1,1]for j in [-1,1]}
    result=dict(passed=bool(all(checks.values())),failures=[k for k,v in checks.items()if not v],
        entered=a/8,through=n[-1]/8,samples=len(n),seated=seating,yaw_start_deg=yaw[0],yaw_min_deg=yaw.min(),
        yaw_max_deg=yaw.max(),yaw_abs_peak_deg=abs(yaw).max(),yaw_peak_frame=n[abs(yaw).argmax()]/8,
        yaw_range_deg=np.ptp(yaw),yaw_end_deg=yaw[-1],yaw_max_substep_deg=abs(np.diff(yaw)).max(),yaw_max_frame_deg=peak8,
        tip_max_radial_mm=xy.max(0),peak_center_shift_mm=delta.max(),center_shift_after_seating_mm=np.linalg.norm(mid[k:]-mid[k],axis=1).max(),
        depth_after_seating_min_mm=held_depth,depth_after_seating_max_mm=depth[k:].max(),
        depth_end_mm=depth[-1],depth_min_mm=depth.min(0),depth_drop_max_mm=(np.maximum.accumulate(depth,axis=0)-depth).max(0),
        tilt_max_deg=tilt.max(),wall_box_excess_mm=wall_max.max(),min_seat_corner_mm=gap[vicinity].min(),min_sdk_face_mm=surface[vicinity].min(),near_third_slot_samples=int(vicinity.sum()),
        gap_after_seating_max_mm=upper[k:].max(),physx_rigid_mm=rigid.max(),physx_leaf_mm=soft.max(),leaves=leaves,
        slide_to_595_mm=slide,peak_slide_mm=np.linalg.norm(travel,axis=1).max(),
        contact_source='all reported' if 'part_hits' in z else 'legacy nonzero impulses only')
    if save:
        rows=[]
        for i,s in enumerate(n):
            rows.append(dict(step=int(s),frame=s/8,time_s=s/HZ,yaw_deg=yaw[i],tip_minus_dx_mm=offset[i,0,0],tip_minus_dy_mm=offset[i,0,1],
                tip_plus_dx_mm=offset[i,1,0],tip_plus_dy_mm=offset[i,1,1],center_from_entry_mm=delta[i],
                depth_minus_mm=depth[i,0],depth_plus_mm=depth[i,1],tilt_deg=tilt[i],seat_min_mm=gap[i],seat_max_mm=upper[i],
                near_slot=int(vicinity[i]),sdk_seat_min_mm=surface[i] if vicinity[i] else None,wall_minus_mm=max(0.,wall[i,0]) if vicinity[i] else None,wall_plus_mm=max(0.,wall[i,1]) if vicinity[i] else None,
                rigid_overlap_mm=rigid[s],leaf_compression_mm=soft[s],sum_point_impulse_norms_Ns=body[s],
                strip_slide_x_mm=travel[i,0],strip_slide_y_mm=travel[i,1]))
        write_csv(folder/'insertion.csv',rows)
        dump(folder/'insertion.json',result)
    return result
if __name__=='__main__':
    from metrics20 import socket_metrics
    for tag in sys.argv[1:]:
        f=D/tag
        if not (f/'substeps.npz').is_file():continue
        z=np.load(f/'substeps.npz');p=z['pose'];sm=socket_metrics(p,rotation(p))
        m=audit(f,z,p,sm,True)
        print(tag,m['passed'],m['failures'],{k:round(float(m[k]),4)for k in ('yaw_min_deg','yaw_max_deg','yaw_end_deg','yaw_max_frame_deg','wall_box_excess_mm','min_sdk_face_mm','physx_rigid_mm','physx_leaf_mm')if k in m},flush=True)
