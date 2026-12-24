"""Plain Python audit of real anchors, all bodies, fits, action costs, counterfactuals."""
from analysis34 import *
from arm21 import forward,TRAVEL,LIMITS
from audit_objects import audit
import csv,collections
STAGES=[
 ('approach',0,154,0),('grip_board',155,205,0),('move_board',206,315,0),('lift_green',316,414,8),
 ('turn_orange',415,537,7),('regrip_orange',538,615,7),('seat_green',616,780,8),('seat_orange',781,967,7),
 ('lift_red',968,1158,6),('seat_red',1159,1430,6),('lift_blue',1431,1544,9),('seat_blue',1545,1696,9),('release',1697,1740,0)]
GRASPS=[(0,182,206),(8,359,392),(7,468,517),(7,569,601),(6,1095,1138),(9,1500,1540)]
SEATS=[(8,719,776),(7,925,960),(6,1340,1425),(9,1670,1695)]
def save_rows(f,rows):
    with f.open('w',encoding='utf-8-sig',newline='')as fp:
        w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
def evidence():
    checks=[]
    def add(i,metric,start,end,lo,hi,src,scope='anchor'):
        checks.append(dict(object=NAMES[i],metric=metric,begin=start,end=end,lower=lo,upper=hi,source=src,scope=scope))
    for i in range(1,6):add(i,'inserted',0,1740,1,1,'SDK starter retention and independent continuous guard','invariant')
    for i,end in [(0,154),(6,967),(7,414),(8,315),(9,1430)]:
        for key in ('drift_mm','tilt_deg'):add(i,key,0,end,0,10,'unhandled piece, top f0 and phase boundaries','invariant')
    for i,f,z in [(8,390,80),(7,605,80),(6,1130,80),(9,1540,30)]:
        add(i,'lowest_mm',f,f,z,500,'wrist lift and measured TCP clearance')
    for i,f1,f2 in GRASPS:
        add(i,'bilateral_recent',f2,f2,1,1,'grasp and visible transport, paired load over previous 3 frames')
    add(0,'lift_to_date_mm',300,300,10,400,'whole-board lift hypothesis, far end depth inconclusive')
    add(0,'towards_robot_mm',305,305,150,400,'top f0, f305')
    add(7,'rightward_mm',530,530,70,400,'left wrist f475–534')
    add(7,'free_of_fingers',534,534,1,1,'left wrist open f534')
    add(8,'bilateral_recent',535,535,1,1,'right hand holds green during orange reposition')
    add(8,'bilateral_recent',605,605,1,1,'right hand holds green during orange regrasp')
    add(7,'bilateral_recent',760,760,1,1,'left hand holds orange during green insertion')
    for i,f1,f2 in SEATS:
        add(i,'inserted',f1,f1,1,1,'wrist peg visible through hole, depth is a simulation measurement')
        add(i,'seated',f2,1740,1,1,'same-color seating after withdrawal','invariant')
        add(i,'free_of_fingers',f2,f2,1,1,'wrist withdrawal')
    for row in load(META/'anchors.json'):
        f=row[0];add(0,'anchor_px',f,f,0,3,'top purple/red endpoint reprojection, visible anchor')
    for i in range(10):add(i,'free_of_fingers',1705,1740,1,1,'both hands withdrawn','invariant')
    stages=[dict(id=k,begin=b,end=e,roles={NAMES[i]:'active',**({NAMES[0]:'support'} if i else {})})for k,b,e,i in STAGES]
    return dict(objects=NAMES[:10],stages=stages,summarize=['x_mm','y_mm','lowest_mm','tilt_deg'],checks=checks)
def action_cost(data,ref=None):
    q=data['q'];u=data['commands'];p=data['pose'];t=data['tcp']
    if ref is None:
        a=np.load(W/'obs.npz')['q'][:len(q)]
        b=a[1:];T=forward(a,load(J/'world.json')['offset'])[0]
        ref_gap=a[:,[6,13]]*93.90+.06218
    else:
        a=ref['q'];b=ref['commands'];T=ref['tcp'];ref_gap=gaps(ref['pose'])
    dx=(t[...,:3,3]-T[...,:3,3])*1000
    angle=np.degrees(Rot.from_matrix((t[...,:3,:3]@T[...,:3,:3].transpose(0,1,3,2)).reshape(-1,3,3)).magnitude().reshape(-1,2))
    def peak(x):
        i=int(np.argmax(abs(x)));return dict(frame=i,value=float(abs(x[i])),rms=float(np.sqrt(np.mean(x*x))))
    records=[]
    for j in [0,1]:
        g=7*j+6;s=slice(7*j,g+1);v=np.diff(q[:,s],axis=0)*30
        changes=np.abs(u[:,s]-b[:,s])>1.e-10
        records.append(dict(arm=['L','R'][j],rows=before_runs(changes.any(1)),col_counts=changes.sum(0),
          position_mm=peak(norm(dx[:,j])),z_mm=peak(dx[:,j,2]),angle_deg=peak(angle[:,j]),
          target_gap_mm=peak(np.r_[0.,(u[:,g]-b[:,g])*93.9]),executed_gap_mm=peak(gaps(p)[:,j]-ref_gap[:,j]),
          v_peak=np.max(abs(v),axis=0),a_peak=np.max(abs(np.diff(v,axis=0)*30),axis=0),joint_peak=np.max(abs(q[:,s]-a[:,s]),axis=0),
          joint_limits_ok=bool(((q[:,s]>=LIMITS[s,0]-1e-8)&(q[:,s]<=LIMITS[s,1]+1e-8)).all())))
    return records
def gaps(p):
    # Dynamic fingertip local +X offsets from I2RT mesh at q=0, gripper separation axis in world.
    r=rotation(p[:,10:14]);gap=[]
    for k in (0,2):
        direction=r[:,k,:,0]+r[:,k+1,:,0];direction/=norm(direction)[:,None]
        a=p[:,10+k,:3]*1000+2.63*r[:,k,:,0]
        b=p[:,11+k,:3]*1000-2.708*r[:,k+1,:,0]
        gap.append(np.sum((b-a)*direction,axis=1))
    return np.stack(gap,axis=1)
def fit_series(folder,z,p,imp,contact,valid,h):
    fit={};rows=[];fit_arrays={}
    for i in range(1,10):
        m=z[i];entry=m['inserted'].astype(bool)
        ids=np.flatnonzero(entry);coat=np.flatnonzero(m['seated'])
        start=int(ids[0]) if len(ids) else len(p)-1
        twist=m['relative_twist_deg'][start:];diff=np.diff(twist)
        sl=slice(start,None)
        stance=m['seated'][sl]
        e=before_runs(entry);landed=before_runs(m['seated'])
        s=landed[-1][0] if landed and landed[-1][1]==len(p)-1 else None
        mm=m['center_error_mm'][sl]
        q=np.stack([m['relative_x_mm'],m['relative_y_mm']],1)
        i0=s if s is not None else len(p)-1
        item=dict(object=NAMES[i],first_enter_f=first(entry,h),first_seat_f=first(m['seated'],h),
            last_continuous_seat_start_f=float(i0/h)if s is not None else None,entry_intervals=len(e),
            final_seated=bool(m['seated'][-1]),final_inserted=bool(entry[-1]),first_wrong_peg_f=first(m['wrong_peg'],h),
            end_axis_depth_mm=m['peg_axis_depth_mm'][-1],end_axis_offset_mm=m['engaged_worst_offset_mm'][-1],
            end_tilt_deg=m['relative_tilt_deg'][-1],end_gap_mm=m['seat_gap_mm'][-1],end_twist_deg=m['relative_twist_deg'][-1],
            duration_s=len(ids)/(30*h))
        if len(ids):
            item.update(twist_range_deg=np.ptp(twist),twist_peak_delta_deg=np.max(abs(twist-twist[0])),
                        max_substep_turn_deg=max(abs(diff),default=0.),max_frame_turn_deg=max(abs(np.diff(twist[::h])),default=0.),
                        max_tilt_deg=m['relative_tilt_deg'][sl].max(),max_axis_offset_mm=m['engaged_worst_offset_mm'][sl].max(),
                        max_depth_mm=m['peg_axis_depth_mm'][sl].max(),min_depth_mm=m['peg_axis_depth_mm'][sl].min(),
                        min_gap_mm=m['seat_gap_mm'][sl].min(),max_slide_mm=norm(q[sl]-q[start]).max(),
                        min_radial_clearance_mm=m['radial_margin_mm'][sl].min(),first_exit_after_enter_f=first((~entry)&(np.arange(len(entry))>start),h))
        if s is not None:item.update(post_seat_slide_mm=norm(q[i0:]-q[i0]).max(),post_seat_twist_range_deg=np.ptp(m['relative_twist_deg'][i0:]),post_seat_peak_tilt_deg=m['relative_tilt_deg'][i0:].max())
        pair=imp[:,0,i]
        item.update(board_impulse_Ns=pair.sum(),first_board_impulse_f=first(pair>1e-7,h))
        if contact is not None:
            a=contact[((contact[:,1]==i)&(contact[:,2]==0))|((contact[:,2]==i)&(contact[:,1]==0))]
            if len(a):item['min_reported_separation_mm']=a[:,6].min()*1e3
        rows.append(item);fit[NAMES[i]]=dict(**item,enter_ranges_frames=np.asarray(e)/h,seat_ranges_frames=np.asarray(landed)/h)
        for key,v in m.items():fit_arrays[NAMES[i]+'__'+key]=v
    save_rows(folder/'fit.csv',rows)
    np.savez_compressed(folder/'fits.npz',**fit_arrays,t=np.arange(len(p))/(h*30))
    dump(folder/'fit.json',fit)
    return fit
def validate(folder):
    folder=Path(folder);a=np.load(folder/'states.npz');s=np.load(folder/'substeps.npz')
    p=s['pose'];imp=s['imp'];vel=s['vel'];h=(len(p)-1)//(len(a['q'])-1)
    valid=s['contact_valid'] if 'contact_valid'in s.files else np.arange(len(p))>0
    assert h==8 and len(a['q'])==1741 and np.array_equal(a['pose'],p[::h]) and np.isfinite(p).all()
    z=metrics(p);alignments=align(p[::h])
    contact=np.load(folder/'contact.npz')['points'] if (folder/'contact.npz').exists() else None
    if contact is not None and len(contact):
        t,i,j=contact[:,:3].astype(int).T
        loc=[]
        for idx in [i,j]:
            pts=contact[:,3:6].copy();ok=idx<BODY
            body=p[t[ok],idx[ok]]
            pts[ok]=(rotation(body).transpose(0,2,1)@(pts[ok]-body[:,:3])[...,None])[...,0]
            loc.append(pts*1000)
        np.savez_compressed(folder/'local_contacts.npz',time_idx=t,i=i,j=j,local_i_mm=loc[0],local_j_mm=loc[1],sep_mm=contact[:,6]*1000,impulse_Ns=contact[:,7:])
    fits=fit_series(folder,z,p,imp,contact,valid,h)
    rows=[];events={}
    for i,name in enumerate(NAMES[:10]):
        m=z[i]
        k=12 if i in [0,6,8] else 10
        pinch=(imp[:,i,k]>1e-7)&(imp[:,i,k+1]>1e-7)
        recent=np.convolve(pinch.astype(int),np.ones(3*h,dtype=int),mode='full')[:len(p)]>0
        now=imp[:,i,10:14].sum(1)>1e-7
        m.update(bilateral_recent=recent.astype(int),free_of_fingers=(~now).astype(int),rightward_mm=m['x_mm']-m['x_mm'][0],
            towards_robot_mm=m['y_mm'][0]-m['y_mm'],lift_to_date_mm=np.maximum.accumulate(m['lowest_mm']))
        m['anchor_px']=np.zeros(len(p))
        if i==0:
            for x in alignments:m['anchor_px'][h*x['frame']]=max(x['errors_px'])
        vals=m['lowest_mm']
        events[name]=dict(first_grip_f=first(pinch,h),last_contact_f=np.flatnonzero(now)[-1]/h if now.any() else None,
            bilateral_steps=int(pinch.sum()),max_height_mm=vals.max(),max_height_f=vals.argmax()/h,
            min_height_mm=vals.min(),max_tilt_deg=m['tilt_deg'].max(),peak_vertical_speed_m_s=abs(vel[:,i,2]).max(),
            max_linear_speed_m_s=norm(vel[:,i,:3]).max(),max_spin_rad_s=norm(vel[:,i,3:]).max(),
            final_mm=p[-1,i,:3]*1000,final_drift_mm=norm((p[-1,i,:3]-p[-36*h:,i,:3])*1000).max())
        for f,k0 in enumerate(range(0,len(p),h)):
            contacts=imp[max(0,k0-h+1):k0+1,i].sum(0)
            row=dict(frame=f,object=name,**{field:round(float(v[k0]),5) for field,v in m.items()},
                     speed_m_s=round(float(norm(vel[k0,i,:3])),6),spin_rad_s=round(float(norm(vel[k0,i,3:])),6),
                     contacts='/'.join((NAMES+['table','shell'])[j]for j in np.flatnonzero(contacts>1e-7)))
            if i==0 and f not in [x['frame']for x in alignments]:row['anchor_px']=''
            rows.append(row)
    save_rows(folder/'objects.csv',rows)
    e=evidence();dump(folder/'evidence.json',e)
    ledger=audit(rows,e);save_rows(folder/'audit.csv',ledger)
    phases=[]
    for k,b,end,target in STAGES:
        u=slice(b*h,(end+1)*h)
        for i in range(10):
            m=z[i];pairs=imp[u,i].sum(0)
            obj=dict(stage=k,object=NAMES[i],begin=b,end=end,active=i==target,
                input_xyz_mm=list(np.round(p[b*h,i,:3]*1e3,3)),output_xyz_mm=list(np.round(p[end*h,i,:3]*1e3,3)),
                tilt_peak_deg=m['tilt_deg'][u].max(),peak_clearance_mm=m['lowest_mm'][u].max(),min_clearance_mm=m['lowest_mm'][u].min(),
                first_bilateral_f=(lambda f:f+b if f is not None else None)(first(m['bilateral_recent'][u],h)),
                impulses_Ns={k:float(v) for k,v in zip(NAMES+['table','shell'],pairs) if v>1e-7},contact_coverage=bool(valid[max(1,b*h):(end+1)*h].all()))
            if i>0:obj.update(seated_through=bool(m['seated'][u].all()),retained_through=bool(m['inserted'][u].all()))
            phases.append(obj)
    dump(folder/'stages.json',phases)
    action=action_cost(a);q=a['q'];g=gaps(a['pose']);obs=np.load(W/'obs.npz')['q']
    np.savez_compressed(folder/'robot.npz',gap_mm=g,measured_gap_mm=obs[:,[6,13]]*93.9+.06218,command=a['commands'],q=q,measured_q=obs,tcp=a['tcp'])
    counts=collections.Counter(r['verdict'] for r in ledger)
    failures=[(r['stage'],r['object'],r['first_mismatch'])for r in ledger if r['verdict']=='mismatch']
    summary=dict(seated=[NAMES[i]for i in range(6,10)if z[i]['seated'][-1]],retained=[NAMES[i]for i in range(1,6)if z[i]['inserted'].all()],
                 ledger_counts=counts,failures=failures,objects=events,anchors=alignments,control=action,
                 complete_contact_coverage=bool(valid[1:].all()),returned_to_initial_q=bool(np.allclose(q[0],q[-1],atol=.01)))
    dump(folder/'metrics.json',summary)
    print('AUDIT',folder.name,'seated',summary['seated'],'retained',len(summary['retained']),'ledger',dict(counts),'mismatch',failures[:8],flush=True)
    return summary
if __name__=='__main__':
    for folder in sys.argv[1:]:validate(D/folder)
