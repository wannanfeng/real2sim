"""Read-only frame, substep, contact, motion-cost and relative-pose checks."""
from common import *
from audit_objects import audit
from threading05 import threading
from separation import discrepancies
from arm21 import forward,LIMITS
from evidence import evidence
from photo import project
import sys,csv
F=984;S=16;END=983*S+1
def writecsv(path,rows):
    if not rows:return
    with Path(path).open('w',encoding='utf-8-sig',newline='')as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
def ranges(mask,div=16.):
    a=np.flatnonzero(mask)
    return [[int(g[0])/div,int(g[-1])/div]for g in np.split(a,np.where(np.diff(a)>1)[0]+1)if len(g)]
def ext(x):
    x=np.asarray(x)
    return [float(x.min()),float(x.max()),float(x[-1])]
def peak(x):
    return dict(max=float(np.max(x)),frame=int(np.argmax(x)))
def angles(r):
    return np.degrees(np.arccos(np.clip((np.trace(r,axis1=-2,axis2=-1)-1)*.5,-1.,1.)))
def minheight(p,r,i):
    v=mesh(i)[0]
    return p[:,i,2]*1000+np.concatenate([np.min(a@v.T,axis=1)for a in np.array_split(r[:,i,2,:],64)])
def gaps(p,tcp):
    cooked=load(ROOT/'outputs/rest/cooked.json') if (ROOT/'outputs/rest/cooked.json').exists() else load(ROOT/'outputs/final/cooked.json')
    ans=[]
    for i in [0,1]:
        x=[]
        for j in [3+2*i,4+2*i]:
            v=np.asarray(cooked[f'D{j:02d}_finger_0'])
            q=p[:,j,:];xyz=v@matrices(q).transpose(0,2,1)+q[:,None,:3]
            axis=tcp[:,i,:3,0]
            x.append(np.sum(xyz*axis[:,None,:],axis=-1))
        ans.append(1000*(np.min(x[1],1)-np.max(x[0],1)))
    return np.array(ans).T
def comparison(z,reference):
    n=min(F,len(z['q']),len(reference['q']))
    q=z['q'][:n];r=reference['q'][:n]
    t=z['tcp'][:n];h=reference['tcp'][:n]
    g=gaps(z['pose'][:n],t)
    g0=gaps(reference['pose'][:n],h)
    out=[]
    for j in [0,1]:
        sl=slice(7*j,7*j+7)
        x=np.linalg.norm(t[:,j,:3,3]-h[:,j,:3,3],axis=1)*1000
        angle=angles(t[:,j,:3,:3]@h[:,j,:3,:3].transpose(0,2,1))
        du=z['commands'][:n-1,sl]-reference['commands'][:n-1,sl]
        moved=np.any(du!=0,1)
        out.append(dict(arm=j,tcp_mm=peak(x),orientation_deg=peak(angle),actual_gap_delta_mm=peak(np.abs(g[:,j]-g0[:,j])),
             target_gap_delta_mm=peak(np.r_[0,np.abs(du[:,6])*93.9]),joint_rad=peak(np.abs(q[:,sl][:,:6]-r[:,sl][:,:6]).max(1)),
             edited_rows=ranges(moved,1),edited_seconds=moved.sum()/30,edited_columns=(np.flatnonzero(np.any(du!=0,axis=0))+7*j).tolist(),
             max_speed_rad_s=float(abs(np.diff(q[:,sl][:,:6],axis=0)).max()*30),max_accel_rad_s2=float(abs(np.diff(q[:,sl][:,:6],n=2,axis=0)).max()*900)))
    return out
def mat_data(points,parts):
    cats=np.array([x[0]for x in parts]);names=np.array([x[1]for x in parts])
    i,j=points[:,1].astype(int),points[:,2].astype(int)
    u,v=np.where(cats[i]<=cats[j],i,j),np.where(cats[i]<=cats[j],j,i)
    return cats[u],cats[v],names[u],names[v]
def analyse(f,output=True):
    z=np.load(f/'states.npz');x=np.load(f/'substeps.npz');cfg=load(f/'config.json')
    data=np.load(D/'obs.npz')
    p=x['pose'];w=x['imp'];vel=x['vel'];pts=x['points'];N=len(p)
    assert len(z['pose'])>=F and np.array_equal(z['pose'],p[::16])
    assert np.all(np.isfinite(p)) and np.all(np.isfinite(w)) and np.all(np.isfinite(vel))
    assert np.allclose(z['t'][:F],data['t'],atol=2e-6)
    assert (z['q']>=LIMITS[:,0]-1e-9).all() and (z['q']<=LIMITS[:,1]+1e-9).all()
    r=matrices(p[:,:3])
    clear=np.array([minheight(p,r,i)for i in range(3)]).T
    tilt=np.degrees(np.arccos(np.clip(r[:,:,2,2],-1,1)))
    yaw=np.mod(np.degrees(np.arctan2(r[:,:,1,0],r[:,:,0,0])),360)
    drift=np.linalg.norm(p[:,:3,:2]-p[:1,:3,:2],axis=-1)*1000.
    v=np.linalg.norm(vel[:,:3,:3],axis=-1)*1000.
    uv=[project(p[::16,i,:3]*1000.)for i in range(3)]
    rim=[project(p[::16,i,:3]*1000.+r[::16,i]@[0,0,95])for i in range(3)]
    held=np.zeros((N,3),bool);hung=np.zeros((N,3),bool);pegn=np.zeros((N,3),int)
    ca,cb,na,nb=mat_data(pts,cfg['parts'])
    peg0=pegs();event={};pairs={}
    for i,(pad,target) in enumerate([(5,0),(3,1),(5,5)]):
        held[:,i]=(w[:,i,pad:pad+2]>1e-7).all(1)
        name=NAMES[i]
        release=np.flatnonzero((w[:,i,3:7]>1e-7).any(1))
        event[name]=dict(grip_intervals=ranges(held[:,i]),last_pad=float(release[-1]/S)if len(release)else None,clearance_mm=ext(clear[:,i]),
                        tilt_deg=ext(tilt[:,i]),lift_intervals=ranges(clear[:,i]>10),end_xyz_mm=p[-1,i,:3]*1000,
                        last_second_drift_mm=float(np.linalg.norm(p[-1,i,:3]-p[-481,i,:3])*1000))
        if not i:continue
        fields=threading(p,i);thread=fields['threaded']
        pegn[:,i]=thread@np.arange(1,7)
        base=np.zeros(N,bool);hit=(ca==0)&(cb==i)
        base[pts[hit&(na=='base'),0].astype(int)]=True
        event[name]['base_intervals']=ranges(base)
        event[name]['all_pegs']={}
        for j in range(6):
            key=f'peg_{j+1}';inside=thread[:,j]
            hp=pts[hit&(na==key)&np.char.startswith(nb,'handle')]
            previous=np.zeros(N,bool)
            previous[hp[:,0].astype(int)]=True
            recent=np.maximum.accumulate(np.where(previous,np.arange(N),-1))
            entered=np.maximum.accumulate(np.where(~inside,np.arange(N),-1))
            other_contact=(w[:,i,3:]>1e-7).any(1)
            # Sleeping contact reports may vanish. Require handle contact since latest entry.
            hang=inside&(recent>entered)&~base&~other_contact&(clear[:,i]>0)
            hung[:,i]|=hang
            if not inside.any()and not len(hp)and j!=target-1:continue
            item=dict(thread_intervals=ranges(inside),hang_intervals=ranges(hang),handle_impulse_Ns=float(hp[:,3].sum()),
                    min_reported_sep_mm=float(hp[:,4].min()*1000.)if len(hp)else None,
                    first_handle_frame=float(hp[0,0]/16)if len(hp)else None,last_handle_frame=float(hp[-1,0]/16)if len(hp)else None)
            event[name]['all_pegs'][key]=item
            if j!=target-1:continue
            k=np.flatnonzero(inside)
            relation=fields['relative'].transpose(0,2,1)
            start=k[0]if len(k)else 0
            twist=Rot.from_matrix(relation@relation[start].T).as_quat()
            axis=peg0[j,1]-peg0[j,0];axis/=np.linalg.norm(axis)
            angle=np.rad2deg(np.unwrap(2*np.arctan2(twist[:,:3]@axis,twist[:,3])))
            angle-=angle[start]
            depth=fields['depth'][:,j];incline=fields['tilt'][:,j]
            margin=fields['margin'][:,j]
            local=fields['local'][:,j]
            between=angles(relation[1:]@relation[:-1].transpose(0,2,1))
            if len(k):
                d=np.linalg.norm(local[k][:,[0,2]]-local[k[0],[0,2]],axis=1)
                item.update(depth_mm=ext(depth[k]),axis_tilt_deg=ext(incline[k]),twist_deg=ext(angle[k]),max_single_step_deg=float(between[start:].max()),
                            aperture_radius_margin_mm=ext(margin[k]),max_inplane_shift_mm=float(d.max()),
                            last_30_frames_twist_span_deg=float(np.ptp(angle[-481:])),last_30_frames_depth_span_mm=float(np.ptp(depth[-481:])))
            pairs['cup'+str(i)]=np.c_[inside,hang,depth,incline,angle,margin,local[:,0],local[:,2]]
    grip_interval=np.array([held[max(0,(i-1)*16+1):i*16+1].any(0)for i in range(F)])
    rows=[]
    for n in range(F):
        h=n*16
        for i in range(3):
            rows.append(dict(frame=n,object=NAMES[i],x_mm=p[h,i,0]*1e3,y_mm=p[h,i,1]*1e3,clearance_mm=clear[h,i],
              tilt_deg=tilt[h,i],yaw_deg=yaw[h,i],grip=int(grip_interval[n,i]),peg=int(pegn[h,i]),hang=int(hung[h,i]),
              speed_mm_s=v[h,i],drift_mm=drift[h,i],location_error_mm=np.linalg.norm(p[h,i,:2]*1000-[588,312]),
              foot_u=uv[i][n,0],foot_v=uv[i][n,1],rim_u=rim[i][n,0]if i else '',rim_v=rim[i][n,1]if i else ''))
    book=audit(rows,evidence());counts={k:sum(x['verdict']==k for x in book)for k in ['checked','mismatch','unknown']}
    exact=np.c_[hung[:,1]&(pegn[:,1]==1),hung[:,2]&(pegn[:,2]==5)]
    steady=[bool(exact[a*16:,i].all())for i,a in enumerate([650,949])]
    movement=np.max(np.linalg.norm(p[245*16:,0,:2]-p[345*16,0,:2],axis=1))*1000
    onpeg=exact[983*16]
    probs=[]
    for i in [1,2]:
        mask=(ca==0)&(cb==i)&np.char.startswith(na,'peg_')&np.char.startswith(nb,'handle')
        if mask.any() and pts[mask,4].min()<-0.001:probs.append(i)
    g=gaps(z['pose'][:F],z['tcp'][:F]);gref=data['q'][:,[6,13]]*93.9+.06218177
    metrics=dict(name=f.name,grid=counts,stable_assigned=steady,assigned_at_983=onpeg,handle_penetration_alerts=probs,
        post_placement_max_rack_drift_mm=movement,placement_345=rows[3*345],
        peak_gap_delta_from_follower_mm=[peak(abs(g[:,i]-gref[:,i]))for i in range(2)],events=event)
    base=ROOT/'outputs/measured'
    if (base/'states.npz').exists():metrics['vs_measured']=comparison(z,np.load(base/'states.npz'))
    if output:
        writecsv(f/'objects.csv',rows);writecsv(f/'audit.csv',book)
        np.savez_compressed(f/'pairs.npz',**pairs,columns=['threaded','hanging','depth_mm','inclination_deg','twist_deg','plane_boundary_mm','plane_x_mm','plane_z_mm'],t=x['t'],held=held,hung=hung,peg=pegn,height_mm=clear,tilt_deg=tilt,drift_mm=drift)
        np.savetxt(f/'gap.csv',np.c_[np.arange(F),gref,g],fmt='%.6f',delimiter=',',header='frame,measured_L_mm,measured_R_mm,sim_L_mm,sim_R_mm',comments='')
        dump(f/'metrics.json',metrics)
    print('AUDIT',f.name,counts,steady,'wall alerts',probs,flush=True)
    return metrics
if __name__=='__main__':
    for key in sys.argv[1:]:
        f=Path(key)
        analyse(f if f.is_dir()else ROOT/'outputs'/f)
