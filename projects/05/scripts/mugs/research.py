"""Archive inputs, stage costs, calibration and substep contact diagnostics for replication."""
from common import *
from evaluate import comparison,writecsv,peak,S
from separation import discrepancies
from evidence import STAGES
from threading05 import aperture
import difflib,datetime,sys
O=ROOT/'outputs'
def timing():
    obs=np.load(D/'obs.npz');raw=np.load(D/'raw.npz')
    report={}
    for side,j in [('left',0),('right',1)]:
        u=raw[side+'_timestamp'];x=raw[side+'_position'];t=obs['t']
        y=np.stack([np.interp(t,u,row)for row in x.T],1)
        q=obs['q'][:,j*7:j*7+7]
        report[side]=dict(N=len(u),duration_s=u[-1]-u[0],median_interval_ms=np.median(np.diff(u))*1000,
            max_interval_ms=np.diff(u).max()*1000,interp_abs_max=np.abs(q-y).max(0),interp_abs_p95=np.percentile(abs(q-y),95,axis=0))
    dump(D/'clock.json',report)
def assets():
    files=list((ROOT/'assets/i2rt').rglob('*'))+list((ROOT/'assets/se3labs/0.0.4').glob('*.whl'))+[J/'cameras.json',J/'station.json',J/'world.json',J/'demo.json',J/'layout.json',J/'evidence.json',D/'obs.npz',D/'raw.npz',D/'episode.json',D/'registration.json']
    dump(D/'manifest.json',{str(f.relative_to(ROOT)):sha(f)for f in sorted(files)if f.is_file()})
    z=zipfile.ZipFile(WHL)
    names=[n for n in z.namelist()if n.endswith(('robodojo_real_05.py','rests.json.gz','yam_kinematics.xml'))]
    asset_info=dict(wheel=sha(WHL),sha256_in_wheel={n:hashlib.sha256(z.read(n)).hexdigest()for n in names},objects={})
    for i,name in enumerate(NAMES[:3]):
        v,t,c,comp=mesh(i)
        xyz=np.vstack([b for a,b,d in collision_data(i)])*1000
        a,b,d=v[t].transpose(1,0,2)
        dyn=load(O/'final/cooked.json');cook=np.vstack([np.array(x)for key,x in dyn.items()if key.startswith(f'D{i:02d}_')])*1000
        asset_info['objects'][name]=dict(n_vertex=len(v),n_face=len(t),AABB_visual_mm=[v.min(0),v.max(0)],AABB_compound_mm=[xyz.min(0),xyz.max(0)],AABB_cooked_mm=[cook.min(0),cook.max(0)],
                    volume_estimate_cc=np.sum(np.cross(a,b)*d)/6000,rest=catalog()[name]['rests'][0],n_hull=len(collision_data(i)))
    asset_info.update(peg_axis_points=pegs(),aperture_xz_bounds_mm=np.asarray(aperture()[1])*.1)
    dump(D/'assets.json',asset_info)
def costs():
    order={'b01':'measured','b02':'b01','b03':'b02','b04':'b03','b05':'b03','b06':'b05','b07':'b06','b08':'b07','e01':'b07','e02':'e01','e03':'e02','e04':'e03','j01':'e03','j02':'j01','j03':'j01','j04':'j01','j05':'j01','final':'j01','open':'final','hold':'final','direct':'measured'}
    summary={};iterations=[]
    for name in ['rest','direct','measured']+[s for s in order if s!='direct']:
        f=O/name
        if not (f/'states.npz').exists():continue
        z=np.load(f/'states.npz')
        if name in order:
            u=order[name];vset={}
            for parent in set([u,'measured']):
                ref=np.load(O/parent/'states.npz')
                m=comparison(z,ref)
                a=z['commands'];b=ref['commands']
                n=min(len(a),len(b))
                k=np.where(np.any(a[:n]!=b[:n],axis=1))[0]
                prefix=int(k[0])if len(k)else n
                ok=np.array_equal(z['pose'][:prefix+1],ref['pose'][:prefix+1])
                vset[parent]=dict(arm_metrics=m,compared_frames=n+1,common_action_prefix=prefix,identical_pose_prefix=ok)
            summary[name]=vset
        c=load(f/'config.json');p=z['pose'];r=matrices(p[:,:3])
        y=np.degrees(np.arctan2(r[:,:,1,0],r[:,:,0,0]))%360
        ix=min(len(p)-1,345)
        rec=dict(id=name,parent=order.get(name,''),states=len(p),physics_wall_s=round(c['elapsed_s'],2),
             rack_x345_mm=round(1000*p[ix,0,0],2),rack_y345_mm=round(1000*p[ix,0,1],2),rack_yaw345=round(y[ix,0],2),rack_z_peak_mm=round(1000*p[:,0,2].max(),2))
        if (f/'metrics.json').exists():
            m=load(f/'metrics.json')
            rec.update(checked=m['grid']['checked'],white=m['stable_assigned'][0],pink=m['stable_assigned'][1])
        if name in order:
            a=vset['measured']['arm_metrics']
            for i,side in enumerate(['L','R']):
                rec[side+'_tcp_mm']=round(a[i]['tcp_mm']['max'],4)
                rec[side+'_q_deg']=round(np.degrees(a[i]['joint_rad']['max']),4)
        iterations.append(rec)
        if name in ('j04','j05','final','open','hold'):np.save(f/'actions.npy',z['commands'][:983])
    dump(O/'costs.json',summary)
    writecsv(O/'iterations.csv',[{k:r.get(k,'')for k in dict.fromkeys(k for a in iterations for k in a)}for r in iterations])
def detailed():
    f=O/'final';x=np.load(f/'substeps.npz');p=x['pose'];m=matrices(p)
    pt=x['points'];parts=load(f/'config.json')['parts'];v=np.load(f/'pairs.npz')
    g=[];row=[]
    for a,b,j in [(1,1,650),(2,5,949)]:
        sub=v[f'cup{a}']
        k=np.flatnonzero(sub[:,0])[0];A=m[:,0].transpose(0,2,1)
        rel=1000.*(A@(p[:,a,:3]-p[:,0,:3])[:,:,None])[:,:,0]
        rh=A@m[:,a]
        base_z=rel[:,2].copy()
        for ids in np.array_split(np.arange(len(rh)),80):
            base_z[ids]+=np.min(rh[ids,2,:]@mesh(a)[0].T,axis=1)
        gap=base_z-13.5
        for n in range(k,len(sub)):
            row.append(dict(step=n,frame=n/16.,mug=NAMES[a],target=b,axis_cross=int(sub[n,0]),independent=int(sub[n,1]),
              depth_mm=sub[n,2],normal_angle_deg=sub[n,3],twist_deg=sub[n,4],aperture_margin_mm=sub[n,5],
              local_x_mm=sub[n,6],local_z_mm=sub[n,7],rack_frame_x_mm=rel[n,0],rack_frame_y_mm=rel[n,1],rack_frame_z_mm=rel[n,2],above_disk_plane_mm=gap[n]))
        g.append(dict(cup=NAMES[a],through=k/16.,window=j,min_vertical_gap_to_disk_mm=gap[j*16:].min(),max_local_drift_mm=np.max(np.linalg.norm(rel[j*16:]-rel[j*16],axis=1))))
    writecsv(f/'fit.csv',row);dump(f/'suspension.json',g)
    row=[]
    for n,i,j,q,d,*pos in pt:
        n=int(n);a,aa=parts[int(i)];b,bb=parts[int(j)]
        if max(a,b)>=7:continue
        u=1000.*(np.array(pos)-p[n,a,:3])@m[n,a]
        v0=1000.*(np.array(pos)-p[n,b,:3])@m[n,b]
        row.append(dict(frame=n/16.,body_a=NAMES[a],section_a=aa,body_b=NAMES[b],section_b=bb,impulse_Ns=q,sep_mm=d*1000,
                    ax_mm=u[0],ay_mm=u[1],az_mm=u[2],bx_mm=v0[0],by_mm=v0[1],bz_mm=v0[2]))
    writecsv(f/'local_contacts.csv',row)
    dump(f/'separation.json',dict(columns=['frame','shape1','shape2','PhysX_report_mm','SAT_previous_mm','SAT_current_mm'],
                    records=discrepancies(f,f/'cooked.json')))
    stage=[]
    for sid,a,b,active in STAGES:
        lo=a*16;hi=(b+1)*16 if b<983 else 983*16+1
        for j in range(3):
            h=v['height_mm'][lo:hi,j];tilt=v['tilt_deg'][lo:hi,j];span=v['drift_mm'][lo:hi,j]
            stage.append(dict(stage=sid,object=NAMES[j],start_frame=a,last_frame=b,min_clearance_mm=h.min(),max_clearance_mm=h.max(),max_tilt_deg=tilt.max(),max_xy_drift_mm=span.max(),min_tilt_frame=(lo+tilt.argmin())/16,max_tilt_frame=(lo+tilt.argmax())/16,substeps=hi-lo))
    writecsv(f/'substep_stages.csv',stage)
if __name__=='__main__':
    timing();assets();costs();detailed()
