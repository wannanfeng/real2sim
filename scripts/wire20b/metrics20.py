"""Read-only geometry, contact and observation comparison for Task 20."""
from base20 import *
from inspect20 import angles
from arm21 import basis,TRAVEL,forward,LIMITS
from scipy.spatial.distance import cdist
from scipy.interpolate import interp1d
from audit_objects import audit
import csv,itertools
STAGES=[
 ('start','Initial rest',0,149,0),('approach','Left wrist approaches',150,171,163),
 ('first','First drag',172,221,201),('adjust','Right grasp attempt',222,271,252),
 ('lift','Grasp and lift',272,329,304),('turn','Second strip turn',330,370,346),
 ('meet','Align wrists',371,464,415),('pass','Midair handover',465,480,471),
 ('orient','Left wrist turns',481,539,517),('entry','Align with socket 3',540,588,566),
 ('press','Press and slide',589,639,598),('release','Release and withdraw',640,669,658),('end','Verify final state',670,693,693)]
LABELS=['strip','cable','plug','adapter']
def write_csv(path,rows):
    with Path(path).open('w',newline='',encoding='utf-8-sig')as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def window(x,op):
    return np.concatenate([x[:1],op(x[1:].reshape((len(x)-1)//8,8,*x.shape[1:]),axis=1)])
def first_last(hit):
    ids=np.flatnonzero(hit)
    return [int(ids[0])/8,int(ids[-1])/8]if len(ids)else [None,None]
def wire_metrics(p,R,layout):
    xyz=p[:,:,0:3].astype(float)*1000
    nodes=np.array(layout['wire'])
    lengths=np.linalg.norm(np.diff(nodes,axis=0),axis=1)
    v=R[:,2:PLUG,:,0];half=lengths[:,None]*v/2
    tail=xyz[:,2:PLUG]+half;head=xyz[:,2:PLUG]-half
    def endpoint(i,local):return xyz[:,i]+R[:,i]@local
    origin=(nodes[0]-layout['strip'][:3])@basis(np.deg2rad(layout['strip'][3]))
    terminal=(nodes[-1]-layout['plug'][:3])@basis(np.deg2rad(layout['plug'][3]))
    gaps=np.concatenate([head,endpoint(PLUG,terminal)[:,None]],axis=1)-np.concatenate([endpoint(0,origin)[:,None],tail],axis=1)
    gaps=np.linalg.norm(gaps,axis=-1)
    path=np.concatenate([head[:,:1],tail],axis=1)
    # Consecutive tangents give geometric bend independent of rigid motion of the strip.
    tang=np.concatenate([R[:,0:1,:,0],v,R[:,PLUG:PLUG+1,:,0]],axis=1)
    bend=np.degrees(np.arccos(np.clip(np.sum(tang[:,:-1]*tang[:,1:],axis=-1),-1,1)))
    return path,gaps,bend
def socket_metrics(p,R):
    r=R[:,0].transpose(0,2,1);b=r@R[:,1]
    origin=(r@((p[:,1,:3]-p[:,0,:3])*1e3)[:,:,None])[:,:,0]-[SLOTS[2],0,15]
    def transform(vertices):
        return origin[:,None,:]+np.array(vertices)@b.transpose(0,2,1)
    tips=transform([[s*6.35,0,35.6]for s in [-1,1]])
    # Full nominal rectangular cross section, both near the bottom and just inside the straight slot walls.
    corners=transform([[s*6.35+x,y,z]for s in [-1,1]for x in [-.75,.75]for y in [-3.,3.]for z in [22.3,35.6]])
    seat=transform([[x,y,20.]for x in [-19.8,19.8]for y in [-13.1,13.1]])
    axial=np.degrees(np.arccos(np.clip(-b[:,2,2],-1.,1.)))
    depth=-tips[:,:,2]
    xyerr=np.linalg.norm(tips[:,:,:2]-[0.,0.],axis=-1)
    blade_xy=np.max(np.abs(tips[:,:,:2]-np.array([[0.,-6.35],[0.,6.35]])),axis=1)
    width=np.max(np.abs(corners[:,:,:2]-np.repeat([[0.,-6.35],[0.,6.35]],8,axis=0)),axis=1)
    # Allow either 180 degree rotation of the adapter.
    reverse=np.max(np.abs(corners[:,:,:2]-np.repeat([[0.,6.35],[0.,-6.35]],8,axis=0)),axis=1)
    width=np.where((reverse.max(1)<width.max(1))[:,None],reverse,width)
    nearest=1+np.argmin(np.abs((tips[:,0,0]+tips[:,1,0])[:,None]/2+SLOTS[2]-SLOTS),axis=1)
    return dict(tips=tips,depth=depth,axis=axial,seat_min=seat[:,:,2].min(1),seat_max=seat[:,:,2].max(1),
        width=width,nearest=nearest,origin=origin,relative=b)
def line_error(x,ref):
    path=x[:,:2]
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    pred=interp1d(d,path,axis=0)(np.linspace(0,d[-1],101))
    ds=cdist(pred,np.array(ref)[:,:2])
    a=ds.min(0);b=ds.min(1)
    return float((a.mean()+b.mean())/2),float(max(a.max(),b.max()))
def anchors(p,R,path):
    meta=load(D/'real.json');rows=[]
    for key in sorted(meta['wire'],key=int):
        n=int(key)
        line,maximum=line_error(path[n*8],meta['wire'][key])
        end_xyz=p[n*8,PLUG,:3]*1000
        err=np.array(meta['terminal'][key])-end_xyz[:2]
        strip=p[n*8,0,:2]*1000;yaw=angles(R[n*8,0])
        actual=meta['strip'].get(key)
        center=delta=None
        if actual is not None:
            center=np.linalg.norm(strip-actual[:2]);delta=abs((yaw-actual[2]+180)%360-180)
        rows.append(dict(frame=n,source_frame=149 if n==0 else n,strip_xy_mm=center,strip_angle_deg=delta,
            wire_mean_mm=line,wire_max_mm=maximum,plug_xy_mm=np.linalg.norm(err),plug_real_x=meta['terminal'][key][0],
            plug_real_y=meta['terminal'][key][1],plug_sim_x=end_xyz[0],plug_sim_y=end_xyz[1],
            strip_sim_x=strip[0],strip_sim_y=strip[1],strip_sim_yaw=yaw))
    return rows
def spec20():
    spec=dict(stages=[dict(id=k,label=name,begin=a,end=b,jump=jump) for k,name,a,b,jump in STAGES],
        objects=LABELS,summarize=['x_mm','y_mm','z_mm','tilt_deg','drift_mm','speed_mm_s','grip','max_bend_deg','min_depth_mm'],checks=[])
    def check(i,key,a,b,lo,hi,src,guard=False):
        spec['checks'].append(dict(object=LABELS[i],metric=key,begin=a,end=b,lower=lo,upper=hi,
            source=('Guard · 'if guard else 'Real · ')+src,scope='invariant' if guard else 'anchor'))
    for i in range(4):check(i,'drift_mm',0,160,0,8,'No spontaneous initial drift',True)
    for i in [0,2]:check(i,'tilt_deg',0,693,0,12,'Support face remains stable',True)
    for i in [1,2]:
        check(i,'arm_hit',0,693,0,0,'Arms do not directly move the cable or its free end',True)
        check(i,'min_z_mm',0,693,-3,100,'No fall',True)
    check(1,'anchor_gap_mm',0,693,0,2,'Neighboring joints stay connected',True)
    check(1,'max_bend_deg',0,693,0,90,'Adjacent segments avoid sharp reversals',True)
    check(3,'drift_mm',0,262,0,8,'Adapter stationary until pickup',True)
    check(3,'z_mm',290,508,30,450,'Clear of table during transfer and transport',True)
    check(3,'grip',290,645,1,2,'Maintain grip during transport',True)
    check(0,'arm_hit',378,693,0,0,'After the second push, force travels only through the adapter or cable',True)
    for i in range(4):check(i,'speed_mm_s',686,693,0,4,'Stable at end',True)
    for n in [0,252,415,693]:
        check(0,'center_error_mm',n,n,0,25,'Overhead estimate from both ends of the strip face')
        check(0,'yaw_error_deg',n,n,0,7,'Strip axis from overhead view, extrapolated from the visible part under occlusion')
        check(1,'line_error_mm',n,n,0,20,'Bidirectional mean error along the visible overhead arc. Use F149 for the initial endpoint')
        check(2,'end_error_mm',n,n,0,35,'Overhead plug housing marker. Use F149 in the static prefix for F0')
    check(0,'arm_hit',181,183,1,1,'First push, overhead')
    check(0,'arm_hit',339,341,1,1,'Second push, overhead')
    check(1,'min_y_mm',215,218,-45,40,'Cable approaches table edge')
    check(1,'min_y_mm',350,365,-50,45,'Cable arc reaches edge during strip rotation')
    check(2,'drift_mm',213,216,45,155,'First drag moves cable end toward the near side')
    check(2,'drift_mm',359,363,60,160,'Plug stays on table during rotation')
    check(3,'tilt_deg',0,25,75,105,'Starts on its side, visible at F188 and F235 in right wrist view')
    check(3,'tilt_deg',165,170,75,105,'Right wrist approaches with prongs horizontal')
    check(3,'grip',246,258,0,0,'No bilateral grip during initial attempt')
    check(3,'right_grasp',278,285,1,1,'Right wrist view and follower opening plateau')
    check(3,'z_mm',305,315,120,350,'Lift confirmed by overhead view and joint angles')
    check(3,'right_grasp',337,360,1,1,'Right hand maintains grip')
    check(3,'right_grasp',389,457,1,1,'Right hand holds as left arm approaches')
    check(3,'grip',469,474,2,2,'Both grippers closed during handover')
    check(3,'left_grasp',486,533,1,1,'Left wrist turns after transfer')
    check(3,'tilt_deg',514,525,0,26,'Left wrist turns downward')
    check(3,'tilt_deg',550,577,0,15,'Prongs point down near the strip')
    check(3,'left_grasp',594,623,1,1,'Left hand maintains grip')
    check(3,'arm_hit',662,668,0,0,'Left hand releases and withdraws')
    check(3,'nearest',690,693,3,3,'Final left wrist view shows the third socket from the switch')
    check(3,'tilt_deg',690,693,0,4,'Upright in final image. Angle limit applies to simulation')
    check(3,'seated',681,693,1,1,'Both prong sections, depth, seating and withdrawal. Interior hidden in real footage',True)
    return spec
def evaluate(folder,save=True):
    folder=Path(folder)
    cfg=load(folder/'config.json');par=cfg['params']
    s=np.load(folder/'states.npz');u=np.load(folder/'substeps.npz')
    p=u['pose'];imp=u['imp'];vel=u['velocity'];q=s['q'];T=s['tcp'];a=s['commands']
    assert p.shape==(5545,len(BODIES),7) and np.isfinite(p).all() and np.isfinite(imp).all() and np.isfinite(vel).all()
    np.testing.assert_array_equal(p[::8],s['pose'])
    np.testing.assert_allclose(np.linalg.norm(p[...,3:],axis=2),1.,atol=4e-6)
    R=rotation(p);xyz=p[...,:3]*1000
    wire,gaps,bends=wire_metrics(p,R,cfg['layout']);sm=socket_metrics(p,R)
    anchor=anchors(p,R,wire)
    at={row['frame']:row for row in anchor}
    body=[0,2+LINKS//2,PLUG,1]
    speed=np.linalg.norm(vel[...,:3],axis=2)*1000
    roll=np.degrees(np.arccos(np.clip(R[:,:,2,2],-1.,1.)))
    roll[:,1]=sm['axis']
    lr=np.stack([(imp[:,1,j:j+2]>1e-6).all(1)for j in [PAD,PAD+2]],axis=1)
    arm=(imp[:,:PAD,PAD:PAD+4].sum(2)+imp[:,:PAD,-1])>1e-6
    arm[:,body[1]]=arm[:,2:PLUG].any(1)
    inside=(sm['width']<=np.asarray(par['slot_size_mm'])/2+.05).all(1)&(sm['depth'].min(1)>=14)&(sm['seat_max']<=2)&(sm['axis']<=4)&~arm[:,1]&(sm['nearest']==3)
    seat=window(inside,np.all)
    grip=window(lr,np.sum)>=4
    arm_hit=window(arm,np.any);max_angle=window(roll,np.max);peak_speed=window(speed,np.max)
    distances=np.linalg.norm(xyz-xyz[0:1],axis=2)
    dmax=window(distances,np.max)
    tip_min=window(sm['depth'].min(1),np.min)
    peak_bend=window(bends.max(1),np.max);max_gap=window(gaps.max(1),np.max)
    low_y=window(wire[:,:,1].min(1),np.min);low_z=window(wire[:,:,2].min(1),np.min)
    wire_speed=window(speed[:,2:PLUG].max(1),np.max)
    cable_drift=window(distances[:,2:PLUG].max(1),np.max)
    rows=[];raw=[];segments=[];spec=spec20()
    hit=window(imp,np.sum)
    for n in range(694):
        k=n*8;obs=at.get(n,{})
        for i,h in enumerate(body):
            x,y,z=xyz[k,h] if i!=1 else wire[k].mean(0)
            rows.append(dict(frame=n,object=LABELS[i],x_mm=x,y_mm=y,z_mm=z,tilt_deg=max_angle[n,h] if i!=1 else peak_bend[n],
                speed_mm_s=peak_speed[n,h]if i!=1 else wire_speed[n],drift_mm=dmax[n,h] if i!=1 else cable_drift[n],
                arm_hit=int(arm_hit[n,h]),grip=int(grip[n].sum())if i==3 else 0,right_grasp=int(grip[n,1]),left_grasp=int(grip[n,0]),
                min_y_mm=low_y[n] if i==1 else y,min_z_mm=low_z[n]if i==1 else z,max_bend_deg=peak_bend[n]if i==1 else 0.,
                min_depth_mm=tip_min[n]if i==3 else 0.,seat_max_mm=sm['seat_max'][k],nearest=int(sm['nearest'][k]),seated=int(seat[n]),
                center_error_mm=obs.get('strip_xy_mm'),yaw_error_deg=obs.get('strip_angle_deg'),line_error_mm=obs.get('wire_mean_mm'),
                end_error_mm=obs.get('plug_xy_mm'),anchor_gap_mm=max_gap[n]))
        if save:
            for j in range(PAD):
                raw.append(dict(frame=n,object=OBJECTS[j],x_mm=xyz[k,j,0],y_mm=xyz[k,j,1],z_mm=xyz[k,j,2],qx=p[k,j,3],qy=p[k,j,4],qz=p[k,j,5],qw=p[k,j,6],
                  speed_mm_s=speed[k,j],omega_rad_s=np.linalg.norm(vel[k,j,3:]),impulse_Ns=hit[n,j].sum(),
                  partners=' '.join(NAMES[b]for b in np.flatnonzero(hit[n,j]>1e-6))))
    for key,title,a0,b0,jump in STAGES:
        sl=slice(a0*8,b0*8+1)
        for i in range(LINKS):
            j=i+2
            segments.append(dict(stage=key,object=OBJECTS[j],entry_mm=' '.join(map(str,xyz[a0*8,j].round(2))),
                exit_mm=' '.join(map(str,xyz[b0*8,j].round(2))),max_bend_deg=bends[sl,i:i+2].max(),
                max_connection_error_mm=gaps[sl,i:i+2].max(),arm_contact_steps=int(arm[sl,j].sum()),
                min_z_mm=xyz[sl,j,2].min(),max_speed_mm_s=speed[sl,j].max(),max_drift_mm=distances[sl,j].max()))
    cells=audit(rows,spec)
    for c in cells:
        c['real_anchors']=sum(r['source'].startswith('Real') for r in json.loads(c['details']))
    measured=np.load(W/'obs.npz')['q'];ref=forward(measured,par['offset'])[0]
    tt=np.linalg.norm(ref[:,:,:3,3]-T[:,:,:3,3],axis=2)*1000
    err_R=Rot.from_matrix((ref[:,:,:3,:3]@T[:,:,:3,:3].transpose(0,1,3,2)).reshape(-1,3,3)).magnitude().reshape(-1,2)
    gap=np.stack([np.sum((xyz[::8,PAD+2*j+1]-xyz[::8,PAD+2*j])*T[:,j,:3,0],axis=1)-5.30 for j in [0,1]],axis=-1)
    final_index=-1
    early=(imp[:,0,PAD:PAD+2].sum(1)>1e-6)
    bar=np.arange(len(p))<270*8
    axial=np.linalg.norm(p[:,1,:3]-p[:,0,:3],axis=1)
    reports=dict(first_push=first_last(early&bar),second_push=first_last(early&~bar),
       right=first_last(lr[:,1]),left=first_last(lr[:,0]),handoff=first_last(lr.all(1)),plate_contact=first_last(imp[:,1,0]>1e-6),
       pins_below=first_last((sm['depth'].min(1)>0)&(sm['width'].max(1)<6)&(axial<.09)),seated=first_last(inside))
    checks={k:sum(r['verdict']==k for r in cells)for k in ['checked','mismatch','unknown']}
    checks['observed']=sum(c['real_anchors']>0 for c in cells)
    result=dict(frames=len(q),substeps=len(p)-1,ledger=checks,events=reports,anchors=anchor,
        min_anchor_z_mm=wire[:,:,2].min(),max_joint_error_mm=gaps.max(),peak_bend_deg=bends.max(),
        max_bend_change_deg=np.abs(bends-bends[0]).max(),max_table_overhang_mm=max(0.,-wire[:,:,1].min()),
        terminal_motion_mm=distances[:,PLUG].max(),end_displacement_mm=distances[-1,PLUG],
        strip_displacement_mm=distances[-1,0],strip_peak_mm=distances[:,0].max(),
        max_tcp_error_mm=tt.max(0),max_tcp_error_frame=tt.argmax(0),max_tcp_angle_deg=np.degrees(err_R.max(0)),
        max_command_joint_delta_rad=np.abs(a-measured[1:])[:,[0,1,2,3,4,5,7,8,9,10,11,12]].max(0),
        max_gap_target_delta_mm=np.abs(a-measured[1:])[:,[6,13]].max(0)*2e3*TRAVEL,
        max_joint_speed_rad_s=np.abs(np.diff(q,axis=0)*30)[:,[0,1,2,3,4,5,7,8,9,10,11,12]].max(),
        max_joint_acc_rad_s2=np.abs(np.diff(q,axis=0,n=2)*900)[:,[0,1,2,3,4,5,7,8,9,10,11,12]].max(),
        gap_LR_mm=[np.median(gap[475:644,0]),np.median(gap[280:468,1])],
        terminal_axis_deg=angles(R[-1,PLUG]),socket_index=int(sm['nearest'][-1]),prongs_mm=sm['depth'][-1],
        end_footprint_half_extent_mm=sm['width'][-1],seat_gap_mm=[sm['seat_min'][-1],sm['seat_max'][-1]],
        end_tilt_deg=sm['axis'][-1],end_strip_yaw_deg=angles(R[-1,0]),speed_end_mm_s=speed[-1,:PAD].max(),
        max_settle_drift_mm=np.linalg.norm(u['settle'][-1,:PAD,:3]-u['settle'][0,:PAD,:3],axis=1).max()*1e3,
        blade_contact_substeps=int((imp[:,0,1]>1e-6).sum()),
        arm_wire_impulse_Ns=float(imp[:,2:PAD,PAD:PAD+4].sum()+imp[:,2:PAD,-1].sum()))
    from twist20 import audit as audit_twist
    result['insertion']=audit_twist(folder,u,p,sm,save)
    result['accepted']=bool(result['insertion']['passed'] and checks['checked']==len(STAGES)*4 and checks['mismatch']==0 and lr[469*8:474*8+1].all() and inside[-1])
    if save:
        write_csv(folder/'objects.csv',rows);write_csv(folder/'bodies.csv',raw);write_csv(folder/'segments.csv',segments)
        write_csv(folder/'stages.csv',cells);write_csv(folder/'anchors.csv',anchor)
        np.savez_compressed(folder/'metrics.npz',wire=wire[::8],bend=bends[::8],anchor_gap=gaps[::8],depth=sm['depth'][::8],
             footprint=sm['width'][::8],tips=sm['tips'][::8],gap=gap,grip=grip,tilt=sm['axis'][::8],
             yaw=angles(R[::8,0]),seat_min=sm['seat_min'][::8],seat_max=sm['seat_max'][::8],seated=seat,
             displacement=distances[::8],tcp_error=tt,arm_hit=arm_hit,nearest=sm['nearest'][::8])
        dump(folder/'summary.json',result);dump(folder/'evidence.json',spec)
    return result
if __name__=='__main__':
    for k in sys.argv[1:]:
        result=evaluate(D/k)
        print(k,result['accepted'],result['ledger'],result['events'],flush=True)
