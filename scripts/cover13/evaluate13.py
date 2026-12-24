"""Audit all six objects at every stage, with physics substeps for short-lived contacts."""
from base13 import *
import csv,itertools
from arm21 import LIMITS,TRAVEL,forward
from audit_objects import audit
STAGES=[
 ('ready','Setup and approach',0,74,None),
 ('cover_D','Cover dark blue',75,215,0),('cover_L','Cover light blue',216,397,1),('cover_G','Cover green',398,538,2),
 ('covered','Three cups at rest',539,592,None),('reveal_D','Reveal dark blue',593,763,0),('reveal_L','Reveal light blue',764,931,1),('reveal_G','Reveal green',932,1055,2),
 ('clear','Check withdrawal',1056,1074,None)]
def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig')as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def evidence():
    real=load(D/'real.json')
    checks=[];stages=[]
    def check(i,field,b,e,lo,hi,source,scope='anchor'):
        checks.append(dict(object=OBJECTS[i],metric=field,begin=b,end=e,lower=lo,upper=hi,source=source,scope=scope))
    for key,name,a,b,i in STAGES:
        roles={}if i is None else {CUPS[i]:'target',BLOCKS[i]:'paired block'}
        stages.append(dict(id=key,label=name,begin=a,end=b,roles=roles))
    for i in range(3):
        check(i+3,'max_drift_mm',0,1074,0,8,'Guard · Position unchanged at visible endpoints. Only simulation covers the occlusion.', 'invariant')
        check(i+3,'max_tilt_deg',0,1074,0,5,'Guard · Keep blocks upright','invariant')
        check(i,'max_tilt_deg',0,1074,0,45,'Guard · Carry inverted cups without tipping','invariant')
        check(i,'unexpected_contact',0,1074,0,0,'Guard · Prevent wrong-hand contact and contact with other cups or blocks','invariant')
        ca,cb=[(75,195),(216,385),(398,522)][i]
        ua,ub=[(593,740),(764,925),(932,1055)][i]
        for start,end,cover in [(0,ca-1,0),(cb,ua-1,1),(ub,1074,0)]:
            for f in (i,i+3):
                check(f,'covered',start,end,cover,cover,'Guard · Check all eight corners against the correct cup interior and top at rest','invariant')
            check(i,'resting',start,end,1,1,'Guard · Released, tilt ≤5°, rim on table, speed ≤10 mm/s','invariant')
            check(i,'rest_drift_mm',start,end,0,8,'Guard · Drift since the start of this rest interval','invariant')
        for k in (i,i+3):
            ev=real['events'][k];p=ev['peak_tcp_frame'];src='Real · '+ev['wrist']+' and follower opening near peak TCP height'
            check(i,'bilateral',p-4,p+4,1,1,src)
            check(i,'rim_low_mm',p-4,p+4,20,250,src+', clearance exceeds block height')
            g=ev['grip_frame'];u=ev['opening_frame']
            check(i,'bilateral',g+5,g+8,1,1,'Real · Both fingers contact after closure settles')
            check(i,'bilateral',g-6,g-5,0,0,'Real · Closing, bilateral grasp not yet established')
            check(i,'bilateral',u-6,u-5,1,1,'Real · Grasp maintained until opening')
            check(i,'arm_contact',u+5,u+8,0,0,'Real · Separation after opening')
    for rec in real['cups']+real['blocks']:
        i=OBJECTS.index(rec['object']);n=rec['frame']
        check(i,'image_error_mm',n,n,0,15 if i<3 else 8,'Real · Overhead center '+str(np.round(rec['uv'],1).tolist()))
    for i,n,c in [(0,215,1),(0,578,1),(1,578,1),(2,578,1),(0,748,0),(1,930,0),(0,1074,0),(1,1074,0),(2,1074,0)]:
        check(i+3,'covered',n,n,c,c,'Real · Confirm coverage at the same block position in overhead and wrist views')
    return dict(stages=stages,objects=OBJECTS,checks=checks,
        summarize=['x_mm','y_mm','z_mm','rim_low_mm','max_tilt_deg','max_drift_mm','pair_margin_mm','covered','bilateral','arm_contact','speed_mm_s'])
def sub_geometry(p,params):
    R=rotation(p);xyz=p[:,:6,:3].astype(float)*1000
    tilt=np.degrees(np.arccos(np.clip(R[:,:6,2,2],-1,1)))
    # Lower bound at the extremal point of the circular rim. Inverted cylinders are not assumed closed.
    low=xyz[:,:,2].copy()
    low[:,:3]-=39.55*np.sin(np.deg2rad(tilt[:,:3]))
    low[:,3:]-=np.abs(R[:,3:6,2,:]).sum(-1)*10
    corners=xyz[:,3:6,None]+np.asarray(list(itertools.product([-10.,10.],repeat=3)))@R[:,3:6].transpose(0,1,3,2)
    local=(corners-xyz[:,:3,None])@R[:,:3]
    axis=local[...,2];rho=np.linalg.norm(local[...,:2],axis=-1)
    z,outer,inner=np.array(params['profile_z_outer_inner_mm']).T
    r=np.interp(axis,z,inner)*np.cos(np.pi/params['facets'])
    # Conservative circular incircle of the polygonal walls. Check all corners.
    margin=(r-rho).min(axis=-1)
    inside=(margin>=0)&(axis.min(-1)>-1.)&(axis.max(-1)<102.6)&(tilt[:,:3]<5)&(np.abs(xyz[:,:3,2])<1.)
    return R,xyz,tilt,low,margin,inside
def evaluate(f,save=True):
    cfg=load(f/'config.json');real=load(D/'real.json')
    z=np.load(f/'states.npz');u=np.load(f/'substeps.npz')
    p=u['pose'];imp=u['imp'];v=u['velocity'];q=z['q'];T=z['tcp'];a=z['commands']
    assert p.shape==(8593,10,7) and np.isfinite(p).all() and np.isfinite(v).all() and np.isfinite(imp).all()
    np.testing.assert_array_equal(p[::8],z['pose'])
    np.testing.assert_allclose(np.linalg.norm(p[...,3:],axis=2),1.,atol=3e-6)
    assert np.all(q>=LIMITS[:,0]-1.e-7) and np.all(q<=LIMITS[:,1]+1.e-7)
    R,xyz,tilt,low,margin,inside=sub_geometry(p,cfg['params'])
    drift=np.linalg.norm(xyz-xyz[:1],axis=-1)
    speed=np.linalg.norm(v[:,:6,:3],axis=-1)*1e3
    # Shapes are 8593 x ... . The causal bin ending in frame n contains eight substeps.
    def window(x,op):
        return np.concatenate([x[:1],op(x[1:].reshape(1074,8,*x.shape[1:]),axis=1)])
    maxima=window(tilt,np.max);dmax=window(drift,np.max)
    hit=window(imp,np.sum)
    arm_hit=(hit[:,:6,6:10].sum(2)+hit[:,:6,11])>1.e-6
    static=(maxima<5)&(window(np.abs(low),np.max)<=1)&(window(speed,np.max)<=10)&~arm_hit
    covered=window(inside,np.all)
    pair=[6,8,8];dual=np.zeros((len(p),3),bool);bad=np.zeros((len(p),3),bool)
    for i,j in enumerate(pair):
        dual[:,i]=(imp[:,i,j:j+2]>1e-6).all(1)
        bad[:,i]=np.any(imp[:,i,[k for k in range(12)if k not in (i,i+3,j,j+1,10)]]>1e-6,axis=1)
    both=window(dual,np.sum)>=4;wrong=window(bad,np.any)
    gap=np.empty((len(q),2))
    for j in [0,1]:
        gap[:,j]=np.sum((p[::8,7+2*j,:3]-p[::8,6+2*j,:3])*T[:,j,:3,0],axis=1)*1e3-5.30
    anchors=[];err={}
    for rec in real['cups']+real['blocks']:
        i=OBJECTS.index(rec['object']);n=rec['frame']
        sim=xyz[n*8,i,:2]
        residual=float(np.linalg.norm(sim-rec['xy_mm']))
        err[(n,i)]=residual
        anchors.append(dict(frame=n,object=rec['object'],u=rec['uv'][0],v=rec['uv'][1],real_x_mm=rec['xy_mm'][0],real_y_mm=rec['xy_mm'][1],
                 sim_x_mm=sim[0],sim_y_mm=sim[1],error_mm=residual))
    spec=evidence()
    rel=np.zeros((1075,6))
    for c in spec['checks']:
        if c['metric']=='rest_drift_mm':
            a0,b=c['begin'],c['end'];i=OBJECTS.index(c['object'])
            rel[a0:b+1,i]=np.linalg.norm(xyz[8*a0:8*b+1:8,i]-xyz[8*a0,i],axis=1)
    rows=[]
    for n in range(1075):
        t=8*n
        for i,name in enumerate(OBJECTS):
            k=i%3
            row=dict(frame=n,object=name,x_mm=xyz[t,i,0],y_mm=xyz[t,i,1],z_mm=xyz[t,i,2],rim_low_mm=low[t,i],max_tilt_deg=maxima[n,i],
                max_drift_mm=dmax[n,i],rest_drift_mm=rel[n,i],speed_mm_s=speed[t,i],omega_rad_s=np.linalg.norm(v[t,i,3:]),
                pair_margin_mm=margin[t,k],covered=int(covered[n,k]),bilateral=int(i<3 and both[n,k]),arm_contact=int(arm_hit[n,i]),
                unexpected_contact=int(i<3 and wrong[n,k]),resting=int(static[n,i]),image_error_mm=err.get((n,i),''),
                contact_impulse_Ns=float(hit[n,i].sum()),partners=' '.join(NAMES[j]for j in np.flatnonzero(hit[n,i]>1e-6)),
                qw=p[t,i,6],qx=p[t,i,3],qy=p[t,i,4],qz=p[t,i,5])
            rows.append(row)
    cells=audit(rows,spec)
    for cell in cells:
        tests=json.loads(cell['details'])
        cell['real_anchors']=sum(t['source'].startswith('Real')for t in tests)
        cell['evidence']='observed' if cell['real_anchors']else 'guard_only'
    group={key:sum(c['verdict']==key for c in cells)for key in ['checked','mismatch','unknown']}
    group['with_real_anchor']=sum(c['real_anchors']>0 for c in cells)
    events=[]
    for k,ev in enumerate(real['events']):
        i=k%3;j=0 if not i else 1;b=ev['grip_frame'];r=ev['opening_frame'];peak=ev['peak_tcp_frame']
        begin=8*(b-12);end=8*(r+24);sub=slice(begin,end+1)
        ii=np.flatnonzero(dual[sub,i])+begin
        lifted=np.flatnonzero((low[sub,i]>1.0)&dual[sub,i])+begin
        top=np.argmax(low[sub,i])+begin;tt=(b+r)//2
        event=dict(cup=CUPS[i],kind=ev['kind'],real_grip=b,real_open=r,first_dual=ii[0]/8 if len(ii) else None,last_dual=ii[-1]/8 if len(ii)else None,
          first_lift=lifted[0]/8 if len(lifted)else None,last_lift=lifted[-1]/8 if len(lifted)else None,sim_peak_frame=top/8,real_tcp_peak=peak,
          peak_rim_mm=low[top,i],peak_tilt_deg=tilt[sub,i].max(),median_sim_gap_mm=np.median(gap[b+5:r-5,j]),
          median_follower_gap_mm=ev['nominal_follower_gap_mm'],dual_fraction=float(np.mean(dual[(b+5)*8:(r-5)*8+1,i])),
          block_contact_substeps=int(np.sum(imp[sub,i,i+3]>1.e-6)),
          end_xy_mm=xyz[8*(r+20),i,:2],end_cover=bool(inside[8*(r+20),i]),clearance_at_rest_mm=margin[8*(r+20),i])
        events.append(event)
    m=np.load(W/'obs.npz')['q'];tf=forward(m,cfg['params']['offset'])[0]
    delta_tcp=np.linalg.norm(T[:,:,:3,3]-tf[:,:,:3,3],axis=2)*1000
    ang=Rot.from_matrix((T[:,:,:3,:3]@tf[:,:,:3,:3].transpose(0,1,3,2)).reshape(-1,3,3)).magnitude().reshape(-1,2)
    result=dict(frames=len(q),substeps=len(p)-1,ledger=group,events=events,peak_drift_blocks_mm=drift[:,3:].max(0),
        peak_tilt_deg=tilt.max(0),final_speed_mm_s=speed[-1],image_max_mm=max(err.values()),
        measured_vs_executed_tcp_mm=delta_tcp.max(0),tcp_angle_max_deg=np.degrees(ang).max(0),
        max_command_delta_rad=np.abs(a-m[1:])[:,[0,1,2,3,4,5,7,8,9,10,11,12]].max(),
        max_command_gap_delta_mm=np.abs(a-m[1:])[:,[6,13]].max(0)*2000*TRAVEL,
        max_qdot_rad_s=(np.abs(np.diff(q,axis=0))*30)[:,[0,1,2,3,4,5,7,8,9,10,11,12]].max(),
        max_qddot_rad_s2=(np.abs(np.diff(q,n=2,axis=0))*900)[:,[0,1,2,3,4,5,7,8,9,10,11,12]].max(),
        max_settle_xy_mm=np.linalg.norm(u['settle'][:,:6,:2]-u['settle'][0,:6,:2],axis=2).max()*1e3,
        final_covered=covered[-1],all_covered_at_578=covered[578],block_hits=int(np.sum(imp[:,:3,3:6]>1e-6)))
    result['accepted']=bool(group['checked']==54 and group['mismatch']==0 and group['unknown']==0 and
        all(e['dual_fraction']>.98 and e['end_cover']==(k<3) and abs(e['first_dual']-e['real_grip'])<=4 and abs(e['last_dual']-e['real_open'])<=4 for k,e in enumerate(events))
        and max(delta_tcp.max(0))<27. and result['block_hits']==0)
    if save:
        write_csv(f/'objects.csv',rows);write_csv(f/'stages.csv',cells);write_csv(f/'image_anchors.csv',anchors)
        dump(f/'evidence.json',spec);dump(f/'summary.json',result)
        np.savez_compressed(f/'track.npz',gap=gap,rim=low[::8,:3],covered=covered,dual=both,tip_error=delta_tcp)
    return result
if __name__=='__main__':
    for tag in sys.argv[1:]:
        r=evaluate(D/tag)
        print(tag,r['ledger'],r['accepted'],r['block_hits'],r['image_max_mm'],flush=True)
