"""Per-object × per-stage observations, conservative protection checks and substep engagement logs."""
from metrics import *
from arm21 import TRAVEL,forward,YAW21
from station import LIMITS
from checks import same
YAW21[:]=np.deg2rad([.21711709,-.95792040])
def write_csv(file,rows):
    rows=list(rows)
    with open(file,'w')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def value(x):
    return round(float(x),5)
def first(a):
    sel=np.flatnonzero(a)
    if len(sel):return value(sel[0]/8)
def last(a):
    sel=np.flatnonzero(a)
    if len(sel):return value(sel[-1]/8)
def checked(folder,logs=True):
    folder=Path(folder);s=np.load(folder/'substeps.npz');z=np.load(folder/'states.npz')
    p=s['pose'];x=p[:,:,:3]*1000.;R=rotation(p);v=s['velocity'];imp=s['imp'];pts=s['contacts'];n=len(p)
    t=np.arange(n)/8.
    if not np.isfinite(p).all() or len(p)!=8*len(z['commands'])+1 or not np.allclose(p[::8],z['pose']):raise ValueError('incomplete or inconsistent substeps')
    links={i:rel(p,i) for i in (1,2)}
    heights={}
    for i in range(3):
        pts0=mesh(i)[0]
        q=pts0[:,2]
        if i==0:pts0=pts0[(q<.1)|(q>51.9)]
        heights[i]=np.concatenate([np.min(pts0@r.T,axis=0) for r in np.array_split(R[:,i,2,:],1+n//300)])+x[:,i,2]
    def interval(a,b):return (t>=a)&(t<=b)
    def both(i,s):return (imp[:,i,3+s*2]>1e-7)&(imp[:,i,4+s*2]>1e-7)
    def touches(i,j):
        return pts[((pts[:,1]==i)&(pts[:,2]==j))|((pts[:,1]==j)&(pts[:,2]==i))]
    events=[]
    for i in range(3):
        for j in range(i+1,9):
            y=touches(i,j);mask=imp[:,i,j]>1e-7
            if len(y):
                events.append(dict(a=NAMES[i],b=NAMES[j],first=first(mask),last=last(mask),steps=int(mask.sum()),peak_impulse_Ns=value(imp[:,i,j].max()),peak_f=value(np.argmax(imp[:,i,j])/8),min_contact_mm=value(y[:,-1].min()*1e3),min_frame=value(y[y[:,-1].argmin(),0]/8)))
    entries=[]
    for i in (1,2):
        a=links[i]
        for well in range(1,11):
            mask=a['entered']&(a['well']==well)
            for b,e in zip(np.flatnonzero(np.diff(np.r_[0,mask])==1),np.flatnonzero(np.diff(np.r_[mask,0])==-1)):
                sl=slice(b,e+1);y=touches(0,i);y=y[(y[:,0]>=b)&(y[:,0]<=e)]
                m=a['clearance_sampled_mm'][sl];m=m[np.isfinite(m)]
                ready=mask&(a['depth']>=40)&(a['tilt']<=8)&(t>=t[b])&(t<=t[e])
                tw=a['twist'][sl];xy=np.c_[a['tip_x'][sl],a['tip_y'][sl]]
                entries.append(dict(object=OBJECTS[i],well=int(well),enter=t[b],end=t[e],first_seated=first(ready),tilt_peak_deg=value(a['tilt'][sl].max()),
                    tilt_end_deg=value(a['tilt'][e]),depth_peak_mm=value(a['depth'][sl].max()),depth_end_mm=value(a['depth'][e]),
                    twist_range_deg=value(np.ptp(tw)),twist_step_deg=value(np.max(abs(np.diff(tw)),initial=0)),twist_net_deg=value(tw[-1]-tw[0]),foot_drift_mm=value(np.linalg.norm(xy-xy[:1],axis=1).max()),
                    min_report_mm=value(y[:,-1].min()*1000.)if len(y)else None,first_report_below_minus1=(value(y[y[:,-1]<-.001][0,0]/8)if (y[:,-1]<-.001).any()else None),
                    min_sampled_clearance_mm=value(m.min())if len(m)else None))
    yaw=np.degrees(np.arctan2(R[:,0,1,0],R[:,0,0,0]))
    tilt=np.degrees(np.arccos(np.clip(R[:,:3,2,2],-1.,1.)))
    rack={}
    for f,base in [(0,[994.5,374.1,-10.2]),(700,[540,263,-.9]),(880,[536,248,-3]),(1300,[567,240,-5.4])]:
        if f*8>=n:continue
        dx=value(np.linalg.norm(x[f*8,0,:2]-base[:2]));dyaw=value(abs((yaw[f*8]-base[2]+180)%360-180))
        rack[str(f)]=dict(observed_xyyaw=base,sim_xyyaw=[*x[f*8,0,:2].round(3),yaw[f*8]],distance_mm=dx,yaw_error=dyaw,within=bool(dx<=20 and dyaw<=8))
    a0=np.linalg.norm(x[:,:3,:]-x[:1,:3,:],axis=-1)
    stages=[]
    for j,(label,start,end)in enumerate(STAGES):
        if end*8>=n:continue
        b=start*8;e=end*8;sl=slice(b,e+1)
        for i,key in enumerate(OBJECTS):
            checks=[];fails=[]
            def test(tag,bad):
                checks.append(tag)
                if np.any(bad):
                    step=(b+int(np.flatnonzero(bad)[0]))/8 if np.ndim(bad)>0 else end
                    fails.append((tag,step))
            if (i==0 and j<4)or(i==1 and j==0)or (i==2 and j<7):test('precontact',a0[sl,i]>10)
            if i==0:
                if j==4:test('push',x[e,0,0]>620 or not (imp[sl,0,5:7]>1.e-7).any())
                for f,o in rack.items():
                    if start<=int(f)<=end:
                        test('rack_anchor_'+f,not o['within'])
                        if not o['within']:fails[-1]=(fails[-1][0],int(f))
                if j>=5:test('upright_rack',tilt[sl,i]>8)
            if i==1:
                if j==1:test('R_two_fingers',not both(i,1)[sl].any());test('off_table',heights[i][e]<10)
                if j==2:test('inspection_lift',heights[i][sl].max()<50);test('retained',heights[i][sl]<2)
                if j in (3,4,5):test('airborne',heights[i][sl]<50)
                if j in (3,5):test('overlap',not (both(i,0)&both(i,1))[sl].any())
                if j in (3,4,5):test('receiving_grip',not both(i,int(j==5))[max(b,e-24):e+1].any())
            if i==2:
                if j==7:test('left_slide',not both(2,0)[sl].any() or (x[e,2,0]-x[b,2,0])<30)
                if j==8:test('handoff',not (both(i,0)&both(i,1))[sl].any());test('lifted',heights[i][sl].max()<50)
            if i in (1,2):
                enter_stage=6 if i==1 else 9
                if j==enter_stage:
                    test('seated_release',not links[i]['seated'][e] or links[i]['well'][e]not in (3,4) or np.any(imp[e,i,3:7]>1e-7))
                    contacts=touches(0,i);contacts=contacts[(contacts[:,0]>=b)&(contacts[:,0]<=e)]
                    bad=contacts[contacts[:,-1]<-.001];test('insertion_overlap',len(bad)>0)
                    if len(bad)>0:fails[-1]=(fails[-1][0],value(bad[0,0]/8))
                if j>enter_stage:test('remains_seated',~links[i]['seated'][sl]|~np.isin(links[i]['well'][sl],[3,4]))
            if j==10:test('last_second_drift',np.max(np.linalg.norm(x[-241:,i]-x[-1,i],axis=1))>5)
            xyz=lambda k:' '.join('%.3f'%q for q in x[k,i])
            stages.append(dict(stage=label,start=start,end=end,id=key,enter_xyz_mm=xyz(b),exit_xyz_mm=xyz(e),peak_motion_mm=value(np.linalg.norm(x[sl,i]-x[b,i],axis=1).max()),min_z_mm=value(heights[i][sl].min()),peak_z_mm=value(heights[i][sl].max()),peak_tilt_deg=value(tilt[sl,i].max()),end_tilt_deg=value(tilt[e,i]),contacts=' '.join(NAMES[k]for k in np.flatnonzero(imp[sl,i].sum(0)>1.e-7)),checks=' '.join(checks),result='unknown'if not checks else 'mismatch'if fails else 'checked',first_mismatch=min([z[1]for z in fails],default=None),failed=' '.join(z[0]for z in fails)))
    final=[]
    for i in (1,2):
        a=links[i];sl=slice(-241,None)
        standalone=bool(a['upright'][sl].all()and not (imp[sl,i,3:7]>1e-7).any())
        final.append(dict(object=OBJECTS[i],well=int(a['well'][-1])if standalone else None,independent=standalone,depth_mm=value(a['depth'][-1]),tilt_deg=value(a['tilt'][-1]),axis_offset_mm=value(a['axis_offset'][-1]),strict=bool(standalone and a['seated'][sl].all())))
    ids=set(r['well']for r in final if r['independent'])
    score=100 if {3,4}<=ids else 75 if len(ids)>1 and ids&{3,4} else 50 if ids&{3,4} else 25 if ids else 10 if max(heights[i].max()for i in (1,2))>40 else 0
    states={k:sum(r['result']==k for r in stages)for k in ['mismatch','unknown','checked']}
    summary=dict(frames=len(z['q']),steps=n-1,estimated_progress=score if n==10481 else None,all_cells=bool(n==10481 and states['mismatch']==0),strict_pass=bool(n==10481 and states['mismatch']==0 and score==100 and min(r['min_contact_mm']for r in events)>=-1),final=final,object_cells=states,rack_anchors=rack,entries=entries,
        minimum_contact_mm=value(min(r['min_contact_mm']for r in events)),peak_lift_mm=[value(heights[i].max())for i in (1,2)])
    dump(folder/'summary.json',summary);write_csv(folder/'stages.csv',stages);write_csv(folder/'pairs.csv',events)
    if entries:write_csv(folder/'entries.csv',entries)
    if logs:
        write_csv(folder/'insertion.csv',(dict(frame=t[k],object=OBJECTS[i],impulse_Ns=value(imp[k,0,i]),**{name:(value(v[k])if np.isfinite(v[k])else '')for name,v in links[i].items()})for k in range(n)for i in (1,2)))
        write_csv(folder/'objects.csv',(dict(frame=k/8,id=OBJECTS[i],x=x[k,i,0],y=x[k,i,1],z=x[k,i,2],tilt_deg=value(tilt[k,i]),minimum_z_mm=value(heights[i][k]),
            speed_ms=value(np.linalg.norm(v[k,i,:3])),spin_rads=value(np.linalg.norm(v[k,i,3:])),L=bool(both(i,0)[k]),R=bool(both(i,1)[k]),contacts=' '.join(NAMES[j]for j in np.flatnonzero(imp[k,i]>1e-7)))for k in range(0,n,8)for i in range(3)))
    return summary
if __name__=='__main__':
    for f in sys.argv[1:]:
        a=checked(D/f)
        print(f,a['estimated_progress'],a['object_cells'],a['peak_lift_mm'],a['strict_pass'])
