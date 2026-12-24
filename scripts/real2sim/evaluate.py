"""External stage and object checks; no simulation targets are set here."""
from common import *
from arm21 import forward
from audit_objects import audit
import csv
LABELS=['Left','Middle','Confirm','Digit 1','Digit 2']
IDS=BUTTONS+['one','two']
def write_rows(path,rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def goal():
    h=json.loads(load(W/'episode.json')['parameters'])
    def val(k,f):return h[k]['values'][0][f]
    return sum(([['left','middle'].index(val('count_'+s,'text'))]*int(val('n_'+s,'integer'))+[2] for s in ['first','second']),[])
def windows():
    return load(D/'alignment.json')['measured_press_windows']
def spec(length):
    # Boundaries between actions are defined from reference load windows and arm transfer.
    cuts=[0,84,124,160,206,255,294,310]
    if length>310:cuts.append(length)
    stages=[];checks=[]
    for i,(l,h) in enumerate(zip(cuts,cuts[1:])):
        active=goal()[i-1] if 1<=i<=5 else -1
        title=['Setup','Middle 1','Middle 2','Confirm 1','Left','Confirm 2','Withdraw','Return home'][i]
        stages.append(dict(id=str(i+1),title=title,begin=l,end=h-1,roles={obj:('target' if active==j else 'context')for j,obj in enumerate(IDS)}))
        def add(j,n,m,metric,lo,hi,src,scope='invariant'):
            checks.append(dict(object=IDS[j],begin=n,end=m,metric=metric,lower=lo,upper=hi,source=src,scope=scope))
        for j in range(5):
            add(j,l,h-1,'drift_mm',0,3 if j<3 else 1,'Allow about one overhead pixel of base drift. Keep the digit blocks still.')
            add(j,l,h-1,'tilt_deg',0,4,'Guard against base lift or digit block tipping')
            if j>=3:continue
            count=int(j==active)
            add(j,h-1,h-1,'stage_hits',count,count,'Check the requested order against wrist observations' if count else 'No extra triggers','anchor' if count else 'invariant')
            add(j,h-1,h-1,'stroke_mm',-.2,.8,'Button returns by stage end')
            if count:
                event=windows()[i-1]
                # Contact must span the real force-proxy neighborhood, not equal its peak amplitude.
                add(j,h-1,h-1,'load_timing_error_frames',0,3,'Simulated impulse centroid within 0.10 s of the measured load proxy peak','anchor')
                add(j,h-1,h-1,'target_arm_contact',1,1,'Active wrist view shows fingertip contact with the target cap','anchor')
            else:add(j,l,h-1,'max_substep_mm',-.2,.8,'Non-target buttons remain up')
    return dict(objects=IDS,stages=stages,checks=checks,summarize=['stroke_mm','max_substep_mm','drift_mm','tilt_deg'])
def evaluate(folder,save=True):
    folder=Path(folder)
    cfg=load(folder/'config.json');ev=load(folder/'switches.json')
    s=np.load(folder/'states.npz');z=np.load(folder/'substeps.npz')
    p,t,imp=z['pose'],z['stroke'],z['imp'];q=s['q'];num=len(q)
    assert np.array_equal(p[::8],s['pose']) and len(p)==1+(num-1)*8
    np.testing.assert_allclose(strokes(p),t,atol=1e-5)
    assert num>=310
    ref=forward(np.load(W/'obs.npz')['q'],cfg['params']['offset'])[0]
    err=np.linalg.norm(s['tcp'][:310,:,:3,3]-ref[:,:,:3,3],axis=-1)*1000
    poses=p[:,[0,1,2,10,11],:];x=poses[:,:,:3]*1e3
    drift=np.linalg.norm(x-x[:1],axis=2)
    tilt=np.degrees(np.arccos(rotation(poses)[:,:,2,2].clip(-1,1)))
    yaw=np.degrees(np.arctan2(rotation(poses)[:,:,1,0],rotation(poses)[:,:,0,0]))
    speed=np.linalg.norm(np.diff(x,axis=0,prepend=x[:1])*240,axis=2)
    finger=imp[:,3:6,6:10].reshape(len(p),3,2,2).sum(-1)
    evidence=spec(num)
    pulses=[];rows=[];ac=[]
    for i,stage in enumerate(evidence['stages']):
        start,end=stage['begin'],stage['end']
        sel=np.arange(max(1,8*(start-1)+1),8*end+1)
        presses=[(n,j)for n,j in ev['events'] if sel[0]<=n<=sel[-1]]
        real=windows()[i-1] if 1<=i<=5 else None
        key=-1;dev=0.;has_contact=0
        if real:
            key=real['button'];arm=real['side']
            response=finger[sel,key,arm];has_contact=int(response.sum()>1e-5)
            center=float(np.average(sel,weights=response)/8) if has_contact else None
            dev=abs(center-real['peak_frame']) if has_contact else 1e3
            clicks=[n/8 for n,j in presses if j==key]
            up=[n/8 for n,j in ev['releases'] if j==key and n in sel]
            pulses.append(dict(stage=i+1,button=BUTTONS[key],arm=['left','right'][arm],
              real_force_proxy_frame=real['peak_frame'],real_fk_low_frame=real['tip_frame'],
              sim_contact_center_frame=center,contact_center_error_frames=dev if has_contact else None,
              threshold_frame=clicks[0] if clicks else None,release_frame=up[0] if up else None,
              max_stroke_mm=float(t[sel,key].max()),contact_impulse_Ns=float(response.sum()),
              base_shift_mm=float(drift[sel,key].max()),peak_tool_error_mm=float(err[start:end+1,arm].max())))
        for n in range(start,end+1):
            k=8*n;sub=slice(max(0,k-7),k+1)
            for j,name in enumerate(IDS):
                partners=np.flatnonzero(imp[sub,[0,1,2,10,11][j]].sum(0)>1e-6).tolist()
                rows.append(dict(frame=n,sec=n/30,object=name,stage=stage['id'],x_mm=x[k,j,0],y_mm=x[k,j,1],z_mm=x[k,j,2],
                  tilt_deg=tilt[sub,j].max(),yaw_deg=yaw[k,j],drift_mm=drift[sub,j].max(),speed_mm_s=speed[sub,j].max(),
                  stroke_mm=t[k,j] if j<3 else 0,max_substep_mm=t[sub,j].max() if j<3 else 0,
                  stage_hits=sum(1 for at,m in presses if m==j and at<=k),
                  contact_L_Ns=finger[sub,j,0].sum() if j<3 else 0,contact_R_Ns=finger[sub,j,1].sum() if j<3 else 0,
                  base_contact_ids=' '.join(map(str,partners)),
                  load_timing_error_frames=dev if j==key and n==end else '',target_arm_contact=has_contact if j==key and n==end else ''))
    ledger=audit(rows,evidence)
    seq=[j for n,j in ev['events']]
    res=dict(sequence=seq,expected=goal(),count_order_ok=seq==goal(),fully_released=len(ev['events'])==len(ev['releases']) and t[-1].max().item()<.8,
        local_return_ok=bool(num>310 and np.array_equal(q[0],q[-1])),frames=num,substeps=len(t)-1,
        real_anchors=windows(),sim_pulses=pulses,peak_drift_mm=drift.max(0),tcp_rmse_mm=np.sqrt(np.mean(err**2,axis=0)),
        max_tcp_error_mm=err.max(0),max_stroke_mm=t.max(0),ledger_counts={v:sum(r['verdict']==v for r in ledger)for v in ('checked','mismatch','unknown')})
    if save:
        dump(folder/'summary.json',res);dump(folder/'evidence.json',evidence)
        write_rows(folder/'objects.csv',rows);write_rows(folder/'stages.csv',ledger);write_rows(folder/'pulses.csv',pulses)
    return res
def verify(folder):
    s=evaluate(folder,False)
    assert s['count_order_ok'] and s['fully_released'] and s['local_return_ok']
    assert s['ledger_counts']==dict(checked=40,mismatch=0,unknown=0)
    assert max(s['max_tcp_error_mm'])<11.1 and max(s['max_stroke_mm'])<5.9
    return s
if __name__=='__main__':
    for k in ['final','direct','measured','skip','stiff']:
        m=evaluate(D/k);print(k,m['sequence'],m['ledger_counts'],m['peak_drift_mm'].round(3),m['tcp_rmse_mm'].round(2))
    verify(D/'final')
