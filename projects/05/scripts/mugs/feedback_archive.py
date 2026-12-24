"""Recompute review quantities and cost deltas. This script operates only on solved logs."""
from common import *
from compare_review import observations,diag,P
from evaluate import analyse,writecsv,comparison
from research import detailed
from scipy.signal import find_peaks
import sys
O=ROOT/'outputs'
def trials():
    links=['prior','prior','prior','q02','q04','q05','q06','q07','q08','q09','q10','q10','q10','q11','q11','q13','q13','q17','q18','q18','q19']
    src=np.load(P/'states.npz');measured=np.load(ROOT/'prior/measured/states.npz')
    cost={};rows=[];ref=observations();angle=ref[:,0]-np.median(ref[500:530,0])
    for n,parent in enumerate(links,1):
        tag=f'q{n:02d}';f=O/tag
        if not(f/'config.json').exists():continue
        state=np.load(f/'states.npz')
        duration=load(f/'config.json')['elapsed_s']
        if len(state['pose'])>=984 and not (f/'metrics.json').exists():analyse(f)
        met=load(f/'metrics.json')if(f/'metrics.json').exists()else None
        prev=np.load(O/parent/'states.npz')if parent!='prior'else src
        cost[tag]={k:comparison(state,z)for k,z in [('parent',prev),('prior',src),('measured',measured)]}
        u,y,raw=diag(f)
        row=dict(version=tag,parent=parent,n=len(state['pose']),duration_s=round(duration,2),
            torque_turn_deg=u['turn_deg'],return_deg=u['recovery_deg'],angle_ok=u['rack_pass'],
            peak_turn_frame=u['min_turn_substep'],rack_shift_mm=u['max_disk_shift_mm'],angle_delta_rmse_deg=np.sqrt(np.mean((y[500:620,1]-angle[500:620])**2)),absolute_yaw_rmse_deg=u['yaw_rmse'],
            recontact_Ns=u['touch_again'][-1]if u['touch_again']else 0.,swing_ok=u['swing_pass'],vertical_rmse_px=u['image_v_rmse'],
            peak_frames='/'.join(map(str,u['peaks'])),amplitudes_px='/'.join('%.2f'%x for x in u['span_px']),
            grid=met['grid']['checked']if met else '',white=met['stable_assigned'][0]if met else '',pink=met['stable_assigned'][1]if met else '',
            left_tcp_mm=cost[tag]['measured'][0]['tcp_mm']['max'],left_accel=cost[tag]['measured'][0]['max_accel_rad_s2'])
        rows.append(row)
    writecsv(O/'trials.csv',rows);dump(O/'costs.json',cost)
def review(f):
    from compare_review import summary
    result=summary(f)
    v=load(f/'metrics.json');a=obs=observations();cam=np.load(D/'optical.npz')
    delta=a[500:620,0]-result['real']['pre_angle']
    b0=diag(P)[1];b1=diag(f)[1]
    for key,x in [('prior',b0),('review',b1)]:
        s=x[500:620,1]-delta
        result[key]['delta_rmse']=float(np.sqrt(np.mean(s*s)))
        result[key]['worst_delta_mismatch']=float(abs(s).max())
    rim=cam['rim'];high=find_peaks(rim,distance=17,prominence=3)[0]
    center=cam['center'][:,:2]
    result['left_wrist']=dict(frames=high+636,thickness_px=rim[high],terminal_median_px=np.median(rim[-50:]))
    result['right_wrist']=dict(disk_center_before=center[24:28].mean(0),disk_center_after=center[65:75].mean(0),knot_539=cam['grain'][0,34,0],corr_539=cam['grain'][0,34,1])
    X,Y=[np.load(k/'substeps.npz')for k in (P,f)]
    lim=528*16+1
    result['equal_through_528']={k:np.array_equal(X[k][:lim],Y[k][:lim])for k in ['pose','vel','imp']}
    assert all(result['equal_through_528'].values())
    old=X['pose'];new=Y['pose'];dist=np.linalg.norm((new[:,:3,:3]-old[:,:3,:3])*1000,axis=2)
    result['max_prop_delta_mm']=dist.max(0);result['where_prop_delta']=dist.argmax(0)/16;result['terminal_prop_delta_mm']=dist[-1]
    for k in ['direct','measured']:
        a0=np.load(ROOT/'prior'/k/'substeps.npz');b0=np.load(O/k/'substeps.npz')
        result[k+'_baseline_repeat']={s:np.array_equal(a0[s],b0[s])for s in ['pose','vel','imp']}
    result['racks_345']=[load(k/'metrics.json')['placement_345']for k in (P,f)]
    # Convergence proxy based on all future substeps in this window, never fed to the solver.
    for k,z in [('prior',X),('review',Y)]:
        u=z['vel'][:,1]
        speed=np.linalg.norm(u[:,:3],axis=1)*1000
        omega=np.linalg.norm(u[:,3:],axis=1)
        ix=np.flatnonzero(((speed>1.)|(omega>.025))&(np.arange(len(u))<760*16))
        result[k]['last_detectable_velocity_frame']=float(ix[-1]/16)
    dump(f/'feedback.json',result)
if __name__=='__main__':
    if len(sys.argv)==1 or sys.argv[1]=='trials':trials()
    if len(sys.argv)==1 or sys.argv[1]=='final':review(O/'final');detailed()
