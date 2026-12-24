"""Reconstruct the experiment ledger, including falsified stage hypotheses and command costs."""
from evaluate import *
from actions import commands
from difflib import SequenceMatcher
def summarize():
    chosen={'B01','B03','G01','G02','G03','O01','O02','O03','O04','O05','O06','R01','R03','R04','R05','R09','R10','I02','T01','T02','T03'}
    all_trials=[];cost=[]
    def records(tag):
        return np.load(D/tag/'states.npz')
    def full(tag):
        return commands('measured')[1] if tag=='measured' else commands('trial',load(META/'trials'/(tag+'.json')))[1]
    def peak(x):
        k=int(np.argmax(abs(x)));return [int(k)+1,float(abs(x[k]))]
    reg=load(J/'world.json')['offset']
    for rec in sorted([load(f)for f in (META/'trials').glob('*.json')],key=lambda x:x['timestamp']):
        tag=rec['tag'];parent=rec['parent'];x=records(tag);n=len(x['pose']);config=load(D/tag/'config.json')
        params=full(tag);p=full(parent)
        np.testing.assert_allclose(x['commands'],params[:n-1],atol=1e-11,rtol=0.)
        common_n=min(n,len(records(parent)['pose']))
        diffs=action_cost(x)
        m=metrics(np.load(D/tag/'substeps.npz')['pose'])
        tip=forward(params,reg)[0];prior=forward(p,reg)[0]
        for j in [0,1]:
            angle=np.degrees(Rot.from_matrix(tip[:,j,:3,:3]@prior[:,j,:3,:3].transpose(0,2,1)).magnitude())
            delta=norm(tip[:,j,:3,3]-prior[:,j,:3,3])*1000
            preloads=93.9*(params[:,7*j+6]-p[:,7*j+6])
            act=diffs[j]
            cost.append(dict(trial=tag,arm='LR'[j],parent=parent,frames_simulated=n,
                previous_edited_rows=before_runs(np.any(abs(params[:,j*7:j*7+7]-p[:,j*7:j*7+7])>1e-10,1)),
                previous_tcp_frame_and_mm=peak(delta),previous_angle_frame_and_deg=peak(angle),previous_target_gap_frame_and_mm=peak(preloads),
                measured_edited_rows=act['rows'],measured_peak_tcp_frame=act['position_mm']['frame'],measured_peak_tcp_mm=act['position_mm']['value'],
                measured_peak_angle_deg=act['angle_deg']['value'],measured_peak_grip_command_mm=act['target_gap_mm']['value'],measured_peak_executed_gap_mm=act['executed_gap_mm']['value']))
        state_diff=np.max(abs(x['pose'][:common_n]-records(parent)['pose'][:common_n]),axis=(1,2))
        newly_seated=[NAMES[i] for i in range(6,10) if m[i]['seated'][-1]]
        seats=[NAMES[i] for i in range(1,6) if m[i]['inserted'].all()]
        a=dict(trial=tag,parent=parent,start_utc=rec['timestamp'],prediction=rec['prediction'],mode=config['mode'],frames=n,elapsed_s=round(config['elapsed_s'],3),
               first_pose_change_vs_parent_frame=first(state_diff>0.,1),max_clear_board_mm=float(m[0]['lowest_mm'].max()),
               board_x_mm=m[0]['x_mm'][-1],board_y_mm=m[0]['y_mm'][-1],board_yaw_deg=m[0]['yaw_deg'][-1],
               end_seats=' '.join(newly_seated),starters_retained=len(seats),selected_in_lineage=tag in chosen)
        for i in range(6,10):
            k=NAMES[i];z=m[i]
            for name,value in dict(peak_clear=z['lowest_mm'].max(),end_gap=z['seat_gap_mm'][-1],end_offset=z['engaged_worst_offset_mm'][-1],end_tilt=z['relative_tilt_deg'][-1]).items():a[k+'_'+name]=round(float(value),3)
        all_trials.append(a)
    save_rows(META/'trials.csv',all_trials);save_rows(META/'edits.csv',cost)
    print(len(all_trials),sum(x['elapsed_s']for x in all_trials))
def controls():
    a,b=[np.load(D/tag/'states.npz')for tag in ('final','open')]
    x,y=[np.load(D/tag/'substeps.npz')for tag in ('final','open')]
    rows,cols=np.where(a['commands']!=b['commands'])
    result=dict(same_actions_through=int(rows.min()-1),edited_actions=[int(rows.min()),int(rows.max())],edited_channels=np.unique(cols))
    for k in ('pose','vel','imp'):
        result['first_'+k+'_difference_frame']=first(np.any(x[k]!=y[k],axis=(1,2)))
        assert np.array_equal(x[k][:1491*8+1],y[k][:1491*8+1])
    result['by_object']={}
    for i,k in enumerate(NAMES[:10]):
        result['by_object'][k]=dict(end_diff_mm=norm(x['pose'][-1,i,:3]-y['pose'][-1,i,:3])*1000,
                                  peak_diff_mm=np.max(norm(x['pose'][:,i,:3]-y['pose'][:,i,:3]))*1000,
                                  first_delta=first(np.any(x['pose'][:,i]!=y['pose'][:,i],axis=1)))
    for key,f in [('replay',x),('open',y)]:
        m=metrics(f['pose']);d=f['imp'][:,9,10:12]
        result[key]=dict(dual_finger_steps=int(np.sum(np.all(d>1e-7,axis=1))),integrated_finger_impulses_Ns=d.sum(0),
                    max_blue_clearance_mm=m[9]['lowest_mm'].max(),seated=[NAMES[i]for i in range(6,10)if m[i]['seated'][-1]])
    dump(META/'intervention.json',result);print(result['replay'],result['open'])
if __name__=='__main__':summarize();controls()
