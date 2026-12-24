"""Read-only diagnostic extracts. Time windows are never consumed by the solver."""
from base13 import *
from evaluate13 import write_csv
from validate13 import intervention
def diagnose(root=D):
    def states(k):return np.load(root/k/'states.npz')
    def sub(k):return np.load(root/k/'substeps.npz')
    def results(k):return load(root/k/'summary.json')
    def cup_contacts(tag):
        u=sub(tag);points=u['contacts'];p=u['pose']
        R=rotation(p);out=[]
        for step,i,j,x,y,z,fx,fy,fz,sep in points:
            s=int(step);i,j=int(i),int(j);point=np.array([x,y,z])
            if max(i,j)>9:continue
            if i>j:i,j=j,i
            if i>=3:continue
            a,b=((point-p[s,k,:3])@R[s,k]*1000 for k in [i,j])
            out.append(dict(frame=s/8,object_a=NAMES[i],object_b=NAMES[j],distance_mm=sep*1e3,
                            impulse_norm_Ns=np.linalg.norm([fx,fy,fz]),
                            ax_mm=a[0],ay_mm=a[1],az_mm=a[2],bx_mm=b[0],by_mm=b[1],bz_mm=b[2]))
        return out
    rows=[];decisions={}
    for tag in ['direct','measured','preload','right17','depth','clear','final','open']:
        result=results(tag);t=sub(tag);p=t['pose']
        entries=[]
        for i in range(3):
            hit=np.flatnonzero(t['imp'][:,i,i+3]>1.e-6)
            if len(hit):entries.append(dict(id=CUPS[i],first_frame=hit[0]/8,last_frame=hit[-1]/8,substep_count=len(hit),impulse_sum_Ns=t['imp'][hit,i,i+3].sum()))
        decisions[tag]=dict(ledger=result['ledger'],hits=entries,accepted=result['accepted'],reference=result['peak_drift_blocks_mm'])
        if tag in ('depth','preload'):
            rows.extend(dict(variant=tag,**r)for r in cup_contacts(tag)if r['object_b']in BLOCKS)
        if tag=='final':
            controls=states(tag)
            np.save(root/'actions.npy',controls['commands'])
            np.save(root/'open_actions.npy',states('open')['commands'])
            write_csv(root/tag/'pad_contacts.csv',[{k:(round(float(v),8)if isinstance(v,(float,np.floating))else v)for k,v in r.items()}for r in cup_contacts(tag)])
    base=states('depth');test=states('clear');r,c=np.where(base['commands']!=test['commands'])
    assert np.array_equal(np.unique(r),np.r_[982:998,1035:1073]) and set(c)<=set(range(7,13))
    assert np.array_equal(sub('depth')['pose'][:982*8+1],sub('clear')['pose'][:982*8+1])
    decisions['last_ik']=dict(action_windows=[[982,997],[1035,1072]],common_pose_through=982,endpoint_slope_effect_mm=np.linalg.norm(base['tcp'][1036:,1,:3,3]-test['tcp'][1036:,1,:3,3],axis=1).max()*1000,maximum_tcp_edit_mm=np.linalg.norm(base['tcp'][:,1,:3,3]-test['tcp'][:,1,:3,3],axis=1).max()*1000)
    dump(root/'iterations.json',decisions);write_csv(root/'block_contacts.csv',rows)
    dump(root/'intervention.json',intervention(root))
    print(json.dumps(decisions,default=lambda x:x.tolist(),ensure_ascii=False))
if __name__=='__main__':diagnose()
