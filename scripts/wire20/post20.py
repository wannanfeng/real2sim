"""Export fitted alternatives, local contact frames and non-rigid motion measured in the strip frame."""
from metrics20 import *
from experiments20 import variants,controls
from verify20 import intervention
def diagnostics(root=D):
    out=root/'final'
    z=np.load(out/'substeps.npz');p=z['pose'];R=rotation(p)
    frames=z['contacts']
    s=frames[:,0].astype(int);a,b=frames[:,1:3].astype(int).T;point=frames[:,3:6]
    i,j=np.minimum(a,b),np.maximum(a,b)
    assert int(max(j))<len(BODIES)
    def local(idx):return ((point-p[s,idx,:3])[:,None,:]@R[s,idx])[:,0]*1e3
    p1=local(i);p2=local(j);imp=np.linalg.norm(frames[:,6:9],axis=1)
    contacts=[]
    for k in range(len(frames)):
        contacts.append(dict(frame=s[k]/8,a=BODIES[i[k]],b=BODIES[j[k]],impulse_Ns=round(float(imp[k]),8),
          separation_mm=round(frames[k,9]*1e3,5),ax=p1[k,0],ay=p1[k,1],az=p1[k,2],
          bx=p2[k,0],by=p2[k,1],bz=p2[k,2]))
    write_csv(out/'contacts.csv',contacts)
    results=[];log=[]
    for k in [*variants(),*controls()]:
        sub=np.load(root/k/'substeps.npz');q=sub['pose'];t=np.load(root/k/'metrics.npz')
        bend=((t['wire']-q[::8,0,None,:3]*1000)@rotation(q[::8,0]))
        residual=np.linalg.norm(bend-bend[:1],axis=2)
        r=load(root/k/'summary.json')
        with open(root/k/'stages.csv',encoding='utf-8-sig')as f:
            rows=list(csv.DictReader(f))
        log.append(dict(run=k,ledger=r['ledger'],accepted=r['accepted'],first_mismatch=min([int(x['first_mismatch'])for x in rows if x['first_mismatch']]or [None]),
             max_shape_change_in_strip_frame_mm=residual.max(),shape_change_at_252_415_693_mm=residual[[252,415,693]].max(1),
             peak_angular_change_deg=r['max_bend_change_deg'],end_error_mm=r['anchors'][-1]['plug_xy_mm']))
        for x in rows:
            results.append({c:x[c]for c in ['stage','object','begin','end','verdict','first_mismatch','real_anchors']}|dict(run=k))
    write_csv(root/'regression.csv',results)
    dump(root/'iterations.json',log)
    dump(root/'intervention.json',intervention(root))
    for k in ['final','skip','open']:
        np.save(root/('actions.npy'if k=='final' else k+'_actions.npy'),np.load(root/k/'states.npz')['commands'])
    print('CONTACTS',len(contacts),'CELLS',len(results),flush=True)
if __name__=='__main__':diagnostics()
