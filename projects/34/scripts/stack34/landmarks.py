from desk import *
def inspect():
    q=np.load(W/'obs.npz')['q'];off=s['offset_m']
    fr,_,tips=robot(q,np.array(BASES)+off)
    layout=np.array(load(J/'layout.json'))
    marks=[[(420,284,70,7),(1450,347,125,9),(1475,363,157,9)],[(150,252,190,1),(175,260,197,1),(185,235,193,1),(345,254,205,8),(350,247,225,8),(355,240,239,8),(1000,171,190,6),(1010,202,199,6)]]
    points=[]
    for j,k in enumerate(['left','right']):
        M=fr[k+'_camera'];t=tips[k]
        ext=np.linalg.inv(t[0])@M[0]
        dep=np.load(W/f'wrist_{k}_depth.npy',mmap_mode='r')
        for n,u,v,i in marks[j]:
            x,y=np.rint(np.array([u,v])*4/3).astype(int)
            p=dep[n,max(y-24,0):y+24,x-24:x+24]
            med=np.median(p[p>0])
            a=rays([[u*4/3,v*4/3]],'wrist_'+k)[0]
            d=M[n,:3,:3]@np.r_[a,1]
            w=M[n,:3,3]*1000
            target=layout[i,:3].copy();target[2]=26 if i==1 else 10
            point=w+med*d
            diff=target-point
            print(k,n,'depth',med,'measured',point.round(1),'target',target.round(1),'error',diff.round(1),'tcp',np.round(t[n,:3,3]*1e3,1))
            points.append(dict(side=k,frame=n,xy=[x,y],object=NAMES[i],depth=med,point=point,target=target,residual=diff))
    dump(META/'landmarks.json',points)
if __name__=='__main__':inspect()
