from desk import *
from scipy.optimize import least_squares
def fit():
    E=load(J/'camera.json')
    q=np.load(W/'obs.npz')['q'];off=s['offset_m']
    fr,_,tips=robot(q,np.array(BASES)+off)
    top=np.load(W/'topdown_left.npy',mmap_mode='r')
    led=np.array([-12.476537942768692,39.30525973823065,39.17343090370229,1000])
    L=np.stack([fr[k+'_link3']@led for k in ['left','right']],1)[:,:,:3]
    uv=project(L,E);hits=[]
    for i in range(0,len(q),2):
        im=top[i].astype('i2');r,g,b=im.transpose(2,0,1);a=((g-r>30)&(g-b>5)&(g>125)).astype('u1')
        n,lab,stats,cent=cv.connectedComponentsWithStats(a)
        for h in range(1,n):
            x,y,w,yh,area=stats[h]
            if not 2<=area<=120: continue
            dist=np.linalg.norm(uv[i]-cent[h],axis=1)
            if dist.min()<=26:hits.append([i,np.argmin(dist),*cent[h]])
    hits=np.array(hits)
    def residual(v,j,mask):
        ids=hits[(hits[:,1]==j)&mask];f=ids[:,0].astype(int)
        p=L[f,j]+v[:3]+v[3]*np.gradient(L[:,j],axis=0)[f]
        return project(p,E)-ids[:,2:]
    data={}
    for j in [0,1]:
        train=(hits[:,0]%4==0)
        def fit(v):return np.r_[residual(v,j,train).ravel(),v[0]/20,v[1]/20,(v[2]+10)/3,v[3]+.6]
        result=least_squares(fit,[0.,0.,-10.,-.6],loss='cauchy',f_scale=2.)
        errs=np.linalg.norm(residual(result.x,j,~train),axis=1)
        pred=dict(fit_mm_and_lag=result.x,heldout_px=np.percentile(errs,[10,50,90,95]),heldout_n=len(errs))
        data[str(j)]=pred;print(j,pred)
    dump(META/'led.json',data)
if __name__=='__main__':fit()
