from base20 import *
from scipy.spatial.distance import cdist
def angles(R):return np.degrees(np.arctan2(R[...,1,0],R[...,0,0]))
def wire(p):
    xyz=p[...,2:PLUG,:3]*1000
    lengths=np.linalg.norm(np.diff(np.array(load(HERE/'layout.json')['wire']),axis=0),axis=1)
    dx=rotation(p[...,2:PLUG,:])[...,0]*lengths[:,None]/2
    return np.concatenate([xyz[...,:1,:]-dx[...,:1,:],xyz+dx],axis=-2)
def dist(a,b):
    d=cdist(a,b)
    return (d.min(axis=1).mean()+d.min(axis=0).mean())/2
def show(tag,ns):
    z=np.load(D/tag/'states.npz');p=z['pose'];imp=np.load(D/tag/'substeps.npz')['imp'];R=rotation(p);xyz=p[:,:,:3]*1e3
    ref=load(D/'anchors.json');W=wire(p)
    for n in ns:
        if n>=len(p):continue
        d=''
        if str(n)in ref['wire']:
            a=W[n];a=np.vstack([np.interp(np.linspace(0,LINKS,101),np.arange(LINKS+1),a[:,i])for i in range(2)]).T
            d=round(dist(a,np.array(ref['wire'][str(n)])[:,:2]),1)
        print(n,'strip',xyz[n,0].round(1),'yaw',round(angles(R[n,0]),1),'end',xyz[n,PLUG].round(1),'wire',d,'miny',round(W[n,:,1].min(),1),'adapter',xyz[n,1].round(1),'prongs',R[n,1,:,2].round(2))
    for i in [0,1,PLUG]:
        print('hits',i,[(k,h[0]/8,h[-1]/8,round(imp[:,i,k].sum(),2))for k in range(len(NAMES))if k!=BODY and len(h:=np.flatnonzero(imp[:,i,k]>1e-6))])
BODY=len(BODIES)
if __name__=='__main__':
    for tag in sys.argv[1:]:show(tag,[0,149,190,201,213,252,280,330,346,360,415,470,490,550,625,693])
