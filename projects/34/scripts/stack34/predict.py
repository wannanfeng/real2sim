from common import *
from arm21 import forward
from analysis34 import tilt
def predict(tag,i,at,beg,end,step=3):
    q=np.load(W/'obs.npz')['q'];T,F=forward(q,load(J/'world.json')['offset'])
    sim=np.load(D/tag/'states.npz');p=sim['pose'];r=rotation(p);t=sim['tcp'];n=at
    P=p[n,0];k=1 if i in [6,8] else 0
    M=T[:,k];R=t[n,k,:3,:3].T@r[n,i]
    v=t[n,k,:3,:3].T@(p[n,i,:3]-t[n,k,:3,3])
    peg=P[:3]*1e3+rotation(P)@[SPOTS[i-6],0,TOP[i-6]]
    pred=(M[:,:3,:3]@v+M[:,:3,3])*1000
    print('peg',peg,'grip point',v*1000)
    for f in range(beg,end,step):print(f,np.round(peg-pred[f],1),round(float(tilt(M[f,:3,:3]@R)),1))
if __name__=='__main__':predict(sys.argv[1],*map(int,sys.argv[2:]))
