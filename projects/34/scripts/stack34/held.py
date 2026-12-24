"""Offline FK diagnostic. Predict hole/peg offsets assuming current grasp does not slip."""
from analysis34 import *
def print_hold(folder,j,n,beg,end,skip):
    x=np.load(D/folder/'states.npz');p=x['pose'];r=rotation(p)
    k=1 if j in [6,8] else 0;T=x['tcp'][:,k]
    i=j-6
    peg=p[n,0,:3]*1000+r[n,0]@np.array([SPOTS[i],0.,TOP[i]])
    rel=T[n,:3,:3].T@(p[n,j,:3]-T[n,:3,3]);rot=T[n,:3,:3].T@r[n,j]
    h=(T[:,:3,:3]@rel+T[:,:3,3])*1000
    o=T[:,:3,:3]@rot
    print('frozen n',n,'peg',peg.round(2),'local',rel*1000)
    for f in range(beg,min(len(p),end+1),skip):
        print(f,'P-H',np.round(peg-h[f],2),'xy offset',round(norm(peg[:2]-h[f,:2]),1),'tilt',round(float(tilt(o[f])),2))
if __name__=='__main__':print_hold(sys.argv[1],*map(int,sys.argv[2:]))
