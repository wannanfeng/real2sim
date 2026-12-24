from analysis34 import *
def inspect(folder,j,beg,end,skip=4):
    f=D/folder
    x=np.load(f/'states.npz');p=x['pose'];r=rotation(p)
    i=j-6;peg=p[:,0,:3]*1000+r[:,0]@np.r_[SPOTS[i],0.,TOP[i]]
    t=1 if j in [6,8] else 0;tcp=x['tcp'][:,t,:3,3]*1000
    hole=p[:,j,:3]*1000;st=np.load(f/'substeps.npz')
    subs=(len(st['pose'])-1)//(len(p)-1);imp=st['imp']
    for k in range(beg,min(end+1,len(p)),skip):
        mat=imp[(k-1)*subs+1:k*subs+1]
        c=mat[:,j].sum(0)
        print(k,'xyzh',np.round(hole[k],2),'h−peg',np.round(hole[k]-peg[k],2),'tilt',round(float(tilt(r[k,j])),1),'Y',round(float(yaw(r[k,j])),1),'peg',np.round(peg[k],1),'contacts',','.join((NAMES+['table','shell'])[m] for m in np.flatnonzero(c>1.e-6)))
if __name__=='__main__':inspect(sys.argv[1],*map(int,sys.argv[2:]))
