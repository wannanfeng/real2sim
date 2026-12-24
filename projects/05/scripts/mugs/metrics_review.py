from common import *
from review_contact import stats
from scipy.signal import find_peaks
import sys
ph=[[580,595,595,607],[608,621,622,633],[634,646,647,660],[661,672,673,686]]
def cycles(signal):
    return np.array([[i+signal[i:j+1].argmax(),k+signal[k:h+1].argmin(),signal[i:j+1].max()-signal[k:h+1].min()]for i,j,k,h in ph])
def diagnose(f,detail=False):
    z=np.load(f/'states.npz');p=z['pose'];m=matrices(p[:,:3]);x=stats(f)[::16]
    raw=np.load(f/'substeps.npz');q=raw['points'];parts=load(f/'config.json')['parts']
    a,b=np.asarray([v[0]for v in parts])[q[:,1:3].astype(int)].T
    ca,cb=np.asarray([v[1]for v in parts])[q[:,1:3].astype(int)].T
    sk=np.where(a==0,ca,cb)
    def limits(mask):
        v=q[mask]
        return (v[0,0]/16,v[-1,0]/16,round(v[:,3].sum(),4))if len(v)else ()
    w=(np.minimum(a,b)==0)&(np.maximum(a,b)==1)
    h=(np.minimum(a,b)==1)&(np.maximum(a,b)==4)&(q[:,0]>580*16)
    loc=np.linalg.norm(p[345,0,:2]*1e3-[588,312]);basea=x[:,1]
    print(f.name,'rackXYerr',round(float(loc),1),'yaw',np.round([basea[345],basea[500:530].mean(),basea[533:550].min(),np.median(basea[575:621])],1),
      'L1',limits(h),'post',limits(w&(sk=='post')),'plate',limits(w&(sk=='base')),'peg',limits(w&(sk=='peg_1')))
    if len(x)>700:
        sig=x[:,6]
        print('peakV',cycles(sig)[:,0].astype(int),'span',cycles(sig)[:,2].round(1),'az span',cycles(x[:,3])[:,2].round(1),'residual',np.ptp(sig[710:760]).round(2),'Pfinal',np.round(p[-1,1,:3]*1000,1))
        for i,u in enumerate([x[:,2],x[:,3],x[:,6]]):
            if detail or i==2:
                k=find_peaks(u[580:720],prominence=(2 if i<2 else 1),distance=10)[0]+580
                l=find_peaks(-u[580:720],prominence=(2 if i<2 else 1),distance=10)[0]+580
                print(i,'max',k,u[k].round(1),'min',l,u[l].round(1))
if __name__=='__main__':
    for name in sys.argv[1:]:
        f=Path(name)
        if not f.is_dir():f=ROOT/'outputs'/name
        if (f/'config.json').exists():diagnose(f)
