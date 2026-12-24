from common import *
import sys
def contacts(key):
    f=ROOT/'outputs'/key
    parts=load(f/'config.json')['parts']
    rows=np.load(f/'substeps.npz')['points'];rec={}
    for n,i,j,u,d,x,y,z in rows:
        (a,b),(c,k)=sorted((parts[int(i)],parts[int(j)]))
        if a==0 and c==0:continue
        if a>2:continue
        def compact(v):return v.split('_')[0]if v.startswith(('wall','handle','finger'))else v
        pair=(NAMES[a],compact(b),NAMES[c],compact(k))
        rec.setdefault(pair,[]).append([n/16,u,d*1000,x*1000,y*1000,z*1000])
    for h,x in sorted(rec.items(),key=lambda k:k[1][0][0]):
        x=np.asarray(x);print(h,'f',x[0,0],x[-1,0],'first xyz',x[0,3:].round(1),'Ns',round(x[:,1].sum(),3),'minsep',round(x[:,2].min(),3))
if __name__=='__main__':contacts(sys.argv[1])
