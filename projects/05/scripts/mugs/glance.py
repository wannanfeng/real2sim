from common import *
from threading05 import threading
import sys
for tag in sys.argv[1:]:
 f=ROOT/'outputs'/tag
 if not (f/'config.json').exists():continue
 p=np.load(f/'states.npz')['pose'];m=matrices(p)
 y=np.mod(np.degrees(np.arctan2(m[:,:3,1,0],m[:,:3,0,0])),360)
 t=np.degrees(np.arccos(np.clip(m[:,:3,2,2],-1.,1.)))
 print(tag,end=' ')
 for i,frames in enumerate([[180,218,345,650,983],[424,540,577,620,983],[729,851,895,924,983]]):
    ids=[n for n in frames if n<len(p)]
    if not ids:continue
    print('%d'%i+' '.join(f' f{n} ({x:.1f} {u:.1f} {z:.1f}) {a:.1f}° tilt{b:.1f}' for n,(x,u,z),a,b in zip(ids,p[ids,i,:3]*1000,y[ids,i],t[ids,i])),end=' ')
    if i:
        o=threading(p,i)
        for k,r in enumerate(o['threaded'].T):
            if r.any():print('PEG',k+1,np.where(r)[0][[0,-1]],'N',sum(r),end=' ')
 print()
