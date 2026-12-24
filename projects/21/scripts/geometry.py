"""Measure circular apertures and decompose the two perforated decks of the SDK rack into convex sectors."""
from tubes import *
from geometry19 import hull
from scipy.spatial import ConvexHull
AUX=np.array([[x,y]for y in (-37.,0.,37.)for x in (-91.25,-54.75,-18.25,18.25,54.75,91.25)])
def radii():
    v=mesh(0)[0];a=[]
    for z in [52,49,7,4]:
        p=v[v[:,2]==z,:2]
        for i,c in enumerate(np.vstack([WELLS,AUX])):
            d=np.linalg.norm(p-c,axis=1);r=d[d<d.min()+.16]
            a.append([z,i+1,*c,np.min(r),np.median(r),np.max(r)])
    return np.array(a)
def cell(c,r,centers,rads):
    a=np.array([[-103.5,-50],[103.5,-50],[103.5,50],[-103.5,50]])-c
    for d,r2 in zip(centers-c,rads):
        if np.linalg.norm(d)==0:continue
        dist=a@d-(d@d+r*r-r2*r2)/2
        if dist.max()<=1e-8:continue
        b=[]
        for i,p in enumerate(a):
            if (dist[i]>0)!=(dist[i-1]>0):b.append(p+(a[i-1]-p)*dist[i]/(dist[i]-dist[i-1]))
            if dist[i]<=0:b.append(p)
        a=np.array(b)
    return a
def fan(c,r,a,m,z0,z1):
    # Radial strips span adjacent boundary vertices. A chord with <.1 mm sagitta on the large holes.
    for p,q in zip(np.roll(a,1,axis=0),a):
        angle=np.arccos(np.clip(p@q/np.linalg.norm(p)/np.linalg.norm(q),-1.,1.))
        if angle<1e-6:continue
        n=int(np.ceil(m*angle/(np.pi*2)))
        t=np.linspace(np.arctan2(p[1],p[0]),np.arctan2(p[1],p[0])+angle,n+1)
        unit=np.c_[np.cos(t),np.sin(t)]
        normal=np.r_[q[1]-p[1],p[0]-q[0]]
        outer=unit*((normal@p)/(unit@normal))[:,None]
        for j in range(n):
            uv=c+np.r_[r*unit[j:j+2],outer[j:j+2]]
            yield hull(np.c_[np.tile(uv,(2,1)),np.repeat([z0,z1],4)]*.001)
@lru_cache(None)
def rack():
    parts=[];rs=radii();cs=np.vstack([WELLS,AUX])
    for z0,z1 in [(49,52),(4,7)]:
        rad=rs[rs[:,0]==z1,5]
        for j,(c,r) in enumerate(zip(cs,rad)):
            n=(32 if j<10 else 14) if z1==52 else (18 if j<10 else 10)
            parts.extend(fan(c,r,cell(c,r,cs,rad),n,z0,z1))
    # Four feet and pillar outer surfaces. Hollow screw cores enclosed by foot and deck.
    v=mesh(0)[0]
    for x in (-73.,73.):
        for y in (-41.,41.):
            d=np.linalg.norm(v[:,:2]-[x,y],axis=1)
            parts.append(hull(v[(d<5.15)&(v[:,2]<=49)]*.001))
    return parts
@lru_cache(None)
def tube(i):
    # Separate convex shell and lid, no change to radius, length or scale.
    v,t,c=mesh(i);cap=(c==[255,102,2]).all(1)
    return [hull(v[m]*.001) for m in (~cap,cap)]
if __name__=='__main__':
    a=radii();np.savetxt(ROOT/'research/holes.csv',a,fmt='%.5f',delimiter=',',header='z,index,x,y,min,median,max')
    for z in (52,49,7,4):
        print(z,a[(a[:,0]==z)&(a[:,1]<=10),5],a[(a[:,0]==z)&(a[:,1]>10),5])
    for obj in (rack(),tube(1)):
        print('parts',len(obj),'n vertices max',max(len(v) for v,t in obj),'volume cm3',sum(ConvexHull(v).volume*1e6 for v,t in obj))
