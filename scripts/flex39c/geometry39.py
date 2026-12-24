"""Rest surfaces in millimetres, convex primitives and passive links. No episode data."""
from base39 import original,lru_cache,np,ConvexHull,NAMES
import itertools
@lru_cache(None)
def geo(i):
    v,t,c=original(i);v=v.copy()
    if i in (5,6,7):
        v[:,1]-=1.0 if i==5 else 1.6
        v[:,2]-=5.0 if i==5 else 4.3
    return v,t,c
def half(i):
    return 22. if i==5 else 18.
def ends(i):
    v=geo(i)[0];return v[:,0].min(),v[:,0].max()
def links(i):
    h=half(i)
    for sign,x,count in [(-1,ends(i)[0],5),(1,ends(i)[1],3)]:
        knots=np.linspace(sign*h,x,count+1)
        for j,(a,b) in enumerate(zip(knots,knots[1:])):
            yield sign,j,a,b,(a+b)*.5
def segment_ids(i):
    return list(range(15+(i-5)*8,23+(i-5)*8))
BODY=39
@lru_cache(None)
def convex(i):
    v=geo(i)[0]
    if i in (5,6,7):v=v[np.abs(v[:,0])<=half(i)+.02]
    h=ConvexHull(v)
    idx,t=np.unique(h.simplices.ravel(),return_inverse=True)
    return (v[idx]*.001).astype('f4'),t.ravel().astype('i4')
@lru_cache(None)
def walls():
    # Four sloped SDK bin walls, a thin base, a widened flange on each side.
    parts=[]
    for k in [0,1]:
        for s in [-1,1]:
            rows=[]
            for z,d,w in [(2.,110,60),(105.,134,76.5)]:
                for inset,o in itertools.product((0,2.5),[-1,1]):
                    rows.append([s*(d-inset),w*o,z] if k==0 else [d*o,s*(w-inset),z])
            v=np.array(rows)*.001
            parts.append((v.astype('f4'),ConvexHull(v).simplices.astype('i4').ravel()))
    return parts
