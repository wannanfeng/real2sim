"""Measurements of the polarized slot mesh, plus passive inner leaves and shell inserts."""
from base20 import *
@lru_cache(None)
def geometry():
    v,_,_=mesh(0)
    result=[]
    for i,x in enumerate(SLOTS):
        pair=[]
        for s in (-1,1):
            mask=(abs(v[:,0]-x)<5)&(abs(v[:,1]-s*6.35)<2.25)
            def bounds(low,high):
                p=v[mask&(v[:,2]>=low)&(v[:,2]<=high),:2]
                return np.r_[p.min(0),p.max(0)]
            a=bounds(13,14.12);b=bounds(14.99,15.01)
            pair.append(dict(id=i+1,side=s,wall=a,entry=b))
        result.append(pair)
    return result

def install(shape,par):
    from physics17 import X,P,material
    from geometry19 import hull
    c=par.get('liner',{})
    if not c:return
    orig=shape.m
    def block(v,name):
        shape.hull(*hull(np.asarray(v)*.001))
        p=shape.st.GetPrimAtPath(shape.path+'/hull%d'%(shape.cnt-1))
        # The mass of the outlet hardware is already included in the measured body model.
        P.MassAPI.Apply(p).CreateDensityAttr(1.e-8)
        p.SetCustomDataByKey('surface',name)
        X.PhysxCollisionAPI.Apply(p).CreateContactOffsetAttr(.00006)
        X.PhysxConvexHullCollisionAPI.Apply(p).CreateHullVertexLimitAttr(64)
    if c.get('walls'):
        for pair in geometry():
            for slot in pair:
                x0,y0,x1,y1=slot['wall']
                a,b,h,d=slot['entry']
                for j,(xa,xb,ya,yb,ua,ub,va,vb) in enumerate([
                        (x0-1.8,x0,y0-1.5,y1+1.5,x0-1.8,a,y0-1.5,y1+1.5),
                        (x1,x1+1.8,y0-1.5,y1+1.5,h,x1+1.8,y0-1.5,y1+1.5),
                        (x0-1.5,x1+1.5,y0-1.8,y0,x0-1.5,x1+1.5,y0-1.8,b),
                        (x0-1.5,x1+1.5,y1,y1+1.8,x0-1.5,x1+1.5,d,y1+1.8)]):
                    vv=[[x,y,z]for z in [-7.9,14.1]for x in (xa,xb)for y in (ya,yb)]
                    vv+=[[x,y,15.]for x in (ua,ub)for y in (va,vb)]
                    block(vv,'wall_%d_%d_%d'%(slot['id'],slot['side'],j))
    if c.get('k_N_m',0)>0:
        shape.m=material(shape.st,shape.prefix+'compliant',.41)
        api=X.PhysxMaterialAPI.Apply(shape.m.GetPrim())
        api.CreateCompliantContactStiffnessAttr(float(c['k_N_m']))
        api.CreateCompliantContactDampingAttr(float(c['damping']))
        api.CreateCompliantContactAccelerationSpringAttr(False)
        for pair in geometry():
            for slot in pair:
                x0,y0,x1,y1=slot['wall']
                x=(x0+x1)/2;y=(y0+y1)/2
                for sign in (-1,1):
                    gap=c['free_gap_mm']/2
                    v=[[x+u,y+sign*j,z] for z,b in [(0.,1.05),(2.,gap),(7.,gap),(9.,1.12)]for u in (-2.6,2.6)for j in (b,1.8)]
                    block(v,'leaf_%d_%d_%d'%(slot['id'],slot['side'],sign))
    shape.m=orig
