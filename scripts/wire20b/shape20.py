"""Read USD collision prims and compare to the measured SDK apertures, independent of trajectory."""
from base20 import *
from liner20 import geometry
def check(f):
    from pxr import Usd,UsdPhysics as P
    st=Usd.Stage.Open(str(f/'construction.usdc'))
    def tagged():
        for prim in st.Traverse():
            surface=prim.GetCustomDataByKey('surface')
            if surface:
                assert prim.HasAPI(P.CollisionAPI)
                yield surface,prim
    parts=dict(tagged());assert len(parts)==48+24+2+1
    v=mesh(1)[0]
    def box(tag):
        a=parts[tag];c=np.array(a.GetAttribute('xformOp:translate').Get())*1000
        h=np.array(a.GetAttribute('xformOp:scale').Get())*500
        return np.stack([c-h,c+h])
    def vertices(tag):
        return np.asarray(parts[tag].GetAttribute('points').Get(),dtype=float)*1000
    report=[]
    for pair in geometry():
        for slot in pair:
            s=slot['side'];i=slot['id'];edges={}
            for z,layer in [(14.1,'wall'),(15,'entry')]:
                # Four independent hulls. Sample their inner surfaces facing the blade.
                bounds=[]
                for j in range(4):
                    pts=vertices(f'wall_{i}_{s}_{j}')
                    axis=j//2
                    active=pts[np.isclose(pts[:,2],z),axis]
                    bounds.append(active.max()if j%2==0 else active.min())
                b=np.array(bounds)[[0,2,1,3]]
                np.testing.assert_allclose(b,slot[layer],rtol=0,atol=.00001)
                edges[layer]=b
            inner=[]
            for side in [-1,1]:
                label=f'leaf_{i}_{s}_{side}'
                shell=parts[label];pts=vertices(label)
                assert shell.GetRelationship('material:binding:physics').GetTargets()[0].name=='compliant'
                inner.append(pts[:,1].min()if side==1 else pts[:,1].max())
            np.testing.assert_allclose(inner,s*6.35+np.array([-.65,.65]),atol=.00001)
            report.append(dict(id=i,side=s,usd_mm=edges,leaf_gap_mm=inner[1]-inner[0]))
    material=st.GetPrimAtPath('/World/E000/compliant')
    cfg=load(f/'config.json')['params']['liner']
    for key,name in [('Stiffness','k_N_m'),('Damping','damping')]:
        val=material.GetAttribute('physxMaterial:compliantContact'+key).Get()
        np.testing.assert_allclose(val,cfg[name],atol=1.e-5)
    for s in [-1,1]:
        xyz=v[(v[:,0]*s>0)&(v[:,2]>20.01)]
        lo=xyz.min(0);lo[2]=20.
        np.testing.assert_allclose(box(f'blade_{s}'),[lo,xyz.max(0)],rtol=0,atol=.00001)
    np.testing.assert_allclose(box('seat_plane')[1,2],20.,atol=.00001)
    joints=[p for p in st.Traverse()if p.IsA(P.Joint)]
    assert len(joints)==21
    for j in joints:
        for rel in ['physics:body0','physics:body1']:
            assert not any(t.name=='D01'for t in j.GetRelationship(rel).GetTargets())
    check=dict(sdk_wall_and_entry_matched=12,usd=report,leaf_material=cfg,
        blades=[box('blade_-1'),box('blade_1')],seat=box('seat_plane'),joints=len(joints),adapter_joints=0)
    dump(f/'geometry.json',check)
    print('USD COLLIDERS OK 12 apertures 24 leaves 2 blades 0 adapter joints',flush=True)
if __name__=='__main__':check(D/'final')
