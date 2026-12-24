from physics17 import *
from arm21 import ORDER,shells21
class Arm21:
    def body(self,name,*args,**kwargs):
        super().body(name,*args,**kwargs)
        if name.startswith('K') and int(name[1:])>=4:
            key=ORDER[int(name[1:])-4]
            v,t=shells21()[key]
            # PhysX permits actual triangle meshes on kinematic bodies.
            m=G.Mesh.Define(self.st,self.path+'/surface')
            m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
            m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(t)//3,3,dtype='i4')))
            m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(t))
            m.CreateSubdivisionSchemeAttr('none');m.CreateDoubleSidedAttr(True)
            m.CreateExtentAttr([V(v.min(0)),V(v.max(0))])
            self.shape(m.GetPrim())
            P.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr('none')
            m.GetPrim().SetCustomDataByKey('part21',key)
    def box(self,c,d):
        if self.name.startswith('K'):return
        if self.name=='Floor':
            # The two Task 03 worktop panels use the same transform as export17.
            # Use independent supports with their actual seam and underside.
            for j in (-1,1):
                super().box([j*298.5,0.,10.5],[596.005,610.,14.])
            return
        return super().box(c,d)
