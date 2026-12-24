from model16 import *
from geometry39 import BODY
from pxr import Usd,UsdGeom as G,UsdPhysics as P,UsdUtils,PhysxSchema as X,Gf,UsdShade,PhysicsSchemaTools
import omni.physx,omni.physics.tensors as tensors
import carb,time
from functools import lru_cache
from scipy.spatial import ConvexHull
from pxr import Vt
V=lambda a:Gf.Vec3f(*np.asarray(a,float).tolist())
def quat(m):
    q=Rot.from_matrix(m[:3,:3]).as_quat()
    return Gf.Quatd(float(q[3]),Gf.Vec3d(*q[:3].tolist()))
def uncode(x):return xf(x[:3],Rot.from_quat(x[3:]).as_matrix())
def material(st,name,mu):
    mat=UsdShade.Material.Define(st,name)
    a=P.MaterialAPI.Apply(mat.GetPrim())
    a.CreateStaticFrictionAttr(float(mu));a.CreateDynamicFrictionAttr(float(.83*mu));a.CreateRestitutionAttr(0.)
    X.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr('max' if mu>=1. else 'multiply')
    return mat


class Lane:
    def add(self,j,m,mass,drag=.35):
        self.body('D%02d'%j,m,mass,False,True,drag)
        self.tf.append(m)
    def body(self,name,m,mass,kin=False,dynamic=True,drag=.35):
        self.name=name
        self.path=self.prefix+name
        obj=G.Xform.Define(self.st,self.path)
        obj.AddTranslateOp().Set(Gf.Vec3d(*(m[:3,3]+self.offset).tolist()))
        obj.AddOrientOp(G.XformOp.PrecisionDouble).Set(quat(m))
        if not dynamic:return
        prim=obj.GetPrim();P.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(kin)
        api=X.PhysxRigidBodyAPI.Apply(prim)
        api.CreateSolverPositionIterationCountAttr(20);api.CreateSolverVelocityIterationCountAttr(3)
        if not kin:
            api.CreateMaxDepenetrationVelocityAttr(.32)
            api.CreateAngularDampingAttr(float(drag))
            P.MassAPI.Apply(prim).CreateMassAttr(float(mass))
            X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
    def shape(self,p):
        P.CollisionAPI.Apply(p)
        a=X.PhysxCollisionAPI.Apply(p)
        a.CreateRestOffsetAttr(0.);a.CreateContactOffsetAttr(.001)
        UsdShade.MaterialBindingAPI.Apply(p).Bind(self.m,materialPurpose='physics')
        cat=int(self.name[1:]) if self.name[0]=='D' else BODY if self.name=='Floor' else BODY+1
        self.batch.lookup[PhysicsSchemaTools.sdfPathToInt(str(p.GetPath()))]=(self.i,cat)
    def box(self,c,d):
        cube=G.Cube.Define(self.st,self.path+'/shape%d'%self.cnt);self.cnt+=1
        cube.CreateSizeAttr(1.);cube.AddTranslateOp().Set(Gf.Vec3d(*(np.asarray(c)*.001).tolist()))
        cube.AddScaleOp().Set(V(np.asarray(d)*.001));self.shape(cube.GetPrim())
    def hull(self,v,t):
        mesh=G.Mesh.Define(self.st,self.path+'/hull%d'%self.cnt);self.cnt+=1
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(t)//3,3,dtype='i4')))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(t))
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateExtentAttr([V(v.min(0)),V(v.max(0))])
        self.shape(mesh.GetPrim())
        P.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
