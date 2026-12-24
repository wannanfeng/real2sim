"""One free board, 9 unbound pieces. Runtime depends on initial state and current action only."""
from physics17 import *
from arm21 import forward,DRIVERS,ORDER,fingers21,path
from solve21 import Arm21
from common import J,load,BODY,NAMES
from geometry import collider
from physics17 import Lane as Core
FINGERS=10
class Shape(Arm21,Core):
    def __init__(self,batch,index,x0,initial,par):
        self.batch=batch;self.st=batch.st;self.offset=batch.offset[index];self.i=index
        self.prefix='/World/E%03d/'%index
        self.mats={};self.tf=[];self.cnt=0;self.par=par
        def mat(mu):
            if mu not in self.mats:self.mats[mu]=material(self.st,self.prefix+'M'+str(len(self.mats)),mu)
            self.m=self.mats[mu]
        mat(par['table_mu'])
        self.body('Floor',xf([.6,.305,-.0175]),None,False,False);self.box(None,None)
        mat(par['wood_mu'])
        for i,a in enumerate(x0):
            m=xf(np.asarray(a[:3])*.001,basis(np.deg2rad(a[3])))
            self.add(i,m,par['masses_kg'][i],par['angular_damping'])
            for v,t in collider(i):
                Core.hull(self,v,t)
                prim=self.st.GetPrimAtPath(self.path+'/hull%d'%(self.cnt-1))
                X.PhysxConvexHullCollisionAPI.Apply(prim).CreateHullVertexLimitAttr(255)
        mat(par['grip_mu'])
        for k,z in enumerate(initial):self.body('K%02d'%k,uncode(z),.08,True)
        for k,z in enumerate(initial[:4]):
            self.add(FINGERS+k,uncode(z),.034)
            for v,t in fingers21()[k]:Core.hull(self,v,t)
            self.wrist(k,par)
            side='left' if k<2 else 'right'
            prim=self.st.GetPrimAtPath(self.prefix+'D%02d'%(FINGERS+k))
            P.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().SetTargets(
                [self.prefix+'K%02d'%num for num,key in enumerate(ORDER,4) if key in (side+'_gripper',side+'_camera')]+[self.prefix+'D%02d'%(FINGERS+(k^1))])
        assert len(self.tf)==BODY
        for i in range(BODY):
            api=X.PhysxRigidBodyAPI(self.st.GetPrimAtPath(self.prefix+'D%02d'%i))
            api.CreateSolverPositionIterationCountAttr(par['iterations'][0]);api.CreateSolverVelocityIterationCountAttr(par['iterations'][1])
    def shape(self,p):
        super().shape(p)
        X.PhysxCollisionAPI(p).CreateContactOffsetAttr(self.par['contact_offset_mm']*.001)
        cat=int(self.name[1:]) if self.name[0]=='D' else BODY if self.name=='Floor' else BODY+1
        self.batch.lookup[PhysicsSchemaTools.sdfPathToInt(str(p.GetPath()))]=(self.i,cat,str(p.GetPath()))
    def wrist(self,k,par):
        # Translation servo with finite force and compliance off the closing axis as well.
        root=self.prefix
        joint=P.Joint.Define(self.st,root+'Wrist%d'%k)
        joint.CreateBody0Rel().SetTargets([root+'K%02d'%k]);joint.CreateBody1Rel().SetTargets([root+'D%02d'%(k+FINGERS)])
        for axis in ['rotX','rotY','rotZ']:
            lim=P.LimitAPI.Apply(joint.GetPrim(),axis)
            lim.CreateLowAttr(1.);lim.CreateHighAttr(-1.)
        for axis in ['transX','transY','transZ']:
            drv=P.DriveAPI.Apply(joint.GetPrim(),axis)
            along=axis=='transX'
            stiffness=par['pad_spring'] if along else par['transverse']
            drv.CreateTypeAttr('force')
            drv.CreateStiffnessAttr(float(stiffness))
            drv.CreateDampingAttr(float(2*np.sqrt(stiffness*.034)))
            drv.CreateMaxForceAttr(float(par['pad_limit'] if along else par['trans_limit']))
            drv.CreateTargetPositionAttr(0.)
class Batch:
    lane_type=Shape
    def __init__(self,layouts,init,params,save=None):
        self.n=len(params)
        self.lookup={}
        self.offset=np.array([[3*(i%6),3*(i//6),0.] for i in range(self.n)],np.float32)
        self.st=st=Usd.Stage.CreateInMemory()
        G.SetStageUpAxis(st,G.Tokens.z);G.SetStageMetersPerUnit(st,1.);P.SetStageKilogramsPerUnit(st,1.)
        st.SetDefaultPrim(G.Xform.Define(st,'/World').GetPrim())
        s=P.Scene.Define(st,'/World/Physics')
        s.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));s.CreateGravityMagnitudeAttr(9.81)
        props=X.PhysxSceneAPI.Apply(s.GetPrim());props.CreateEnableGPUDynamicsAttr(False)
        props.CreateBroadphaseTypeAttr('MBP');props.CreateSolverTypeAttr('TGS')
        props.CreateTimeStepsPerSecondAttr(HZ)
        for i,x in enumerate(layouts):self.lane_type(self,i,x,init[i],params[i])
        if save:st.GetRootLayer().Export(str(save))
        self.cache=UsdUtils.StageCache.Get();self.sid=self.cache.Insert(st)
        self.sim=omni.physx.get_physx_simulation_interface()
        self.sim.attach_stage(self.sid.ToLongInt())
        self.tick=0
        self.advance()
        self.sv=tensors.create_simulation_view('numpy',self.sid.ToLongInt())
        self.driver=self.sv.create_rigid_body_view('/World/E*/K*')
        self.body=self.sv.create_rigid_body_view('/World/E*/D*')
        def key(p):
            _,_,a,b=p.split('/');return (int(a[1:]),int(b[1:]))
        self.slot=np.array([key(s) for s in self.driver.prim_paths])
        self.order=np.array([i*BODY+j for i,j in map(key,self.body.prim_paths)]).argsort()
        self.indices=np.arange(len(self.slot),dtype='uint32')
        assert len(self.slot)==DRIVERS*self.n and len(self.order)==BODY*self.n
        self.before=self.read()[0].copy()
        for _ in range(HZ//3-1):self.advance()
    def advance(self):
        self.tick+=1
        self.sim.simulate(1/HZ,self.tick/HZ);self.sim.fetch_results()
    def step(self,targets):
        batch=self.slot[:,0]
        x=targets[batch,self.slot[:,1]]
        x[:,:3]+=self.offset[batch]
        self.driver.set_kinematic_targets(x,self.indices)
        self.advance()
    def read(self):
        t=self.body.get_transforms()[self.order].reshape(self.n,BODY,7)
        t[:,:,:3]-=self.offset[:,None]
        return t
    def close(self):
        self.body=self.driver=self.sv=None
        self.sim.detach_stage();self.cache.Erase(self.sid)


class World:
    def __init__(self,params=None):
        self.params=copy.deepcopy(params or load(J/'world.json'));self.engine=None
    def close(self):
        if self.engine is not None:self.engine.close()
        self.engine=None
    def reset(self,layout,q0,save=None):
        self.close();x=np.asarray(layout,float);self.q=np.asarray(q0,float)
        if x.shape!=(10,4) or self.q.shape!=(14,) or not np.isfinite(np.r_[x.ravel(),self.q]).all():
            raise ValueError('Expected 10 initial poses and 14 robot targets')
        self.q=np.clip(self.q,*LIMITS.T)
        t,f=forward(self.q[None],self.params['offset'])
        self.engine=Batch([x],encode(f),[self.params],save)
        self.n=0;self.state=self.engine.read()[0].copy();self.touch=[]
        return self.observe(t[0],np.zeros((BODY+2,BODY+2)))
    def observe(self,t,contacts):
        return dict(pose=self.state.copy(),q=self.q.copy(),tcp=t.copy(),contacts=contacts,
            names=NAMES[:],time=self.n/HZ)
    def advance(self,u,contacts=True,detail=False):
        self.n+=1;b=self.engine
        b.step(u[None]);self.state=b.read()[0].copy()
        mat=np.zeros((BODY+2,BODY+2),dtype=np.float32)
        if contacts:
            rows,pts=b.sim.get_contact_report()[:2]
            for h in rows:
                if not h.num_contact_data:continue
                i,j=b.lookup[h.collider0][1],b.lookup[h.collider1][1]
                value=0.
                for k in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    x,y,z=pts[k].impulse;imp=(x*x+y*y+z*z)**.5
                    if imp>1e-7:
                        value+=imp
                        if detail and (10<=i<14 or 10<=j<14 or (0 in (i,j) and 6<=max(i,j)<10)):
                            self.touch.append((self.n,i,j,*pts[k].position,pts[k].separation,x,y,z))
                if value:mat[i,j]+=value;mat[j,i]+=value
        return mat
    def step(self,action):
        if self.engine is None:raise RuntimeError('reset first')
        a=np.asarray(action,float)
        if a.shape!=(14,) or not np.isfinite(a).all():raise ValueError('14 finite joint and grip targets required')
        q,t,u=path(self.q,a[None],self.params)
        m=sum(self.advance(k)for k in u[1:])
        self.q=q[-1];return self.observe(t[-1],m)
