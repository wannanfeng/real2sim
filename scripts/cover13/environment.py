"""Open cups, cubes and YAM on a split worktop. No episode or motion reference in step()."""
from base13 import HERE,BODIES,NAMES,load
from physics17 import *
from press_env import Shape as YAM
from arm21 import forward,DRIVERS,ORDER,fingers21,path
from geometry19 import hull
BODY=len(BODIES)

def cup_parts(params):
    n=params['facets']
    profile=params['profile_z_outer_inner_mm']
    theta=np.arange(n+1)*2*np.pi/n
    unit=np.c_[np.cos(theta),np.sin(theta)]
    for a,b in zip(profile,profile[1:]):
        for j in range(n):
            v=[[x*r,y*r,z]for z,outer,inner in (a,b) for r in (outer,inner) for x,y in unit[j:j+2]]
            yield hull(np.asarray(v)*.001)
    v=[[x*27.7,y*27.7,z] for z in (102.6,104.8)for x,y in unit[:-1]]
    yield hull(np.asarray(v)*.001)

class Shape(YAM):
    def __init__(self,batch,index,x0,initial,par):
        self.batch=batch;self.st=batch.st;self.offset=batch.offset[index];self.i=index
        self.prefix='/World/E%03d/'%index
        self.mats={};self.tf=[];self.cnt=0;self.par=par
        def mat(key):
            self.m=material(self.st,self.prefix+key,par[key])
        mat('table_mu')
        self.body('Floor',xf([.6,.305,-.0175]),None,False,False);self.box(None,None)
        m=[xf(np.asarray(a[:3])*.001,basis(np.deg2rad(a[3]))) for a in x0]
        mat('cup_mu')
        parts=list(cup_parts(par))
        for i in range(3):
            self.add(i,m[i],par['cup_mass'],1.1)
            for v,t in parts:self.hull(v,t)
        mat('cube_mu')
        for i in range(3,6):
            self.add(i,m[i],par['cube_mass'],.6)
            self.box([0.,0.,0.],[20.,20.,20.])
        mat('grip_mu')
        for k,z in enumerate(initial):self.body('K%02d'%k,uncode(z),.08,True)
        for k,z in enumerate(initial[:4]):
            self.add(6+k,uncode(z),.034)
            for v,t in fingers21()[k]:self.hull(v,t)
            self.wrist(k,par)
            side='left' if k<2 else 'right'
            prim=self.st.GetPrimAtPath(self.prefix+'D%02d'%(6+k))
            P.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().SetTargets(
                [self.prefix+'K%02d'%num for num,key in enumerate(ORDER,4) if key in (side+'_gripper',side+'_camera')]+[self.prefix+'D%02d'%(6+(k^1))])
        assert len(self.tf)==BODY
        for i,label in enumerate(BODIES):
            prim=self.st.GetPrimAtPath(self.prefix+'D%02d'%i)
            prim.SetCustomDataByKey('label',label)
            api=X.PhysxRigidBodyAPI(prim)
            api.CreateSolverPositionIterationCountAttr(par['iterations'][0]);api.CreateSolverVelocityIterationCountAttr(par['iterations'][1])
    def shape(self,p):
        P.CollisionAPI.Apply(p)
        a=X.PhysxCollisionAPI.Apply(p)
        a.CreateRestOffsetAttr(0.);a.CreateContactOffsetAttr(.001*self.par['contact_offset_mm'])
        UsdShade.MaterialBindingAPI.Apply(p).Bind(self.m,materialPurpose='physics')
        cat=int(self.name[1:]) if self.name[0]=='D' else BODY if self.name=='Floor' else BODY+1
        if 6<=cat<=9 and self.par.get('torsion_mm',0):
            a.CreateTorsionalPatchRadiusAttr(self.par['torsion_mm']*.001)
            a.CreateMinTorsionalPatchRadiusAttr(self.par['torsion_mm']*.001)
        self.batch.lookup[PhysicsSchemaTools.sdfPathToInt(str(p.GetPath()))]=(self.i,cat,str(p.GetPath()))

# Tensor integration follows the shared press_env batch implementation.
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
        # Verify that all ten dynamic bodies were cooked and retain nontrivial counts.
        order=self.order
        self.physics=dict(
            paths=[self.body.prim_paths[i]for i in order],
            masses_kg=self.body.get_masses()[order],
            com=self.body.get_coms()[order],
            inertia=self.body.get_inertias()[order],
            collider_paths=[entry[2] for entry in self.lookup.values()])
        self.settle=[self.read()[0].copy()]
        for _ in range(HZ//4-1):
            self.advance()
            self.settle.append(self.read()[0].copy())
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
        self.params=copy.deepcopy(params or load(HERE/'world.json'))
        self.engine=None
    def close(self):
        if self.engine is not None:self.engine.close()
        self.engine=None
    def reset(self,layout,q0,save=None):
        self.close();x=np.asarray(layout,float);self.q=np.asarray(q0,float)
        if x.shape!=(6,4) or self.q.shape!=(14,) or not np.isfinite(np.r_[x.ravel(),self.q]).all():
            raise ValueError('Expected 6 initial poses and 14 robot targets')
        self.q=np.clip(self.q,*LIMITS.T)
        t,f=forward(self.q[None],self.params['offset'])
        self.engine=Batch([x],encode(f),[self.params],save)
        self.n=0;self.points=[]
        self.state=self.engine.read()[0].copy()
        return self.observe(t[0],np.zeros((BODY+2,BODY+2)))
    def observe(self,t,contacts):
        return dict(pose=self.state.copy(),q=self.q.copy(),tcp=t.copy(),contacts=contacts,
            names=NAMES[:],time=self.n/HZ,velocity=self.velocity())
    def velocity(self):
        return self.engine.body.get_velocities()[self.engine.order].copy()
    def advance(self,u):
        self.n+=1;b=self.engine
        b.step(u[None]);self.state=b.read()[0].copy()
        mat=np.zeros((BODY+2,BODY+2),dtype=np.float32)
        rows,pts=b.sim.get_contact_report()[:2]
        for h in rows:
            if not h.num_contact_data:continue
            i,j=b.lookup[h.collider0][1],b.lookup[h.collider1][1]
            for k in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                d=pts[k];x,y,z=d.impulse;imp=(x*x+y*y+z*z)**.5
                if imp>1e-7:
                    mat[i,j]+=imp;mat[j,i]+=imp
                    if min(i,j)<6 and max(i,j)!=BODY:
                        self.points.append((self.n,i,j,*d.position,x,y,z,d.separation))
        return mat
    def step(self,action):
        if self.engine is None:raise RuntimeError('reset first')
        a=np.asarray(action,float)
        if a.shape!=(14,) or not np.isfinite(a).all():raise ValueError('14 finite joint and grip targets required')
        q,t,u=path(self.q,a[None],self.params)
        m=sum(self.advance(k)for k in u[1:])
        self.q=q[-1];return self.observe(t[-1],m)
