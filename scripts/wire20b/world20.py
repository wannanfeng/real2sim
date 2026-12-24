"""Articulated, freely sliding disconnected strip, wire and adapter. SI PhysX simulation."""
from base20 import HERE,BODIES,NAMES,load,PAD,PLUG,LINKS,SLOTS,mesh
from physics17 import *
from solve21 import Arm21
from arm21 import forward,DRIVERS,ORDER,fingers21,path
from geometry19 import hull
BODY=len(BODIES)

def yaw(p):
    return xf(np.asarray(p[:3])*.001,basis(np.deg2rad(p[3])))
def aligned(direction):
    x=direction/np.linalg.norm(direction)
    y=np.cross([0,0,1],x);y/=np.linalg.norm(y)
    return np.stack([x,y,np.cross(x,y)],axis=1)

class Shape(Arm21,Lane):
    def __init__(self,batch,index,x0,initial,par):
        self.batch=batch;self.st=batch.st;self.offset=batch.offset[index];self.i=index
        self.prefix='/World/E%03d/'%index
        self.mats={};self.tf=[];self.cnt=0;self.par=par
        def mat(key):
            self.m=material(self.st,self.prefix+key,par[key])
        mat('table_mu')
        self.body('Floor',xf([.6,.305,-.0175]),None,False,False);(Lane.box(self,[0.,0.,10.5],[1194.,610.,14.]) if par.get('flat_support') else self.box(None,None))
        mat('strip_mu')
        self.add(0,yaw(x0['strip']),par['strip_mass'],1.5)
        self.strip(par)
        if par.get('liner'):
            from liner20 import install
            install(self,par)
        mat('adapter_mu')
        a=x0['adapter'];self.add(1,xf(np.array(a[:3])*.001,basis(np.deg2rad(a[3]))@Rot.from_euler('x',90,degrees=True).as_matrix()),par['adapter_mass'],1.)
        v=mesh(1)[0]
        self.hull(*hull(v[v[:,2]<=20.01]*.001))
        if par.get('liner',{}).get('seat'):
            # The full-width planar support present on the SDK face can be lost in hull simplification.
            self.box([0,0,19.2],[34.,23.6,1.6])
            face=self.st.GetPrimAtPath(self.path+'/shape%d'%(self.cnt-1))
            P.MassAPI.Apply(face).CreateDensityAttr(1.e-8)
            X.PhysxCollisionAPI.Apply(face).CreateContactOffsetAttr(.00006)
            face.SetCustomDataByKey('surface','seat_plane')
        for s in [-1,1]:
            self.box([s*6.35,0,27.8],[1.5,6,15.6])
            blade=self.st.GetPrimAtPath(self.path+'/shape%d'%(self.cnt-1))
            blade.SetCustomDataByKey('surface','blade_%d'%s)
        mat('wire_mu')
        points=np.array(x0['wire'])*.001
        for j,(p,q) in enumerate(zip(points,points[1:])):
            k=j+2
            self.add(k,xf(.5*(p+q),aligned(q-p)),par['wire_mass']/LINKS,.35)
            seg=G.Capsule.Define(self.st,self.path+'/cable')
            seg.CreateAxisAttr('X');seg.CreateRadiusAttr(par['radius_mm']*.001);seg.CreateHeightAttr(float(np.linalg.norm(q-p)))
            self.shape(seg.GetPrim())
            self.bend(0 if j==0 else k-1,k,p,par)
        mat('plug_mu')
        self.add(PLUG,yaw(x0['plug']),par['plug_mass'],.8)
        v,t,c=mesh(PLUG)
        self.hull(*hull(v[v[:,0]<13]*.001))
        for s in [-1,1]:self.box([21,s*6.35,1.6],[15,1.55,6.])
        self.box([21,0,-6.8],[17,4.1,4.1])
        self.bend(PLUG-1,PLUG,points[-1],par)
        mat('grip_mu')
        for k,z in enumerate(initial):self.body('K%02d'%k,uncode(z),.08,True)
        for k,z in enumerate(initial[:4]):
            self.add(PAD+k,uncode(z),.034)
            for v,t in fingers21()[k]:self.hull(v,t)
            self.wrist(k,par)
            side='left' if k<2 else 'right'
            prim=self.st.GetPrimAtPath(self.prefix+'D%02d'%(PAD+k))
            P.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().SetTargets(
                [self.prefix+'K%02d'%num for num,key in enumerate(ORDER,4) if key in (side+'_gripper',side+'_camera')]+[self.prefix+'D%02d'%(PAD+(k^1))])
        assert len(self.tf)==BODY
        for i,label in enumerate(BODIES):
            prim=self.st.GetPrimAtPath(self.prefix+'D%02d'%i)
            prim.SetCustomDataByKey('label',label)
            api=X.PhysxRigidBodyAPI(prim)
            api.CreateSolverPositionIterationCountAttr(par['iterations'][0]);api.CreateSolverVelocityIterationCountAttr(par['iterations'][1])
    def strip(self,par):
        # 30 mm shell with six open twin slots. Local deck z=15 mm.
        self.box([0,0,-11.5],[250,40,7])
        sx,sy=par['slot_size_mm'];bevel=par['bevel_mm']
        def wall(x0,x1,y0,y1,faces):
            # Straight internal wall to z=13 and a chamfer for the final 2 mm.
            if not bevel:
                self.box([(x0+x1)/2,(y0+y1)/2,3.5],[x1-x0,y1-y0,23])
                return
            a,b,c,d=faces
            points=[[x,y,z] for z in [-8,13,15] for x in [x0+a*bevel*(z==15),x1-b*bevel*(z==15)] for y in [y0+c*bevel*(z==15),y1-d*bevel*(z==15)]]
            self.hull(*hull(np.asarray(points)*.001))
        prev=-125.
        for x in SLOTS[::-1]:
            wall(prev,x-sx/2,-20,20,(int(prev>-125),1,0,0))
            for lo,hi in [(-20,-6.35-sy/2),(-6.35+sy/2,6.35-sy/2),(6.35+sy/2,20)]:
                # Extend the cross-bars to meet the longitudinal walls at the top.
                self.box([x,(lo+hi)/2,2.5],[sx,hi-lo,21])
                v=[[xx,y,z]for z in [13,15]for xx in [x-sx/2-bevel*(z==15),x+sx/2+bevel*(z==15)] for y in [lo+bevel*(lo>-20)*(z==15),hi-bevel*(hi<20)*(z==15)]]
                self.hull(*hull(np.asarray(v)*.001))
            prev=x+sx/2
        wall(prev,125,-20,20,(1,0,0,0))
        self.box([93.3,0,17.1],[15.8,23,4.2])
        self.box([132.5,0,-1],[15,7.5,7.5])
    def bend(self,i,k,p,par):
        # D6: common anchor with translation locked. Independent passive angular springs.
        # The local frames agree at the initial curve, so the drives have a fixed rest bend.
        j=P.Joint.Define(self.st,self.prefix+'Bend%02d'%k)
        j.CreateBody0Rel().SetTargets([self.prefix+'D%02d'%i])
        j.CreateBody1Rel().SetTargets([self.prefix+'D%02d'%k])
        a,b=self.tf[i],self.tf[k]
        j.CreateLocalPos0Attr(V(a[:3,:3].T@(p-a[:3,3])))
        j.CreateLocalPos1Attr(V(b[:3,:3].T@(p-b[:3,3])))
        j.CreateLocalRot0Attr(Gf.Quatf(quat(np.linalg.inv(a)@b)))
        j.CreateLocalRot1Attr(Gf.Quatf(1.))
        j.CreateCollisionEnabledAttr(False)
        for axis in ('transX','transY','transZ'):
            lim=P.LimitAPI.Apply(j.GetPrim(),axis);lim.CreateLowAttr(1.);lim.CreateHighAttr(-1.)
        for axis in ('rotX','rotY','rotZ'):
            drive=P.DriveAPI.Apply(j.GetPrim(),axis)
            drive.CreateTypeAttr('force')
            drive.CreateStiffnessAttr(float(par['angular_stiffness']*np.pi/180))
            drive.CreateDampingAttr(float(par['angular_damping']*np.pi/180))
            drive.CreateTargetPositionAttr(0.)
    def shape(self,p):
        P.CollisionAPI.Apply(p)
        a=X.PhysxCollisionAPI.Apply(p)
        a.CreateRestOffsetAttr(0.);a.CreateContactOffsetAttr(.001*self.par['contact_offset_mm'])
        UsdShade.MaterialBindingAPI.Apply(p).Bind(self.m,materialPurpose='physics')
        cat=int(self.name[1:]) if self.name[0]=='D' else BODY if self.name=='Floor' else BODY+1
        if PAD<=cat<BODY and self.par.get('torsion_mm',0):
            a.CreateTorsionalPatchRadiusAttr(self.par['torsion_mm']*.001)
            a.CreateMinTorsionalPatchRadiusAttr(self.par['torsion_mm']*.001)
        self.batch.lookup[PhysicsSchemaTools.sdfPathToInt(str(p.GetPath()))]=(self.i,cat,str(p.GetPath()))
    def wrist(self,k,par):
        # Translation servo with finite force and compliance off the closing axis as well.
        root=self.prefix
        joint=P.Joint.Define(self.st,root+'Wrist%d'%k)
        joint.CreateBody0Rel().SetTargets([root+'K%02d'%k]);joint.CreateBody1Rel().SetTargets([root+'D%02d'%(k+PAD)])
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
        # Verify that all dynamic bodies were cooked and retain nontrivial counts.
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
        self.close();x=copy.deepcopy(layout);self.q=np.asarray(q0,float)
        if np.shape(x["wire"])!=(LINKS+1,3) or self.q.shape!=(14,) or not np.isfinite(np.r_[np.asarray(x["wire"]).ravel(),self.q]).all():
            raise ValueError('Expected object layout and 14 robot targets')
        self.q=np.clip(self.q,*LIMITS.T)
        t,f=forward(self.q[None],self.params['offset'])
        self.engine=Batch([x],encode(f),[self.params],save)
        self.n=0;self.points=[];self.part_hits=[]
        self.part_names=[self.engine.st.GetPrimAtPath(v[2]).GetCustomDataByKey('surface') or v[2].split('/')[-1] for v in self.engine.lookup.values()]
        self.part_ids={k:i for i,k in enumerate(self.engine.lookup)}
        self.engine.physics['part_names']=self.part_names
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
                if (i==0 and j==1)or(i==1 and j==0):
                    self.part_hits.append((self.n,self.part_ids[h.collider0 if i==0 else h.collider1],self.part_ids[h.collider1 if i==0 else h.collider0],*d.position,imp,d.separation))
                if imp>1e-7:
                    mat[i,j]+=imp;mat[j,i]+=imp
                    if min(i,j)<PAD and max(i,j)!=BODY:
                        self.points.append((self.n,i,j,*d.position,x,y,z,d.separation))
        return mat
    def step(self,action):
        if self.engine is None:raise RuntimeError('reset first')
        a=np.asarray(action,float)
        if a.shape!=(14,) or not np.isfinite(a).all():raise ValueError('14 finite joint and grip targets required')
        q,t,u=path(self.q,a[None],self.params)
        m=sum(self.advance(k)for k in u[1:])
        self.q=q[-1];return self.observe(t[-1],m)
