"""Original analytic geometry. All rigid authors use SI, including passive joint anchors."""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from . import registration,robot

COLORS=dict(blue=(.08,.25,.70),orange=(.95,.35,.06),yellow=(1.,.67,.07),green=(.28,.65,.3),
            red=(.82,.16,.12),white=(.94,.93,.86),pink=(.94,.53,.48),black=(.10,.15,.18),
            wood=(.73,.48,.25),left=(.58,.8,.35),middle=(.04,.63,.53),confirm=(.1,.36,.68))


def prototype(name,shape):
    """Records separate source footprints from estimates of a physical surface."""
    if name.endswith('_button'):
        m,k=.025,1100.
        return dict(kind='switch',radius=shape['circle_radius'],body_h=.021,cap_h=.025,
            mass=.14,cap_mass=m,stiffness=k,damping=2*math.sqrt(k*m),preload=.0004,travel=.005,mu=.8)
    if name.endswith('_card'):
        return dict(kind='card',sx=shape['rectangle']['width'],sy=shape['rectangle']['height'],mass=.008,mu=.48)
    if name.endswith('_mug') or 'mug_tree' in name:
        from . import mugs
        return mugs.prototype(name,shape)
    if name.endswith('_bin'):
        return dict(kind='tray',sx=.288,sy=.19,sz=.105,wall=.004,mass=.21,mu=.52)
    if 'pepper' in name:
        from . import sorting
        return dict(**sorting.defaults('pepper'),kind='pepper',radius=shape['circle_radius']*.91,mass=.045,mu=.58)
    if 'figurine' in name:
        return dict(kind='figure',radius=shape['circle_radius'],mass=.014,mu=.55)
    if 'watch' in name:
        digital='smart' in name
        from . import sorting
        return dict(**sorting.defaults('watch'),kind='watch',case_width=.042 if digital else .034,thickness=.010,strap_width=.021 if digital else .017,
                    strap_thickness=.003,strap_length=.092,strap_mass=.014,mass=.04 if digital else .019,
                    bend=.0025,damping=.00004,lug=.00038,mu=.57)
    raise ValueError('No public construction for '+name)


def build_config(meta,clicks=None):
    fit=registration.fit(meta,clicks)
    objects={}
    for obj in meta['layout']['objects']:
        k=obj['id']
        o=prototype(k,obj['footprint']['shape'])
        objects[k]=dict(pose=fit['poses'][k]+[.001],**o)
    return dict(table=[fit['width_m'],round(fit['height_m'],5)],objects=objects),fit


def validate(c,reference):
    if set(c)!=set(reference) or not np.allclose(c['table'],reference['table'],rtol=0,atol=1e-7) or set(c['objects'])!=set(reference['objects']):
        raise ValueError('Only static prop parameters may change')
    for name,o in c['objects'].items():
        base=reference['objects'][name]
        if set(o)!=set(base) or o['kind']!=base['kind']:
            raise ValueError('Unknown fields or mechanism for '+name)
        for field,x in o.items():
            if field=='kind':
                continue
            if field=='pose':
                if type(x)!=list or len(x)!=4 or not all(type(v) in (int,float) and math.isfinite(v) for v in x):
                    raise ValueError('One static [x_m,y_m,yaw_deg,clearance_m] required')
            elif type(x) not in (int,float) or not math.isfinite(x) or x<0 or x==0 and field not in (
                 'mu','damping','preload','stiffness','bend','lug'):
                raise ValueError('Invalid passive coefficient '+name+'.'+field)
        if o['kind'] in ('cup','stand'):
            from . import mugs
            mugs.validate(o['kind'],o)
        if o['kind'] in ('pepper','figure','tray','watch'):
            from . import sorting
            sorting.validate(o['kind'],o)
        if o['kind']=='cup' and (o['wall']>=o['radius'] or o['rod']>=min(o['handle_h'],o['handle_span'])):
            raise ValueError('Closed cup cavity')
        if o['kind']=='tray' and 2*o['wall']>=min(o['sx'],o['sy'],o['sz']):
            raise ValueError('Closed bin cavity')


class Maker:
    def __init__(self,stage):
        self.stage=stage
        self.names=[]
        self.members={}
        self.shape_count=0
        self.shapes=[]

    def material(self,name,mu):
        from pxr import UsdPhysics as P,UsdShade
        mat=UsdShade.Material.Define(self.stage,'/World/'+name)
        api=P.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(float(mu))
        api.CreateDynamicFrictionAttr(float(.8*mu))
        api.CreateRestitutionAttr(0.)
        return mat.GetPath()

    def body(self,part,z,mass):
        from pxr import Gf,UsdGeom as G,UsdPhysics as P,PhysxSchema as X
        label=self.name+'_'+part
        path='/World/Props/'+label
        obj=G.Xform.Define(self.stage,path)
        obj.AddTranslateOp().Set(Gf.Vec3d(self.x,self.y,self.z+z))
        obj.AddRotateZOp().Set(float(self.yaw))
        p=obj.GetPrim()
        if mass:
            self.members.setdefault(self.name,[]).append(len(self.names))
            self.names.append(label)
            P.RigidBodyAPI.Apply(p)
            P.MassAPI.Apply(p).CreateMassAttr(float(mass))
            api=X.PhysxRigidBodyAPI.Apply(p)
            api.CreateSolverPositionIterationCountAttr(36)
            api.CreateSolverVelocityIterationCountAttr(4)
            api.CreateMaxDepenetrationVelocityAttr(1.)
            X.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
        self.path=path
        return path

    def piece(self,form,pos,size,color=None,rot=None,part=None):
        from pxr import UsdGeom as G,UsdPhysics as P,PhysxSchema as X,UsdShade,Gf
        path=self.path+f'/piece_{self.shape_count}'
        self.shape_count+=1
        if form=='box':
            obj=G.Cube.Define(self.stage,path)
            obj.CreateSizeAttr(1.)
            scale=size
        elif form=='round':
            obj=G.Cylinder.Define(self.stage,path)
            obj.CreateRadiusAttr(float(size[0]))
            obj.CreateHeightAttr(float(size[1]))
            obj.CreateAxisAttr('Z')
            scale=None
        elif form=='ball':
            obj=G.Sphere.Define(self.stage,path)
            obj.CreateRadiusAttr(float(size))
            scale=None
        else:
            raise ValueError(form)
        obj.AddTranslateOp().Set(Gf.Vec3d(*map(float,pos)))
        if rot is not None:
            q=rot.as_quat()
            obj.AddOrientOp().Set(Gf.Quatf(float(q[3]),Gf.Vec3f(*q[:3].tolist())))
        if scale is not None:
            obj.AddScaleOp().Set(Gf.Vec3f(*map(float,scale)))
        rgb=self.color if color is None else color
        obj.CreateDisplayColorAttr([Gf.Vec3f(*map(float,rgb))])
        self.shapes.append(dict(path=path,form=form,pos=list(map(float,pos)),size=size,
                                part=part or form,color=list(map(float,rgb)),
                                quat=rot.as_quat().tolist() if rot is not None else [0.,0.,0.,1.]))
        p=obj.GetPrim()
        P.CollisionAPI.Apply(p)
        col=X.PhysxCollisionAPI.Apply(p)
        col.CreateContactOffsetAttr(.00025)
        col.CreateRestOffsetAttr(0.)
        UsdShade.MaterialBindingAPI.Apply(p)
        p.CreateRelationship('material:binding:physics',False).SetTargets([self.mat])

    def rod(self,a,b,width,form='round',part=None):
        a,b=np.asarray(a),np.asarray(b)
        r=Rotation.align_vectors([(b-a)/np.linalg.norm(b-a)],[[0,0,1]])[0]
        length=np.linalg.norm(b-a)+.0004
        self.piece(form,(a+b)/2,(width/2,length) if form=='round' else [width,width,length],rot=r,part=part)

    def joint(self,a,b,angular,anchor0,anchor1,k,d,travel,target=0.):
        from pxr import Gf,UsdPhysics as P
        cls=P.RevoluteJoint if angular else P.PrismaticJoint
        j=cls.Define(self.stage,'/World/Joints/'+b.split('/')[-1])
        j.CreateBody0Rel().SetTargets([a])
        j.CreateBody1Rel().SetTargets([b])
        j.CreateLocalPos0Attr(Gf.Vec3f(*map(float,anchor0)))
        j.CreateLocalPos1Attr(Gf.Vec3f(*map(float,anchor1)))
        j.CreateAxisAttr('Y' if angular else 'Z')
        j.CreateLowerLimitAttr(-float(travel))
        j.CreateUpperLimitAttr(float(travel) if angular else 0.)
        j.CreateCollisionEnabledAttr(False)
        drv=P.DriveAPI.Apply(j.GetPrim(),'angular' if angular else 'linear')
        drv.CreateTypeAttr('force')
        drv.CreateTargetPositionAttr(float(target))
        unit=np.pi/180. if angular else 1.
        drv.CreateStiffnessAttr(float(k*unit))
        drv.CreateDampingAttr(float(d*unit))

    def add(self,name,o):
        self.name=name
        self.x,self.y,self.yaw,self.z=o['pose']
        self.mat=self.material(name,o['mu'])
        self.color=COLORS.get(name.split('_')[0],COLORS['wood'])
        k=o['kind']
        b=self.body('root',0.,o['mass'])
        if k in ('cup','stand'):
            from . import mugs
            mugs.add(self,name,o,b)
            return
        if k in ('pepper','figure','tray','watch'):
            from . import sorting
            if sorting.add(self,name,o,b):
                return
        if k=='switch':
            r,h,c=o['radius'],o['body_h'],o['cap_h']
            self.piece('round',[0,0,h/2],[r,h],COLORS['black'],part='base')
            cap=self.body('cap',0.,o['cap_mass'])
            self.piece('round',[0,0,h+c/2],[r*.89,c],part='cap')
            self.joint(b,cap,False,[0]*3,[0]*3,o['stiffness'],o['damping'],o['travel'],o['preload'])
        elif k=='card':
            self.piece('box',[0,0,.001],[o['sx'],o['sy'],.002],COLORS['wood'])
        elif k=='tray':
            x,y,z,d=(o[m] for m in ['sx','sy','sz','wall'])
            self.piece('box',[0,0,d/2],[x,y,d],part="floor")
            for sign in [-1,1]:
                self.piece('box',[sign*(x-d)/2,0,z/2],[d,y,z],part="wall")
                self.piece('box',[0,sign*(y-d)/2,z/2],[x-2*d,d,z],part="wall")
        elif k=='figure':
            r=o['radius']
            self.piece('round',[0,0,r*.6],[r*.77,r*1.2])
            self.piece('ball',[0,0,1.65*r],r*.8)
            for i in [-1,1]:
                self.piece('ball',[i*r*.54,0,r*2.18],r*.29)
        else:
            raise ValueError(k)
