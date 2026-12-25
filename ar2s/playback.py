"""Export a separate, physics-free recording for timeline inspection in a USD viewer."""
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
from scipy.spatial.transform import Rotation
from .source import load


def export(run,dest):
    from pxr import Usd,UsdGeom as G,UsdLux,Gf,Vt,UsdPhysics
    if dest.exists():
        raise FileExistsError(dest)
    cfg=load(run/'construction.json')
    source=Usd.Stage.Open(str(run/'construction.usdc'))
    with np.load(run/'states.npz') as z:
        poses=np.concatenate([z['pose'],z['robot']],axis=1)
    stage=Usd.Stage.CreateNew(str(dest))
    G.SetStageUpAxis(stage,'Z')
    G.SetStageMetersPerUnit(stage,1.)
    stage.SetTimeCodesPerSecond(30.)
    stage.SetFramesPerSecond(30.)
    stage.SetStartTimeCode(0.)
    stage.SetEndTimeCode(len(poses)-1)
    stage.SetDefaultPrim(G.Xform.Define(stage,'/Recorded').GetPrim())
    stage.GetRootLayer().documentation='Post-solve preview only. Run pipeline.py to simulate. Derived from public SE3 Labs recording (CC BY 4.0) and I2RT YAM (MIT).'
    lamp=UsdLux.DomeLight.Define(stage,'/Recorded/Skylight')
    lamp.CreateIntensityAttr(550.)
    camera=G.Camera.Define(stage,'/Recorded/Overhead')
    model=cfg['calibration']['camera']
    R=np.array(model['R']).T
    pos=-R@model['t']
    rot=Rotation.from_matrix(R@np.diag([1,-1,-1])).as_quat()
    camera.AddTranslateOp().Set(Gf.Vec3d(*pos))
    camera.AddOrientOp().Set(Gf.Quatf(float(rot[-1]),Gf.Vec3f(*rot[:3].tolist())))
    camera.CreateClippingRangeAttr(Gf.Vec2f(.01,20.))
    camera.CreateFocalLengthAttr(float(model['K'][0][0]/20))
    camera.CreateHorizontalApertureAttr(32.)
    camera.CreateVerticalApertureAttr(18.)

    def copy_geometry(parent,prim):
        # Copy only display geometry. No applied schemas, constraints, drives,
        # collision properties or external material references enter this layer.
        for obj in prim.GetChildren():
            if obj.GetName().startswith('convex_'):
                continue
            path=parent.GetPath().AppendChild(obj.GetName())
            geom=stage.DefinePrim(path,obj.GetTypeName())
            for attr in obj.GetAttributes():
                k=attr.GetName()
                if k.startswith(('physics','physx','material:','state:','collection:')) or not attr.HasAuthoredValue():
                    continue
                a=geom.CreateAttribute(k,attr.GetTypeName(),False)
                a.Set(attr.Get())
                if k=='primvars:displayColor':
                    a.SetMetadata('interpolation','constant')

    table=G.Xform.Define(stage,'/Recorded/Table')
    copy_geometry(table,source.GetPrimAtPath('/World/Worktop'))
    actors=['/World/Props/'+label for label in cfg['labels']]+['/World/E000/'+k for k in cfg['station']['robot_rows']]
    for j,key in enumerate(actors):
        obj=G.Xform.Define(stage,'/Recorded/'+key.rsplit('/',1)[-1])
        copy_geometry(obj,source.GetPrimAtPath(key))
        shift=obj.AddTranslateOp()
        ori=obj.AddOrientOp()
        last=None
        for i,pose in enumerate(poses[:,j]):
            q=pose[3:]
            if last is not None and q@last<0:
                q=-q
            last=q
            shift.Set(Gf.Vec3d(*pose[:3].tolist()),float(i))
            ori.Set(Gf.Quatf(float(q[-1]),Gf.Vec3f(*q[:3].tolist())),float(i))
    stage.GetRootLayer().Save()
    reopened=Usd.Stage.Open(str(dest))
    if (any(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in reopened.Traverse()) or
            reopened.GetPrimAtPath('/Recorded/D00').GetAttribute('xformOp:translate').GetNumTimeSamples()!=len(poses)):
        raise RuntimeError('Invalid display layer')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('trial',type=Path)
    parser.add_argument('destination',type=Path)
    a=parser.parse_args()
    export(a.trial,a.destination)
