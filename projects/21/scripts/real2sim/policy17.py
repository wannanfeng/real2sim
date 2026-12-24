"""External robot controller. Smooth Cartesian correction knots around the recorded follower reference.
Only produces joint targets. No object substep or state is written here."""
from model16 import *
from scipy.interpolate import PchipInterpolator

def wrist(q,s):
    links,tip=CHAINS[s]
    m=xf(BASES[s],basis(np.pi/2))
    origins=[];axes=[]
    for j,(fixed,axis,_) in enumerate(links):
        m=m@fixed
        axes.append(np.broadcast_to(m[...,:3,:3]@axis,(len(q),3)))
        origins.append(np.broadcast_to(m[...,:3,3],(len(q),3)))
        r=Rot.from_rotvec(q[:,j,None]*axis).as_matrix()
        h=np.broadcast_to(np.eye(4),(len(q),4,4)).copy();h[:,:3,:3]=r
        m=m@h
    m=m@tip
    p=m[:,:3,3];a=np.stack(axes,1)
    jac=np.concatenate((np.cross(a,p[:,None]-np.stack(origins,1)),.11*a),axis=-1).transpose(0,2,1)
    return m,jac

def adjust(actions,s,knots):
    knots=np.array(knots,float)
    fs=np.arange(1,len(actions)+1)
    ii=np.where((fs>knots[0,0])&(fs<knots[-1,0]))[0]
    if len(ii)==0:return
    z=PchipInterpolator(knots[:,0],knots[:,1:],axis=0)(fs[ii])
    J=slice(s*7,s*7+6)
    q=actions[ii,J].copy()
    m0,_=wrist(q,s)
    target=m0[:,:3,3]+z[:,:3]*.001
    orient=Rot.from_rotvec(np.deg2rad(z[:,3:])).as_matrix()@m0[:,:3,:3]
    for _ in range(9):
        now,jac=wrist(q,s)
        e=np.c_[target-now[:,:3,3],.11*Rot.from_matrix(orient@now[:,:3,:3].transpose(0,2,1)).as_rotvec()]
        jt=jac.transpose(0,2,1)
        dq=np.linalg.solve(jt@jac+.000025*np.eye(6),jt@e[:,:,None])[...,0]
        q=np.clip(q+np.clip(dq,-.14,.14),*LIMITS[J].T)
    actions[ii,J]=q

