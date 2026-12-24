"""Desk extrinsics from table edges and f0 masks only. Post-contact samples are checks."""
from desk import *
from geometry import mesh
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
def extrinsic():
    prior=s['desk_cameras']['C']
    def extr(x):return dict(R=Rot.from_rotvec(x[:3]).as_matrix()@prior['world_to_camera_R'],eye_mm=x[3:])
    def residual(x):
        E=extr(x)
        left=world([[132.5,160],[125.5,180],[120.5,200],[114.5,220],[100.5,260],[94.5,280],[88.5,300]],0,E)[:,0]-3
        right=world(np.c_[[489.5,495.5,500.5,506.5,511.5,517.5,522.5,528.5,533.5],range(160,321,20)],0,E)[:,0]-1197
        seam=world([[311.5,168],[311,236],[311,310]],0,E)[:,0]-600
        far=world([[157,149.5],[240,149.5],[300,149.5],[362,149.5],[420,150.5],[456,150.5]],0,E)[:,1]-610
        near=world([[240,347.5],[270,347.5],[300,347.5],[335,347.5],[450,344.5]],0,E)[:,1]
        return np.r_[left,right,seam,far,near,x[:3]*300]
    fit=least_squares(residual,np.r_[0.,0.,0.,prior['eye_mm']],loss='soft_l1',f_scale=2.)
    E=extr(fit.x);E['edge_rmse_mm']=np.sqrt(np.mean(fit.fun[:-3]**2))
    E['resid_mm']=fit.fun[:-3]
    return E
def align(E):
    im=np.load(W/'topdown_left.npy',mmap_mode='r')
    # Colors, top image f0. Centers of the colored face at nominal top height.
    uv=np.array([[363.7,184.7],[350.6,180.9],[339,176.4],[328,172.6],[314.7,167.6]])
    xyz=world(uv,26,E);rot=np.degrees(np.arctan2(*(xyz[-1,:2]-xyz[0,:2])[::-1]))
    rot0=Rot.from_euler('z',rot,degrees=True).as_matrix()
    center=(xyz[:,:2]-SPOTS[:,None]*rot0[None,:2,0]).mean(0)
    print('board',xyz.round(1),center.round(1),rot)
    # The starter pieces are separately rotatable, as seen on the wrist.
    yaws=[0,rot,-25,101,0]
    layout=[[center[0],center[1],.25,rot]]+[[*x,19.25,a] for x,a in zip(center+SPOTS[:,None]*rot0[None,:2,0],yaws)]
    px=[[309.2,190.2],[212,216.8],[468.8,173.4],[281.3,278.9]]
    loose=world(px,10,E);print('loose',loose)
    for x,a in zip(loose,[-29.,-27.,8.,-63.]):layout.append([*x[:2],.25,a])
    frame=np.median(im[:3],axis=0).astype('u1');over=cv.resize(frame,None,fx=5,fy=5,interpolation=cv.INTER_CUBIC)
    for i,p in enumerate(layout):
        points=mesh(i)[0]@Rot.from_euler('z',p[3],degrees=True).as_matrix().T+p[:3]
        uv2=project(points,E)
        cv.polylines(over,[np.rint(uv2[ConvexHull(uv2).vertices]*5+2).astype('i4')],True,(38,251,192),1,cv.LINE_AA)
    cv.imwrite(str(META/'f0_overlay.png'),over[725:1460,930:2440,::-1])
    dump(META/'initial_estimates.json',dict(starter_uv=uv,loose_uv=px,layout=layout,desk=E))
    dump(J/'layout.json',np.round(layout,3));dump(J/'camera.json',E)
    for f,pu,ru in [(304,[281,242],[338,246]),(1740,[292,247],[350,247])]:
        ps=world([pu,ru],[26,26 if f==304 else 36],E)
        print('held-out board',f,ps.round(1),ps.mean(0).round(1))
if __name__=='__main__':
    E=extrinsic();print(E);align(E)
