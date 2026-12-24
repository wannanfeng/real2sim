"""Like-for-like disk displacement. Compare *changes* in the same near-stationary wrist view."""
from common import *
from arm21 import robot,BASES
O=ROOT/'outputs'
def moving_camera():
    q=np.load(D/'obs.npz')['q']
    a=robot(q,np.array(BASES)+load(J/'world.json')['offset'])[0]['right_camera'][529:580]
    cam=load(J/'cameras.json')['stations']['se3-labs-yam-3']['cameras']['wrist_right']['views']['left']
    K=np.array(cam['K']);d=cam['distortion']
    def project(xyz):
        x,y,z=np.einsum('ij,ijk->ik',xyz-1000*a[:,:3,3],a[:,:3,:3]).T
        x=x/z;y=y/z;r=x*x+y*y;s=1+r*(d[0]+r*(d[1]+d[4]*r))
        return np.c_[(x*s+2*d[2]*x*y+d[3]*(r+2*x*x))*K[0,0]+K[0,2],(y*s+2*d[3]*x*y+d[2]*(r+2*y*y))*K[1,1]+K[1,2]]
    shift=np.max(np.linalg.norm(a[:,:3,3]-a[0,:3,3],axis=1))*1e3
    rotation=np.rad2deg(Rot.from_matrix(a[:,:3,:3]@a[0,:3,:3].T).magnitude()).max()
    return project,shift,rotation
def report():
    project,shift,rotation=moving_camera()
    opt=np.load(D/'optical.npz');top=opt['peg'][1,:,0]
    disk=opt['center'][24:75]
    def delta(values):
        start=values[:4].mean(0);end=values[-10:].mean(0)
        return dict(start=start,end=end,net=np.linalg.norm(end-start),peak=np.linalg.norm(values-start,axis=1).max())
    v,t,c,k=mesh(0);r=v[k==0,0].max();h=v[k==0,2].max()
    result=dict(windows=[[529,532],[570,579]],camera_shift_mm=shift,camera_rotation_deg=rotation,
                observed_px=delta(disk[:,:2]),observed_size_px=np.median(disk[:,2]),nominal_radius_mm=r,
                ego_motion_px=delta(project([588,312,h])),observed_yaw_deg_f330_360=np.median(top[30:61]),observed_yaw_deg_f345=top[45])
    data=[np.arange(529,580)[:,None],disk,project([588,312,h])]
    names=['frame','real_u','real_v','real_r','fixed_u','fixed_v']
    for tag,folder in [('old',ROOT/'prior/final'),('new',O/'final'),('q20',O/'q20')]:
        p=np.load(folder/'substeps.npz')['pose'][:,0].astype(float)
        xyz=p[:,:3]*1e3+matrices(p)@[0.,0.,h]
        uv=project(xyz[529*16:580*16:16])
        xy=p[529*16:580*16:16,:2]*1e3
        d=np.linalg.norm(p[500*16:620*16,:2]-p[500*16,:2],axis=1)*1e3
        result[tag]=dict(wrist_px=delta(uv),table_mm=delta(xy),peak_slide_substep_mm=d.max(),peak_frame=500+d.argmax()/16.)
        data.extend([uv,xy]);names.extend([tag+'_'+x for x in ['u','v','x_mm','y_mm']])
    np.savetxt(O/'disk.csv',np.hstack(data),delimiter=',',fmt='%.5f',header=','.join(names),comments='')
    dump(O/'disk.json',result)
if __name__=='__main__':report()
