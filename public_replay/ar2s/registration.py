"""Metric initialization from annotated public RGB at frame zero, with independent evidence."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# Manual corner and object clicks from the pinned public video only. Height and
# yaw are hypotheses. New recordings can supply their own annotations file.
CLICKS={
    173:([[139,151],[489,148],[545,345],[83,351]],
        {'left_button':[244,221,46,0],'middle_button':[318,222,46,0],
         'confirm_button':[387,220,46,0],'left_card':[250,177,2,0],'middle_card':[312,176,2,0]}),
    159:([[139,151],[489,148],[545,345],[83,351]],
        {'left_button':[243,222,46,0],'middle_button':[320,219,46,0],
         'confirm_button':[390,222,46,0],'left_card':[247,178,2,0],'middle_card':[312,174,2,0]}),
    99:([[141,152],[488,147],[544,344],[84,352]],
        {'wooden_mug_tree_six_pegs':[402,191,12,136],'white_mug':[197,213,76,-66],'pink_mug':[393,242,76,0]}),
    487:([[141,152],[488,147],[544,344],[84,352]],
        {'blue_bin':[193,172,105,0],'orange_bin':[295,169,105,4],'yellow_bin':[442,165,105,2],
         'figurine_1':[290,258,15,0],'figurine_2':[150,310,15,0],
         'green_bell_pepper':[388,306,41,0],'red_bell_pepper':[490,291,41,0],
         'yellow_bell_pepper':[382,255,41,0],'red_band_watch':[440,225,8,15],
         'yellow_band_watch':[353,237,8,42],'black_smartwatch':[449,244,8,-6]})
}


def distort(xy,d):
    x,y=xy.T
    k1,k2,p1,p2,k3=d
    r=x*x+y*y
    radial=1+r*(k1+r*(k2+r*k3))
    return np.c_[x*radial+2*p1*x*y+p2*(r+2*x*x),y*radial+p1*(r+2*y*y)+2*p2*x*y]


def project(cam,xyz):
    K=np.array(cam['K'])
    m=np.array(xyz)@np.array(cam['R']).T+cam['t']
    return distort(m[:,:2]/m[:,2:],cam['distortion'])*np.diag(K)[:2]+K[:2,2]


def unproject(cam,uv,z):
    K=np.array(cam['K'])
    pixel=(np.atleast_2d(uv)-K[:2,2])/np.diag(K)[:2]
    ray=pixel.copy()
    for _ in range(10):
        ray+=pixel-distort(ray,cam['distortion'])
    R=np.array(cam['R'])
    eye=-R.T@cam['t']
    ray=np.c_[ray,np.ones(len(ray))]@R
    pts=eye+ray*((np.asarray(z)-eye[2])/ray[:,2])[:,None]
    return pts


def fit(meta,clicks=None):
    if clicks is None:
        clicks=CLICKS.get(meta['episode'])
    if not clicks:
        raise ValueError('Supply observed table corners and object pixels in an annotation file')
    corners,marks=clicks
    layout=meta['layout']
    if set(marks)!={item['id'] for item in layout['objects']}:
        raise ValueError('Every object needs explicit frame-zero evidence')
    rect=layout['table']['shape']['rectangle']
    w,h=rect['width'],rect['height']
    table=np.array([[0,h,0],[w,h,0],[w,0,0],[0,0,0]])
    intrinsic=meta['intrinsics']['topdown']
    def view(x):
        r=Rotation.from_rotvec(x[:3]).as_matrix()
        return {'R':r.tolist(),'t':(-r@x[3:6]).tolist(),'K':intrinsic['K'],'distortion':intrinsic['distortion']}
    def objective(x):
        world=table.copy()
        world[:2,1]=x[6]
        return np.r_[(project(view(x),world)-corners).ravel(),(x[6]-h)/.06]
    initial=np.r_[np.deg2rad(150),0,0,w/2,-.16,.94,h]
    a=least_squares(objective,initial,loss='soft_l1',f_scale=2)
    if not a.success or a.x[5]<=0 or np.linalg.matrix_rank(a.jac)!=7:
        raise ValueError('Table registration is unobservable')
    cam=view(a.x)
    poses={}
    for key,(u,v,mm,yaw) in marks.items():
        xyz=unproject(cam,[u,v],mm*.001)[0]
        poses[key]=[round(float(xyz[0]),6),round(float(xyz[1]),6),yaw]
    return dict(camera=cam,poses=poses,height_m=float(a.x[6]),nominal_height_m=h,width_m=w,corner_residual_px=objective(a.x)[:8].reshape(4,2).tolist(),
                estimated_eye_m=a.x[3:6].tolist(),evidence=clicks,
                source='Public first-frame pixels, sampled table dimensions and recorded intrinsics. '
                       'Click height and yaw are hypotheses. Corner fit is in-sample. No future prop poses.')
