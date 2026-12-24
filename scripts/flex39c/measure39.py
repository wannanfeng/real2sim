from base39 import *
from vision15 import cv,K,dist
C=load(ROOT/'outputs/pack03/fit21/calibration/camera.json')
def matrices(key):
 if key=='robot':return np.array(C['world_to_topdown_left_R']),np.array(C['world_to_topdown_left_t_mm'])
 k=C['desk_cameras'][key];return np.array(k['world_to_camera_R']),np.array(k['world_to_camera_t_mm'])
def uv(x,key='robot'):
 A,t=matrices(key)
 return cv.projectPoints(np.ascontiguousarray(x,dtype='f8').reshape(-1,3),Rot.from_matrix(A).as_rotvec(),t,K,dist)[0].reshape(-1,2)
def world(p,z=0,key='robot'):
 A,t=matrices(key);eye=-A.T@t
 rays=cv.undistortPoints(np.asarray(p,dtype='f8').reshape(-1,1,2),K,dist).reshape(-1,2)
 R=np.c_[rays,np.ones(len(rays))]@A;return eye+R*((np.asarray(z)-eye[2])/R[:,2])[:,None]
# top-down view, visible centroids at frame 0. Small left figurine partly visible.
pts=[[151,309],[290,258],[389,306],[381,255],[490,292],[448,244],[441,225],[353,237]]
z0=[16,16,44,44,44,11,10,10]
bins=[[[148,141],[245,141],[241,202],[137,198]],[[245,144],[341,140],[347,197],[244,203]],[[389,139],[478,137],[497,193],[397,196]]]
ends=[[[397,240],[478,246]],[[400,235],[470,217]],[[384,211],[328,260]]]
def layout(k):
 xy=world(pts,z0,k)[:,:2];ax=[]
 for bb in bins:
    u=world(bb,110,k)[:,:2]
    xy=np.vstack([xy,u.mean(0)])
    a=(u[1]-u[0]+u[2]-u[3])/2;b=(u[0]-u[3]+u[1]-u[2])/2
    ax.append(np.degrees(np.arctan2(a[1],a[0])))
    print(row(a),row(b),end='  ')
 ang=[]
 for bb in ends:
    x1,x2=world(bb,4,k)[:,:2];ang.append(np.degrees(np.arctan2(*(x2-x1)[::-1])))
 print('angle',row(ang+ax))
 return xy
if __name__=='__main__':
 rgb=camview('topdown_left');dep=camview('topdown_depth')
 for k in ['robot',*C['desk_cameras']]:
    print(k,'desk proj',row(uv([[3,0,0],[1197,0,0],[600,610,0],[600,0,0]],k).ravel()))
    print(layout(k).round().astype(int).T)
 print('depth',[(x,y,int(np.median(dep[:6,y-1:y+2,x-1:x+2])))for x,y in pts])
