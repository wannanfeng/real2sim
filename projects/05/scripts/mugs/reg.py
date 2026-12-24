from measure import *
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
def camera():
    A,e=extr()
    # tabletop far, near and center seam. corners from edge-line extrapolation
    xy=np.array([[3,610,0],[1197,610,0],[3,0,0],[1197,0,0],[600,610,0],[600,0,0]])
    px=np.array([[139.,151.7],[484.,146.8],[81.,350.8],[543.5,339.9],[313.3,149.2],[317.5,345.7]])
    def setnew(x):
        H=Rot.from_rotvec(x[3:]*.001).as_matrix()@A;o=e+x[:3]
        sta['desk_cameras']['F']={'world_to_camera_R':H.tolist(),'world_to_camera_t_mm':(-H@o).tolist()}
    def error(x):
        setnew(x)
        return np.r_[(project(xy,'F')-px).ravel(),x/[20,20,20,15,15,20]]
    fit=least_squares(error,np.zeros(6))
    setnew(fit.x)
    return fit.x,(project(xy,'F')-px)
def peg_tips(x,y,yaw):
    return np.array([x,y,0])+np.array([[80.5,0,137],[-83,0,161],[0,81,209],[0,-76.5,231],[84,0,292],[-84.5,0,311]])@Rot.from_euler('z',yaw,degrees=True).as_matrix().T
first=np.array([[402,190],[434.2,126.6],[390,149],[443,184],[402,112],[466,154]])
placed=np.array([[307,227],[303.5,177],[273,215],[341,199],[263,190],[346,171]])
def rackfit(pts):
    def solve(x):
        px=project(np.vstack([[*x[:2],10],[*x[:2],320],peg_tips(*x)]),'F')
        return (px[[0,1,2,3,6,7]]-pts).ravel()
    x0=np.r_[world(pts[:1],10,'F')[0,:2],120 if pts[0,0]>380 else 174]
    res=least_squares(solve,x0)
    print('fit',res.x,res.fun.round(1))
    pp=peg_tips(*res.x)
    print(pp.round(1),project(pp,'F').round(1))
    return res.x
if __name__=='__main__':
    print(camera());A,e=extr('F');print(A,e)
    print('objects',world([[197.1,212.5],[392.4,242.2],[402,190],[434.2,126.6],[307,227],[303.5,177]],np.array([95,95,10,320,10,320]),'F'))
    rackfit(first);rackfit(placed)
    q=np.load(D/'obs.npz')['q'];T,F=forward(q,off)
    for i,j in [(121,1),(130,1),(218,1),(421,0),(425,0),(738,1)]:
        u=T[i,j]; print(i,'tcp',u[:3,3]*1000,'rot',u[:3,:3].round(3),'finger Z limits')
        from geometry19 import finger_mesh
        for k in range(j*2,j*2+2):
            t=F[i,k];v=finger_mesh()[k].reshape(-1,3);v=(v[v[:,2]>-.005]@t[:3,:3].T+t[:3,3])*1000
            print(k,v.min(0).round(1),v.max(0).round(1))
