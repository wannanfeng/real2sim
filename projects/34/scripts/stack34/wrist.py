from desk import *
from scipy.optimize import least_squares
def examine():
    q=np.load(W/'obs.npz')['q'];off=s['offset_m']
    fr,_,tips=robot(q,np.array(BASES)+off)
    for j,k in enumerate(['left','right']):
        camera=fr[k+'_camera'];t=tips[k]
        ext=np.linalg.inv(t[0])@camera[0]
        print(k,ext.round(3))
        dep=np.load(W/f'wrist_{k}_depth.npy',mmap_mode='r')
        rgb=np.load(W/f'wrist_{k}_left.npy',mmap_mode='r')
        v,u=np.mgrid[3:356:6,3:637:6];xy=rays(np.c_[u.ravel(),v.ravel()],'wrist_'+k);r=np.c_[xy,np.ones(len(xy))]
        normals=[];vals=[]
        for n in range(0,len(q),3):
            z=dep[n,v,u].ravel();im=rgb[n,v,u].reshape(-1,3).astype(float)
            a=(z>=65)&(z<660)&(im.mean(1)>95)&(np.ptp(im,1)<85)
            if a.sum()<100:continue
            pts=(r*z[:,None])[a]
            ids=np.arange(len(pts))
            for _ in range(4):
                m=pts[ids].mean(0);w,p=np.linalg.eigh(np.cov((pts[ids]-m).T));normal=p[:,0]
                if normal[2]>0:normal=-normal
                e=abs((pts-m)@normal)
                ids=np.flatnonzero(e<=np.percentile(e,60))
            normals.append([*normal,*t[n,2,:3]])
            vals.append([n,np.median(e),normal@m,len(ids),float(t[n,2,3])*1000])
        normals=np.asarray(normals);vals=np.asarray(vals)
        def residual(v,ids):
            return ((normals[ids,:3]@Rot.from_rotvec(v).as_matrix().T-normals[ids,3:])*100).ravel()
        idx=(vals[:,1]<1.6)&(vals[:,3]>400)
        x=least_squares(residual,Rot.from_matrix(ext[:3,:3]).as_rotvec(),args=(idx,),loss='soft_l1',f_scale=2)
        R=Rot.from_rotvec(x.x).as_matrix();print('R',R.round(4),Rot.from_matrix(R@ext[:3,:3].T).as_euler('xyz',degrees=True))
        pred=normals[:,:3]@R.T
        rot=np.linalg.norm(normals[:,3:]-pred,axis=1)*57
        bias=vals[:,4]+vals[:,2]+normals[:,3:]@ext[:3,3]*1000
        print('error',np.percentile(rot[idx],[10,50,90]),'desk',np.percentile(bias[idx],[10,50,90]))
        for n in [[420,453,468,477,501,519,546,567,576,600,888,921,1476,1500,1512,1581,1650,1680],[150,171,186,192,204,222,252,267,276,279,339,354,363,369,375,399,621,681,717,750,1011,1056,1104,1116,1134,1197,1359,1389]][j]:
            m=np.argmin(abs(vals[:,0]-n))
            print(n,'normal',normals[m,:3].round(2),'dot',np.round(rot[m],1),'desk',round(bias[m],1),'std',round(vals[m,1],2))
        np.savetxt(META/(k+'_planes.csv'),np.c_[vals,normals,rot,bias],delimiter=',',fmt='%.5f',header='frame,median_err,plane_d,pixels,tcp_z,nx,ny,nz,tool_nx,tool_ny,tool_nz,error_deg,bias_mm')
        dump(META/(k+'_R.json'),dict(fit_R=R,vendor_m=ext))
if __name__=='__main__':examine()
