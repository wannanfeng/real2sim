"""Topological and contact checks for a free peg against an open handle. Millimetres."""
from common import *
from scipy.ndimage import label,map_coordinates,distance_transform_edt
@lru_cache(None)
def aperture():
    # Intersect SDK with local Y=0 through the handle midplane. Enclosed region around (48,55).
    v,t,_,idx=mesh(1);tri=v[t]
    a=tri.reshape(-1,3);b=np.roll(tri,1,axis=1).reshape(-1,3)
    ok=(a[:,1]>=0)!=(b[:,1]>=0)
    a=a[ok];b=b[ok]
    x=(a+(b-a)*(a[:,1]/(a[:,1]-b[:,1]))[:,None]).reshape(-1,2,3)
    grid=np.zeros((1051,801),bool)
    for u,w in x:
        if max(u[0],w[0])<0:continue
        p=np.rint(np.linspace(u,w,int(2+np.linalg.norm(u-w)*25))*10).astype(int)
        grid[p[:,2]+30,np.minimum(800,np.maximum(0,p[:,0]))]=True
    from scipy.ndimage import binary_dilation
    labels,_=label(~binary_dilation(grid,iterations=1))
    k=labels[580,480]
    assert k!=0 and labels[1000,720]!=k
    inside=labels==k
    z,x=np.where(inside)
    field=(distance_transform_edt(inside)-distance_transform_edt(~inside))*.1
    return field,[(x.min(),x.max()),(z.min()-30,z.max()-30)]
def threading(p,i):
    R=matrices(p[:,:3]);M=R[:,i].transpose(0,2,1)
    # Peg centreline in the mug's own axes at each physics substep.
    ab=pegs()
    local=M@R[:,0]
    delta=(M@((p[:,0,:3]-p[:,i,:3])*1000)[:,:,None])[:,:,0]
    ends=delta[:,None,None,:]+ab@local[:,None].transpose(0,1,3,2)
    a=ends[:,:,0];b=ends[:,:,1];d=b-a
    t=np.divide(-a[:,:,1],d[:,:,1],out=np.full_like(a[:,:,1],-1e4),where=np.abs(d[:,:,1])>1e-7)
    c=a+t[...,None]*d
    length=np.linalg.norm(d,axis=2)
    depth=(1-t)*length
    angle=np.degrees(np.arccos(np.clip(abs(d[:,:,1])/length,0,1)))
    margin=map_coordinates(aperture()[0],[c[:,:,2]*10+30,c[:,:,0]*10],order=1,mode='constant',cval=-100)
    threaded=(margin>0)&(t>=0)&(t<=1)
    return dict(threaded=threaded,depth=depth,tilt=angle,margin=margin,local=c,
                relative=local,tip=b)
if __name__=='__main__':
    print('mid-plane aperture mm',np.asarray(aperture()[1])*.1)
