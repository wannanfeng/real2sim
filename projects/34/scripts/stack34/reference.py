"""Read RGB and real depth at visible board marks; uncertainty includes the near-table variance."""
from desk import *
def verify():
    E=load(J/'camera.json')
    im=np.load(W/'topdown_left.npy',mmap_mode='r');dep=np.load(W/'topdown_depth.npy',mmap_mode='r')
    marks=[[0,315,168],[195,310,168],[210,350,162],[220,342,186],[225,341,201],[230,338,215],[235,324,229],[240,308,244],[245,296,253],[250,292,258],[304,281,242],[601,281,242],[780,285,242],[975,285,239],[1425,292,248],[1740,292,247]]
    out=[]
    for n,x,y in marks:
        Y,X=np.mgrid[y-11:y+12,x-11:x+12];rgb=im[n,Y,X].astype('i2');r,g,b=rgb.transpose(2,0,1)
        gate=(b-g>12)&(b-r>12)&(r<135)&(r>25)
        if gate.sum()<6:continue
        u,v=X[gate],Y[gate]
        p=np.c_[u,v];ray=rays(p);z=dep[n,v,u]
        a=(z>400)&(z<1450);q=((np.c_[ray,np.ones(len(ray))]*z[:,None])@E['R']+E['eye_mm'])[a]
        row=dict(frame=n,uv=p.mean(0),depth_pixels=len(q))
        if len(q):row.update(z_percentiles_mm=np.percentile(q[:,2],[10,50,90]))
        out.append(row)
        print(n,len(q),row['uv'].round(1),np.round(row.get('z_percentiles_mm',[0]),1))
    dump(META/'purple_depth.json',out)
if __name__=='__main__':verify()
