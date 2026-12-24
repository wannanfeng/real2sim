"""Visual face for the strip. The SDK triangle soup has open spans between adjacent sockets."""
import numpy as np
from pxr import UsdGeom as G,Vt,Gf
from base20 import SLOTS
def face(st,path):
    verts=[];tris=[];rgb=[]
    def quad(a,b,c,d,color):
        i=len(verts);verts.extend([a,b,c,d]);tris.extend([[i,i+1,i+2],[i,i+2,i+3]])
        rgb.extend([color,color])
    from liner20 import geometry
    openings=[(cx-12.1,0.,5.4,5.) for cx in SLOTS]
    for pair in geometry():
        for slot in pair:
            x,y,a,b=slot['entry'].round(4)
            openings.append(((x+a)/2,(y+b)/2,a-x,b-y))
    xs=sorted(set([-122,70]+[x+j*w/2 for x,y,w,h in openings for j in [-1,1]]))
    ys=sorted(set([-17.3,17.3]+[y+j*h/2 for x,y,w,h in openings for j in [-1,1]]))
    for a,b in zip(xs,xs[1:]):
        for c,d in zip(ys,ys[1:]):
            aperture=any(abs((a+b)/2-x)<w/2 and abs((c+d)/2-y)<h/2 for x,y,w,h in openings)
            z=-7.92 if aperture else 15.08
            quad([a,c,z],[b,c,z],[b,d,z],[a,d,z],[.08,.07,.06] if aperture else [.765,.74,.685])
    for x,y,w,h in openings:
        a,b=x-w/2,x+w/2;c,d=y-h/2,y+h/2
        pts=[[a,c],[b,c],[b,d],[a,d]]
        for i,p in enumerate(pts):
            q=pts[i-1]
            quad([*q,15.08],[*p,15.08],[*p,-7.92],[*q,-7.92],[.405,.378,.337])
    m=G.Mesh.Define(st,path+'/Faceplate')
    pts=(np.array(verts)*.001).astype('f4')
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tris),3,'i4')))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(tris,'i4').ravel()))
    m.CreateSubdivisionSchemeAttr('none');m.CreateDoubleSidedAttr(True)
    m.CreateDisplayColorPrimvar(G.Tokens.uniform).Set(Vt.Vec3fArray.FromNumpy(np.array(rgb,'f4')))
    m.CreateExtentAttr([Gf.Vec3f(*pts.min(0).tolist()),Gf.Vec3f(*pts.max(0).tolist())])
