"""Check visible USD meshes independently of the solver contacts, at one wrist and frame."""
from pathlib import Path
import argparse,csv,json,sys
import numpy as np
from pxr import Usd,UsdGeom
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.surface import Surface

def project(x, camera):
    v=(x-camera[:3,3]*1000.)@camera[:3,:3]
    uv=v[:,:2]/np.maximum(.001,v[:,2:])*600.+[639.5,359.5]
    return uv,v[:,2]


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--render",type=Path,required=True)
    p.add_argument("--frame",type=int,default=911)
    p.add_argument("--watch",type=int,choices=[5,6,7],default=5)
    p.add_argument("--arm",choices=["left","right"],default="right")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args(argv)
    n=a.frame
    side=a.arm
    f=a.render/"frames"/f"wrist_{n:04}.jpg"
    src=Image.open(f).convert("RGB")
    if src.size!=(1280,720):raise ValueError("Expected an uncalibrated RTX wrist frame")
    stage=Usd.Stage.Open(str(a.render/"replay.usdc"))
    def xf(prim):
        return np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode(n))).T
    camera=xf(stage.GetPrimAtPath(f"/World/YAM/{side}/camera"))
    watch=["black_smartwatch","red_band_watch","yellow_band_watch"][a.watch-5]
    def read(path):
        prim=stage.GetPrimAtPath(path)
        t=xf(prim)
        vertices=np.array(prim.GetAttribute('points').Get(n),float)
        pts=(vertices@t[:3,:3].T+t[:3,3])*1000.
        idx=np.array(prim.GetAttribute("faceVertexIndices").Get()).reshape(-1,3)
        return pts,idx
    bodies=[read("/World/Objects/"+watch+"/solid")]
    bodies.extend(read(f"/World/YAM/{side}/tip_{k}/shell") for k in ("left","right"))
    start=11 if side=="left" else 13
    masks=[]
    for pts,idx in bodies:
        uv,z=project(pts,camera)
        mask=Image.new("1",src.size)
        pen=ImageDraw.Draw(mask)
        for face in idx[(z[idx]>.1).all(1)]:
            pen.polygon([tuple(v) for v in np.rint(uv[face]).astype(int)],1)
        masks.append(np.asarray(mask))
    canvas=np.full((720,1280,3),[24,40,55],np.uint8)
    for j,mask in enumerate(masks):
        canvas[mask]=[(54,196,175),(110,154,212),(110,154,212)][j]
    canvas[masks[0]&(masks[1]|masks[2])]=[234,178,76]
    img=Image.fromarray(canvas)
    d=ImageDraw.Draw(img)
    logs=list(csv.DictReader((a.run/"pad_points.csv").open()))
    rows=[]
    for pad in [start,start+1]:
        hits=[x for x in logs if int(x["frame"])==n+1 and x["step"]=="0" and
              {int(x["i"]),int(x["j"])}=={a.watch,pad} and float(x["impulse_Ns"])>1e-6]
        if not hits:continue
        pos=np.array([[float(x[k+"_mm"]) for k in "xyz"] for x in hits])
        uv,z=project(pos,camera)
        distances=[Surface(pt[t]).distance(pos).tolist() for pt,t in (bodies[0],bodies[pad-start+1])]
        rows.append(dict(pad=pad,pixels=uv.tolist(),watch_distance_mm=distances[0],finger_distance_mm=distances[1]))
        for x,y in uv:
            d.ellipse([x-9,y-9,x+9,y+9],fill="#fa6e44",outline="white",width=3)
    # A frame-specific visual sentinel for a dark watch on a dark pad against
    # the bright worktop. A bright pixel is not a measurement of physical distance.
    evidence=dict(frame=n,watch=a.watch,contacts=rows,view_status="unobserved")
    if n==911 and a.watch==5 and side=="right" and len(rows)==2:
        u,v=np.mean(rows[0]["pixels"],axis=0)
        x,y=np.indices(masks[0].shape)[::-1]
        use=(x>u+5)&(x<u+70)&(y>v-60)&(y<v-6)&masks[0]&~masks[1]&~masks[2]
        if use.sum()>=1200:
            leak=float((np.asarray(src).mean(axis=2)[use]>128).mean())
            evidence.update(fraction_bright=leak,pixels_tested=int(use.sum()),
                            view_status="review" if leak>.2 else "consistent")
    out=Image.new("RGB",(1520,672),"#0b1c2b")
    draw=ImageDraw.Draw(out)
    def caption(x,y,t,c="#ecf3f9",size=19):
        draw.text((x,y),t,font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",size),fill=c)
    caption(22,18,f"F{n}    /    {side.upper()} WRIST    /    {watch.upper().replace('_',' ')}",size=23)
    caption(22,72,"RTX camera image")
    caption(772,72,"Direct projection of exported USD triangles")
    for src_im,x in ((src,22),(img,772)):
        out.paste(src_im.crop((280,250,1000,720)),(x,107))
    caption(22,601,"Same camera and frame. Projected silhouettes ignore occlusion. Orange markers show positive-impulse contacts.","#aad7e9")
    if rows:
        m=max(max(r[k]) for r in rows for k in ("watch_distance_mm","finger_distance_mm"))
        caption(22,635,f"Maximum point-to-mesh distance at the sampled step    {m:.3f} mm","#6ce6d0")
    a.out.mkdir(parents=True,exist_ok=False)
    out.save(a.out/"projection.png")
    (a.out/"projection.json").write_text(json.dumps(evidence,indent=2)+"\n")
    print("Projected wrist check",evidence["view_status"],a.out/"projection.png")


if __name__=="__main__":
    main()
