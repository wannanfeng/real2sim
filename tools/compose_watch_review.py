"""Six synchronized views with raw substep contact counts. Local recording required."""
import argparse
from pathlib import Path
import numpy as np
import csv
import json
import subprocess
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont
import cv2 as cv
cv.setNumThreads(1)

ROOT=Path(__file__).resolve().parents[1]
START,END=840,1351
WIDTH,HEIGHT=560,315
BG="#0b1c2b"
CYAN="#70e4d5"
WARM="#ffca81"
WHITE="#f3f7f9"


@lru_cache(None)
def font(size,bold=False):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if bold else "")+".ttf",size)


def mapping(side):
    key="wrist_"+side
    m=json.loads((ROOT/"outputs/official/cameras.json").read_text())["stations"]["se3-labs-yam-3"]["cameras"][key]["views"]["left"]
    y,x=np.indices((HEIGHT,WIDTH))
    uv=np.stack([(x+.5)*(640/WIDTH)-.5,(y+.5)*(360/HEIGHT)-.5],axis=-1)
    rays=cv.undistortPoints(uv.reshape(-1,1,2),np.array(m["K"]),np.array(m["distortion"])).reshape(uv.shape)
    return (rays*600+[639.5,359.5]).astype(np.float32)


def activity(path):
    hits=np.zeros((END,8,4,3),bool)
    with (path/"pad_points.csv").open() as stream:
        for r in csv.DictReader(stream):
            n,k=int(r["frame"]),int(r["step"])
            i,j=int(r["i"]),int(r["j"])
            if i<11 or i>14:
                i,j=j,i
            if n<END and 5<=j<=7 and 11<=i<=14 and float(r["impulse_Ns"])>1e-6:
                hits[n,k,i-11,j-5]=True
    return hits


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path,required=True,help="Output of render_watch_review.py with its default frame interval")
    p.add_argument("--trials",type=Path,required=True,help="Folder containing original and split runs")
    p.add_argument("--comparison",type=Path,help="Full trial directory rendered in --source, defaulting to trials/split")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    src=ROOT/"outputs/flex39/work/487"
    views=[np.load(src/(k+"_left.npy"),mmap_mode="r") for k in ("wrist_left","wrist_right","topdown")]
    videos=[cv.VideoCapture(str(f)) for f in (ROOT/"outputs/flex39c/final/gripper.mp4",a.source/"wrist.mp4",
                                              a.source/"wide.mp4",a.source/"profile.mp4")]
    assert videos[0].set(cv.CAP_PROP_POS_FRAMES,START)
    comparison=a.comparison or a.trials/"split"
    for k in ("pose","q","commands"):
        np.testing.assert_array_equal(np.load(a.source/"states.npz")[k],np.load(comparison/"states.npz")[k])
    np.testing.assert_array_equal(np.load(a.trials/"original/states.npz")["commands"],np.load(comparison/"states.npz")["commands"])
    active=[activity(a.trials/"original"),activity(comparison)]
    model="Four slabs" if comparison.name=="housing_4" else "Split case"
    maps=[mapping("left"),mapping("right")]
    proc=subprocess.Popen(["ffmpeg","-loglevel","error","-n","-f","rawvideo","-pixel_format","rgb24",
        "-video_size","1728x844","-r","30","-i","-","-vcodec","libx264","-threads","4","-preset","veryfast",
        "-crf","16","-pix_fmt","yuv420p","-movflags","+faststart",str(a.out)],stdin=subprocess.PIPE)
    for n in range(START,END):
        side=1 if n<993 or 1092<=n<1147 or 1186<=n<1250 else 0
        idx=0 if n<993 else 1 if side else 2
        caption=["Black watch","Red watch","Yellow watch"][idx]
        name=["Left","Right"][side]
        films=[]
        for j,cap in enumerate(videos):
            ok,im=cap.read()
            if not ok:raise ValueError(f"Missing view {j} frame {n}")
            im=cv.remap(im,maps[side],None,cv.INTER_LINEAR) if j==1 else cv.resize(im,(WIDTH,HEIGHT),interpolation=cv.INTER_AREA)
            films.append(Image.fromarray(im[:,:,::-1]))
        background=Image.new("RGB",(1728,844),BG)
        d=ImageDraw.Draw(background)
        def label(x,y,txt,color=WHITE,size=19,bold=False):
            d.text((x,y),txt,fill=color,font=font(size,bold),anchor="lm")
        label(16,27,"39 / 487     WATCH CONTACT",CYAN,23,True)
        label(568,27,caption+"   /   "+name+" wrist",WHITE,22,True)
        label(1440,27,f"F{n:04}      {n/30:.2f} s",WHITE,22,True)
        pics=[Image.fromarray(views[side][n]).resize((WIDTH,HEIGHT)),films[0],films[1],
              Image.fromarray(views[2][n]).resize((WIDTH,HEIGHT)),films[2],films[3]]
        labels=["Recording  /  wrist","Single hull  /  wrist",model+"  /  wrist","Recording  /  overhead",
                model+"  /  both arms",model+"  /  side view"]
        for j,(pic,title) in enumerate(zip(pics,labels)):
            x,y=12+568*(j%3),86+355*(j//3)
            background.paste(pic,(x,y))
            label(x+4,y-20,title,WARM if j%3==0 else CYAN,18,True)
        label(16,783,"Case contact  /  240 Hz",WHITE,19,True)
        for k,t in enumerate(active):
            mask=t[n,:,side*2:side*2+2,idx]
            label(584+568*k,783,f"Finger A  {mask[:,0].sum()}/8     B  {mask[:,1].sum()}/8     Both  {mask.all(1).sum()}/8",CYAN,18,True)
        label(16,821,"Same robot commands and physics settings. Counts show solver contact on the case only. Mesh consistency is a separate test.","#b4c8d8",17)
        if n in [911,1048,1143,1194,1230]:
            background.save(a.out.with_name(f"F{n:04}.jpg"),quality=94)
        proc.stdin.write(background.tobytes())
    proc.stdin.close()
    if proc.wait():raise RuntimeError("Video export failed")


if __name__=="__main__":
    main()
