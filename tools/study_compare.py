"""Compose a diagnostic video from synchronized dataset and rendered Isaac frames."""
import argparse
from contextlib import ExitStack,contextmanager
from functools import lru_cache
import os
from pathlib import Path
import subprocess as sp

import numpy as np
from PIL import Image,ImageFont,ImageDraw
from experiments.io import load,sha
from experiments.new_press import video,checked
from tools.study_report import detail

COLORS=["#98e999","#57e2e2","#98baff"]
BUTTON=["LEFT","MIDDLE","CONFIRM"]
INK="#f3f7f7"
BG="#0c1f2d"
DIM="#aac3d6"
MINT="#5de2bf"
ALERT="#ff9d7e"


@lru_cache(None)
def font(size,bold=False):
    family="DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(os.getenv("R2S_FONTS","/usr/share/fonts/truetype/dejavu"))/family),size)


def text(draw,xy,msg,color=INK,size=18,bold=False,anchor="lm"):
    draw.text(xy,msg,fill=color,font=font(size,bold),anchor=anchor)


@contextmanager
def reader(path,n,offset=0.):
    cmd=["ffmpeg","-nostdin","-v","error","-ss",f"{offset:.9f}","-threads","2","-i",str(path),
         "-vf","scale=640:360:flags=lanczos","-frames:v",str(n),"-f","rawvideo","-pix_fmt","rgb24","-threads","1","-"]
    with sp.Popen(cmd,stdout=sp.PIPE) as p:
        def read():
            b=p.stdout.read(640*360*3)
            if len(b)!=640*360*3:
                raise ValueError("Unexpected video length in "+str(path))
            return Image.frombytes("RGB",(640,360),b)
        try:
            yield read
        finally:
            p.stdout.close()
    if p.returncode:
        raise RuntimeError(str(path))


def compare(root,dataset,ep,mode):
    from tools.study_render import sources
    src,folder=sources(root,ep,mode)
    packet=root/"packets"/str(ep)
    camera=load(folder/"camera.json")
    if (sha(folder/"replay.usdc")!=camera["input_sha256"]
            or sha(src/"states.npz")!=load(src/"score.json")["diagnostics"]["source"]["states.npz"]
            or camera.get("mode",mode)!=mode or
            ("states_sha256" in camera and camera["states_sha256"]!=sha(src/"states.npz"))):
        raise ValueError("USD changed since rendering")
    meta=load(packet/"metadata.json")
    n=meta["length"]
    anchors=load(packet/"anchors.json")["windows"]
    score=load(src/"score.json")
    steps=detail(root,dict(id=src.name,episode=ep,error=None,observed=[a["button"] for a in anchors]))
    with np.load(src/"substeps.npz",allow_pickle=False) as z:
        stroke=z["stroke"]
    hits=score["diagnostics"]["hit_frames"]
    windows=score["stages"]
    left,wide,base=30,1240,961
    def x(f):
        return int(left+wide*f/(n-1))
    def y(s):
        return base-int(min(6.,max(0.,float(s)))*12)
    template=Image.new("RGB",(1300,1016),BG)
    g=ImageDraw.Draw(template)
    text(g,(16,27),f"REAL  /  RoboDojo 17   ·   #{ep}",INK,21,True)
    budget=max(load(root/"protocol.json").get("shots",[3]))
    text(g,(666,27),f"SIM  /  PhysX   ·   K = {budget}   ·   "+{"direct":"RAW ACTION","measured":"FOLLOWER","replay":"ADAPTED"}[mode],MINT,19,True)
    for i in range(2):
        text(g,(16+656*i,430),"OVERHEAD    /    ACTIVE WRIST BELOW",DIM,15,True)
    g.line((left,y(2.7),left+wide,y(2.7)),fill="#8196a7",width=1)
    g.line((left,base,left+wide,base),fill="#455968",width=1)
    for b in range(3):
        g.line([(x(t/8.),y(v)) for t,v in enumerate(stroke[:,b])],fill=COLORS[b],width=2)
    for a,s in zip(anchors,steps,strict=True):
        u=x(a["peak_frame"])
        color=COLORS[a["button"]] if s["correct_trigger"] else ALERT
        g.line((u,879,u,base),fill="#3f5868",width=1)
        text(g,(u,874),str(s["stage"]),color,15,True,"mm")
    text(g,(18,989),"Sim cap travel   /   line at 2.7 mm",DIM,16)
    for i,b in enumerate(BUTTON):
        text(g,(335+i*110,989),b,COLORS[i],15,True)
    text(g,(735,989),"Numbers mark real load peaks. Orange indicates a trigger mismatch.",DIM,15)
    with ExitStack() as stack:
        def real(name):
            path,t=video(meta,name)
            return stack.enter_context(reader(checked(dataset,path),n,t))
        top=real("topdown_left")
        wrist=[real("wrist_"+s+"_left") for s in ["left","right"]]
        renders=[stack.enter_context(reader(folder/(s+".mp4"),n)) for s in ("top","wrist")]
        tmp=folder/"compare.tmp.mp4"
        enc=stack.enter_context(sp.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24",
            "-s","1300x1016","-r","30","-i","-","-an","-c:v","libx264","-preset","veryfast","-crf","16",
            "-pix_fmt","yuv420p","-threads","6","-movflags","+faststart",str(tmp)],stdin=sp.PIPE))
        for t in range(n):
            frame=template.copy()
            g=ImageDraw.Draw(frame)
            b,j=next((b,j) for f,b,j in reversed(camera["cuts"]) if f<=t)
            real_top=top()
            if t==0:
                np.testing.assert_array_equal(np.asarray(real_top),np.load(packet/"initial.npy",allow_pickle=False))
            frame.paste(real_top,(6,50))
            frame.paste(renders[0](),(654,50))
            frame.paste([fn() for fn in wrist][j],(6,450))
            frame.paste(renders[1](),(654,450))
            text(g,(1280,27),f"F{t:03d}     {t/30:5.2f} s",INK,18,True,"rm")
            for i in range(2):
                text(g,(630+i*648,430),("L","R")[j]+"   /   "+BUTTON[b],COLORS[b],16,True,"rm")
            count=sum(f<=t for f,_ in hits)
            attempts=sum(a["peak_frame"]<=t for a in anchors)
            text(g,(16,839),f"Load peaks    {attempts} / {len(anchors)}",INK,18,True)
            text(g,(296,839),f"Sim triggers    {count}",MINT,18,True)
            for s,z in zip(windows,steps):
                if s["window"][0]<=t<=s["window"][1]:
                    mark="MATCH" if z["correct_trigger"] else "MISMATCH"
                    msg=f"Window {z['stage']:02d}    /    peak {z['max_stroke_mm']:.2f} mm    /    {mark}"
                    text(g,(1280,839),msg,MINT if z["correct_trigger"] else ALERT,19,True,"rm")
            g.line((x(t),887,x(t),968),fill="white",width=2)
            if any(a["peak_frame"]==t for a in anchors):
                frame.save(folder/f"compare-{t}.jpg",quality=95)
            enc.stdin.write(frame.tobytes())
        enc.stdin.close()
        if enc.wait()!=0:
            raise RuntimeError("Encoding failed")
    tmp.replace(folder/"compare.mp4")
    print("COMPARED",ep,n)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--episode",type=int,default=171)
    p.add_argument("--mode",choices=["direct","measured","replay"],default="replay")
    a=p.parse_args()
    compare(a.out.resolve(),a.dataset.resolve(),a.episode,a.mode)
