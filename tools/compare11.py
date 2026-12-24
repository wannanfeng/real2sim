"""Synchronized camera review. Real frames are indexed from the verified recording, never retimed to hide mistakes."""
import argparse,subprocess,os
from contextlib import ExitStack
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from experiments.io import ROOT,load,sha
from experiments.new_press import checked
from tools.study_compare import reader

NAVY='#0b1825';SURFACE='#122637';GLOW='#4de0bf';WHITE='#f2f7f9';DIM='#9cb4c8'
ACCENT=['#b6ec6c','#40e1d6','#55a9ff'];CORAL='#ffac86'
BKEYS=['LEFT','MIDDLE','CONFIRM']
@lru_cache(None)
def font(size,bold):
    family='DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    return ImageFont.truetype(str(Path(os.getenv('R2S_FONTS','/usr/share/fonts/truetype/dejavu'))/family),size)

def label(g,xy,txt,c=WHITE,size=20,b=False,align='lm'):
    g.text(xy,str(txt),font=font(size,b),fill=c,anchor=align)

def compose(src,target,mirror):
    m=load(src/'manifest.json')
    task,ep=m["task"],m["episode"]
    f=Path(m["run"])
    v=load(f/'verdict.json')
    a=load(f/'measurement.json')
    h=m["first"];n=m['frames'];stride=m.get("step",1)
    if sha(f/'replay.usdc')!=m['sha256'] or not v["strict_verified"]:raise ValueError("Unverified movie")
    if stride!=1 or h or n!=v["strict"]["frames"]:raise ValueError("Expected all recorded frames")
    info=load(ROOT/f'examples/v10/task{task}/evidence/{ep}.json')
    if info["sources"]["obs.npz"]!=v['strict']['obs_sha256']:raise ValueError("Episode mismatch")
    def active(i):
        return next((b,j)for start,b,j in reversed(m['cuts'])if start<=i)
    goal={17:'Press by number',39:'Object sorting',5:'Hang mugs'}[task]
    panel=Image.new('RGB',(1920,1080),NAVY)
    x0,x1=340,1886
    def x(i):return x0+int((x1-x0)*i/(n-1))
    labels=['REAL   /   OVERHEAD','SIM   /   REGISTERED VIEW','SIM   /   CONTACT DETAIL','REAL   /   WRIST','SIM   /   WRIST','SIM   /   FULL STATION']
    cells=[(24+(i%3)*632,128+(i//3)*391) for i in range(6)]
    g=ImageDraw.Draw(panel)
    g.rectangle((0,0,1920,78),fill=SURFACE)
    g.rectangle((24,18,30,59),fill=GLOW)
    label(g,(46,39),goal,WHITE,34,True)
    label(g,(474,40),f'TASK {task:02}   /   EP {ep}',DIM,22,True)
    label(g,(834,40),'MEASURED FOLLOWER    ·    30 Hz',GLOW,20,True)
    label(g,(1336,40),f'PhysX  {v["strict"]["hz"]} Hz',DIM,21)
    for j,(xx,yy) in enumerate(cells):
        g.ellipse((xx,yy-29,xx+10,yy-19),fill=CORAL if j%3==0 else GLOW)
        label(g,(xx+22,yy-23),labels[j],WHITE,17,True)
    g.rounded_rectangle((24,881,1896,1057),14,fill=SURFACE)
    label(g,(46,909),'SIMULATED TRIGGERS' if task==17 else 'REPLAY STATUS',DIM,16,True)
    g.line((310,900,310,1039),fill='#345369',width=2)
    g.line((x0,1028,x1,1028),fill='#406179',width=1)
    if task==17:
        w=load(ROOT/f'examples/study17/packets/{ep}/anchors.json')["windows"]
        expected=[o["button"] for o in w]
        hits=load(f/'switches.json')['events']
        with np.load(f/'substeps.npz') as z:strokes=z['stroke']
        y=lambda z:1028-int(np.clip(z,0,6)*14)
        label(g,(x0,908),'CAP TRAVEL    /    mm',WHITE,16,True)
        for j,txt in enumerate(BKEYS):label(g,(575+132*j,908),txt,ACCENT[j],16,True)
        label(g,(1082,908),'Marks show real load peaks',DIM,16)
        label(g,(x1,908),'Switch threshold   2.70 mm',DIM,16,False,'rm')
        for i in range(x0,x1,12):g.line((i,y(2.7),i+5,y(2.7)),fill='#7391a5',width=1)
        for row in w:
            px=x(row['peak_frame'])
            g.line((px,944,px,1027),fill='#355067',width=2)
            g.polygon(((px-5,934),(px+5,934),(px,941)),fill=ACCENT[row['button']])
        for j in range(3):
            g.line([(x(i/8),y(d)) for i,d in enumerate(strokes[:,j])],fill=ACCENT[j],width=3)
        label(g,(46,1025),f'CRF   {v["score"]:.3f}  /  1',GLOW,20,True)
    else:
        with np.load(f/'states.npz') as z:q=z['q']
        label(g,(46,956),'PARTIAL' if not v["accepted"] else 'ACCEPTED',CORAL if not v['accepted'] else GLOW,28,True)
        label(g,(46,1025),f'CRF   {v["score"]:.3f}  /  1',WHITE,20,True)
        label(g,(x0,908),'MEASURED OPENING',WHITE,16,True)
        label(g,(568,908),'LEFT',ACCENT[0],16,True)
        label(g,(650,908),'RIGHT',ACCENT[2],16,True)
        label(g,(x1,908),'0  closed     /     1  open',DIM,16,False,'rm')
        for j in (0,1):g.line([(x(i),1028-int(y*84))for i,y in enumerate(q[:,7*j+6])],fill=ACCENT[j*2],width=3)
    target=Path(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        def real(tag):
            key=next(s for s in info['sources'] if s.startswith("videos/observation.images."+tag+"/"))
            path=checked(mirror,key)
            return stack.enter_context(reader(path,n,info['camera_offsets_s'][tag]))
        down=real("topdown_left");cams=[real("wrist_"+j+"_left") for j in ("left","right")]
        top,wide,profile,wrist=[stack.enter_context(reader(src/(k+".mp4"),n)) for k in ("top","wide","profile","wrist")]
        cmd=["ffmpeg","-y","-nostdin","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080","-r","30","-i","-",
             "-an","-filter_threads","2","-c:v","libx264","-preset","veryfast","-crf","17","-threads","4","-g","30","-pix_fmt","yuv420p","-movflags","+faststart",str(target)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as out:
            for i in range(n):
                obj,side=active(i)
                im=panel.copy()
                for cell,data in zip(cells,(down(),top(),profile(),[c() for c in cams][side],wrist(),wide())):
                    im.paste(data.resize((608,342),Image.Resampling.LANCZOS),cell)
                g=ImageDraw.Draw(im)
                label(g,(1892,40),f'{i/30:05.2f} s    /    F {i:04d}',WHITE,23,True,"rm")
                for k in (3,4):
                    label(g,(cells[k][0]+608,cells[k][1]-23),('LEFT','RIGHT')[side],DIM,16,True,'rm')
                cursor=x(i)
                g.line((cursor,928,cursor,1034),fill=WHITE,width=2)
                g.ellipse((cursor-4,1031,cursor+4,1039),fill=WHITE)
                if task==17:
                    ct=sum(step<=8*i for step,k in hits)
                    label(g,(46,957),f'{ct:02d} / {len(expected):02d}',WHITE,38,True)
                    label(g,(46,995),BKEYS[obj],ACCENT[obj],16,True)
                    label(g,(cells[2][0]+608,105),f'{strokes[i*8,obj]:.2f} mm',ACCENT[obj],16,True,'rm')
                if i==n//3:im.save(target.with_suffix(".jpg"),quality=94)
                out.stdin.write(im.tobytes())
            out.stdin.close()
            if out.wait():raise ValueError("Video encoding failed")
    print(target,n,sha(target))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("src",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--mirror",type=Path,default=Path(os.getenv("ROBO_HF",ROOT.parents[1]/"hf_datasets/real-robodojo-teleop-500")))
    a=p.parse_args()
    compose(a.src,a.out,a.mirror)
