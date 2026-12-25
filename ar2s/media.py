"""Time-aligned review from three verified public streams and solved poses."""
from pathlib import Path
from functools import lru_cache
from contextlib import ExitStack,contextmanager
import subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from .geometry import Review
from .source import load,verified
from .eval_data import tip_frames

INK='#eff5fb'
DIM='#aec0cf'
TEAL='#44dcc9'
WARM='#ffbd76'
NAVY='#101c29'
PANEL='#162637'
W,H=1440,900
NAMES={5:'Hang two mugs',17:'Count and confirm',39:'Sort eight objects'}


@lru_cache(None)
def font(size,bold=False):
    return ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',size)


def text(d,xy,s,col=INK,size=16,bold=False,anchor='la'):
    d.text(xy,str(s),font=font(size,bold),fill=col,anchor=anchor)


@contextmanager
def decoder(hf,stream,n):
    path=verified(hf,stream['path'],{stream['path']:stream['sha256']})
    cmd=['ffmpeg','-loglevel','error','-nostdin','-ss',str(stream['time_s']),'-threads','1','-i',str(path),
         '-frames:v',str(n),'-threads','1','-pix_fmt','rgb24','-f','rawvideo','-']
    p=subprocess.Popen(cmd,stdout=subprocess.PIPE)
    try:
        def read():
            data=p.stdout.read(640*360*3)
            if len(data)!=640*360*3:
                raise ValueError('Incomplete stream at episode boundary')
            return Image.frombytes('RGB',(640,360),data)
        yield read
        if p.wait(timeout=15):
            raise ValueError('Decoder failed')
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait()
        p.stdout.close()


def label(d,x,y,s,c):
    width=d.textlength(s,font(14,True))+22
    d.rounded_rectangle((x,y,x+width,y+25),5,fill=NAVY)
    text(d,(x+10,y+4),s,c,14,True)


def trace_template(meta,obs,sim,info):
    im=Image.new('RGB',(W,H),NAVY)
    d=ImageDraw.Draw(im)
    text(d,(18,12),'REAL2SIM',TEAL,21,True)
    text(d,(166,12),'%02d   /   %s   ·   #%d'%(meta['task'],NAMES[meta['task']],meta['episode']),INK,21,True)
    text(d,(1050,14),'14 original inputs    /    30 Hz    /    PhysX 600 Hz',DIM,16,False,'ra')
    for row,(y,tag,c) in enumerate(((54,'RECORDED',WARM),(442,'PHYSX',TEAL))):
        for hand in range(2):
            x=672+hand*384
            d.rectangle((x+4,y+218,x+378,y+377),fill=PANEL)
            text(d,(x+17,y+231),('Finger opening' if not row else 'Tool height')+'    /    mm',DIM,15,True)
            for t in [0,.5,1]:
                h=y+362-t*79
                d.line((x+18,h,x+364,h),'#304151')
    heights=[tip_frames(q,info) for q in (obs,sim)]
    charts=[]
    for row,y in enumerate((54,442)):
        for hand in range(2):
            x=672+hand*384
            sig=np.array([z[hand][:,2,3]*1000 for z in heights]) if row else np.stack(
                   (obs[:,hand*7+6],sim[:,hand*7+6]))*93.9
            top=max(100.,np.ceil(sig.max()/50)*50)
            bottom=min(0.,np.floor(sig.min()/50)*50)
            coord=np.linspace(x+18,x+364,len(obs))
            points=y+362-(sig-bottom)*79/(top-bottom)
            for line,color in zip(points,(WARM,TEAL)):
                d.line(list(zip(coord,line)),fill=color,width=2)
            charts.append((x,y,sig,coord,points))
    d.line((20,852,W-20,852),'#35495a',width=3)
    text(d,(20,865),'SE3 Labs   /   real-robodojo-teleop-500   /   CC BY 4.0',DIM,14)
    text(d,(W-20,865),'Public YAM CAD   ·   estimated props   ·   software rendering of solved states',DIM,14,False,'ra')
    return im,charts


def panel(base,charts,i,n,real,sim,verdict):
    im=base.copy()
    d=ImageDraw.Draw(im)
    for y,tag,color,feeds in ((54,'RECORDED',WARM,real),(442,'PHYSX',TEAL,sim)):
        for j,feed in enumerate(feeds):
            x=[0,672,1056][j]
            im.paste(feed.resize((672,378) if not j else (384,216),Image.Resampling.BILINEAR),(x,y))
            label(d,x+10,y+9,[tag+'    /    OVERHEAD','LEFT WRIST','RIGHT WRIST'][j],color)
    for x,y,sig,coord,points in charts:
        u=coord[i]
        d.line((u,y+277,u,y+364),'#d2d8dd')
        for j,(c,s) in enumerate(((WARM,'Real'),(TEAL,'Sim'))):
            text(d,(x+18+126*j,y+254),f'{s}  {sig[j,i]:.1f}',c,15,True)
            v=points[j,i]
            d.ellipse((u-3,v-3,u+3,v+3),fill=c)
    text(d,(W-18,12),f'{i/30:05.2f} s     {i+1:04d} / {n:04d}',INK,20,True,'ra')
    x=20+(W-40)*(i+1)/n
    d.line((20,852,x,852),TEAL,width=4)
    events=[e for e in verdict['events'] if e['start']<=i<=e['end']]
    tags=['%s  /  %s  /  %s'%(e['arm'].upper(),e['kind'].upper(),e['object'].replace('_',' ')) for e in events]
    text(d,(20,826),'     +     '.join(tags) or 'TRANSITION',INK,15,True)
    state='PASS' if verdict['accepted'] else 'REVIEW'
    text(d,(W-20,826),f"Run   {state}      CRF   {verdict['score']:.3f}",TEAL if verdict['accepted'] else WARM,15,True,'ra')
    return im


def compare(hf,data,run,dest):
    dest=Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    renderer=Review(run,load(data/'episode.json'))
    verdict=load(run/'verdict.json')
    meta=load(data/'episode.json')
    with np.load(data/'observed.npz') as obs,np.load(run/'states.npz') as sim:
        base,charts=trace_template(meta,obs['q'],sim['q'],renderer.info)
    n=meta['frames']
    temp=dest.with_suffix('.part.mp4')
    cmd=['ffmpeg','-nostdin','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
         '-r','30','-i','-','-an','-c:v','libx264','-crf','18','-threads','3','-preset','veryfast',
         '-g','30','-pix_fmt','yuv420p','-movflags','+faststart','-n',str(temp)]
    failing=[e for e in verdict['events'] if not e['passed']]
    picks=(failing or verdict['events'])
    frames={(e['start']+e['end'])//2 for e in (picks[:1]+picks[-1:])}
    frames.update([0,n-1])
    with ExitStack() as stack:
        read=[stack.enter_context(decoder(hf,meta['streams'][key+'_left'],n)) for key in renderer.keys]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
            for i in range(n):
                reference=[get() for get in read]
                solved=[Image.fromarray(arr) for arr in renderer.images(i)]
                image=panel(base,charts,i,n,reference,solved,verdict)
                if i in frames:
                    jpg=dest.parent/(dest.stem+f'-event-{i:04d}.jpg')
                    image.save(jpg,quality=94)
                encoder.stdin.write(image.tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError('Encoding failed')
    count=subprocess.check_output(['ffprobe','-loglevel','error','-show_entries','stream=nb_frames',
                                   '-of','default=nw=1:nk=1',str(temp)])
    if int(count)!=n:
        raise ValueError('Comparison length mismatch')
    temp.rename(dest)
