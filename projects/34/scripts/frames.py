import os
from pathlib import Path
import subprocess as sp, sys, numpy as np,json
from PIL import Image,ImageDraw
root=Path(__file__).resolve().parents[1]
hf=Path(os.environ.get('ROBO_HF',Path.home()/'.cache/auto-real2sim/real-robodojo-teleop-500'))
r=json.load(open(root/'source/episode.json'))
def take(k,indices,cols=3,w=320):
    name=k+'_left'
    p='videos/observation.images.'+name
    path=hf/p/('chunk-000/file-%03d.mp4'%r[p+'/file_index'])
    f=root/'source'/(name+'.npy')
    n=len(indices)
    if f.exists() and f.stat().st_size>=r['length']*640*360*3:
        im=np.load(f,mmap_mode='r')[indices]
    else:
        v='+'.join('eq(n\\,%d)'%i for i in indices)
        res=sp.run(['ffmpeg','-v','error','-ss',str(r[p+'/from_timestamp']),'-threads','2','-i',str(path),'-vf','select='+v,'-fps_mode','passthrough','-frames:v',str(n),'-threads','1','-pix_fmt','rgb24','-f','rawvideo','-'],stdout=sp.PIPE,check=True)
        im=np.frombuffer(res.stdout,np.uint8).reshape(n,360,640,3)
    h=w*9//16
    out=Image.new('RGB',(cols*w,(n+cols-1)//cols*h))
    for m,(img,i) in enumerate(zip(im,indices)):
        x=Image.fromarray(img).resize((w,h));draw=ImageDraw.Draw(x);draw.text((4,0),str(i),fill=(255,255,255),stroke_width=2,stroke_fill=(0,0,0))
        out.paste(x,(w*(m%cols),h*(m//cols)))
    out.save(root/'tmp'/(k+'.jpg'),quality=94)
if __name__=='__main__':take(sys.argv[1],list(map(int,sys.argv[2].split(','))),*map(int,sys.argv[3:]))
