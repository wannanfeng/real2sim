"""Source-synchronized reviews. Frames remain at 30 fps with no timing interpolation."""
from tubes import *
import subprocess,os
from metrics import STAGES
from render_keys import active,close,KEYS
from functools import lru_cache
os.environ['OMP_NUM_THREADS']='1'
def run(cmd):
    subprocess.run(['ffmpeg','-v','error','-y','-filter_complex_threads','1','-filter_threads','1',*map(str,cmd)],check=True)
def encode(n=2):return ['-c:v','libx264','-preset','veryfast','-threads',str(n),'-crf','16','-pix_fmt','yuv420p','-g','30','-movflags','+faststart']
def real():
    for key in ['topdown','wrist_left','wrist_right']:
        f=W/(key+'.mp4')
        if not f.exists():
            p=W/(key+'_left.npy');a=np.load(p,mmap_mode='r')
            assert a.shape==(1311,360,640,3)
            run(['-threads','1','-f','rawvideo','-pixel_format','rgb24','-video_size','640x360','-framerate','30','-skip_initial_bytes',a.offset,'-i',p,*encode(),f])
STAGE_LABELS=['Layout and approach','Right hand lifts tube A','Probe the rack and retreat','Pass A from right to left','Right hand pushes rack left','Pass A back to the right','Insert and release A','Left hand grips and slides B','Pass B to the right','Insert and release B','Withdraw and settle']
def clock(f):
    cs=round(f*100/30)
    return '0:%02d:%02d.%02d'%(cs//6000,cs//100%60,cs%100)
def assfile(folder,detail):
    s=['[Script Info]','ScriptType: v4.00+','PlayResX: 1560','PlayResY: 1024','ScaledBorderAndShadow: yes','','[V4+ Styles]',
       'Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding']
    for name,font,size,color,bold in [('Big','DejaVu Sans',29,'&H00FFFEF9',1),('Label','DejaVu Sans',22,'&H00E0CEC3',0),('Tag','DejaVu Sans',23,'&H0097D9FF',1),('Mono','DejaVu Sans Mono',23,'&H00E6E2C5',0),('Value','DejaVu Sans',22,'&H00DCDE86',0)]:
        s.append('Style: %s,%s,%d,%s,&H00000000,&H00000000,&H00000000,%d,0,0,0,100,100,0,0,1,0,0,4,0,0,0,1'%(name,font,size,color,bold))
    s+=['','[Events]','Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text']
    def text(x,y,msg,style='Label',a=0,b=1311):
        s.append(f'Dialogue: 0,{clock(a)},{clock(b)},{style},,0,0,0,,{{\\pos({x},{y})}}{msg}')
    text(18,33,'RO BODOJO     /     21    +    277'.replace('RO B','ROB'),'Tag')
    for k,(key,a,b) in enumerate(STAGES):
        text(421,34,'%02d    %s'%(k+1,STAGE_LABELS[k]),'Big',a,b+1)
    for f in range(1311):
        text(1268,34,'F %04d    %05.2f s'%(f,f/30),'Mono',f,f+1)
    if detail:
        for a in [0,390,552,694,741,875,1010,1222]:
            b=next((k for k in range(a+1,1311)if active(a)!=active(k)),1311)
            w='Left wrist' if active(a)==0 else 'Right wrist'
            text(18,80,'Real    /    '+w,'Label',a,b); text(792,80,'Sim    /    '+w,'Value',a,b)
        text(18,551,'Real    /    Overhead')
    else:
        text(18,80,'Real    /    Overhead')
        text(792,80,'Sim    /    Calibrated view','Value')
        text(18,551,'Sim    /    Both arms','Value')
    for i in range(1311):
        if i and close(i)==close(i-1):continue
        j=next((f for f in range(i+1,1311)if close(i)!=close(f)),1311)
        lab={'Wide':'Both arms','Profile':'Rack detail','PickA':'Grasp A','PickB':'Grasp B','Handoff':'Midair handover'}[close(i)]
        text(792,551,'Sim    /    '+lab+(' · Rear view' if close(i)!='Wide' else ''),'Value',i,j)
    text(18,1013,'SE3 Labs    /    CC BY 4.0       ·       YAM     +     PhysX 240 Hz       ·       Measured joints with local translation corrections','Label')
    file=folder/('detail.ass' if detail else 'compare.ass');file.write_text('\n'.join(s)+'\n')
    return file
def compose(folder,detail):
    assert (folder/'states.npz').exists()
    ins=[W/'topdown.mp4',folder/'top.mp4',folder/'wide.mp4',folder/'profile.mp4'] if not detail else [W/'wrist_left.mp4',W/'wrist_right.mp4',folder/'wrist.mp4',W/'topdown.mp4',folder/'profile.mp4']
    captions=assfile(folder,detail)
    ds=[];chain=''
    for i,s in enumerate(ins):ds+=['-threads','1','-i',s]
    if detail:
        chain="[0:v][1:v]blend=all_expr='if(between(N,391,552)+between(N,695,741)+between(N,876,1010)+gte(N,1223),A,B)'[w];"
    streams=['w','2:v','3:v','4:v']if detail else ['0:v','1:v','2:v','3:v']
    outs=['a','b','c','d']
    for k,v in zip(outs,streams):
        chain+=f'[{v}]scale=768:432:flags=lanczos,setsar=1[{k}];'
    chain+=f"[a][b][c][d]xstack=inputs=4:layout=0_0|776_0|0_470|776_470:fill=0x0d1c2a,pad=1560:1024:8:98:0x0d1c2a,ass={captions}[v]"
    out=folder/('detail.mp4' if detail else 'compare.mp4')
    run(ds+['-filter_complex',chain,'-map','[v]',*encode(),out])
    print(out,flush=True)
if __name__=='__main__':
    real()
    if len(sys.argv)>1:
        folder=Path(sys.argv[1]).resolve()
        compose(folder,False);compose(folder,True)
