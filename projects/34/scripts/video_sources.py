"""Frame-exact 30 Hz RGB proxies of the three extracted views, independent of simulation."""
from pathlib import Path
import subprocess as sp,numpy as np
root=Path(__file__).resolve().parents[1]/'source'
for key in ('topdown','wrist_left','wrist_right'):
    rgb=np.load(root/(key+'_left.npy'),mmap_mode='r')
    assert rgb.shape==(1741,360,640,3)
    path=root/(key+'.mp4')
    enc=sp.Popen(['ffmpeg','-y','-v','error','-threads','1','-f','rawvideo','-pix_fmt','rgb24','-s','640x360','-r','30','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-threads','2','-preset','veryfast','-crf','13','-g','30','-movflags','+faststart',str(path)],stdin=sp.PIPE)
    for x in rgb:enc.stdin.write(x.tobytes())
    enc.stdin.close()
    if enc.wait():raise RuntimeError(path)
    print(path,path.stat().st_size,flush=True)
