"""Save view-only colour clips for portable re-composition. Raw shards pinned in inputs.json."""
from common import *
import sys,subprocess
if __name__=='__main__':
    for name in ['topdown','wrist_left','wrist_right']:
        path=D/(name+'_left.npy')
        x=np.load(path,mmap_mode='r')
        dest=D/(name+'.mp4')
        with subprocess.Popen(['ffmpeg','-loglevel','error','-filter_threads','1','-y','-threads','1','-f','rawvideo','-pix_fmt','rgb24','-s','640x360','-r','30','-i','-','-c:v','libx264','-threads','2','-crf','13','-g','30','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],stdin=subprocess.PIPE)as p:
            for frame in x:p.stdin.write(frame.tobytes())
            p.stdin.close();assert p.wait()==0
        print(name,len(x),dest.stat().st_size,flush=True)
