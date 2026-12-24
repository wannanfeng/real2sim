"""Encode the verified real RGB frames with no cuts or overlays."""
from base13 import *
from compose import writer
from PIL import Image
def encode():
    for side in ['topdown','wrist_left','wrist_right']:
        a=np.load(W/(side+'_left.npy'),mmap_mode='r')
        assert len(a)==1075
        with writer(D/(side+'.mp4'),640,360) as emit:
            for rgb in a:emit(Image.fromarray(rgb))
        print('REAL',side,len(a),flush=True)
if __name__=='__main__':encode()
