import sys, numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
from scipy.ndimage import label
sys.path.insert(0,str(Path(__file__).resolve().parent/'real2sim'))
from arm21 import forward,TRAVEL
Q=np.load('input/obs.npz')
q=Q['q']; t,F=forward(q,[[.046,-.051,-.00931],[-.054,-.053,-.0047]])
def sheet(side='topdown',fs=range(0,1311,50),crop=(0,0,640,360),sz=360,cols=4,out='tmp/top.jpg'):
 a=np.load('input/'+side+'_left.npy',mmap_mode='r')
 h=round(sz*(crop[3]-crop[1])/(crop[2]-crop[0])); im=Image.new('RGB',(cols*sz,((len(fs)+cols-1)//cols)*h))
 for i,f in enumerate(fs):
  k=Image.fromarray(a[f]).crop(crop).resize((sz,h))
  d=ImageDraw.Draw(k);d.rectangle((0,0,39,15),fill='#000000');d.text((2,1),str(f),fill='yellow')
  im.paste(k,((i%cols)*sz,(i//cols)*h))
 im.save(out,quality=95)
if __name__=='__main__':
 print('grip min max',q[:,[6,13]].min(0),q[:,[6,13]].max(0))
 for f in range(0,1311,15):
  print(f,*np.c_[t[f,:,:3,3]*1e3,q[f,[6,13]]*TRAVEL*2e3,Q['a'][f,[6,13]]*TRAVEL*2e3].round().astype(int).tolist())
 for s in ['topdown','wrist_left','wrist_right']:sheet(side=s,out='tmp/'+s+'.jpg')
