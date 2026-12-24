"""Optical, FK and depth checks. Reference observations stay out of the physics."""
import json
from pathlib import Path
import numpy as np
import cv2 as cv
cv.setNumThreads(1)
from arm21 import forward,robot,BASES
J=Path(__file__).resolve().parent
D=J.parents[1]/'data'
sta=json.loads((J/'station.json').read_text())
off=np.array(sta['offset_m'])
C=json.loads((J/'cameras.json').read_text())['stations']['se3-labs-yam-3']['cameras']
def array(tag):return np.load(D/(tag+'.npy'),mmap_mode='r')
def viewing(side):
    c=C[side]['views']['left']
    return np.array(c['K']),np.array(c['distortion'])
def rays(side,px):
    x=cv.undistortPoints(np.array(px,dtype=float).reshape(-1,1,2),*viewing(side)).reshape(-1,2)
    return np.c_[x,np.ones(len(x))]
def extr(key='C'):
    g=sta['desk_cameras'][key]
    A=np.array(g['world_to_camera_R']);o=-A.T@g['world_to_camera_t_mm']
    return A,o
def world(px,z,key='C'):
    A,o=extr(key);d=rays('topdown',px)@A
    return o+d*((z-o[2])/d[:,2])[:,None]
def project(xyz,key='C'):
    A,o=extr(key);v=(np.asarray(xyz).reshape(-1,3)-o)@A.T
    return cv.projectPoints(v,np.zeros(3),np.zeros(3),*viewing('topdown'))[0].reshape(-1,2)
def sheet(pick,dest):
    imgs=[]
    for side,frames in pick:
        src=array(side+'_left')
        for i in frames:
            im=src[i].copy()
            cv.putText(im,str(i)+' '+side,(16,30),0,.75,(225,225,0),2,16)
            imgs.append(cv.resize(im,(410,231)))
    while len(imgs)%3: imgs.append(imgs[-1]*0)
    cv.imwrite(str(dest),np.vstack([np.hstack(imgs[i:i+3])for i in range(0,len(imgs),3)])[:,:,::-1])
if __name__=='__main__':
    v=np.load(D/'obs.npz');q=v['q']
    T,F=forward(q,off)
    for key in 'ABCD':
        print(key,world([[196.5,212],[392.5,242],[402,190],[435,127]],np.array([95,95,12,320]),key).round(1))
        print(project([[3,610,0],[1197,610,0],[3,0,0],[1197,0,0],[600,610,0],[600,0,0]],key).round(1))
    for side,I in enumerate([[400,411,422,426,439,480,553,576],[115,127,136,218,685,710,731,738,905,914]]):
        for i in I:
            t=T[i,side,:3];print(i,'tip',np.round(t[:,3]*1e3,2),'closing',t[:,0].round(2),'down',t[:,2].round(2))
    if (D/'wrist_right_left.npy').exists():
        sheet([('wrist_right',[60,95,100,112,121,131,152,184,205,225,233,240,265]),('wrist_left',[370,390,398,410,421,426,439,480,504,519,540,552,566,577,585,600])],D.parent/'logs/wr1.jpg')
        sheet([('wrist_right',[653,675,695,712,723,735,746,775,825,844,861,875,887,897,907,915,921,928,936,949,960])],D.parent/'logs/wr2.jpg')
