"""Two YAM arms. SI. Only the vendor MJCF is needed for kinematics."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2]
from yam import XML, ET, node, xf, el
SIDES=('left','right')
DOC=ET.ElementTree(ET.fromstring('<mujoco '+XML.read_text().split('<mujoco ',1)[1]))
spacing=-node(DOC.find('.//body[@name="right_base"]'))[1,3]
BASES=tuple(((1.2+s*spacing)/2,0.,0.) for s in (-1,1))
def chain(side):
    links=[]
    obj=DOC.find(f'.//body[@name="{side}_base"]')
    for i in range(1,7):
        obj=obj.find('body')
        joint=obj.find('joint')
        assert joint.get('name')==f'{side}_joint{i}'
        links.append((node(obj),el(joint,'axis','0 0 1'),el(joint,'range','')))
    return links,node(obj.find(f'./site[@name="tcp_{side}"]'))
CHAINS=[chain(s) for s in SIDES]
LIMITS=np.array([x for links,_ in CHAINS for x in [*[r for _,_,r in links],[0,1]]])
TRAVEL=el(DOC.find('.//joint[@name="left_joint7"]'),'range','')[1]
def fk(q):
    q=np.asarray(q,float)
    result=np.empty((*q.shape[:-1],2,4,4))
    for j,(links,tcp) in enumerate(CHAINS):
        m=xf(BASES[j],Rotation.from_euler('z',90,degrees=True).as_matrix())
        for i,(origin,axis,_) in enumerate(links):
            z=q[...,7*j+i,None]*axis
            mat=np.broadcast_to(np.eye(4),(*q.shape[:-1],4,4)).copy()
            mat[...,:3,:3]=Rotation.from_rotvec(z.reshape(-1,3)).as_matrix().reshape(*q.shape[:-1],3,3)
            m=m@origin@mat
        result[...,j,:,:]=m@tcp
    return result
