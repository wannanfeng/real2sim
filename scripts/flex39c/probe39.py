"""Independent free fall, bending and settling checks without a demonstration command sequence."""
from base39 import *
from env39 import World
from geometry39 import segment_ids
def run(dst):
    layout=load(J/'layout39.json');par=load(J/'world39.json');q0=obs()['q'][0]
    # Bodies are placed at reset only. The built-in 0.25 s gravity settling
    # is also integrated, so start the watch above its usual resting plane.
    layout[5][2]+=455
    world=World(par)
    try:
        a=world.reset(layout,q0);p=[a['pose']];hits=[]
        for i in range(90):
            a=world.step(q0)
            p.append(a['pose']);hits.append(a['contacts'])
        p=np.array(p);hits=np.array(hits)
        delta=np.linalg.norm(np.ptp(p[-30:,:11,:3],0),axis=1)*1000
        idx=np.flatnonzero(hits[:,5,39]>1e-6)+1
        track=dict(start_after_gravity_warmup_mm=p[0,5,2]*1000,rest_mm=p[-1,5,2]*1000,
          first_case_table_frame=int(idx[0]),finger_to_case_Ns=hits[:,5,11:15].sum(),
          drift_last_second_mm=delta,rate=30,initial_z_mm=layout[5][2],warmup_s=.25)
        assert 110<track['start_after_gravity_warmup_mm']<185 and 2<track['rest_mm']<12
        assert track['finger_to_case_Ns']==0 and max(delta)<1
        np.savez_compressed(dst/'drop.npz',pose=p,imp=hits)
        dump(dst/'drop.json',track);print('DROP_OK',track,flush=True)
    finally:world.close()
