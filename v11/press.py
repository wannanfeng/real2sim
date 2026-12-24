"""Task 17. Replay the recorded follower samples with kinematic collision fingers."""
import sys
from pathlib import Path
import numpy as np
from . import environment

from experiments.io import ROOT, load, sha, plain
from multidemo.contract import FIELDS, validate_model
from multidemo.press_data import digit_factory

CORE=ROOT/"scripts/real2sim"
SOURCE=ROOT/"examples/study17"
BUTTONS=["left","middle","confirm"]


def packet(ep):
    return SOURCE/"packets"/str(ep)


def case(ep):
    src=packet(ep)
    manifest=load(SOURCE/"evidence.json")["packets"][str(ep)]
    if any(sha(src/k)!=v for k,v in manifest.items()):
        raise ValueError("Changed recording")
    ref=load(src/"reference.json")
    anchors=load(src/"anchors.json")["windows"]
    if ref["obs_sha256"]!=sha(src/"obs.npz") or ref["case"]!=f"17-{ep}":
        raise ValueError("Wrong press reference")
    windows=[dict(id=s["id"],start=s["window"][0],end=s["window"][1],
                  arm=("left","right")[w["side"]],object=BUTTONS[w["button"]],
                  button=w["button"],peak_frame=w["peak_frame"],off_center_mm=w["xy_residual_mm"])
             for s,w in zip(ref["stages"],anchors,strict=True)]
    w=load(CORE/"world.json")
    units=dict(stiffness="N/m",damping="N s/m",cap_mass="kg",base_mass="kg")
    parameters={k:dict(default=w[k],lo=a,hi=b,unit=units.get(k,"1"),object="all_buttons",
                       source="Task 17 engineering range in experiments/candidate.py. Nominal from world.json.")
                for k,(a,b) in FIELDS.items()}
    files=[*(src/k for k in manifest),SOURCE/"evidence.json",CORE/"world.json",CORE/"demo.json",
           *CORE.glob("*.py"),*CORE.glob("*.json"),ROOT/"multidemo/press_data.py"]
    return dict(task=17,episode=ep,stream="strict-state",obs=str(src/"obs.npz"),windows=windows,parameters=parameters,
                files=sorted(set(map(str,files))),fixed=dict(physics_hz=240,button_ids=BUTTONS,
                scope="Three free bases and three caps share six coefficients. Digits are passive approximations.",
                state="Real attempts use follower effort and proximity. No hardware switch readings.",
                action_source="Exact 30 Hz follower state and linearly interpolated substeps.",
                **{k:v for k,v in w.items() if k not in parameters}))


def setup(ep):
    if str(CORE) not in sys.path:
        sys.path.insert(0,str(CORE))
    import common
    if Path(common.__file__).resolve().parent!=CORE.resolve():
        raise RuntimeError("Isolate the press adapter in its own process")
    return load(packet(ep)/"digits.json")


def solve(ep,out,model):
    digits=setup(ep)
    import adapt,press_env
    import replay
    from . import strict
    if set(model)!=set(FIELDS):
        raise ValueError("Incomplete press model")
    src=packet(ep)
    press_env.digits=digit_factory(digits)
    adapt.W=src
    with strict.motion(ep,out,src/"obs.npz",replay,press_env,6,8):
        replay.solve(out,mode="measured",recipe={"source":"observation.state"},
                     params=dict(load(CORE/"world.json"),**validate_model(model)),
                     layout=environment.layout(17,ep,out),extend=False)


def measure(ep,out,model):
    setup(ep)
    from experiments.extract import extract
    from common import rotation,strokes
    from scipy.signal import peak_widths
    src=packet(ep)
    spec=load(src/"reference.json")
    cfg=load(out/"config.json")
    if (cfg["params"]!=dict(load(CORE/"world.json"),**model) or cfg["layout"]!=environment.layout(17,ep,out)
            or cfg["adapter"]!={"source":"observation.state"} or cfg["mode"]!="measured" or cfg["extension"]!=0):
        raise ValueError("Robot stream or scene changed")
    from unittest.mock import patch
    from .scene import audit
    with patch("experiments.extract.audit",audit):
        data=extract(out,spec,src/"obs.npz")
    with np.load(src/"obs.npz") as z,np.load(out/"states.npz") as s:
        np.testing.assert_array_equal(s["commands"],z["q"][1:])
        effort=z["e"]
    with np.load(out/"substeps.npz") as z:
        p=z["pose"].astype(float)
        x=strokes(p)
        imp=z["imp"]
        np.testing.assert_allclose(x,z["stroke"],atol=.0001)
    dr=(p[:,:3,:3]-p[:1,:3,:3])*1000
    tilt=np.degrees(np.arccos(rotation(p[:,:3])[:,:,2,2].clip(-1,1)))
    probes=[];events={}
    anchors=load(src/"anchors.json")["windows"]
    for w,s in zip(anchors,spec["stages"],strict=True):
        a,b=s["window"]
        sl=slice((a-1)*8+1,b*8+1)
        k=w["button"];j=w["side"];f=w["peak_frame"];name=s["id"]
        pulse=imp[sl,3+k,6+2*j:8+2*j].sum(axis=1)
        signal=effort[:,7*j+1]-effort[:,7*j+2]
        # Two widths are different observables. Use only as a soft timing proxy.
        width=float(peak_widths(signal,[f],rel_height=.5,wlen=2*min(f-a,b-f)+1)[0][0]/30*1000)
        duration=float((pulse>1e-6).sum()/240*1000)
        at_end=abs(float(x[b*8,k]))
        events[name]=dict(button=BUTTONS[k],attempt_frame=f,offset_mm=round(w["xy_residual_mm"],3),
            target_contacts=data["events"][name],max_stroke_mm=round(float(x[sl,k].max()),4),
            triggered=data["values"][name+"_triggers"],reset_mm=round(at_end,4),
            simulated_impulse_magnitudes_Ns=round(float(pulse.sum()),6),load_width_ms=round(width,3),
            contact_ms=round(duration,3),base_shift_mm=(dr[sl,k][-1]-dr[(a-1)*8,k]).round(3).tolist())
        def add(key,val,target,tol,unit,source,kind="abs",origin="guard"):
            probes.append(dict(id=name+"."+key,stage=name,object=BUTTONS[k],kind=kind,value=float(val),
                          target=float(target),tol=tol,unit=unit,source=source,origin=origin,required=False))
        add("travel",x[sl,k].max(),2.7,1.35,"mm","Trigger threshold. No extra credit for pressing harder.","min")
        add("reset",at_end,0,.8,"mm","Engineering end-of-window reset margin")
        add("drift",np.linalg.norm(dr[sl,k],axis=1).max(),0,3.,"mm","Free base stability margin from initial state")
        add("tilt",tilt[sl,k].max(),0,4.,"deg","Base tilt margin")
        add("duration",duration,width,max(100.,width*.65),"ms","Contact occupancy vs local follower effort half-prominence width. Weak proxy.",origin="proxy")
    return plain(dict(spec=spec,data=data,command_sha256=data["diagnostics"]["command_sha256"],probes=probes,
                      diagnostics=dict(presses=events,source_supported=spec["instruction_supported"],
                                       max_drift_by_button_mm=np.linalg.norm(dr,axis=2).max(0).round(3),
                                       max_tilt_by_button_deg=tilt.max(0).round(3))))


def export_visual(ep,out):
    profile=setup(ep)
    import common,make_scene
    from pxr import Usd
    make_scene.digits=digit_factory(profile)
    make_scene.NAMES=common.NAMES[:-2]+[f"numeral_{i}_{k}" for i,k in enumerate(profile["labels"])]
    make_scene.export(out)
    st=Usd.Stage.Open(str(out/"replay.usdc"))
    st.GetPrimAtPath("/World").SetCustomDataByKey("episode",f"RoboDojo 17 episode {ep} strict measured state")
    st.GetRootLayer().Save()
