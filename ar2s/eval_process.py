"""Process checks anchored to measured response and public RGB intent."""
import numpy as np

from .eval_data import BUTTONS, HANDS, STAND, WATCHES, grip_windows, press_plan, press_windows, relative, world
from .eval_goals import (assigned_bins, contact, containment, displacement, longest, mug_number,
                         outcome, peg_status, tilt)


def quality(x,scale):
    return float(1./(1.+(abs(float(x))/scale)**2))


def edges(travel):
    """Original 2.7/0.8 mm rule at solver rate, without smoothing or debouncing."""
    down=False
    hits=[]
    releases=[]
    for i,x in enumerate(travel):
        if not down and x>=2.7:
            down=True
            hits.append(i)
        elif down and x<=.8:
            down=False
            releases.append(i)
    return hits,releases


def press_events(ctx):
    found,unknown=press_windows(ctx)
    c=ctx.contacts
    plan=press_plan(ctx.meta)
    expected={k:plan.count(k) for k in BUTTONS}
    signals={}
    sequence=[]
    goals=[]
    for name in BUTTONS:
        root=ctx.steps[:,ctx.root(name)]
        cap=ctx.steps[:,ctx.labels.index(name+'_cap')]
        travel=-1000*relative(root,cap[:,:3])[:,2]
        signals[name]=travel
        hits,released=edges(travel)
        sequence.extend((i,name) for i in hits)
        d=displacement(root).max()
        checks=dict(count=len(hits)==expected[name],reset=travel[-1]<=.8,
                    physical_travel=travel.max()<=1000*ctx.cfg[name]['travel']+.5,
                    base_stable=d<=5.)
        goals.append(outcome(name,checks,requested=expected[name],actual=len(hits),base_drift_mm=d,
                             peak_travel_mm=travel.max(),last_mm=travel[-1],
                             down_frames=[ctx.frame(i) for i in hits],reset_frames=[ctx.frame(i) for i in released]))
    sequence.sort()
    order=[k for _,k in sequence]
    goals.append(outcome('press_order',dict(exact_sequence=order==plan),observed=order,requested=plan))
    events=[]
    for idx,w in enumerate(found):
        name,arm=w['object'],HANDS.index(w['arm'])
        region=ctx.span(w['start'],w['end'])
        target=c.match('robot',name,body_y=name+'_cap',arm=arm).any(axis=1)
        active=target[region]
        samples=np.flatnonzero(active)+region.start
        mass=c.pads[name][samples,2*arm:2*arm+2].sum(axis=1)
        centroid=np.average(samples,weights=mass)/ctx.sub if len(mass) else None
        lag=None if centroid is None else centroid-w['peak']
        local=[(i,k) for i,k in sequence if region.start<=i<region.stop]
        attributed=len(local)==1 and local[0][1]==name
        travel=signals[name]
        # The reset is observable in the physical return. Pad separation
        # is reported independently because a lightly loaded cap can reset.
        released=0
        clear=0
        driven=False
        if attributed:
            edge=local[0][0]
            following=next((i for i,k in sequence if i>edge),len(travel))
            last=slice(edge,following)
            reset=travel[last]<=.8
            released=longest(reset)
            clear=longest(reset&~c.hands(name)[last])
            driven=target[max(0,edge-ctx.sub):edge+1].any()
        wrong=sum(c.pads[k][region].sum() for k in BUTTONS if k!=name)
        foreign=max((signals[k][region][c.pads[k][region].any(axis=1)].max(initial=0.)
                     for k in BUTTONS if k!=name),default=0.)
        stroke=travel[region][active].max(initial=0.)
        checks=dict(one_raw_edge=attributed,cap_loaded=driven and stroke>=2.7,
                    in_time=lag is not None and abs(lag)<=5.,
                    no_foreign_press=foreign<2.7,
                    sustained_return=released>=ctx.sub)
        e=outcome(name,checks,edges=[(ctx.frame(i),k) for i,k in local],load_center_frame=centroid,
                  offset_frames=lag,peak_supported_travel_mm=stroke,cap_contact_s=len(samples)/ctx.hz,
                  longest_reset_s=released/ctx.hz,longest_free_reset_s=clear/ctx.hz,
                  contact_free_reset_observed=bool(clear),other_switch_pad_impulse_ns=wrong,other_loaded_stroke_mm=foreign)
        e['credit']=dict(contact=float(checks['cap_loaded'] and checks['no_foreign_press']),
                         timing=quality(lag,3.) if lag is not None else 0.,
                         motion=float(checks['sustained_return'] and attributed))
        events.append({**w,**e})
    return events,goals,unknown


def stable_gap(gap):
    """First and last samples within 3 mm of the lower plateau."""
    near=np.flatnonzero(gap<=np.percentile(gap,20)+3.)
    return int(near[0]),int(near[-1])


def grasp_check(ctx,w):
    c=ctx.contacts
    name,arm=w['object'],HANDS.index(w['arm'])
    a,b=w['start'],w['open_frame']
    region=ctx.span(a,b-1)
    actual=ctx.measured_gap[a:b,arm]
    simulated=ctx.gap[a:b,arm]
    first,last=stable_gap(actual)
    window=slice(first,last+1)
    # Require an observation during the low-gap period, even when the
    # simulator never reported contact. Do not select rows by sim events.
    error=np.abs(actual[window]-simulated[window])
    loaded_error=np.percentile(error,90)
    closed_gap=actual.min()
    min_gap=simulated.min()
    gap_offset=min_gap-closed_gap
    checks=dict(loaded_gap=loaded_error<=8.,closure_reached=abs(gap_offset)<=8.)
    metrics=dict(measured_min_mm=closed_gap,sim_min_mm=min_gap,gap_p90_mm=loaded_error,
                 min_gap_error_mm=gap_offset,measured_plateau=[a+first,a+last])
    obj=ctx.steps[:,ctx.root(name)]
    rise=(obj[region,2]-obj[region.start,2])*1000
    pads=c.pads[name][:,2*arm:2*arm+2]>0
    target=c.match('robot',name,arm=arm,body_y=name+'_root')
    both=target.all(axis=1)
    release=not c.hands(name)[ctx.span(w['end']-2,w['end'])].any()
    checks['released']=release
    metrics.update(peak_origin_rise_mm=rise.max(),pad_contact_s=pads[region].any(axis=1).sum()/ctx.hz,
                   simultaneous_root_contact_s=both[region].sum()/ctx.hz)
    if w['kind']=='miss':
        # A slip visible on the wrist camera is neither a successful
        # transport nor a no-contact approach.
        checks.update(touched=pads[region].any(),no_carry=rise.max()<25.,
                      failed_closure_reproduced=closed_gap<6. and min_gap<6.)
        credit=dict(contact=float(checks['touched']),timing=quality(loaded_error,5.),
                    motion=float(checks['no_carry'] and checks['failed_closure_reproduced']))
    else:
        hold=ctx.span(a+first,a+last)
        pair=both[hold]
        which=np.flatnonzero(both[region])
        lead=ctx.frame(which[0])-first if len(which) else None
        tail=ctx.frame(which[-1])-last if len(which) else None
        metrics.update(contact_lead_frames=lead,contact_tail_frames=tail,
                       dual_fraction=pair.mean(),longest_dual_s=longest(pair)/ctx.hz)
        checks.update(pinch=pair.mean()>=.60 and longest(pair)>=ctx.sub*2,
                      pinch_time=lead is not None and abs(lead)<=10. and abs(tail)<=10.)
        if name==STAND or w['kind']=='hang':
            part='post' if name==STAND else 'wall'
            hits=c.match('robot',name,arm=arm,part_y=part)[hold].all(axis=1)
            metrics['part_dual_fraction']=hits.mean() if c.shapes else None
            checks['pinch_'+part]=hits.mean()>=.5 if c.shapes else None
        # Compare the displacement of the material point near the initial
        # pinch to measured tip displacement. Assumes little slip at pinch.
        k0,k1=a+first,a+last
        tip=ctx.ref[arm][k0:k1+1,:3,3]
        sample=ctx.pose[k0:k1+1,ctx.root(name)]
        local=relative(sample[0],ctx.tip[arm][k0,:3,3])
        point=world(sample,local)
        delta=(point-point[:1])-(tip-tip[:1])
        carry=np.percentile(np.linalg.norm(delta,axis=1)*1000,90)
        lag_tip=1000*(tip[:,2].max()-tip[0,2])
        actual_rise=1000*(point[:,2].max()-point[0,2])
        lifted=(obj[hold,2]-obj[region.start,2])*1000
        high=lifted[pair].max(initial=0.)
        metrics.update(measured_tip_rise_mm=lag_tip,gripped_point_rise_mm=actual_rise,
                       supported_root_rise_mm=high,carry_delta_p90_mm=carry)
        checks.update(lift=high>=20.,carry=carry<=45.,lift_height=abs(lag_tip-actual_rise)<=45.)
        if w['kind']=='hang':
            status=peg_status(ctx,name,mug_number(ctx,name),ctx.span(b-10,b+6))
            checks['threaded_at_release']=None if status is None else status[0].any()
        elif w['kind']=='stand':
            checks['placed_upright']=tilt(obj[ctx.span(b,w['end'])]).max()<15.
        elif w['kind']=='transfer':
            checks['table_return']=contact(ctx,name,'table')[ctx.span(b-10,b+15)].any() if c.scope=='all' else None
        elif w['kind']=='sort':
            tray=assigned_bins(ctx)[name]
            inside,_=containment(ctx,name,tray,ctx.span(b+18,b+20)) if b+20<ctx.n else (None,{})
            metrics['retained_after_600ms']=inside
        timing=0. if lead is None else quality(max(abs(lead),abs(tail)),6.)
        credit=dict(contact=float(pair.mean())*quality(loaded_error,5.),timing=timing,
                    motion=quality(carry,25.)*min(1.,float(high)/20.))
    e=outcome(name,checks,**metrics)
    return {**w,**e,'credit':credit}


def process(ctx):
    if ctx.t==17:
        return press_events(ctx)
    windows,missing=grip_windows(ctx)
    return [grasp_check(ctx,w) for w in windows],None,missing
