"""Tabulate all saved trials, including exploratory prefix runs, without rerunning or changing any dynamics."""
from diffs import *
import datetime
def make():
    records=[]
    plan=[('baseline/direct',None),('baseline/measured',None)]
    for f in sorted((ROOT/'research/jobs').glob('*.done'),key=lambda f:load(f)['utc']):
        plan.append((f.stem,load(f)))
    for name,rec in plan:
        folder=D/name
        s=checked(folder,logs=False)
        d={}
        if rec:
            parent=rec['parent']
            g=D/'baseline/measured' if parent=='measured' else D/parent
            d=delta(folder,g)
            dump(folder/'change.json',d)
        end=s['final'];rack=list(s['rack_anchors'].values())[-1]
        records.append(dict(run=name,parent=rec['parent']if rec else '',end_frame=s['frames']-1,score_est=s['estimated_progress'],A_lift=s['peak_lift_mm'][0],B_lift=s['peak_lift_mm'][1],A_well=end[0]['well'],B_well=end[1]['well'],A_tilt=end[0]['tilt_deg'],B_tilt=end[1]['tilt_deg'],
            cells_checked=s['object_cells']['checked'],cells_mismatch=s['object_cells']['mismatch'],last_rack_anchor_error_mm=rack['distance_mm'],min_report_mm=s['minimum_contact_mm'],
            delta_L_mm=d['position_mm'][0]['mm_or_deg']if d else '',delta_R_mm=d['position_mm'][1]['mm_or_deg']if d else '',edited_rows=d.get('row_intervals',''),start_utc=rec['utc']if rec else '',prediction=rec['prediction']if rec else ''))
        print(name,records[-1]['score_est'],records[-1]['cells_mismatch'],flush=True)
    write_csv(ROOT/'research/trials.csv',records)
if __name__=='__main__':make()
