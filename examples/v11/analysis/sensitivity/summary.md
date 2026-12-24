# Task 17 table height sensitivity

Both selected scenes passed. Only **2 of 8** height offsets passed, both in episode 157. The shared height of +8.05 mm failed both episodes. These are development checks on previously fitted recordings. They provide no held-out evidence.

The [plan](plan.json) fixed all ten trials before execution. Only the height of the table and resting objects changed together. The episode layouts in the horizontal plane, shared button model, measured robot samples and CRF-v3.1 gates stayed fixed. No trial replaced either selected scene. CRF-v3.1 scores use the [0, 1] scale.

| Table setting | E157 triggers | E157 score | E159 triggers | E159 score |
|---|---:|---:|---:|---:|
| Selected +9.08 / +7.02 mm | 18/18 | **0.9000 pass** | 10/10 | **0.9000 pass** |
| −1.0 mm | 11/18 | 0.3957 | 2/10 | 0.3831 |
| −0.5 mm | 15/18 | 0.4018 | 5/10 | 0.4011 |
| +0.5 mm | 18/18 | **0.9000 pass** | 10/10 | 0.5235 |
| +1.0 mm | 18/18 | **0.8940 pass** | 9/10 | 0.1469 |
| Shared +8.05 mm | 11/18 | 0.3963 | 9/10 | 0.1468 |

The weakest selected presses exceeded the 2.7 mm simulated threshold by 0.043 mm at E157 press 13 and 0.085 mm at E159 press 5. Peak 3D displacement of any base from its settled start was 0.473 and 0.351 mm respectively. All 28 selected presses had target pad impulses, the correct switch order and releases. Hardware switch readings are unavailable. The real references use effort peaks and finger proximity.

At E159 +0.5 mm, the left pad pair maintained contact at all 279 physics samples from frame 251.875 through 286.625. This merged presses 6 and 7 into one contact despite two switch activations. At +1.0 mm and the shared height, the cap stayed above the 0.8 mm release threshold between presses, preventing the seventh trigger.

## Independent checks

The source Parquet checksum and all 14 follower channels matched the two packets exactly at 671 and 488 frames. Across all 12 traces, every configuration and transition target matched. The nominal 30 Hz clock differed from stored timestamps by at most 0.891 microseconds. Forward kinematics at 240 Hz matched all 20 drivers and four pads within 0.000105 mm and 0.000019 degrees. Projecting cap displacement along each moving base axis independently reproduced every trigger and release step.

See [trial results and failures](summary.csv), [motion checks](motion.csv), [per-press measurements](stages.csv) and [contacts](contacts.csv). Contacts group same-pair impulses above 0.000001 N·s with at most 12 sampling intervals between detections. Run `python -m tools.robust11` from the configured project root to repeat the offline audit.
