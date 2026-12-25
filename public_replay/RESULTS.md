# Public reconstruction and replay checks

These are local development experiments. Each selected replay used the same station, time base, jaw controller, gravity compensation and experimental J2 load model. The three recipes reconstruct scenes from the public recordings. They contain estimated object parameters and starting poses. No trajectory for any object was supplied to PhysX.

## Selected demonstrations

| Task | Episode | Rows | Physics ticks | Successful checks | Left / right TCP P95, mm | Left / right jaw P95, mm | CRF | Strict acceptance |
|---|---|---:|---:|---:|---|---|---:|---|
| Hang mugs | 99 | 984 | 19,680 | 3/3 | 15.20 / 20.43 | 3.29 / 3.59 | 0.6731 | Pass |
| Count and confirm | 173 | 901 | 18,020 | 12/12 | 14.89 / 12.34 | 4.11 / 5.04 | 0.8523 | Pass |
| Sort objects | 487 | 1,398 | 27,960 | 12/12 | 18.93 / 20.08 | 4.77 / 4.94 | 0.6649 | Pass |

All 3,283 rows and 65,660 physics ticks were checked against the recorded 14-channel input. The audit also reconstructed 1,050,560 drive setpoint values. Drive arithmetic uses the logged PhysX gravity terms. Forward kinematics uses the published robot model. This checks internal consistency. It cannot certify the real motor model. Physical task outcome, event checks and the score are different quantities. See [the metric definition](EVALUATION.md).

### Hanging

The public views support a freestanding rack with opposite pegs at three levels. Reusing the initial calibration after changing station response made the white handle miss. A glancing contact then shifted the rack by about 32 mm. Changing the two initial headings from −72° and +8° to −67° and +2° preserved the measured shape hypotheses and recovered the two insertions. An alternative with a wider pink handle also passed. The selected recipe keeps the same dimensions for both cups.

Both cups were threaded for the complete terminal window. The minimum insertion depths were 33.32 and 36.56 mm on pegs 1 and 5. Relative drift was 1.70 and 0.03 mm. The pink rim projected 11.88 pixels away from its overhead observation. Aperture margins of 0.33 and 0.09 mm are sensitive to geometry. PhysX reported a transient 4.09 mm negative separation at the white rim, with a 99th percentile of 0.010 mm. The reported points were above the rim. A separate original convex hull check found up to 0.14 mm overlap before correction. Cooking can change the collision surface. The warning remains.

### Sorting

All eight objects were retained in their prescribed containers with support after release. The containment check includes the thirty articulated strap segments. The real yellow watch approach fails once. In the simulation the case rose only 0.43 mm on that attempt. On the retry, the recorded and simulated minimum openings were 36.735 and 36.772 mm. Both pads touched the case for 99.75% of the measured loaded interval. Real tool rise was 310.75 mm and simulated material-point rise was 298.64 mm. Case mass and registration remain estimates. The final adjustment relative to the identified-station scene was +0.9 mm in X, +1.0 mm in Y and +3 g on the yellow case.

The red pepper had a 13.12 pixel projection residual at frame 804. The peak negative pad separation was 1.18 mm, with a 99th percentile of 0.026 mm. The hinged bands omit continuous elastic deformation. The event windows tolerate small shifts in slip timing. A separate candidate retained all eight objects but pinched only the strap, with a gap near 13 mm. The evaluator rejected it.

### Switches

The shared recipe uses a base height of 18 mm, 25 mm cap, 5 mm travel, 25 g cap, 270 g base, 1,100 N/m stiffness, 29 N s/m damping and a static friction estimate of 0.65. The detector retains its raw 2.7 mm press and 0.8 mm rearm thresholds at 600 Hz. Colors locate each cap at frame zero. The table and number-card slots share the calibrated camera rig.

| Episode | Role | Instructed edges | Simulated edges | Strict result | CRF |
|---|---|---:|---:|---|---:|
| 159 | Calibration | 10 | 10 | Pass | 0.853 |
| 161 | Calibration | 13 | 13 | Pass | 0.855 |
| 173 | Calibration | 12 | 12 | Pass | 0.852 |
| 157 | Replay check | 18 | 18 | Pass | 0.864 |
| 164 | Replay check | 18 | 16 | Fail | 0.278 |
| 167 | Replay check | 12 | 11 | Fail | 0.309 |
| 171 | Replay check | 12 | 12 | Pass | 0.847 |
| 191 | Replay check | 8 | 8 | Pass | 0.855 |
| 192 | Replay check | 13 | 13 | Pass | 0.858 |
| 196 | Replay check | 9 | 8 | Fail | 0.364 |

Three of three calibration recordings and four of seven other recordings passed. All ten had been inspected during development, including earlier response experiments. The seven cases are a same-recipe regression check. No blind evaluation or new-layout success rate is claimed. In the archive, the 173 run freezes the physical recipe and transfers it to all nine other episodes, including two calibration episodes.

* Episode 164 contains two real effort peaks at frames 628 and 643 during one continuous right-hand descent. The frozen detector reports 19 attempts. Separately, the simulated left cap failed to return sufficiently between presses around frames 282 and 309. This remains a task failure.
* Episode 167 has eight simulated left edges for nine required. The second event lacks a distinct rearm cycle.
* Episode 196 contains one right-hand confirmation. After the last counting motion, the recording ends without a second approach. Action FK, measured FK, overhead and right wrist views support this interpretation. The original task still requires nine events. All eight detected attempts pass individually.

## Controlled checks and limitations

The reference servo continued to wind up behind a blocked jaw. A force-limited internal target tied to actual jaw feedback changed sorting from 3/8 supported objects and 3/12 event checks to 8/8 and 12/12 with the same identified station and scene. The full identified-station sorting trial still missed the 25 mm tracking limit on both arms at 27.00 / 26.54 mm. Mugs passed with either jaw formulation.

A separate station study used paired opposing free motions from 99, 159, 161, 173 and 487. Nineteen paired cells gave a shared J2 damping scale near 6.35. We froze 6 for both arms. Simulation with the original props improved arm tracking but missed both handles and the yellow watch retry. The revised starting orientations and watch parameters were calibrated on these same recordings. The final gains and tuned scene results therefore include development feedback. A new benchmark needs new data, explicit split registration, fixed calibration budgets and external checks of material properties.

In a separate one-owner test on episode 173, Python launched a single Codex modeling session from an underdamped scene. It inspected the journals and images and proposed a static 2 mm increase in middle cap height and travel, preserving the depth at full compression. A full rerun improved 13 edges to 12, with CRF 0.306 to 0.846. The proposal and both runs are preserved under owner. This experiment tested automatic repair on one example. The three selected recipes also used expert and agent-guided engineering and exploratory simulations.
