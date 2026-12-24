# Task 05, episode 99 · Preregistered criteria and limits

English translation of the protocol recorded on 2026-12-21 before the first physics run. The original registration and the translation have separate checksums.

## Source and timing

See `data/inputs.json` for source versions and SHA-256 checksums. The recording spans frames 0–983 at 30 Hz. Align by camera timestamps. The station's prior optical delay of −0.637 frames is diagnostic only. Command row i drives state i to state i+1. The final source action at index 983 is preserved in obs.npz without a subsequent observation. The measured baseline uses `q[1:]`. Each arm has six joint angles in radians followed by a normalized opening.

SE3 Labs marks the episode successful. The SDK and task page require the white mug to hang independently on peg 1 and the pink mug on peg 5 at the same time. Finger, table or base support disqualifies a mug. The demonstration includes moving the stand. Report `rack_disturbed` separately. The official scorer is outside this experiment.

## Observations and continuous constraints

Review the original RGB frames and the historical images logs/top.jpg, wr1.jpg and wr2.jpg. Where contact is obscured, compare opening plateaus, rising effort and the images. Windows include both endpoints. Check entry, exit, changes and constraints for every object in each stage. Keep substep logs for all three objects. The wrist view is occluded at F915–928. Contact details in this interval and penetration inside the handle cannot be established from the images.

| Stage and frames | Evidence and expected response | Other objects |
|---|---|---|
| A 0–109 | Right hand approaches the top of the upright stand. | Both mugs stationary |
| B 110–145 | Right fingers grasp the top. Gap about 18.5 mm at F121–123. Lift after F140. | Both mugs stationary |
| C 146–226 | Carry and turn the stand toward the center. Base clear at F180 and descending at F220–226. | Both mugs stationary |
| D 227–390 | Right hand releases and withdraws. Left arm approaches white mug. At F345 the stand is near (588, 312) mm with local +X yaw near 190°. | Both mugs stationary |
| E 391–440 | Left fingers straddle the rim. Loaded gap around 3.6 mm at F424. White mug lifted by F440. | Stand upright, pink mug stationary |
| F 441–529 | Lift the white mug, approach the stand and probe for the peg. Wrist anchors at F480, F504 and F519. | Stand upright, pink mug stationary |
| G 530–573 | Feed the white handle over the low peg. Opening begins at F573. Handle interior partly occluded. | Stand upright, pink mug stationary |
| H 574–650 | White mug swings after release and hangs independently on peg 1. Right hand approaches pink mug. | Stand upright, pink mug stationary until approach |
| I 651–744 | Right hand adjusts around the rim. At F730 the fingers straddle it under load with about 2.7 mm opening. | Stand upright, white mug remains hung |
| J 745–843 | Lift pink mug to upper peg. Right wrist sees the stand and white mug at F825. | Stand upright, white mug remains hung |
| K 844–912 | Right wrist shows the peg entering at F861–887, through by F897, with further insertion at F907. | Stand upright, white mug remains hung |
| L 913–983 | Release from F913. At F936, F949 and the final frame verify independent support on peg 5 and arm withdrawal. | Stand upright, white mug remains hung |

## Measurement limits

- The image scale is roughly 2–3 mm/px. Median table-edge error is 1.82 mm. The LED 95th percentiles are 3.44 px left and 5.21 px right. A 2–3 px error on a 60–70 mm handle corresponds to roughly 5–9°.
- Stationary objects may drift at most 10 mm and tilt at most 8°. Stand tilt on the table must remain within 8°. At F345 allow up to 20 mm base position error and 10° yaw error.
- During the observed grasp window, require simultaneous impulses at both fingers. Count a lift when the lowest mesh point clears the table by more than 10 mm. The unloaded stand must clear 20 mm at F180.
- Check continuous hanging at F650–983 for white and F949–983 for pink. Require the correct peg axis to cross the closed handle loop, evidence of handle contact, release and clearance from table and base. Flag local handle–peg penetration over 1 mm separately.
- Allow rotation and swing along free degrees of freedom. At physics substeps report insertion depth, relative angle, drift extrema, false insertions, exits and re-entry. Mark uncertain real angles and contact times unknown. Test all 984 frames. An extra one-second hold of the final robot command may test stability.

## Physics and control limits

Read three objects from rests.json.gz in SDK 0.0.4, SHA-256 `99c0a1e212579daa097697104904c58ad17cc158e5f1eb1dba379c6dd8e7387f`. Preserve scale, visual triangles and colors. The source provides no full physics assembly. Build separate convex hulls for the base, post and six pegs. Split mug shells into sectors and partition the handles separately to preserve their openings. Use right-handed coordinates with X right, Y away and Z up. Use the SDK local origins for the base center and mug axes and place by minimum Z.

All three objects move freely. Prohibit binding, injecting poses or selecting physical properties to fit the replay. Volume and provisional densities of 650 kg/m³ for wood and 1100 kg/m³ for thin mug walls give mass estimates of 203 g and 46 g. Actual materials are unknown. Use earlier experimental evidence and station estimates for finger properties, grip force and friction. These values lack hardware calibration. Use 480 Hz for thin walls, with identical settings across baselines and candidates.

Fix the station registration in data/registration.json. At F0 annotate stand top and base centers, four visible tips, mug rim centers and handle directions. Keep the scene fixed during fitting.

| Allowed translation | Target frames |
|---|---|
| Right hand on stand | 80–265 |
| Left hand on white mug | 375–620 |
| Right hand on pink mug | 640–963 |

Target frame f corresponds to action row f−1. Limit opening changes to the vicinity of each grasp. Relative to measured forward kinematics (FK), cap tool-center translation at 16 mm left and 20 mm right. Preserve orientation, with inverse kinematics (IK) residual at most 0.2°. The bounds reflect approximate combined uncertainties from LED P95 (10/15 mm), table-height prior and registration differences (9/13 mm), and wrist depth near the stand top (15 mm).

Compensate for grip pressure through opening alone. For the post, measured opening is 18.5 mm, SDK diameter 16 mm and loaded leader opening about 2.13 mm. With a 7.5 N per-finger maximum and 3000 N/m spring estimate, limit target reduction to 7.5 mm. For mug walls about 1.5–2 mm thick and loaded grip near 2.7 mm, reduce by at most 3 mm. Respect [0, 1]. Record actual gap, speed, joint limits and cost relative to the prior version. Stop when evidence or allowance runs out. Do not add wrist rotation.

## Trial sequence

Run untouched settling, full original and measured baselines, targeted comparisons at the earliest divergence and a continuous replay from reset. For the single-change control, hold the gripper open before grasp. Expect the same prefix and no lift of that object. If moving the stand fails, still inspect arm–mug contact and downstream failures. Allow at most 15 hypothesis-driven candidates per major grasp. Stop earlier if evidence cannot distinguish explanations. Keep failed runs.
