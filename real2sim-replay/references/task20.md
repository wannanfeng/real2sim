# Task 20, episode 238 · Why did the adapter twist inside socket 3?

This unpowered power strip case illustrates two checks. Establish which parts can load directly from the official release. Measure the cost of a local edit against the entire recorded trajectory. This corrected PhysX replay still includes derived collision shapes and estimated parameters. Its values are specific to this episode.

## Asset provenance

The project used `robodojo_real_20.py` and `rests.json.gz` from SE3 Labs SDK 0.0.4. This package supplied task definitions, resting information, geometry and colors. We found no complete loadable PhysX strip assembly in the inspected package. Other releases were outside this review.

| Component | Implementation | Limits |
|---|---|---|
| Strip and white adapter | Transform official vertices and triangles into station coordinates. Extract cable and free end separately. Repair a panel gap in the visual layer. | Track original mesh, visual repair and physics geometry separately. |
| Slots and prongs | Measure all 12 straight slots and their entrances separately. Reconstruct collision walls from the contours. Pair 3 measures about 7.3 × 2.3 and 8.4 × 2.3 mm. Use square-ended bounding boxes for prongs. | These are derived colliders. The previous uniform 8.8 × 3.0 mm approximation lost the asymmetry. |
| Grip and support | Add 24 compliant contact faces to restore support missing from simplified convex hulls. | Gap, stiffness and damping are estimates without measured insertion or extraction forces. |
| Cable | Use 16 dynamic capsules and 17 passive joints. Leave the plug free to slide. | Stiffness, damping, mass and friction are estimates. A cable probe demonstrated force transmission without uniquely identifying material properties. |

If a matching release provides colliders, contact leaves or materials, establish a new baseline with those values. Measure other strip models independently.

## Wrist, strip and adapter motion

From F578 to F600, measured left wrist yaw changed by about 0.3°. The earlier correction added 11°. The gripper continued twisting after entry and pushed sideways before seating. Transform both prongs into strip coordinates. Measure the angle between their connecting line and the slot-pair direction. Also measure depth, tilt and boundary violations on each side.

| Trial | Outcome |
|---|---|
| Original | Passed 52 checks across 13 stages and four object categories. Relative yaw still peaked at 10.15° and ended at 7.43°. Remeasuring against official slot geometry gave a worst overrun of about 0.74 mm. |
| Remove extra wrist turn only | Peak still 4.99°. Inspect the order of downward and lateral motion. |
| Delay lateral motion | Twist decreased but strip center error grew to 42.76 mm at F595. Keep this failed timing control. |
| Revision | Use wrist height to finish the downward press earlier, then translate laterally. Strip center error was 14.07 mm at F595. Across 1,054 substep samples from entry to the end, absolute yaw peaked at 0.423° and ended at 0.022°. Minimum depth across both prongs after seating was 15.50 mm. |
| Added twist or lift after seating | An extra 4° turn produced a 3.76° peak. Lifting extracted the adapter. Stability under the selected input coexists with motion under load. |

The real socket interior was occluded. Precise depths and relative angles above come from simulation. Rigid walls do not establish zero clearance. Never lock the object on a scheduled frame. Recheck synchronized video for timing or neighbor regressions. Final strip yaw relative to the recording differed by about 6.33°, roughly 0.25° worse than the earlier run. This measures a different quantity from the 0.022° adapter-to-strip angle.

## Correction cost

- **Relative to the previous revision.** Only command rows 570–678 and left-arm columns 0–5 changed, using zero-based indices. Poses, velocities and impulse matrices matched through F564.125. Changes in collision geometry could affect contact before the first control edit.
- **Relative to measurements.** Raw and measured baselines both failed to pick up the adapter. Peak left and right TCP shifts were about 106.3 and 40.6 mm. Peak 3D orientation errors were about 17.55° and 16.40°. Classify the full replay as substantially corrected. For a small-edit requirement, revisit station registration, timing, base, tool and grasp point. Never borrow these magnitudes as tolerances.

## Verify in the original project

The following read-only checks compare the SDK checksum, object states, mating geometry and twist and pull controls. The final command checks edit bounds and pose differences. Establish provenance and acceptable edit magnitude separately. Source integrity alone does not verify an imported asset.

```bash
cd "$REAL2SIM_ROOT"
printf '%s  %s\n' 99c0a1e212579daa097697104904c58ad17cc158e5f1eb1dba379c6dd8e7387f \
  assets/se3labs/0.0.4/se3labs-0.0.4-py3-none-any.whl | sha256sum -c -
python pipeline.py --task 20 --episode 238 --revision stable --mode check
base=outputs/wire20b_238
python real2sim-replay/scripts/compare_runs.py "$base/old/states.npz" "$base/final/states.npz" \
  --edit 570:678 0,1,2,3,4,5 --same-through 564 --window 561:693 --bodies 0,1
```

In `outputs/wire20b_238/review.html`, inspect F588 for the old twist, F595 for strip sliding, F656 for release and F693 for the final state. Use `final/geometry.json` for exported USD, `final/insertion.csv` for substeps, `wrist.csv` for the measured and simulated wrists and `revision.csv` for failures. The USD check does not inspect every vertex cooked by the engine.

These files and the task-specific checker belong to the original project. For new tasks, derive acceptance limits from the relevant geometry, sensor error and allowed motion.
