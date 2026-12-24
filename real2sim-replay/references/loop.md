# From a real demonstration to an interactive simulation

**Find the first divergence in motion or contact before deciding what to change.** If a hammer head bounces on landing, rewind to just before release. Check whether it was already rotating between the fingers. The landing frame alone can lead you to change restitution prematurely.

For a new project, copy the [experiment template](../assets/experiment.md). Fill in the objective, inputs and first stage. Extend it as you work. The [RoboDojo walkthrough](robodojo.md) includes SSH exercises and case studies.

## Three questions to keep separate

| Question | Evidence | Scope of the answer |
|---|---|---|
| How closely did we reproduce a successful demonstration? | Synchronized footage, robot motion, contact order, dimensions and goal conditions | Performance of the recorded or corrected controls on that episode |
| Does the scene respond to a different action? | Same reset, one changed action and the resulting contact and pose divergence | Interaction in the tested part of the action space |
| Does the method transfer to another layout or episode? | Held-out cases selected in advance, fixed world parameters and adapter rules, no tuning to future test outcomes | Transfer on the specified held-out set |

If the assignment is a single replay, deliver the first result. When a policy will use the environment, design for the second question from the start. The third requires independent data.

## 1. Define observable events

### 1.1 Watch one complete successful recording

Watch at normal speed before stepping through the contact windows. Match task description, instruction variant, arm roles, evidence of success, video and log episode IDs. Identify any success judgment based on visual inspection alone. Check requirements for orientation, full insertion, stability and a return to home.

Split the demonstration at state changes such as rest, approach, grasp, loss of support, transport, transfer of support or free fall, opening, withdrawal and settling. Follow the observed order. Record which state the next operation depends on. A right-hand ruler pickup depends on both endpoints after the left hand places it. Brush placement depends on the toy car's tail position, heading and wheel motion.

For each event record **when it occurs, which parts touch, what should change and what should remain stable**. A brush handle may press the rear of a car, briefly lift the nose and then slide off while the hammer head remains stationary. Record intervals and competing explanations when contact is hidden.

### 1.2 Align the clocks

Preserve source revision, initial timestamp, dropped frames, cropping, units, channel order and sampling rate. Align by timestamps and cross-check opening, reversal and lift-off events. Video, controls and physics may use different rates. Retain physics substeps. When state 0 records the reset result, command i often advances state i to i+1. Verify the logging convention.

| Input | Use | Common error |
|---|---|---|
| `observation.state` | Measured joints and opening, forward kinematics (FK) for tool center point (TCP) | Treating an observed state as the next command |
| `action` | Establish absolute or incremental targets, control mode, units, direction, limits and delay. Keep a direct baseline. | Inferring a secure grasp from a close command |
| Velocity, effort and current | Locate loading, unloading and slip relative to free motion. Compare opening changes. | Inferring force, mass or exact contact points without calibration |
| Fixed RGB | Table geometry, visible contours, global motion and timing | Assuming the image horizontal is the world horizontal or occlusion excludes contact |
| Wrist RGB, stereo and depth | Grasp location, pad faces, local clearance and height | Treating moving-camera depth change as lift in world coordinates |

With monocular footage, prioritize relative events, silhouettes and motion on known planes. Explicitly flag depth, hidden actions, mass or friction that scale, calibration or logs cannot determine. Label assumptions when reconstructing missing controls.

## 2. Verify assets and the station

### Asset priority order

Inspect each component. Confirm release version, dependencies and assembly variant. Record source, path, SHA-256, units, source axes, resting surfaces and transforms. Distinguish vendor parts, scoring geometry and the recorded station. Include palms, fingers and camera housings that may contact objects.

| Available source | Implementation | Verification |
|---|---|---|
| Loadable official scene, robot or object | Reference the original. Preserve meshes, scale, collisions, joint axes and limits, inertia and materials. Store episode layout separately. | Compare frames, dimensions, critical gaps, contact pairs, masses and degrees of freedom. Identify engine overrides. |
| Format or unit conversion required | Keep a read-only source and the conversion script, transforms and derived outputs. | Round-trip units and inspect landmarks, aperture sections, support surfaces and axes. Measure simplification and cooking errors. |
| Official visual mesh or incomplete collision definitions | Reuse available geometry and derive only missing surfaces from measured mesh sections. Store procedure and values. | Inspect both sides, inner and outer walls, entrances and straight sections. Test near misses, contact, entry and withdrawal. Compare authored USD with cooked shapes. |
| Missing properties, compliance or mechanisms | Bound unknowns with independent clips or measurements. Keep experimental additions removable and document assumptions. | Compare identical actions with and without the addition. Vary the action and examine load and rebound. Mark unidentified parameters estimated or unknown. |

Never tune object dimensions, initial layout, margins or official parameters to force a successful replay. Resolve conflicts between footage and reset instructions by checking versions and coordinates. Store a measured initial pose separately from the asset. Fix conversion errors at the source, rerun original baselines and report before/after differences. When the user requires strict originals, document how far they work and list all approximation trials separately.

### Calibration and initial state

Confirm length and angle units, quaternion order, handedness and camera optical axes. Project a known world point into the image. Recover the table from edges or markers, robot bases from link features across several poses, and flange-to-tool offsets from measurements or a model. Validate unused landmarks and views. Resolve global image offsets before estimating individual poses.

Let `T_AB` map coordinates in B to A.

- **Tool pose.** Use `T_WT = T_WB · FK(q) · T_FT` where FK gives the flange pose in the base frame. Record flange, TCP and pad surfaces separately.
- **Back-projection.** For an undistorted pixel with axial depth Z, use `p_C = Z · K⁻¹ · [u,v,1]ᵀ`. Apply camera extrinsics at the observation time. A tabletop homography cannot recover an elevated point's depth.
- **Clearance.** Use the signed distance from the lowest support point to the table. On a horizontal table, set `z_origin = z_table − min((R·v)_z)` for local vertices v. Apply a resting offset only once. A level cube with 30 mm edges and a centered origin rests 15 mm above the plane. For an airborne release, start at the measured height and allow free fall.
- **Relative motion.** For grip slip measure `T_TO = inverse(T_WT) · T_WO`. For movement inside a box use `T_box,O = inverse(T_W,box) · T_WO`. Remove global rigid motion before measuring local compression and rebound.

Estimate initial positions and orientations from frame zero, multiple views, layout and resting surfaces. Preserve uncertainty. Settle under gravity without manipulation and compare poses, lowest points and abnormal initial impulses. For jumps or spontaneous sliding, inspect overlap, centers of mass, axles, table normals and preload. Record the settled state as state 0. Justify any change from initial observations.

## 3. Isolate the physics before full replay

### Module responsibilities

| Module | Responsibility | Boundary |
|---|---|---|
| World, reset and step | Geometry, contacts, materials, joints, drives, gravity and sensors | Accept new controls and policies. Never depend on demonstration frame numbers or future object trajectories. |
| Demonstration adapter | Time alignment, opening conversion, registration, resampling and inverse kinematics (IK) | Send only robot controls, log deviations and allow custom controls to bypass the adapter. |
| Replay and evaluation | Execute, record, align, measure, render and compare | Restrict reference object motion to evaluation. Never feed previous results back as pose targets. |

A kinematic arm with dynamic objects can test contact. Document approximations in joint and controller dynamics. Torque policy or hardware servo validation requires a suitable drive model and sensor checks.

### Discriminating tests by asset

Record the source, uncertainty and observable effects of mass, inertia, friction, restitution, stiffness, damping and actuator limits. Compute what the evidence determines and keep ranges for unresolved parameters.

| Asset | Controlled trials | Measurements |
|---|---|---|
| Gripper and thin rod | Open pass, empty closure, grasp, lift and release | Actual gap, bilateral load, slip, clearance and unloading. Exclude one-finger hooking and attraction across a gap. |
| Box and block | No contact, short and long pushes at one point, off-center push | Translation, rotation, slide to rest and contact order. One position-controlled push cannot identify mass. |
| Toy car | Free roll, coast at matched speed, light pressure at rear | Wheel centers and axes, rolling versus sliding, center of mass, nose lift and secondary bounce |
| Shoe, cloth and cable | Shallow and deep presses at the same point, release, cable-only touch and raised pass | Shape, free end, anchored end and reaction. Verify that the probe did not directly touch the indirectly driven object. |
| Insertion and assembly | Align, enter, seat, release and withdraw. Separately twist or pull. | Slot walls per prong, relative twist and slip, loss of support and ability to separate |
| Containers and assemblies | Gentle placement, wall contact and clearance on exit | Floor support, openings, inner walls, unintended contact and collider differences |

A drop tests height, time step and rebound. Use a separate coast interval for resistance and multiple actions or episodes to narrow property estimates. Retain alternative parameter sets when the evidence cannot distinguish them.

### Uncorrected baselines and edit limits

Run original actions when the control interface is known. Label measured-joint playback separately. Record interface conversions, omissions and initial failures.

Synchronize clocks, base frames and TCP definitions. Bound plausible errors with repeated captures, held-out reprojection, tool calibration and actual travel. Contact clearance describes risk. Establish correction allowances independently. Where reliable limits are missing, report magnitudes and uncertainty without imposing universal thresholds.

1. List authorized rows, arms, joints and opening channels. Make minimal smooth edits only where images, FK or contact evidence justify them. Leave other channels unchanged. Check limits, velocity, acceleration and prefix agreement.
2. Compare full executed motion with measurements and compare the new run with its parent. Use TCP Euclidean distance, shortest relative rotation angle and actual finger spacing. Report peaks per arm, frame numbers, duration, changes in contact order and supporting evidence. `compare_runs.py --edit` checks edit location only. Test magnitude separately.
3. Recheck timing, calibration, geometry and contacts when edits exceed the evidence. Preserve failures. Label extensive corrections or replans explicitly. Freeze assets for action comparisons and test import repairs or unknown properties in separate trials.

## 4. Repeat for every stage

| Step | Action | Evidence to proceed |
|---|---|---|
| Freeze the starting conditions | Fix baseline, initial state, earlier actions, protected parts and criteria. | Declare permitted changes. |
| Replay and observe | Rerun the prefix through withdrawal and the next approach. Solve before rendering candidate clips. | Synchronized real images, fixed details, wrist views and contact logs |
| Locate the fault | Find the last matching frame and first deviation. Follow both sides of contact and adjacent substeps. | Identify the first affected pair and event. |
| Test a hypothesis | Predict a measurable outcome. Change one variable or one physically linked set. | Support or refute the explanation. If ambiguous, design a discriminating intervention. |
| Accept or revert | Compare baseline, prior run and candidate across local events, dynamics, protected items and later stages. | Save the new baseline only after acceptance. Revert or report tradeoffs. |
| Continue | Feed the actual solved end state into the next operation. Check handoff, support and collision. | If the next stage starts wrong, go back to the earliest divergence. |

Stages help diagnose errors. Final replay must run continuously from reset. Restoring only positions and orientations loses velocities, joints, contact caches and deformation. Rerun the prefix if a complete snapshot is unavailable. Never rearrange props at a stage boundary.

### Object audit

Use an outer loop over event windows and an inner loop over all persistent object IDs. Stages may overlap. Track containers, untouched neighbors, transferred objects and packed objects until the end. After changing a factor, update the affected contacts and every downstream stage.

1. **Define visible features.** For a bear, use feet to head as up and eyes and nose to define the face. For a pepper, use the body base to stem axis. Check local axis signs against frame zero. Respect symmetries and unobservable yaw. Measure tilt by `acos(clip(n·R·axis, -1, 1))` using the normal of the actual support, including slopes and containers. For a flexible watch, also track both ends, attachment bends and fold direction.
2. **Record real evidence.** Use overhead and wrist images, depth and joint FK. Log visible frames, pixels or local coordinates, sources and confidence intervals. For occlusions, retain observations on both sides and an interval for possible changes. Never fill real gaps from simulation. Use continuous tracks where available and sparse observations elsewhere.
3. **Record simulation.** At each frame store world and container-relative pose, linear and angular velocities, grasp, support, contact partners, state and visibility. Inspect substeps for impact, rebound, temporary tipping and secondary contact. A sleeping body can receive no new reported impulses while supported.
4. **Close each cell.** Keep entry, transitions, exit, first deviation and evidence. Compare the previous version and the new run separately. Fix the earliest discrepancy and recheck other cells. Report posture errors even if landing positions match. If a later action knocks over a placed object, revisit that collision.
5. **Separate anchors and guards.** Evaluate observed anchors only when visible. Continuous protections inferred from endpoints are hypotheses. Count unobserved cells, checked cells and mismatches separately. List residual failures and their costs.

#### Run a cell-by-cell audit

Prepare a per-frame CSV with `frame,object` and numerical metric columns. Save a JSON file defining evidence windows. The following schema is illustrative. Set thresholds from resting poses, marker uncertainty and task objectives.

```json
{"objects":["toy","bin"],"stages":[{"id":"drop","begin":0,"end":30,"roles":{"toy":"target","bin":"support"}}],
"summarize":["tilt_deg"],
"checks":[{"object":"toy","metric":"tilt_deg","begin":29,"end":29,"lower":65,"upper":115,"scope":"anchor","source":"wrist frame 29"},
{"object":"bin","metric":"tilt_deg","begin":0,"end":30,"lower":0,"upper":5,"scope":"invariant","source":"assumed stable, top view before and after"}]}
```

```bash
python scripts/audit_objects.py states.csv evidence.json audit.csv --fail-on-mismatch
```

An `anchor` applies only to stages containing the entire observation. An `invariant` is evaluated over the intersection with each stage. Both endpoints are included. Missing states and requested measurements raise errors. A `checked` cell meets the specified tests. An `unknown` cell had no applicable test. Preserve missing evidence for individual metrics even in a checked cell.

### Relative motion of mating parts

Separate object placements can look correct while an interface slides or twists. Define support A, inserted body B, insertion axis, asymmetric markers and allowed degrees of freedom. Compute `T_AB(t) = inverse(T_WA(t)) · T_WB(t)` to remove support motion. Distinguish camera motion from rotation of A.

- Keep continuous substeps from first entry through release, withdrawal and settling. For multiple prongs record first and complete entry, exit and re-entry. Check section clearance against walls and chamfers. Report rigid penetration separately from material compression.
- Measure relative twist with an in-plane orientation feature. Handle angle wrapping and symmetry. Also measure axis tilt, per-prong depth, seat gap, lateral slip and load. Record extrema, largest frame-to-frame change, drift after seating and first violation. Inspect the entire interval.
- Derive allowed motion from the task. For threaded connections verify the relationship between turn and feed. Rigid walls alone do not establish zero clearance or locking. Branch from the real prefix to test small twists, pulls and withdrawal. Inspect support motion, spring contact compression, sliding and separation. Never add a fixed joint on the entry frame.
- Run new criteria against a known failure. Label hidden interior quantities as simulated. Report object checks, mating checks and any official score separately. See the [power strip case](task20.md).

### Dynamic response

Follow each load path from before contact through withdrawal. Evaluate the object and its support separately. Check hammer rebound, unintended stand translation during rotation, premature settling of the white mug and persistent oscillation of the pink mug. Compare synchronized real, prior and candidate curves. At the first divergence inspect substeps, withdrawal, sleep and evidence for missing properties. See [dynamic checks and counterexamples](dynamics.md).

### Diagnostic order

| Symptom | First inspection | Next control |
|---|---|---|
| All grasps early or shifted the same way | Timestamps, lag, base, TCP and units | Reproject multiple unloaded poses. |
| Visible gap during grasp or apparent penetration | Cooked surfaces, filtering, margins and rendering time | Hold and pass slowly through the same pose. Check contact pairs and closest distance. |
| Motion before apparent contact | Indirect transfer through a lace, palm, camera or neighbor | Move only the suspected part clear. |
| Regular transport jitter | Hammer head relative to wrist, contact switches, preload and time step | Change solver precision with fixed action, then action with fixed precision. |
| Flip at touchdown | Twist before release, endpoint height difference and impact order | Slow a fixed view and check for fingers pressing neighboring objects before changing restitution. |
| Correct landing, incorrect collision order | First normal, relative velocity, contact point and grasp offset | Vary approach angle or path alone. Recheck the car, box and tools. |

## 5. Acceptance and handoff

Define each metric and its tolerance in advance from the task, occlusion, pixel scale, timing and run variation. Separate failed constraints from insufficient evidence. Compare scaled residuals in critical windows and report worst cases. Forbidden contact or unauthorized control changes cannot be averaged away.

| Area | Record |
|---|---|
| Robot | Time-aligned TCP position and orientation, closure and release heights, measured and executed gap, correction cost |
| Objects | Grasp point, lowest point, slip, support, rebound, time to settle, final contour and orientation |
| Contacts | First and last contact, breaks and reconnections, parts, local points, impulse, overlaps and expected stationary bodies |
| Dynamics | Rotation and slide, period and decay by cycle, rebound height, settling, renewed motion, failed and unobservable events |
| Task | Individual success criteria, event order, failures, downstream feasibility and stability after withdrawal |
| Evidence | Direct measurements, image estimates, fitting data, independent validation and use of the official scorer |

For impulses record the integration window, whether magnitudes were summed per point and the units. Sleep may suppress reports. Inspect mesh intersection, contact reports and motion separately. Zero distance alone cannot determine penetration depth.

**Run two complete validations.** Repeat from reset with fixed configuration and compare online with batch results. Then change one action after the same prefix, such as stopping, moving a grasp point or raising the hand on exit. Verify identical prefixes, changed contact and a causal explanation for downstream motion. If nothing changes, confirm the intervention altered executed motion and contact. Use predeclared physical tolerances across hardware.

**Leave a reproducible handoff.** Save data revision and permissions, asset inventory, calibration, initial conditions, world configuration, raw and corrected commands, code, dependencies, events, trials and commands. Provide synchronized wide, wrist and fixed detail views with arms, source frame numbers, seconds and normal playback speed. Add optional arm-hidden views for occlusions. SSH users can download MP4 or offline HTML. Identify which files show a solved timeline and which entry points recompute from reset with replacement actions.

Close with the evidence behind the change, the prediction tested and the behaviors still unsupported by independent evidence.
