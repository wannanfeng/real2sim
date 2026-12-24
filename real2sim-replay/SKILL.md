---
name: real2sim-replay
description: "Reconstruct interactive physics simulations from robot teleoperation demonstrations. Use for Real2Sim and real-to-sim tasks involving official assets, joint logs, multiview images or depth, calibration, staged replay, contact diagnosis and regression tests. Covers Isaac Sim and PhysX grasping, sliding, deformable contacts, insertion, assembly, alternative actions and review of rotation, swing, rebound and settling."
---

# Interactive Real2Sim replay

For registered tasks start with [the arm-first controller](references/arm-first.md). Use one modeling owner and the deterministic Python backend by default. Numerical workers execute physics and have no modeling authority. The optional panel is available on explicit request. Report the owner count, model invocations, calibration cache use, new solves, accepted studies and unresolved evidence.

Compute a robot-only FK pass before fitting movable objects. Keep every measured follower channel and timestamp. Detect the last closing stroke, velocity change, load-compatible slowdown, rotation, approach and rise. A load change is fallible timing evidence. Estimate the surface region that the two real fingertip patches can reach over the approach. Respect the SDK shapes, bounded supporting plane and independent F0 image evidence. Never change a robot sample or prescribe a prop trajectory.

Set one initial pose per physical object. A first miss, regrasp or new contact later in the recording cannot initialize a new copy. Track both arms and all movable parts. Require an actual contact witness on the intended part before claiming a grasp. For a displaced target, inspect the first earlier movement and the recent incoming impulses, including the other hand, other objects, containers and all free links. Follow strictly earlier impacts upstream and test one initial transform from reset before attributing the error to that asset. Avoid inferring a real cause from a simulated contact alone.

Keep every solver check and previous verified observation. Recompute a continuous approach, carry, placement and release under the locked trajectory. Recheck candidates independently at both registered solver rates. Block a tabletop candidate when a whole object falls below the worktop on either clock. A hanging link alone is insufficient. Preserve the pre-screen, full solver, counterfactual and rejection logs. Run the deep audit. Separate the retained scene, diagnostic videos and holdout claims. Consult [shared physical repair](references/shared-repair.md), [single-owner workflow](references/single-owner.md) and [the evaluation contract](references/object-repair.md) for the underlying checks. Extend shared operators using repeated failures across tasks. Keep task IDs, physical part bindings, annotations and goals in adapters. Never carry fitted calibration coordinates into a different episode by default.

Check for a second object that rises with the same hand during every single-target carry. Include contact on a single finger and group all child links by their physical parent. Report the first and last witness, count, offending fingers and lifted height. Reject a new unintended carry even when the intended object is held between both fingers and the final placement succeeds. Keep the contact veto distinct from the CRF score.

For ten-episode studies, follow the [nested study guide](references/study.md). A single expert owns a one-shot study. Only explicit larger-shot panel experiments use a separate master. Preserve the common test set, separate each agent request, freeze all shared models before opening primary tests, and retain source discrepancies and failed tests.

Build a scene where robot actions produce observable physical consequences. First deliver one reproducible demonstration, then extend it within the requested scope. Report raw command replay, measured-state replay, corrected replay, response to new actions and held-out performance separately.

- For a new task or walkthrough, use the [iteration guide](references/loop.md) and [experiment template](assets/experiment.md). Keep an existing project format when it captures the same evidence.
- For RoboDojo, Isaac Sim or concrete examples, read the [case studies and commands](references/robodojo.md). For insertion, assembly or unexplained rotation after seating, see the [Task 20 review](references/task20.md). Treat each example's frames, mechanisms, parameters and tolerances as local to that experiment.
- With comparable numerical logs, use [compare_runs.py](scripts/compare_runs.py) to inspect edit scope, prefix poses and downstream changes. Read `--help` first. The tool compares two logs. Model construction, calibration and task scoring require separate work.
- For controlled comparisons, use the [experiment runner guide](references/experiments.md) when the project supports it. Keep generator feedback separate from frozen evaluation.

## Establish the scope

Identify whether the request concerns a new build, local repair, evaluation or instruction. For local changes, preserve the accepted version and record what may change and what must remain fixed. An explanation alone needs no simulation. For a reconstruction, check available assets, inputs and runtime, then produce a visible baseline early. State what can only be estimated and complete the parts supported by evidence.

## Official assets and action corrections

1. **Reuse the official release wherever possible.** Locate the matching loadable assets, reference the original files, and record paths, versions and checksums. Audit visuals, collisions, joints and physical properties independently. Never force a demo to succeed by rescaling objects, changing hole widths, thickening fingers, replacing friction values or adding hidden support. Inspect effective dimensions, contact surfaces and degrees of freedom after import, even when source files are untouched.
2. **Fill only evidence-supported gaps.** Preserve physical equivalence when converting units or coordinates. If only a mesh exists, properties are missing or the engine needs conversion, keep the original and document derived models, estimates and errors following the [asset priority order](references/loop.md#asset-priority-order). Preserve official definitions. Compare additional mechanisms with and without the approximation. Clearly distinguish estimates from supplied values.
3. **Lock recorded robot motion before calibration.** Use exact measured joint and gripper samples. Keep the entire source timeline. Record interpolation and verify all collision bodies. Local motion corrections, additional closure, new waypoints and scripted trajectories are ineligible. Diagnose mismatch with independent physical evidence.

## Establish a testable baseline

1. **Define success.** Verify a successful demonstration. Record the task, revision, episode and original time base. Split the footage into causal events, including incidental contact, stationary objects, release and withdrawal. Declare protected metrics, measurement uncertainty and failure criteria in advance. Separate recorded behavior from official scoring rules.
2. **Verify assets and station.** Inspect versions, physical mesh dimensions, resting surfaces, units, origins, handedness, joint axes, fingertips, axles and container openings. Check layout footprints, visible geometry and compiled colliders separately. Label every value as official, measured, estimated, fitted, default or unknown. Calibrate cameras, timing, bases, tools and opening before estimating each initial scene. Never tune an initial pose from the final frame.
3. **Build and test the world.** The shared environment takes initial conditions, physical parameters and current actions. Test settling, contact and near misses, grasp and release, sliding, rolling, compression and rebound as applicable. Verify collision filters and effective geometry. Leave movable objects free. Flexible and articulated components must exert reaction forces. Record the limits of each approximation.
4. **Run strict measured-state replay.** Leave leader commands, velocities, loads and cameras as observations. Verify the original sample times and all joint and gripper values. Keep alternative controller studies separate and preserve unsuccessful recordings.

## Check every object in every stage

Keep persistent object IDs. In every stage inspect the target, placed and untouched objects, containers and affected neighbors. Continue tracking objects after their active stage. Save per-frame state and use physics substeps to inspect short-lived tipping, slip and impulse. Audit destination, resting orientation and later disturbance separately. Mark obscured evidence unknown. Follow the [object audit](references/loop.md#object-audit) and use [audit_objects.py](scripts/audit_objects.py) for real observations and continuous constraints.

For insertion, assembly and nesting, check [relative motion of mating parts](references/loop.md#relative-motion-of-mating-parts). Track both bodies at each substep from first entry through withdrawal. Measure twist, tilt, depth, relative slide and penetration. Verify that new checks catch known failures in older runs.

## Audit dynamic response

For every stage identify which bodies should move after contact, how they should move, when they should settle and which bodies should stay still. Register windows and tolerances by event, body and observable before testing. Follow the response beyond withdrawal and up to the next disturbance. Separate support rotation from translation. Check relative motion, oscillation period and amplitude decay, impact rebound and sustained settling where relevant. Distinguish inapplicable, occluded and missing measurements. A matching final state cannot cancel a process failure.

Follow the [dynamic response guide](references/dynamics.md) to prepare aligned signals. Compare old and candidate runs over the same windows with [audit_dynamics.py](scripts/audit_dynamics.py). Include known failures. A required mismatch or unknown prevents a full pass. Preserve original results when adding retrospective checks. Keep these signals exclusively on the evaluation side.

## Iterate within each stage

1. Start from the same initial state and include all preceding actions. Use short runs for diagnosis. Save synchronized wide, wrist and fixed detail views, executed joints, tool poses, actual gap, body states and contact substeps.
2. **Find the earliest divergence.** Work back to the last matching frame. Check inputs and clocks, calibration and initial conditions, effective collision geometry, first contact and force transmission, material properties and solver precision. Use local frames of both contacting bodies. Distinguish camera motion, rigid motion and deformation. Flag occlusion.
3. **Test one explanation.** Write a falsifiable prediction and hold unrelated variables fixed. Calculate what FK, geometry, depth and timing allow. Use bounded trials for the remaining unknowns. Track world parameters, episode layout, numerical settings and control edits separately. If several explanations fit or a parameter has no effect, record the ambiguity and change the observation or intervention.
4. **Rerun every meaningful change.** Check local events, negative controls, the preceding stage and the next handoff. Keep successes, failures and tradeoffs. Once the full sequence can run, require an uninterrupted replay from reset before accepting a candidate. Revert regressions or report them explicitly. Keep the original criteria.
5. Freeze an accepted stage before moving on. Stop the search when residuals fall below measurement precision, the budget expires or evidence cannot distinguish hypotheses. Deliver the best reproducible result and unresolved issues. If a later stage reveals an upstream error, return to the earliest affected stage and retest downstream stages.

## Final validation

- Run continuously from reset. Never write object poses or velocities mid-run, snap, teleport, freeze, reset, or hide jitter by smoothing the video. Label any auxiliary visualization separately and exclude it from interaction results.
- Fork from the same initial state and action prefix. Test an interpretable intervention such as stopping early or raising the wrist on exit. Verify that contact and response change as predicted. To test cross-demonstration performance, freeze shared parameters and evaluate unused episodes without fitting to their future outcomes.
- Report alignment, control cost, downstream effects, task outcome, interaction evidence and limitations. Distinguish execution integrity from physical acceptance. Provide commands, synchronized video with the arms visible, event close-ups and log locations. For an interactive deliverable include construction code, assets or acquisition instructions, configuration, reset and action interfaces. Identify playback-only timelines.
