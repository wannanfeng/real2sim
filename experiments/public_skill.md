---
name: real2sim-replay
description: "Reconstruct interactive physics simulations from robot teleoperation demonstrations. Use for Real2Sim and real-to-sim tasks involving official assets, joint logs, multiview images or depth, calibration, staged replay, contact diagnosis and regression tests. Covers Isaac Sim and PhysX grasping, sliding, deformable contacts, insertion, assembly, alternative actions and review of rotation, swing, rebound and settling."
---

# Interactive Real2Sim replay

Build a scene where robot actions produce observable physical consequences. First deliver one reproducible demonstration, then extend it within the requested scope. Report raw command replay, measured-state replay, corrected replay, response to new actions and held-out performance separately.

## Establish the scope

Identify whether the request concerns a new build, local repair, evaluation or instruction. For local changes, preserve the accepted version and record what may change and what must remain fixed. An explanation alone needs no simulation. For a reconstruction, check available assets, inputs and runtime, then produce a visible baseline early. State what can only be estimated and complete the parts supported by evidence.

## Official assets and action corrections

1. **Reuse the official release wherever possible.** Locate the matching loadable assets, reference the original files, and record paths, versions and checksums. Audit visuals, collisions, joints and physical properties independently. Never force a demo to succeed by rescaling objects, changing hole widths, thickening fingers, replacing friction values or adding hidden support. Inspect effective dimensions, contact surfaces and degrees of freedom after import, even when source files are untouched.
3. **Freeze the scene before local robot corrections.** Keep raw and measured baselines. Set the allowed arm, channels, time window and amplitude from calibration uncertainty before fitting. Never mask an error by adding wrist rotation, prescribing an object path or changing world parameters. Report total deviation from the measured motion and the increment from the prior version. Recheck calibration and contacts if the evidence cannot justify an edit. Classify larger replans separately. If the user requests raw actions, leave them unchanged.

## Establish a testable baseline

1. **Define success.** Verify a successful demonstration. Record the task, revision, episode and original time base. Split the footage into causal events, including incidental contact, stationary objects, release and withdrawal. Declare protected metrics, measurement uncertainty and failure criteria in advance. Separate recorded behavior from official scoring rules.
2. **Verify assets and station.** Inspect versions, physical mesh dimensions, resting surfaces, units, origins, handedness, joint axes, fingertips, axles and container openings. Check layout footprints, visible geometry and compiled colliders separately. Label every value as official, measured, estimated, fitted, default or unknown. Calibrate cameras, timing, bases, tools and opening before estimating each initial scene. Never tune an initial pose from the final frame.
3. **Build and test the world.** The shared environment takes initial conditions, physical parameters and current actions. Test settling, contact and near misses, grasp and release, sliding, rolling, compression and rebound as applicable. Verify collision filters and effective geometry. Leave movable objects free. Flexible and articulated components must exert reaction forces. Record the limits of each approximation.
4. **Run the direct replay.** Distinguish commands, measured joints, velocities, loads and images, including their delays. Log requested and executed motion. Keep calibration, resampling and inverse kinematics in the external adapter. Preserve unsuccessful baselines. Use separate names for corrected targets and original actions.

## Check every object in every stage



## Audit dynamic response

For every stage identify which bodies should move after contact, how they should move, when they should settle and which bodies should stay still. Register windows and tolerances by event, body and observable before testing. Follow the response beyond withdrawal and up to the next disturbance. Separate support rotation from translation. Check relative motion, oscillation period and amplitude decay, impact rebound and sustained settling where relevant. Distinguish inapplicable, occluded and missing measurements. A matching final state cannot cancel a process failure.


## Iterate within each stage

1. Start from the same initial state and include all preceding actions. Use short runs for diagnosis. Save synchronized wide, wrist and fixed detail views, executed joints, tool poses, actual gap, body states and contact substeps.
2. **Find the earliest divergence.** Work back to the last matching frame. Check inputs and clocks, calibration and initial conditions, effective collision geometry, first contact and force transmission, material properties, solver precision and finally action adaptation. Use local frames of both contacting bodies. Distinguish camera motion, rigid motion and deformation. Flag occlusion.
3. **Test one explanation.** Write a falsifiable prediction and hold unrelated variables fixed. Calculate what FK, geometry, depth and timing allow. Use bounded trials for the remaining unknowns. Track world parameters, episode layout, numerical settings and control edits separately. If several explanations fit or a parameter has no effect, record the ambiguity and change the observation or intervention.
4. **Rerun every meaningful change.** Check local events, negative controls, the preceding stage and the next handoff. Keep successes, failures and tradeoffs. Once the full sequence can run, require an uninterrupted replay from reset before accepting a candidate. Revert regressions or report them explicitly. Keep the original criteria.
5. Freeze an accepted stage before moving on. Stop the search when residuals fall below measurement precision, the budget expires or evidence cannot distinguish hypotheses. Deliver the best reproducible result and unresolved issues. If a later stage reveals an upstream error, return to the earliest affected stage and retest downstream stages.

## Final validation

- Run continuously from reset. Never write object poses or velocities mid-run, snap, teleport, freeze, reset, or hide jitter by smoothing the video. Label any auxiliary visualization separately and exclude it from interaction results.
- Fork from the same initial state and action prefix. Test an interpretable intervention such as stopping early or raising the wrist on exit. Verify that contact and response change as predicted. To test cross-demonstration performance, freeze shared parameters and evaluate unused episodes without fitting to their future outcomes.
- Report alignment, control cost, downstream effects, task outcome, interaction evidence and limitations. Distinguish execution integrity from physical acceptance. Provide commands, synchronized video with the arms visible, event close-ups and log locations. For an interactive deliverable include construction code, assets or acquisition instructions, configuration, reset and action interfaces. Identify playback-only timelines.

## Contact evidence and calibration priors

- Run the deterministic verifier after every complete replay. A reset-only scene can receive a structural audit and has no trajectory score. Use the case-specific reference, keep the entire failure ledger and distinguish numerical score from the acceptance decision.
- For parallel-jaw grasps require substep overlap on the correct body or declared subpart, opposition of both witnesses and normals when logged, sustained lift, and release. Check wrong-object pinches and dropped bystanders. A short failed attempt may be a positive real observation. Annotate it separately.
- Check actual authored and cooked shape surfaces against the official geometry. Measure local shape error as well as overall extents. Keep distances from reported impulse points to meshes separate from the physical clearance of the two bodies. Keep every control trajectory identical in geometry or friction comparisons.
- Use documented analogues only to order bounded searches for unknowns. Lock official and measured values. Distinguish complete mass from body mass, static from sliding friction and a material parameter from effective pair friction. Fit on calibration records only. Archive new demonstrations without changing thresholds after a failure.
