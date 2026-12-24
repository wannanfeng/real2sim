# Real2Sim experiment record

Copy this template per experiment. Duplicate section 3 for each stage and add a row for each trial. Record unavailable evidence as unknown and explain the effect on the conclusion.

## 1. Goal and inputs

| Item | Record |
|---|---|
| Task, instruction variant, episode ID and basis for success | |
| Claim under test and exclusions | |
| Revision, scripts, dependencies, device, random seed and output path | |
| Frozen baseline, permitted parts and windows, protected outcomes | |
| Channel semantics, clock offset, dropped frames, rates, units and coordinates | |
| Views, calibration evidence, scale and occlusion intervals | |
| Fitting evidence, independent checks and any held-out sample | |
| Budget, stopping criteria and fallback version | |

## 2. Assets and physics

### Official asset inventory

Use a row per component and layer. Separate visuals, collisions, joints and physical properties. An object may use both an official mesh and a derived collider. Mark each item as directly reused, equivalently converted, derived from official geometry, estimated or unknown. Include the loaded path, source checksum and measured effective dimensions.

| Object / part / layer | Official revision, file and checksum | Loaded item and classification | Reason for conversion | Source, imported and effective values with error | Control result |
|---|---|---|---|---|---|
| | | | | | |

- [ ] Compare holes, slots, thin walls and contact surfaces. Record omissions, double scaling, added geometry, material overrides and joint changes.
- [ ] Preserve official definitions. Keep derived assets separate and additional mechanisms removable or reproducible independently.

### Parameters and initial state

Use one row per significant parameter. Identify official, measured, image-estimated, fitted, assumed, default and unknown values. Distinguish layout, visible geometry and solver values. Track shared physics, episode-specific initialization, numerical settings and control edits separately.

| Part, parameter and layer | Value, units and interval | Source, path and uncertainty | Downstream dependencies | Independent check and result |
|---|---|---|---|---|
| | | | | |

- [ ] Compare frame zero before and after gravity settling.
- [ ] Verify colliders, joint freedoms, self-collision filtering and reaction to deformation.
- [ ] Archive raw and measured baselines, including failure cases.

### Action edit budget

Record calibration and measurement uncertainty before fitting. Allow local edits only in supported windows. Compare both arms separately and distinguish commands from execution.

| Baseline and arm | Allowed time, rows, columns, bounds and rationale | Actual edits | Peak TCP shift, rotation and gap change with frame IDs | Duration over limit and first contact change | Classification and decision |
|---|---|---|---|---|---|
| Current vs measured | | | | | |
| Current vs parent | | | | | |

## 3. Stage record

Stage and source frames ______   Active arm and contact part ______   Upstream dependency ______   Required handoff state ______

| Event or constraint | Real frames and source | Observable, frame and unit | Target or range | Limit and evidence | Baseline | Candidate | Verdict |
|---|---|---|---|---|---|---|---|
| First contact or grasp | | | | | | | |
| Transport or load | | | | | | | |
| Release, touchdown and withdrawal | | | | | | | |
| Protected or forbidden contact | | | | | | | |
| Final state and handoff | | | | | | | |

### Object record

List every persistent ID, including untouched and packed objects. Split important objects across rows if needed. Save frame states and substep contacts separately. Identify real anchors, assumed invariants and unsupported metrics.

| ID and role | Orientation axis and frame | Entry | Events and extrema | Exit and later protection | Source frames, view and occlusion | Baseline to candidate | First divergence, action and retest |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

Unobserved intervals and metrics ______   Objects affected later ______   Stages still to retest ______

### Mating parts, where applicable

| Support, inserted part and axis | First entry, seating, release and withdrawal | Twist peak, range, per-frame change and final value | Tilt, depths, gap and slip | Rigid overrun or compression | First anomalous substep, visibility and controls |
|---|---|---|---|---|---|
| | | | | | |

### Dynamic response after contact

Separate each loaded object, support and stationary neighbor by event. Record whether criteria were preregistered or added later and whether each is required or diagnostic. Explain missing evidence and physically inapplicable checks.

| Event and frames | Body, support and reference frame | Signal, source, unit, rate and visibility | Metric, tolerance basis and registration time | Real | Baseline to candidate | Verdict, first issue and later retest |
|---|---|---|---|---|---|---|
| Before contact, load and return | | | Onset, angle, recovery, displacement vector and peak excursion | | | |
| Release, withdrawal and return to support | | | Count, period, amplitudes, decay or rebound | | | |
| After withdrawal until next disturbance | | | Rest band, dwell, last exit and residual motion | | | |

Common clock and error ______   Plan and signals ______   Negative controls and strict result ______   Missing windows or metrics ______

### Stage iterations

Last consistent time ______   First divergence ______   Suspected load path ______   Additional views or substeps needed ______

| Trial and parent | Hypothesis and falsifiable prediction | Single change, old and new values | Fixed items | Outcome and evidence | Regressions and downstream effects | Accept, revert or unresolved |
|---|---|---|---|---|---|---|
| | | | | | | |

Conclusion ______   Unresolved errors and costs ______   Next discriminating test ______

## 4. End-to-end acceptance

| Check | Result, evidence and limitations |
|---|---|
| Same world and initial state, continuous solve, no intermediate reset, placement or attachment | |
| Official coverage, missing components, derivations and retained baselines | |
| Separate raw, measured and corrected commands, cost and prefix agreement | |
| Edits outside justified limits, including larger corrections and replans | |
| Full mating interval, allowed freedoms, load controls and known failures | |
| Contact partners, order, complete final state and stability after withdrawal | |
| Dynamic failures, unknowns, late regressions and separate post-hoc results | |
| Other regressions or original criteria still unmet | |
| Single action change after common prefix, prediction, execution and response | |
| Independent rerun, held-out assessment and official score, noting omissions | |
| Entry points and outputs for construction, solving, viewing, control changes and verification | |

Conclude with what the experiment established, which parameters were fitted and what claims remain unsupported.
