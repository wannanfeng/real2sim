# Verification and physics priors in Auto Real2Sim v6 RC2

The Codex Harness still authors experiments. Python runs the verifier. The CRF scoring function uses only the standard library. Reading live simulation evidence additionally requires NumPy, SciPy, OpenUSD Python bindings and the correct task assets. Isaac Sim produces dynamics and cooked shape records. No model or API call is used for scoring.

## Fast review

From the project root, choose a new output path.

    python pipeline.py regression --out outputs/contact-review
    python pipeline.py priors pad_pair_static_mu --current 1.32

Open outputs/contact-review/report/index.html locally. It includes 22 frozen observations covering seven episodes. The summary counts failed controls. An exit code of zero for regression means the recorded numerical results and decisions were reproduced, including failures. The older experiment demo has its own ten observations. Do not combine them as independent samples.

## Fresh runs

1. Prepare the software described in README.md. Use a controller Python environment with the requirements installed. Run Isaac with its bundled USD rather than adding a separate copy of usd-core to Kit. Set ISAAC_PYTHON to the Isaac interpreter. The configured full workspace can use the existing sibling RoboLab environment. No SDK wheel or robot geometry is bundled.

       python tools/prepare17.py --i2rt /path/to/i2rt --sdk-wheel /path/to/se3labs-0.0.4-py3-none-any.whl --with-cover --with-wire

2. Run a simulation. The postflight automatically reads the run it just created.

       python pipeline.py --task 17 --episode 170 --mode physics --gpu 0
       python pipeline.py --task 17 --episode 197 --mode physics --gpu 0
       python pipeline.py --task 39 --episode 487 --mode physics --watch-geometry housing-4 --gpu 0
       python pipeline.py --task 39 --episode 486 --mode direct --gpu 0

   The ordinary CLI supports cover 13/130, press 17/170, 17/180, 17/197, wire 20/238 stable, and watch 39/486 and 39/487. Existing full project adapters for 13 and 20 can require local video, anchors and historical traces. For portable wire simulation use the paired worker in EXPERIMENTS.md. The transfer trials expose direct and measured streams. The physics mode uses the fixed height adapter on the two new press recordings and unmodified follower targets on 39/486. Replay also exports the visual scene. For other modes use --help. The Task 05 example remains an offline dynamics audit.

3. Inspect RUN/crf/score.json and RUN/crf/report/index.html. For watch trials, inspect grasps.json, pad_points.csv and cooked.json. Inputs and code hashes are in provenance.json. Use --strict for a nonzero exit on an unmet requirement. Solver or verifier errors retain their logs. A high score alone cannot authorize acceptance. Construction without motion writes a structural audit and a pending score. Custom actions, the old wire version, console, home, standalone checks and interactive probes have no automatic demonstration score. Register an appropriate reference first.

4. Recheck a saved trial without launching Isaac. The CLI uses a new folder if the default report already exists. For an alternate real recording, supply --reference and --obs together. The workspace controls both inputs. The candidate cannot supply its own verdict.

       python pipeline.py verify-run --task 39 --episode 487 --run outputs/flex39c/final --out outputs/legacy-audit
       python pipeline.py verify-run --task 39 --episode 487 --run RUN --out outputs/strict-check --strict

## What the verifier checks

The formula in EXPERIMENTS.md is unchanged. Each case has its own evidence profile. Compare conditions only under the same profile, observation source, initial layout and robot commands. The Task 39 profile is 39-grasp-v2. These are engineering gates on development recordings.

- **Physical model.** Read the USD dynamic flags, actual collision bindings, joint graph, passive strap axes, limits, table and pin geometry. For each watch case, compare its authored hull union with the SDK rest triangles on both sides. The fixed XZ patch spans −14 to 14 mm and −2.5 to 4.5 mm at 0.25 mm spacing. Require at least 95 percent coverage, no phantom rays and at most 1 mm P95 excess and deficit. Check outer bounds separately. These patches do not cover every surface.
- **Contact.** Reconcile point logs with per-shape impulses and frame sums. Use 240 Hz substeps with impulse magnitude over 1e-6 N s. A successful case pinch requires both pads on the same case. A folded strap can touch different links. Count continuous loss of dual support, incorrect target pinches and false lifts on failed attempts. The current carry rules require at least 85 percent simultaneous expected-part contact, at least 80 percent opposed contact and no dropout or wrong pinch longer than 50 ms. Opposed case contacts bracket the body origin on the pad axis. When point normals exist their dot product must be below −0.5. The target rise floor is 25 mm. The failed-attempt ceiling is 20 mm. Additional probes check measured opening, FK rise, release and containment. These thresholds are versioned engineering choices, not universal constants.
- **Surface consistency.** Transform each positive-impulse witness into pre-step local coordinates. Compute its closest distance to official triangles including face interiors, edges and vertices. The case and finger P95 limit is 1 mm. Old logs use a shape-pair impulse centroid. New full watch replays record contact points, normals, impulse vectors and separations. A witness far from a surface flags a contact-model discrepancy. It does not measure the physical air gap. Individual band-link witnesses still lack a full deforming-surface audit.
- **Independent separation.** Read the physical convex representations of the case and distal finger from the live PhysX cooking interface. Check each sampled contacting pair with separating axes from face normals and crossed edge directions. The largest signed projection is a separation bound. Sampling uses the first occurrence of each pair and one substep per video frame. This diagnostic is separate from the 240 Hz contact and grasp decisions. Unavailable cooked data remain marked unavailable.
- **Outcomes.** Test the entire recorded sequence, including rejected failed grasps, the final pose of bears and peppers, span between strap endpoints, which items and strap centers enter the intended bins, bystander falls and quiet endpoints. Bin tests use centers and the wall taper. They cannot certify all triangle intersections. Aperture and lift from real FK are proxies. The two 487 pepper release windows are engineering checks with uncertain timing. Follower opening starts near frames 728 and 918, so the reported late contact deserves manual review. Original failures have been retained.

## Reproducing the watch controls

Use 39/487 with --mode physics. The original single-hull scene remains the compatibility default. The official release in this workspace provides rest meshes, not a complete validated PhysX model. All collision variants use SDK vertices or intersections of their edges. They do not scale objects, change grasp timing or prescribe an object motion. Alternative geometries retain the original solver's mass, center of mass and principal inertia. These are simulated, not measured inertias.

| CLI option | Change |
|---|---|
| --watch-geometry legacy | Original one-hull case |
| --watch-geometry cases | Separate housing, lugs, pins, crown, pushers and other case components |
| --watch-geometry cases-and-tips | Also reduce distal YAM input vertices to investigate cooking |
| --watch-geometry housing-4 | Split each half of the black housing into four X slabs, preserving pre-cook volume |
| --watch-geometry housing-8 | Eight slabs per half as a sensitivity control |
| --pad-probe | Change only the four pad materials to 0.70 static and 0.581 dynamic with the max rule retained |

The component experiment shows why a box extent test is insufficient. On the yellow failed pinch, witness error at the left pad relative to the case falls from 3.047 mm to 0.130 mm P95. With only lower friction it remains 2.988 mm. A black-case contact discrepancy appears after splitting cases. Subdivision into four slabs removes it. Eight slabs bring it back. With four slabs all tested watch case contacts pass, while red and yellow strap ends remain too far apart. Do not promote this profile to a fully validated environment.

The new 39/486 episode demonstrates another failure. In the original direct trial, both pads touch the red watch for 743 of 744 substeps while the real right hand should lift a folded yellow strap. The left pickup improves after changing geometry, but the right-hand error remains and the yellow bin falls. The two additional press recordings fail for insufficient stroke or excessive drift. These are diagnostic transfers from one station. No model-training or hardware transfer claim is made.

## Choosing physical priors

Use experiments/physics_priors.json as a small source catalogue. The calibration helper returns an ordered one-factor grid. It never writes materials or motion. An official value takes precedence, followed by an independent measured value. With no such value, an analogue only suggests a center and a deliberately broader engineering range.

    python pipeline.py priors analog_watch_total_g --current 47.27
    python pipeline.py priors pad_pair_static_mu --measured 0.81
    python pipeline.py priors stacking_cup_mass_g --current 16

For local refinement, pass --trials calibration.json. Supply three or more distinct settings with the same parameter and unit. Every record must contain split set to calibration, parameter, unit, value and a nonnegative loss. The next interval spans the neighbors of the best observation. A flat response stops refinement. Boundary optima are flagged for review. Do not pass held-out results back to this search. A reduction in search time has not been established.

- Casio publishes assembled masses for the [LRW-200H](https://www.casio.com/us/watches/casio/product.LRW-200H-1BV/), [MRW-200H](https://www.casio.com/us/watches/casio/product.MRW-200H-1BV/) and [DW-H5600](https://www.casio.com/europe/watches/gshock/product.DW-H5600-1/). Compare assembled simulated mass including strap links. Identity with the recorded watches is unknown.
- [Spiers et al., section III-A](https://www.eng.yale.edu/grablab/pubs/Spiers_RAL2018.pdf) measured a urethane finger surface on ABS and aluminum. This motivates the 0.70 pair sensitivity probe. The recorded YAM finger material is unverified. Compute the effective pair from both bound materials and their combine modes.
- [YCB object measurements](https://arxiv.org/pdf/1502.03143) supply stacking-cup masses and solid wood dimensions and masses. [Yu et al., Figure 4](https://arxiv.org/pdf/1604.04038) report dynamic friction changes during repeated planar pushing. These are different measurement contexts. Keep sliding friction, static grip friction, rolling resistance and whole-object mass separate.

## Separate render check on Task 39 episode 487

Visual export represents each case as a rigid transform. Strap vertices deform in that case frame. The exporter reconstructs all world vertices and requires less than 0.0002 mm coordinate error relative to the same solver-driven skinning. The renderer updates the camera, both arms and case transforms before image capture and gives the deforming mesh a second render update.

The 487 replay postflight runs an independent check if a raw wrist image for frame 911, per-point records and the animated USD exist. The check projects the actual USD triangles and positive-impulse witnesses into the ideal RTX wrist camera. It does not alter the CRF value. A frame-specific sentinel reports bright pixels where a projected dark watch should appear against a bright background. The sentinel is inapplicable to other scenes, backgrounds and materials without validation. It cannot measure a physical gap.

    python tools/check_watch_projection.py --run RUN --render RUN --out outputs/wrist-inspection

The controller needs Pillow for this optional check. For supplementary comparison movies in a full workspace use tools/render_watch_review.py, then tools/compose_watch_review.py with the local recording, calibration, full baseline logs and the exact paired trial. The archive excludes original wrist streams, the recorded environment's calibration folder and the full trial logs.
