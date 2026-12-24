# Strict replay · Verification results

The motion lock passed on all 13 fixed-world recordings. No recording passed the full physical task checks. The same 13 traces were scored with CRF-v2 and CRF-v3. The historical v9 trajectories are excluded from this comparison because they used other control mappings or finger dynamics.

| Task | Episodes | Motion verified | Task accepted | Mean v2 | Mean v3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [17 · Press](examples/v10/task17/report/index.html) | 10 | 10 | 0 | 38.91 | 1.20 |
| [39 · Watch bands](examples/v10/task39/report/index.html) | 2 | 2 | 0 | 28.05 | 8.28 |
| [05 · Mug tree](examples/v10/task5/report/index.html) | 1 | 1 | 0 | 34.62 | 10.89 |

This fixed panel uses each task's registered nominal parameters. It measures the consequences of the new motion policy before further fitting. It is a repeated development benchmark. The new scores are lower on these failed trials. They do not prove stronger discrimination between near-perfect environments.

## Motion verification

- All 10,091 frames had exact agreement on all 14 channels. Every one of the 88,488 physics transitions was checked. The maximum position difference between the prescribed and returned finger collision bodies was 0.000129 mm or less. Maximum rotation error was below 0.000021°. These figures measure numerical tracking of the prescribed FK, not absolute real-world accuracy.
- The independent audit read the original state arrays and construction layers, repeated FK, checked object mobility, replayed the measurement code on solver traces and recomputed the scores. The source audit decoded 1,232 evidence cells over 154 windows again. The checks do not imply that every object was visible.
- A separate command-line launch for episode 164 reproduced the same visual USD file hash as the fixed panel. The exported timelines are for viewing. The dynamic simulation is driven by the source project.

## Physical failures

- **Press.** Of 124 registered attempt windows, only five had an impulse over the declared threshold between the intended cap and the correct finger pair. One contained the intended simulated trigger. In 98 windows, the lowest point of both finger hulls remained more than 1 mm above the highest point of the target cap over the entire window. This is a sufficient test of vertical separation. Overlapping vertical intervals alone do not demonstrate contact. For episode 161 the first attempt retained a 7.58 mm gap. The registered switch threshold is 2.7 mm. The original hardware switch state is unobserved. [Per-window geometry](examples/v10/press-clearance.csv)
- **Watches.** The black watch had bilateral support and stayed in the target bin in episode 487. The red and yellow carries had no bilateral support. Episode 486 also failed. Both recordings now use the same measured-state replay policy. Inspect the initial pose readbacks and finger-to-object registration before inferring strap coefficients.
- **Mugs.** The rack failed the first grasp and never reached the hanging location. The white cup was lifted. Neither cup was supported by a peg at the end. The recording ends without an extra hold.
- **Physical validation.** All tunable fields were read back from the constructed USD. No independent measurements establish the actual friction, mass or compliance values. The physical validation dimension is unknown.

## Agent integration

A separate [one-shot study](examples/v10/agent17/report/index.html) used one new Codex expert on episode 161 for two turns. Four calibration trials included the nominal world. The selected candidate decreased spring stiffness from 1,050 to 550 N/m. It did not pass calibration and passed 0/9 other recordings after freezing. This result cannot identify a true spring constant. The observation gap precedes most contact events, so friction and spring changes have little leverage. The 13 agent-study runs are separate from the 13 fixed trials above.

## Audit notes

An early set of warm Kit processes could not import the newly added USD coefficient reader. Those job errors remain in the original development logs and are excluded. The successful cold-start rerun kept the same registration and freeze hashes, physical parameters, trajectories and score rules. The host passed 91 tests. Four source-dependent tests are skipped outside the full workspace.

[Protocol, commands and limitations](V10.md)
