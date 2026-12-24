# Automatic registration for ten press recordings

**Episodes 157 and 159 passed.** Both refined replays scored 0.900 and stayed within the 5.5 mm slider range. All ten recordings informed their own initial fits and refinements. These are development results. The trial prefix `blind-` serves only as a filename namespace.

Each episode used the unmodified `v11.fit_press.propose`, one continuous solve, `v11.fit_press.refine` on that solve and a second continuous solve. The [predeclared rule](plan.json) favors a pass, then smaller maximum excess above 5.5 mm among registered windows, then higher CRF-v3.1, then the initial fit. The comparison uses the measured positions of the arm and gripper at every recorded timestamp and joint interpolation at 240 Hz. Only the reset environment changes between the solves.

| Fit | Accepted | Exact triggers by window | Matching sequences | All resets | Above 5.5 mm | Mean CRF-v3.1 |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 1/10 | 102/124 | 2/10 | 10/10 | 9/10 | 0.361820 |
| Refined | 2/10 | 111/124 | 5/10 | 8/10 | 8/10 | 0.335765 |
| Selected | 2/10 | 102/124 | 2/10 | 10/10 | 7/10 | 0.399114 |

## Paired results

Each trial links to its full verdict. Trigger targets derive from measured effort and pad proximity. Physical switch readings are unavailable. Peak stroke and base drift are in millimetres.

| Episode | Fit | CRF-v3.1 | Triggers | Peak | Drift | Status | Selected |
|---:|---|---:|---:|---:|---:|---|---|
| 161 | [initial](../press/blind-161-i/verdict.json) | 0.119893 | 11/13 | 6.4009 | 4.938 | provisional | yes |
| 161 | [refined](../press/blind-161-r/verdict.json) | 0.014156 | 12/13 | 7.0345 | 8.666 | provisional |  |
| 159 | [initial](../press/blind-159-i/verdict.json) | 0.527054 | 10/10 | 5.9874 | 0.485 | provisional |  |
| 159 | [refined](../press/blind-159-r/verdict.json) | 0.900000 | 10/10 | 4.0753 | 0.146 | pass | yes |
| 173 | [initial](../press/blind-173-i/verdict.json) | 0.169780 | 7/12 | 5.6097 | 4.461 | provisional | yes |
| 173 | [refined](../press/blind-173-r/verdict.json) | 0.058831 | 11/12 | 6.2108 | 6.000 | provisional |  |
| 171 | [initial](../press/blind-171-i/verdict.json) | 0.399288 | 11/12 | 6.0581 | 2.356 | provisional | yes |
| 171 | [refined](../press/blind-171-r/verdict.json) | 0.214482 | 12/12 | 6.6332 | 4.150 | provisional |  |
| 196 | [initial](../press/blind-196-i/verdict.json) | 0.391055 | 6/8 | 5.9545 | 1.408 | provisional | yes |
| 196 | [refined](../press/blind-196-r/verdict.json) | 0.817356 | 8/8 | 6.4674 | 1.688 | provisional |  |
| 157 | [initial](../press/blind-157-i/verdict.json) | 0.900000 | 18/18 | 5.8515 | 1.107 | pass |  |
| 157 | [refined](../press/blind-157-r/verdict.json) | 0.900000 | 18/18 | 5.4782 | 0.402 | pass | yes |
| 192 | [initial](../press/blind-192-i/verdict.json) | 0.304349 | 7/13 | 5.7633 | 1.318 | provisional | yes |
| 192 | [refined](../press/blind-192-r/verdict.json) | 0.000769 | 8/13 | 8.9215 | 18.012 | provisional |  |
| 191 | [initial](../press/blind-191-i/verdict.json) | 0.398812 | 7/8 | 6.2726 | 0.792 | provisional | yes |
| 191 | [refined](../press/blind-191-r/verdict.json) | 0.417959 | 8/8 | 7.0578 | 3.259 | provisional |  |
| 164 | [initial](../press/blind-164-i/verdict.json) | 0.063043 | 14/18 | 5.2395 | 5.890 | provisional | yes |
| 164 | [refined](../press/blind-164-r/verdict.json) | 0.029096 | 14/18 | 6.0120 | 7.210 | provisional |  |
| 167 | [initial](../press/blind-167-i/verdict.json) | 0.344922 | 11/12 | 5.5275 | 2.594 | provisional | yes |
| 167 | [refined](../press/blind-167-r/verdict.json) | 0.005003 | 10/12 | 7.0680 | 8.870 | provisional |  |

## Interpretation

- Episode 157 passed twice. Refinement lowered the table offset from 9.50 to 9.05 mm and brought peak travel below 5.5 mm. Episode 159 initially reproduced all ten triggers but failed the separate contact checks on presses 6 and 7. Both checks passed after refinement.
- Refinement recovered full trigger sequences in episodes 171 and 191, but each base drifted more than 3 mm. Episode 192 was the largest stability failure after refinement, with 18.012 mm of drift and 8.9215 mm peak travel.
- Episode 196 has only eight attempts. The recording lacks the ninth, final confirmation after the last middle press at frame 425. Refinement matched all eight recorded attempts, yet the source discrepancy blocks acceptance. The smaller initial overtravel wins under the declared rule. Episode 196 remains in every ten-episode denominator.
- Eleven of the 30 selected cap offsets reached the 15 mm horizontal bound. The projected centers and table offsets are fit estimates. Independent measurements of the physical coefficients are unavailable, limiting CRF-v3.1 to 0.900.

## Verification and files

All 20 replays passed strict checks, with zero measured joint and gripper error. The largest pad discrepancy was 0.00008941 mm. Rechecking the saved trace hashes, source and command digests, first-solve links and verdicts produced the [paired summary](summary.json). The worker confirmed 20 completed solves before shutting down.

The host study directory contains both static candidates and fitting reports for each episode. The sibling `press/blind-<episode>-i` and `press/blind-<episode>-r` directories contain the full solves. The controller is [tools/auto11.py](../../../tools/auto11.py). On a fresh output tree, `python -m tools.auto11` expects a dedicated Task 17 worker on lane 3 and stops it when done. To verify the existing results without a worker, run this command from the project root.

```sh
PYTHONPATH=.:/usr/lib/python3/dist-packages:../robodojo-replay/.deps PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -c "from tools.auto11 import summarize; summarize()"
```
