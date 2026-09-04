# Human-in-the-loop vs. autonomous agentic tuning — `orca_inhand`

![search trace](orca_inhand_hitl_vs_auto_search_trace.png)

**(a)** Incumbent `reorient_score` (lower is better) against iteration, one candidate each, linear. Only candidates an arm could actually adopt enter its incumbent — the rows it kept — since both protocols reset to the best kept commit after a `discard` or a `tie`. Markers are the keeps. The band is ±1 standard error of the incumbent over the three training seeds — the protocol's own decision threshold rather than a generic error bar, since a candidate is a `keep` only if it beats `mean_best − sem_best`. The dotted line is the untuned baseline both arms fork from; the two measured it at 0.311938 and 0.317347, a difference inside that same noise floor, so it is drawn once at their mean.

**(b)** The single checkpoint each campaign ships, measured twice. The open marker is its `reorient_score` on the **validation** batch the search selected on; the filled marker is the same checkpoint re-scored on the **held-out** batch (`TEST_SEED = 24601`, 2048 envs) that the selection never saw, and the line between them is the generalisation gap. Both arms ship their seed-A checkpoint, so the open marker is that checkpoint's own seed-A score rather than the 3-seed selection mean panel (a) ends on — a mean is an average over three checkpoints and cannot be re-scored as one. All four numbers are in the table below.

![held-out champion](orca_inhand_hitl_vs_auto_heldout_champion.png)

**Agentic tuning with and without a human in the loop, at equal compute.** Both arms run the same task under the same protocol for the same 21-iteration budget (63 training runs each, 3 seeds per candidate: 3742/101/202), and both fork from commit `d0362b7`, where `prepare.py`, `assets/`, `model.py`, `train.py` and `test.py` are byte-identical. `orca_inhand_auto/exp01`'s `PROGRAM.md` is a diff of `orca_inhand_tuning/exp04`'s in which the human-in-the-loop step is replaced by a written per-iteration self-report: **the removal of the human is the only manipulation**, so the metric, the seeds, the 400-iteration compute budget and the `keep`/`tie`/`discard` rule are all held fixed.

The two arms invert between the panels. On the batch they selected on the human-in-the-loop arm is 12.8% ahead (0.171839 vs 0.197138), and it gets there far earlier — most of its gain lands at iterations 7-8, where the user proposed the delta-action interface, against iteration 17 for the autonomous arm. On the held-out batch the order reverses: 0.177288 for the autonomous arm against 0.189516, a 6.5% lead. Read panel (b) before panel (a): one held-out evaluation per arm is a single measurement, so the reversal is worth reporting but not worth much weight.

**What the bands add: the final gap is not resolved at three seeds.** The two arms' closing bands overlap on [0.174785, 0.177997]. The 0.025299 difference is 1.09× the combined standard error, so a two-sample reading does not separate them; by the protocol's own one-sided rule it does, since 0.171839 < 0.174785. Both readings are reported because they disagree, and neither is a significance test. The clearer difference in panel (a) is not the endpoint but the dispersion: the human-in-the-loop arm's s.e. stays between 0.0040 and 0.0079 across its keeps, while the autonomous arm's climbs from 0.0158 to 0.0224 — its own journal records the outcome distribution turning bimodal on the noise-free-observation candidates, which three seeds cannot resolve.

### Table view — metric `reorient_score` (minimize)

| | human-in-the-loop | autonomous |
|---|---|---|
| branch | `orca_inhand_tuning/exp04` | `orca_inhand_auto/exp01` |
| iterations | 21 | 21 |
| training runs | 63 | 63 |
| baseline (iter 0, 3-seed mean) | `0.311938` | `0.317347` |
| keeps | 4 (iters 7, 8, 11, 12) | 4 (iters 2, 5, 14, 17) |
| shipped iteration | 12 (`c8477fb`) | 17 (`16edb2c`) |
| final incumbent, 3-seed mean *(panel a)* | `0.171839` | `0.197138` |
| its standard error *(panel a, band)* | `±0.006158` | `±0.022353` |
| s.e. at each keep | `0.003963`, `0.007944`, `0.004279`, `0.006158` | `0.015758`, `0.021019`, `0.021843`, `0.022353` |
| improvement on baseline | 44.9% | 37.9% |
| shipped checkpoint, validation *(panel b, open)* | `0.181815` | `0.174341` |
| shipped checkpoint, held-out *(panel b, filled)* | `0.189516` | `0.177288` |

`exp04`'s held-out composite is not in its `results.tsv` — that column was added after the campaign closed, so the branch records only the `orient_rmse` component and the composite is read from `orca_inhand/search_journal.md:1432`. `exp01` records it directly as `test_reorient_score`.
