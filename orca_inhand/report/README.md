# report/ — figures, tables & summary for orca_inhand exp01

Showcase of the 15-iteration tuning search. Everything here is **regenerated from
[`../results.tsv`](../results.tsv)** (the authoritative metric log) by a single script,
so it stays in sync if more iterations are added.

## Regenerate

From the `orca_inhand/` folder:

```bash
uv run --no-sync python report/make_report.py
# or, directly against the venv:
.venv/bin/python report/make_report.py
```

Pure `matplotlib` + `numpy` + stdlib — no extra dependencies. The seed-confirm
(variance-guard) numbers for iters 3/5/10 are transcribed from
[`../search_journal.md`](../search_journal.md) into the `SEED` table at the top of the
script (they are not columns in `results.tsv`); update them there if the confirm runs
change.

## Contents

**Start here:** [`SUMMARY.md`](SUMMARY.md) — the narrative write-up with all figures embedded.

### Figures
| File | What it shows |
|---|---|
| `fig1_score_trajectory.png` | reorient_score per iteration, running-best, baseline; the whole search on one line |
| `fig2_best_vs_baseline.png` | best model vs baseline, % improvement per metric (all improved) |
| `fig3_variance_guard.png` | why iters 5 & 10 were discarded — default seed vs confirm seed 101 |
| `fig4_accuracy_chatter_tradeoff.png` | all 16 runs by accuracy vs chatter, bubble = drop rate |
| `fig5_lever_axes_breadth.png` | the six lever axes explored, colored by axis |

### Tables
| File | What it shows |
|---|---|
| `table_all_iterations.md` | every iteration: change, all metrics, Δ vs baseline, decision |
| `table_best_vs_baseline.md` | best model vs baseline, per-metric |
| `table_lever_axes.md` | the six axes, parameters swept, verdict |

## Metric

`reorient_score = orient_rmse + drop_rate + 0.3·action_slew` (**lower is better**).
All metrics are "lower is better" except `success_rate`.
