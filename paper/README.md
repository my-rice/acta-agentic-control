# Reproducing the paper's figures and tables

Scripts and pointers for every figure and table in *Agentic Controller Design from
Quantitative and Natural-Language Feedback* (ACTA).

The experiment branches are the audit trail of each tuning campaign: every candidate
is one commit, and they are not edited after the campaign. The scripts in this folder
live on `master` and read the campaigns' records directly from those branches with
`git show`, so you do not need to check anything out. Run `git fetch` once so the
branches are available locally as `origin/<branch>`.

## Where each result comes from

| Paper | Source branch | How to reproduce |
|---|---|---|
| Fig. 4, Fig. 5 (`orca_inhand` search traces) | `orca_inhand_auto/exp01` (autonomous), `orca_inhand_tuning/exp04` (human-in-the-loop), random/TPE sweeps in `baselines/results/orca_inhand/` | `python paper/orca_inhand_figures.py OUT_DIR` |
| Table 3, validation rows | as above | `results.tsv` of each branch; `baselines/results/orca_inhand/baseline_results.tsv` |
| Table 3, held-out row | `orca_inhand_auto/exp01` | `orca_inhand/test_best.log` and `orca_inhand/best_model/MODEL_CARD.md` on that branch; random/TPE in `baselines/results/orca_inhand/champion.log` |
| §5.1.2 human-in-the-loop held-out (0.182 / 0.190) | `orca_inhand_tuning/exp04` | `orca_inhand/best_model/MODEL_CARD.md` on that branch |
| Fig. 6, Tables 4–6 (`carla_overtake`) | _to be added_ | _to be added_ |
| Fig. 7–10, Tables 7 and 9 (`nanodrone`) | `nanodrone_tuning/exp01` | `nanodrone/scripts/reproduce_paper.py` on that branch; outputs in `nanodrone/artifacts/working/paper_figures/` and `paper_videos/` |

The scripts need only `matplotlib`; `orca_inhand_figures.py` reuses the loaders in
`baselines/report.py`.
