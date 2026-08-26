# Non-agentic baselines

Random search and Bayesian optimization over a declared, pre-registered parameter
space, run through the **same** evaluation path the agent used, so the agentic
search has something to be compared against.

Read [`PREREGISTRATION.md`](./PREREGISTRATION.md) first — it fixes the spaces, the
bound rule, the budget, the selection rule and the predictions, and it was
committed before any sweep was run.

## Relationship to `PROGRAM.md`

Every task's `PROGRAM.md` says *"No loop script anywhere in the repository"* and
*"No new packages or dependencies"*. Both rules bind **the tuning agent on a tuning
branch**: they exist so `train.py` stays a single-run trainer and the agent cannot
batch-search its way to a result. This directory is not a tuning experiment — it is
the human-run scientific control that the tuning result is measured against.

Concretely:

- `baselines/` exists only on `baselines/exp01` and is **never merged into a
  `*_tuning/*` branch**. On every tuning branch both rules hold byte-for-byte.
- Nothing under `cartpole/`, `orca/` or `orca_inhand/` is created or edited by this
  code, at author time or at run time. Training artifacts go to
  `baselines/results/<task>/runs/`, never to `<task>/logs/`; the worker deliberately
  does not call `prepare.make_log_dir()` (hardcodes `<task>/logs/`) and does not call
  `train.main()` (writes `<task>/checkpoints/last_run.json`, which `test.py` and
  `record_video.py` read).
- The one real departure: **Optuna is installed into the three task venvs**, so
  `pyproject.toml` and `uv.lock` do change there. That is a deliberate, recorded
  trade for a standard citable optimizer rather than a hand-rolled one.

## Layout

```
baselines.py       SPACE per task, sampling, the driver loop, TSV writing
worker.py          ONE trial, in the task's venv, in a fresh process
report.py          import agent rows, attribution table, figures
results/<task>/
  baseline_results.tsv   one row per candidate, existing contract + method + params
  trials.jsonl           append-only, one record per training run (the source of truth)
  design.json            the random arm's pre-drawn design
  runs/<tag>/            spec.json, out.json, pruned checkpoints   (git-ignored)
  trial_logs/<tag>.log   full stdout of each trial                 (git-ignored)
  sweep.log              one heartbeat line per trial
```

## Usage

```bash
# no task imports, no GPU
python baselines.py selftest
python baselines.py space --task orca

# reproduce a task's iteration 0 through this exact path
../orca/.venv/bin/python baselines.py replay --task orca --baseline --seed 3742

# a sweep: launch once in the background, it loops internally
cd /home/davide/agentic-control-tuning/baselines
nohup ../orca/.venv/bin/python -u baselines.py drive --task orca --method random --n 60 \
  2>&1 | tee -a results/orca/sweep.log &

# progress -- poll the log, never trust a background-completion notification
tail -5 results/orca/sweep.log
```

Any of the three venvs can run the driver (they all have numpy and optuna); the
driver picks the right venv per trial itself. Use the task's own venv anyway, so a
sweep has no cross-task dependency.

## Stopping and resuming

The whole campaign is safe to kill at any moment and restart later — that is how a
multi-day sweep survives a reboot.

```bash
# STOP.  Kill the queue first or it launches the next sweep.  Note the bracket:
# a plain `pkill -f "baselines.py drive"` matches pkill's OWN argv and kills the
# calling shell before it reaches the target.
pkill -f queue_all.sh ; sleep 1
pkill -f "baselines[.]py drive" ; sleep 2
pkill -f "baselines/worker[.]py"
pgrep -af "queue_all|drive --task|worker.py" || echo "all stopped"

# RESUME  (same command as the first launch; it works out where it got to)
cd ~/agentic-control-tuning/baselines
setsid nohup ./queue_all.sh > results/queue.log 2>&1 < /dev/null &

# STATUS
grep '^\[queue\]' results/queue.log | tail -3      # which stage
tail -3 results/<task>/sweep.log                   # progress within it
```

What survives: everything already written to `trials.jsonl`. Each `drive` replays
it, skips completed `(candidate, seed)` pairs and continues, so **a kill loses at
most the one training run in flight** (≤ 9 min). The one-off steps — champion
evaluations and the orca_inhand pre-flight — are guarded on their output file, so
a restart skips them instead of redoing ~50 minutes of work.

Two caveats. The random arm's design is drawn up front from a fixed seed, so its
candidates are unchanged by a restart; **TPE's are not bit-identical**, because
replaying the history through `add_trial` restores the observations but not the
sampler's internal RNG position (PREREGISTRATION.md §11). And workers carry
`PR_SET_PDEATHSIG`, so killing the driver takes its worker with it — but check
`pgrep -f baselines/worker.py` anyway before resuming, since an orphan would race
the new run for the GPU.

## Design notes

**Subprocess per trial.** Import cost is 4.3 s, under 1% of an `orca_inhand` run.
It buys crash isolation (a CUDA OOM is not catchable in-process and would end a
25-hour sweep), no allocator fragmentation across 180 sequential runs, and no leak
of the `prepare.SEED` module global that `train.main()` permanently mutates. It also
makes every baseline run a fresh process, exactly like every agent run.

**Parameters are applied to live objects, never by editing source.** Two phases
around `build_controller()`: module-level values first (`train.config_pars`,
`model.HAND_KD`, `model.PARAMS`), then mutations on the returned controller dict
(reward weights and kernel `std`, observation noise). Every cfg object there is an
unfrozen dataclass and `build_env_cfg` assigns the same objects onto the env cfg,
with the deepcopy happening later inside `train_once`, so the mutations land. This
is the mechanism `orca_inhand/tune_smoothness.py:60` already relies on.

**Serialisation.** A single `flock` on `.sweep.lock` covers all trials machine-wide.
It has to cover cartpole too, not just the GPU tasks: cartpole's `feasible` gate is
wall-clock (`mean_plan_time_ms <= 20`) and a concurrent GPU sweep would inflate it
and silently flip the gate.

**Resume.** `trials.jsonl` is the source of truth. On restart the driver replays it,
skips completed `(trial, seed)` pairs and continues; a kill loses at most one run.
The random arm's design is drawn up front, so candidate *i* is a pure function of
`(task, seed, i)`. `baseline_results.tsv` can be rebuilt from `trials.jsonl`.

**Artifact pruning.** `agent_cfg.save_interval = 10**9` suppresses the 8 intermediate
checkpoints that `train_once` would otherwise write (`train_once` overrides
seed/num_envs/max_iterations but not `save_interval`), and the final save still
happens. Plus a post-run sweep of stale `model_*.pt` and `.onnx`. ~6 MB per run
instead of ~45 MB.
