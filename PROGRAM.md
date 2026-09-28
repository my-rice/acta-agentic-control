# Program — preference calibration experiments

The ASIA counterpart of `PROGRAM.md`. It is written for whoever runs the
experiment loop: you at the terminal, or an AI coding agent (Claude Code,
Codex) that you ask to run a scripted persona. The LLM that actually proposes
parameters is a separate API call inside `train.py`; its instructions are
`agent_prompt.md`, not this file.

## What is being calibrated

A fixed path planner + MPC stack (`stack/`) drives the ego car in CARLA
(Town01, spawn 20 → 100, two slower cars, seed 0). After each episode a human
says in plain language how the driving should change; the LLM turns that into
bounded changes of the 21 numbers in `params/`. A candidate is **kept** when
the car reaches the finish with no collision and no footprint overlap;
otherwise the parameters are **reverted**. Pace, comfort and solver
feasibility are measured, not gated — the human judges the preference.

## Files and who may change them

| file | role | may change during an experiment? |
|---|---|---|
| `prepare.py` | scenario, validation scenarios, retention gate, table layout | **no** |
| `stack/*.py` | planner, MPC, CARLA interface, simulator | **no** |
| `model.py` | parameter surface: bounds, validation, rollback | **no** |
| `train.py` | one calibration step per call | **no** |
| `test.py` | held-out validation | **no** |
| `agent.py`, `agent_prompt.md` | the LLM calibrator and its system prompt | **no** |
| `params/*.json` | the calibrated parameters | only via `train.py` |
| `results.tsv`, `journal.md`, `memory.md`, `records/`, `retained.json`, `validation.tsv` | experiment record | only via `train.py` / `test.py` |

`manifest.json` stores a hash of every fixed file. `train.py` warns when the
fixed code no longer matches it. Only branches with identical fixed code can be
compared.

## Branches

- `main` — frozen baseline parameters **and** the recorded baseline run
  (iteration 0). Never calibrate on `main`; `train.py` refuses to.
- `pref/<persona>-<tag>` — one preference loop, created from `main`, e.g.
  `pref/fast-gen01`, `pref/cautious-gen01`, `pref/ablation-sonnet5-fast`.
  One commit per calibration step (kept **or** reverted) and one per
  validation batch. The branch must not exist yet when a loop starts.
- Tags (optional) — `git tag fast-final pref/fast-gen01` once a loop is done.

## Setting up a new loop

1. Agree on a persona and a tag with the user, e.g. `fast` + `gen01`.
2. `git switch main` and check that `results.tsv` has the `baseline` row.
   If it does not, run `uv run train.py --baseline` on `main` first.
3. `git switch -c pref/fast-gen01 main`.
4. Read `agent_prompt.md`, `prepare.py` and `feedback_scripts.json` (read-only).
5. Confirm: branch created, baseline row inherited, `params/` clean
   (`git status`).

## The loop

One call = one step:

```bash
uv run train.py --feedback "I want to drive faster and get past these cars sooner."
```

or, for the fixed persona scripts (reproducible input):

```bash
uv run train.py --script fast            # gives the next line
uv run train.py --script fast --all      # gives all remaining lines
```

Rules:

- Give exactly one feedback sentence per step. Name no parameters; say what a
  driver would say.
- Accept whatever the agent proposes; the retention gate decides. Use
  `--review` only if the protocol of that loop says a human may decline.
- If a step is reverted, give the **same** sentence again (the memory table now
  tells the agent why it was reverted). `--script` does this automatically:
  it only moves to the next line after a `keep` (or a `no_change`).
- The last line of each script is a satisfaction statement. A `no_change` there
  is a valid and interesting result — record it, do not force a change.
- Never hand-edit `params/` on a preference branch. If you must, commit it on
  its own (`manual: ...`) and say so in the branch name.
- Do not change the scenario between personas; `prepare.py` is read-only.
- Do not run `test.py` in the middle of a loop to choose what to do next.
- Budget: 5 feedback lines per persona (the scripts); stop there.

After each step, read the newest entry of `journal.md` (feedback, reasoning,
hypothesis, changes, measured outcome, preference check). Plots and traces are
in `runs/<branch>/plots/`; the raw prompt and response in
`runs/<branch>/agent_logs/`.

## Validation (after the loop)

```bash
uv run test.py                     # V1..V4 (those defined in prepare.py), 3 runs each
uv run test.py --scenario V2 -n 3
```

On `main`, `uv run test.py --scenario tuning -n 3` gives the baseline
variance (error bars): a persona effect smaller than one standard deviation of
it is not a result.

Claims to support: every persona keeps its ordering on held-out scenarios
(fast stays fastest, cautious keeps the largest margins) and the pass rate
stays at baseline level.

## Persona metrics

| persona | should move | must not degrade |
|---|---|---|
| fast | `race_time_s` ↓, `mean_v` ↑, `gate_blocked` ↓ | no contact, `min_clear_m` |
| comfort | `rms_jerk` ↓, `rms_steer_rate` ↓, `rms_speed_err` ↓ | 2/2 overtakes |
| cautious | `min_ttc_s` ↑, `min_clear_m` ↑, `gate_blocked` ↑ | finish reached |

## Ablations (each its own branch from `main`)

- Model: `uv run train.py --script fast --all --model claude-sonnet-5` on
  `pref/ablation-sonnet5-fast`.
- No memory: before each step, delete the data rows of the `## Iteration Log`
  table in `memory.md` (they are committed with the step, so the ablation is
  visible in the history).
- No human: `uv run train.py --auto` (metric-derived feedback).
- Sparse changes: `CAROVERTAKE_MAX_CHANGES=3 uv run train.py ...`.

## Reporting

```bash
uv run summarize.py --out runs/summary.md
git diff main pref/fast-gen01 -- params/
git log --oneline main..pref/fast-gen01
```

## Rules for an AI coding agent running the loop

- Read this file, then set up as above; ask the user for the persona and tag.
- Modify **no** files by hand. Only `uv run train.py ...` and
  `uv run test.py ...` write, and they commit their own outputs.
- Run one step at a time and wait for it to finish (a CARLA episode takes a
  few minutes). Keep commentary to one line per step: iteration, status,
  changes.
- Stop at the end of the script, on a non-operational baseline, or when a
  step fails twice with `agent_failed` / `episode_failed`, and report.
