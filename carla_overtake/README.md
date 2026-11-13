# AutoCalibrator — human-in-the-loop tuning of an MPC + path planner

You watch the car drive in CARLA and say how you want it to drive differently
("overtake earlier", "smoother braking", "keep a bigger gap"). An LLM turns
each sentence into bounded changes to the 21 parameters of a **fixed** path
planner + MPC. CARLA runs the new parameters. They are **kept** if the car
reaches the finish without contact; otherwise they are **reverted**
automatically. Repeat until the driving matches your preference, then
optionally do one final test run.

The project uses [ASIA](https://github.com/dariopi/ASIA)'s working style
(`uv` environment, `prepare.py` / `model.py` / `train.py` / `test.py`, one git
branch per experiment), with no cross-validation.

- `main` = the **baseline controller** (frozen parameters + one baseline run).
- `pref/<name>` = **one preference loop** (e.g. `pref/fast-gen01`), created
  from `main`. Each feedback round is one commit on it.

**New here?** [`GIT_GUIDE.md`](GIT_GUIDE.md) has the step-by-step version:
environment (no conda needed), a diagram of which script calls what, creating
the git repository and remote, the baseline run, and the per-preference branch
workflow.

**Printable user manual:** [`docs/manual/manual.pdf`](docs/manual/manual.pdf)
(LaTeX source `docs/manual/manual.tex`), covering the browser app with screenshots, the
command line, which file calls which, and what the agent can and cannot change.

You can drive the loop from the **terminal** (Part A) or from the **browser
app** (Part B). Both do exactly the same thing and write the same files and
commits. Setup (Section 1) is shared.

---

## 0. What each file does

| file | what it does | changes during tuning? |
|---|---|---|
| `prepare.py` | Setup check (packages, CARLA, parameters); defines the tuning scenario (Town01, spawn 20→30, ~352 m, 2 slow cars) and the keep/revert rule | no |
| `model.py` | Loads, saves and checks the 21 parameters in `params/` against their bounds; restores them if a candidate is rejected | no |
| `train.py` | **One feedback round** per call (or `--interactive` for many): LLM proposal → CARLA episode → keep/revert → record → git commit. `--baseline` records the untuned controller | no |
| `test.py` | **Optional**: one final run of the current parameters, no LLM | no |
| `summarize.py` | Optional: compares branches (baseline → final metrics, parameter changes) | no |
| `agent.py`, `agent_prompt.md` | The LLM calibrator and its instructions | no |
| `gui/app.py` | The browser app (Part B) | no |
| `stack/` | The controller: path planner, MPC, CARLA interface, simulator | no |
| `params/planner_params.json`, `params/mpc_params.json` | **The tuned parameters** | yes (by `train.py` / the app) |
| `results.tsv` | One row per feedback round: status + key metrics | yes |
| `journal.md` | Readable log: your feedback, the LLM's reasoning, what changed, what happened | yes |
| `memory.md` | The LLM's own table of past rounds (its memory) | yes |
| `retained.json` | Metrics of the currently kept parameters (what the LLM reasons from) | yes |
| `records/` | Full JSON of every round and test run | yes |
| `test_results.tsv` | Final test run(s) | yes |
| `runs/<branch>/` | Plots, traces and raw LLM prompts/responses (**not** in git) | yes |

---

## 1. One-time setup

**1.1 Tools.** Install git (https://git-scm.com) and uv:

```bash
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

(`pip install uv` also works.)

**1.2 Git identity.** `train.py` and the app commit for you, so git needs your
name and email (once per machine):

```bash
git config --global user.name "Your Name"
```

```bash
git config --global user.email "you@example.com"
```

**1.3 Python environment.** In this folder:

```bash
uv sync
```

This installs Python 3.10, numpy, scipy, matplotlib, rich, anthropic and
`carla==0.9.16` into `.venv/`. If it fails with *"Missing expected target
directory for Python minor version link"*, run `uv sync --python 3.10.21`
once instead.

**1.4 API key.**

```bash
setx ANTHROPIC_API_KEY "sk-ant-..."
```

Open a new terminal afterwards. With the app, you can instead paste the key
in the *Agent* card.

**1.5 Start CARLA 0.9.16** (`CarlaUE4.exe`) and check everything:

```bash
uv run prepare.py --check-carla
```

**1.6 Record the baseline, once, on `main`.** This runs the untuned
controller and makes its metrics the starting point for every preference
loop.

Terminal:

```bash
git switch main
```

```bash
uv run train.py --baseline
```

App: see B.2.

If the baseline is not operational (it stalls, collides or does not finish),
nothing is committed. Fix that before tuning.

---

## Part A — without the app (terminal)

**A.1 Start a preference loop.** Create a new branch from `main`; the name is
up to you:

```bash
git switch -c pref/fast-gen01 main
```

**A.2 Give feedback, round by round.** The interactive mode asks for a
sentence, runs the round, commits it, and asks again. Type `done` to stop.

```bash
uv run train.py --interactive
```

Or run one round per command:

```bash
uv run train.py --feedback "I want to drive faster and get past these cars sooner."
```

Each round prints the LLM's proposal, runs the CARLA episode, shows the
metrics, and says **keep** or **revert**. Useful options:

| option | effect |
|---|---|
| `--review` | show the proposal and ask **y/N** before running it (a "no" is logged as `declined`) |
| `--dry-run` | only show what the LLM would change; nothing is run or recorded |
| `--model claude-sonnet-5` | choose the LLM (default `claude-opus-5`) |
| `--headless` | no CARLA window |

**A.3 Look at the result of each round**, then decide on your next
sentence:
- the latest entry in `journal.md`;
- the plot `runs/pref_fast-gen01/plots/iteration_NNN.png`;
- `results.tsv`.

If a round was reverted, you can simply say the same thing again; the LLM
now knows (from `memory.md`) why it failed.

**A.4 Stop when you are happy.** Optionally, run one final test of the tuned
parameters:

```bash
uv run test.py
```

**A.5 See what changed:**

```bash
git log --oneline main..pref/fast-gen01
```

```bash
git diff main pref/fast-gen01 -- params/
```

To tune for another preference, go back to A.1 with a new branch name, e.g.
`git switch -c pref/cautious-gen01 main`.

---

## Part B — with the app (browser)

The app runs the same loop in a web page, with live plots of the track,
speed, steering, acceleration and MPC solve time. Every button calls the same
code as Part A, so the records and commits are identical.

**B.1 Start the app** (CARLA running, in this folder):

```bash
uv run gui/app.py
```

A browser opens at http://127.0.0.1:8000. To use another port, set
`CAROVERTAKE_GUI_PORT=8077` first.

**B.2 Baseline (once, on `main`).** The *Experiment branch* card shows the
active branch. On `main` with no baseline yet, press **Run baseline**. The
run is recorded and committed on `main`.

**B.3 Start a preference loop.** In the *Experiment branch* card, type a name
such as `fast-gen01` and press **Switch / create**. The app runs
`git switch -c pref/fast-gen01 main`. Picking an existing branch from the
drop-down switches back to it.

**B.4 The loop:**
1. In *Your feedback*, type what you want (or click a phrase chip), then press
   **Ask the agent**.
2. Read the *Agent proposal*: reasoning, hypothesis, each parameter change.
3. Press **Apply & run next iteration**. Watch the car drive.
4. The *History* card shows the round as KEPT (green) or REVERTED (red).
   Metrics appear under *Run*. Click a history row to see its metrics again.
5. Repeat from step 1.

**B.5 Final test (optional).** When you are happy, press **Final test run**.
It runs the current parameters once, with no agent, and commits the result to
`test_results.tsv`.

**B.6 Other buttons:**
- **Apply parameters** (Parameters card) edits parameters by hand. It is
  committed as `manual: ...`. Avoid it during a loop, since it muddles which
  change came from the agent.
- **Export summary** writes `runs/summary.md`, comparing all branches.
- **Scenario** card: leave it on the defaults while tuning, so every round is
  judged on the same scenario.
- **Agent** card: choose the LLM and paste the API key. The key is kept in
  memory only, never written to disk.

Don't run the app and `train.py` at the same time; CARLA accepts one client.
You can alternate between them from one round to the next, since both read
and write the same files on the current branch. Restart the app after using
`train.py`, so its history panel is up to date.

---

## 2. Git in this project

```
main ──●──●                       baseline controller + baseline run
           \
            ├─ pref/fast-gen01      ●──●──●──●──●   one commit per feedback round (+ final test)
            ├─ pref/cautious-gen01  ●──●──●
            └─ pref/comfort-gen01   ●──●
```

- **Never tune on `main`.** `train.py` and the app refuse to.
- **Every loop starts from `main`**, so every loop starts from the same
  baseline.
- **Every round is committed, kept or reverted.** A reverted round's commit
  contains only its records (the parameters were restored).
- **A new attempt is a new branch**, e.g. `pref/fast-gen02`. Old branches stay
  as they are.
- **Change the controller code or baseline parameters only on `main`**, before
  creating loops. Then run `uv run prepare.py --refresh-manifest` and
  `uv run train.py --baseline --force`.

Useful commands:

| command | shows / does |
|---|---|
| `git branch --list "pref/*"` | all preference loops |
| `git switch pref/fast-gen01` | go to a loop (to continue or inspect it) |
| `git log --oneline main..pref/fast-gen01` | its rounds |
| `git diff main pref/fast-gen01 -- params/` | what the loop changed in the controller |
| `git diff pref/fast-gen01 pref/cautious-gen01 -- params/` | two preferences side by side |
| `git show pref/fast-gen01~2:params/planner_params.json` | parameters at an earlier round |
| `git switch -c pref/fast-gen01-alt <commit>` | continue differently from an earlier round |
| `git tag fast-final pref/fast-gen01` | mark a finished result |
| `uv run summarize.py` | table comparing all branches |

To back up or share, create an empty repository on GitHub or GitLab, then:

```bash
git remote add origin <url>
```

```bash
git push -u origin --all
```

---

## 3. Troubleshooting

| message | fix |
|---|---|
| "You are on 'main' …" | Create a loop branch: `git switch -c pref/<name> main` (app: *Switch / create*) |
| "No retained.json …" | The baseline was never run. Record it on `main` (step 1.6), then create the branch again |
| "params/ has uncommitted edits" | Commit them (`git commit -m "manual: ..." -- params`) or discard them (`git restore params`) |
| "fixed code differs from manifest.json" | Controller code changed after the baseline. Undo the change, or redo step 1.6 on `main` after `uv run prepare.py --refresh-manifest` |
| Ctrl+C during an episode | Candidate parameters are restored automatically; nothing is committed |
| CARLA import / version error | The client must be 0.9.16 like the server; check with `uv run python -c "import carla"` |

---

## 4. Extras (not needed for normal use)

- `uv run train.py --script fast` replays a fixed persona sentence from
  `feedback_scripts.json`. `--all` replays all of them.
- `uv run train.py --auto` uses feedback generated from the metrics (no human),
  as a comparison.
- `CAROVERTAKE_MAX_CHANGES=3 uv run train.py ...` limits the LLM to 3
  parameter changes per round.
- `PROGRAM.md` gives the same rules in a form an AI coding agent can follow if
  you ask one to run a scripted loop.
