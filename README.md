# AutoCalibrator — agentic MPC / planner calibration from driving feedback

A human describes a driving style in plain language ("drive faster", "keep
bigger gaps"). An LLM turns each sentence into bounded changes to the 21
parameters of a **fixed** path-planner + MPC stack. CARLA tests each change,
and a no-contact / finish-reached gate decides whether it is kept.

This folder uses the same structure as
[ASIA](https://github.com/dariopi/ASIA): `uv` for the environment, the
`prepare.py` / `model.py` / `train.py` / `test.py` split, and **one git branch
per experiment**. The frozen baseline controller is on `main`, and every
preference loop (fast, cautious, …) is a branch created from it.

---

## 1. Layout

```
prepare.py        FIXED  scenario, validation scenarios, retention gate, manifest   (ASIA: prepare.py)
model.py          FIXED  the calibratable model: parameter bounds, validation,
                         rollback. Its "weights" are params/*.json               (ASIA: model.py)
train.py                 ONE calibration step per call: feedback -> LLM ->
                         params -> CARLA episode -> keep/revert -> commit       (ASIA: train.py)
test.py                  held-out validation of the current params (no LLM)     (ASIA: test.py)
summarize.py             compare branches (reads them straight from git)
agent.py                 the LLM calibrator (Anthropic API, structured JSON output)
agent_prompt.md          its system prompt (the GUI project's program.md, verbatim)
PROGRAM.md               experiment protocol: rules for running persona loops
feedback_scripts.json    fixed persona scripts (fast / comfort / cautious)
stack/                   FIXED control stack: path_planner, mpc_controller,
                         simulator, carla_interface, config, ...
gui/                     optional browser GUI (git-aware: project = branch)

params/                  TRACKED  planner_params.json, mpc_params.json
results.tsv              TRACKED  one row per calibration step
journal.md               TRACKED  one readable entry per step
memory.md                TRACKED  the LLM's iteration table (its memory)
retained.json            TRACKED  metrics of the currently retained params
records/                 TRACKED  full JSON per step / validation run
validation.tsv           TRACKED  one row per validation run
manifest.json            TRACKED  code hashes of the fixed files + scenario
runs/<branch>/           ignored  plots, traces (.npz), raw agent prompts/responses
```

What gets committed: the small records needed to cite and reproduce a result.
What stays out of git: bulky run output, which can be regenerated.

### Mapping to ASIA

| ASIA | here |
|---|---|
| the coding agent edits `model.py` / `train.py` | the LLM only edits the numbers in `params/*.json`, through `model.validate()` |
| `train.py` = one training run | `train.py` = one feedback round (one CARLA episode) |
| validation MAE decides keep / discard | no contact + finish reached decides keep / revert; the human judges the preference |
| `results.tsv`, `search_journal.md` | `results.tsv`, `journal.md` (+ `memory.md`, `records/`) |
| branches `main` / `autoresearch/<tag>` / `best` / `final` | branches `main` / `pref/<persona>-<tag>` (+ tags) |
| discarded run → `git reset` to the best commit | reverted step → params restored automatically, and the attempt is still committed |

---

## 2. One-time setup

### 2.1 Install uv and git

```bash
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

(`pip install uv` also works; on Linux/macOS use
`curl -LsSf https://astral.sh/uv/install.sh | sh`.) Git for Windows is at
https://git-scm.com.

### 2.2 Create the environment

From this folder:

```bash
uv sync
```

This installs Python 3.10 plus `numpy`, `scipy`, `matplotlib`, `rich`,
`anthropic` and **`carla==0.9.16`** (from PyPI, so no manual wheel install) into
`.venv/`, exactly as pinned in `uv.lock`. Add the optional video dependencies
with `uv sync --extra video`.

### 2.3 API key and CARLA

```bash
setx ANTHROPIC_API_KEY "sk-ant-..."
```

Open a new terminal afterwards. Alternatively, put the key in a `.env` file
(git-ignored) and run commands as `uv run --env-file .env train.py ...`.
Start the CARLA 0.9.16 server (`CarlaUE4.exe`) before any episode.

### 2.4 Check everything

```bash
uv run prepare.py --check-carla
```

This prints the package check, the CARLA server version and map, and the
current parameters. It also creates `manifest.json` and the empty tables if
they are missing.

### 2.5 Git repository

`train.py` and `test.py` commit their own results, so git needs your identity
(once per machine):

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

The folder is already a git repository with one commit on `main`. If you copy
it somewhere else without `.git/`, recreate it like this:

```bash
git init -b main
git add -A
git commit -m "baseline controller"
```

To share it (optional), create an empty repository on GitHub or GitLab, then:

```bash
git remote add origin <url>
git push -u origin main
```

---

## 3. Git workflow

```
main ──●────────────●  baseline params + iteration-0 run (+ baseline variance)
        \
         ├── pref/fast-gen01      ●──●──●──●──●──●   iter 1..5 (+ validation)
         ├── pref/cautious-gen01  ●──●──●──●──●──●
         └── pref/comfort-gen01   ●──●──●
```

- **`main` = baseline controller.** It holds the frozen baseline parameters,
  the baseline run (iteration 0, which becomes the agent's first reference),
  and optionally the baseline-variance runs. Nobody calibrates on `main`, and
  `train.py` refuses to.
- **One branch per preference loop**, always created from `main`:
  `pref/<persona>-<tag>`, e.g. `pref/fast-gen01`. Starting from `main` is what
  guarantees that every persona starts from the same baseline and the same
  baseline metrics.
- **One commit per step**, written by `train.py`/`test.py` itself. A step is
  committed whether it was kept or reverted. The commit contains the new
  `params/` (only if kept) plus the new rows in `results.tsv`, `journal.md` and
  `memory.md`, and `records/iter_NNN.json`. So `git log` of a branch is the
  full experiment.
- **Rerunning a persona** (another model, another seed, a new attempt) means a
  new branch from `main` with a new tag, e.g. `pref/fast-gen02`. Old branches
  are never rewritten.
- Changing the **fixed code or the baseline** happens only on `main`,
  **before** creating preference branches. Afterwards, run
  `uv run prepare.py --refresh-manifest` and re-record the baseline. Branches
  made from an older `main` are then not comparable with new ones.

Useful git commands:

```bash
git branch --list "pref/*"                        # all preference loops
git switch pref/fast-gen01                        # work on / inspect one loop
git log --oneline main..pref/fast-gen01           # its steps
git diff main pref/fast-gen01 -- params/          # what the loop changed in the controller
git diff pref/fast-gen01 pref/cautious-gen01 -- params/   # fast vs cautious parameters
git show pref/fast-gen01~2:params/planner_params.json     # params after an earlier step
git tag fast-final pref/fast-gen01                # mark the final result
git switch -c replay/fast-iter3 <commit>          # start a new branch from any step
```

To **try a different continuation from step k** (for example, different
feedback after iteration 3):

```bash
git switch -c pref/fast-gen01-alt <sha-of-iter-003>
```

then continue with `train.py`. The iteration numbers continue from that point.

---

## 4. Running the whole pipeline

### Step 0: environment (once)

```bash
uv sync
uv run prepare.py --check-carla
```

### Step 1: freeze the scenario and baseline on `main` (once)

1. Check `params/planner_params.json` and `params/mpc_params.json`. They hold
   the paper's baseline: `cruise_speed` 16, `trigger_dist` 18, `N` 7, `Q_v`
   2000, and so on.
2. Optional: fill in the held-out spawn pairs V3/V4 in
   `prepare.VALIDATION_SCENARIOS`. Use `uv run prepare.py --spawn-points` to
   list them. Commit the change on `main` now; it cannot be done later.
3. Record the baseline (iteration 0) and, optionally, its variance:

```bash
git switch main
uv run train.py --baseline
uv run test.py --scenario tuning -n 3
```

Each of these commits on `main`. If the baseline is not operational (it
stalls or makes contact), nothing is committed; fix that first.

### Step 2: one branch per persona

```bash
git switch -c pref/fast-gen01 main
```

Then either give free-text feedback, one step per call:

```bash
uv run train.py --feedback "I want to drive faster and get past these cars sooner."
uv run train.py --feedback "Still too slow behind the car ahead - commit to the overtake earlier."
```

or use the fixed persona script for reproducible input. `--script` gives the
next line; `--all` gives all remaining lines and retries a reverted line once:

```bash
uv run train.py --script fast
uv run train.py --script fast --all
```

or type feedback round by round, with one commit per round:

```bash
uv run train.py --interactive
```

Useful options:

| option | effect |
|---|---|
| `--review` | show the proposal and ask before simulating it (a "no" is recorded as `declined`) |
| `--dry-run` | only ask the LLM and show what would change; nothing is recorded |
| `--model claude-sonnet-5` | choose the LLM (default `claude-opus-5`, or env `AUTOCAL_MODEL`) |
| `--headless` | no CARLA window / follow camera |
| `--no-commit` | write the results but do not commit |
| `--auto` | feedback generated from the metrics (the "no human" control) |

After each step, look at:
- the newest entry of `journal.md` (feedback → reasoning → changes → measured
  outcome);
- the plot `runs/<branch>/plots/iteration_NNN.png`;
- `results.tsv`, one line per step, with status `keep` / `revert` /
  `no_change` / `agent_failed` / `episode_failed` / `declined`.

Repeat Step 2 for the other personas, each on a fresh branch from `main`:

```bash
git switch -c pref/cautious-gen01 main
uv run train.py --script cautious --all
git switch -c pref/comfort-gen01 main
uv run train.py --script comfort --all
```

### Step 3: validate each final parameter set (no LLM)

On each preference branch:

```bash
git switch pref/fast-gen01
uv run test.py
uv run test.py --scenario V2 -n 3
```

The first command runs every defined V-scenario, 3 runs each; the second runs
a single scenario. Results go to `validation.tsv` and `records/val_*.json`,
and are committed.

### Step 4: compare

```bash
uv run summarize.py
uv run summarize.py --out runs/summary.md
git diff main pref/fast-gen01 -- params/
```

`summarize.py` gives, per branch: baseline → final retained metrics, the
parameter diff against `main`, the step log, and validation pass rates.

---

## 5. The GUI (optional)

```bash
uv run gui/app.py
```

This opens http://127.0.0.1:8000; use `CAROVERTAKE_GUI_PORT=8077` for another
port. It is the original browser GUI, made git-aware:

- **Experiment branch** card: the active project is the checked-out branch.
  Typing `fast-gen02` and pressing *Switch / create* runs
  `git switch -c pref/fast-gen02 main`. Picking an existing branch switches to
  it.
- *Run baseline* records iteration 0 on `main`. Once the baseline exists, the
  button re-runs the current parameters and logs it as validation `rerun`.
- *Ask the agent* → *Apply & run* is exactly `train.py`'s step. It gets the
  same records and the same commit.
- *Validate* runs `test.py` on the scenario set in the left card.
- *Apply* in the Parameters card is a manual edit, committed as `manual: ...`.
- *Export summary* writes `runs/summary.md` (`summarize.py`).

Do not run the GUI and `train.py` at the same time; there is one CARLA client.

---

## 6. Troubleshooting

- **`train.py` refuses on `main`.** This is intended. Run
  `git switch -c pref/<name> main`.
- **"params/ has uncommitted edits".** Commit them
  (`git commit -m "manual: ..." -- params`) or discard them
  (`git restore params`).
- **"No retained.json".** The baseline was never run. Run
  `git switch main` and `uv run train.py --baseline`, then create the branch
  again from the updated `main`.
- **Warning "fixed code differs from manifest.json".** A fixed file changed
  after the baseline. Either undo the change, or (on `main`, on purpose) run
  `uv run prepare.py --refresh-manifest` and re-record the baseline.
- **`uv sync` fails with "Missing expected target directory for Python minor
  version link".** uv cannot create its Python-version link on this machine;
  this happened on the machine where this folder was built. Run
  `uv sync --python 3.10.21` once; after that, `uv run ...` works normally.
- **CARLA import error.** Run `uv run python -c "import carla"`. CARLA 0.9.16
  wheels exist for Python 3.10–3.12, and the client must match the server
  version (0.9.16).
- **An interrupted episode (Ctrl+C).** The candidate parameters are restored
  automatically; nothing is committed for that step.
