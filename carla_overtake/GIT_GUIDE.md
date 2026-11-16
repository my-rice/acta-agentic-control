# Git guide — set up the repository and run the tuning loop with it

Step-by-step instructions: environment, git repository, baseline, one
preference loop per branch. The concepts are in `README.md`; this file is the
"do this, then this" version.

---

## 0. Which terminal? Do I need conda?

**No conda.** `uv sync` creates a private environment in the project folder
(`.venv/`) with Python 3.10 and every package, including `carla==0.9.16`.
Run everything as `uv run <script>` from **any terminal**; Cursor's integrated
terminal (PowerShell or Git Bash) is fine.

- `uv run` always uses the project's `.venv`, even when a conda environment
  (e.g. `base`) is active in the terminal. At most uv prints a warning. You
  may `conda deactivate` to keep things tidy, but you don't have to.
- For code navigation in Cursor, select the interpreter
  `.venv\Scripts\python.exe` (Ctrl+Shift+P → *Python: Select Interpreter*).
  This is optional; it does not affect how scripts run.
- Your old conda environment (`carla_016` / `CarOvertake`) is still what the
  original `GUI/` folder uses. `Final code` does not need it.
- `uv` must be on `PATH`. If `uv --version` fails in Cursor, restart Cursor
  after installing uv.

---

## 1. The big picture

### 1a. What you run, in order

```mermaid
flowchart TD
    S1["1. uv sync<br/>once: creates the Python environment"] --> S2["2. uv run prepare.py --check-carla<br/>once: checks packages and CARLA"]
    S2 --> S3["3. uv run train.py --baseline<br/>once, on main: the untuned controller"]
    S3 --> S4["4. git switch -c pref/fast-gen01 main<br/>once per preference (or the app's Switch / create)"]
    S4 --> S5["5. uv run train.py --interactive (or the app)<br/>repeat: one sentence = one round, committed automatically"]
    S5 --> S6["6. uv run test.py<br/>optional final check"]
    S6 --> S7["7. git push<br/>optional backup to GitHub"]
```

Steps 1–3 happen once. Step 4 happens once per preference. Step 5 is where
you spend your time.

### 1b. Inside one round (what `train.py` calls in step 5)

You don't run `prepare.py` by hand every round. `train.py` loads it for the
scenario settings and the keep/revert rule, so it appears inside the round
too.

```mermaid
flowchart TD
    APP["gui/app.py (browser) — same steps"] -.-> T1
    T1["1. train.py<br/>you run it: one feedback round"] --> P2["2. prepare.py<br/>tuning scenario + checks"]
    P2 --> A3["3. agent.py<br/>LLM proposes new values"]
    A3 --> CL[("Claude API<br/>prompt, memory, metrics")]
    A3 --> M4["4. model.py<br/>bounds check, write params/*.json"]
    M4 --> S5["5. stack/simulator.py<br/>runs one CARLA episode"]
    S5 --> PMC["path_planner + mpc_controller + carla_interface<br/>every 0.1 s control step"]
    S5 --> G6{"6. prepare.py<br/>keep or revert?"}
    G6 -- revert --> R["model.py restores the old params"]
    G6 --> T7["7. train.py<br/>results.tsv, journal.md, memory.md, records/ + git commit"]
    R --> T7
```

1. **`train.py`** — you start it (or press a button in `gui/app.py`, which
   calls the same functions).
2. **`prepare.py`** — provides the fixed tuning scenario (Town01, spawn
   20→30, ~352 m, 2 slow cars) and the code-hash check. `train.py` itself refuses to
   run on `main` or with uncommitted `params/` edits.
3. **`agent.py`** — sends your sentence, the current parameters with their
   bounds, the last kept metrics and `memory.md` to the Claude API. It gets
   back a JSON proposal.
4. **`model.py`** — clips the proposal to the bounds and writes
   `params/planner_params.json` / `params/mpc_params.json`.
5. **`stack/simulator.py`** — runs one CARLA episode. At every 0.1 s step,
   `path_planner.py` builds the reference, `mpc_controller.py` computes
   steering and acceleration, and `carla_interface.py` applies them in CARLA.
6. **`prepare.py`** — keep/revert rule: no collision, no overlap, finish
   reached. On revert, `model.py` puts the old parameters back.
7. **`train.py`** — writes `results.tsv`, `journal.md`, `memory.md`,
   `records/iter_NNN.json` (plots go to `runs/`) and makes the git commit.

`train.py --baseline` and `test.py` skip steps 3–4: no LLM call and no
parameter change.

---

## 2. One-time setup

### Step 1 — Tell git who you are (on every machine)

`train.py` commits after every round, so git needs an identity. Without it,
the commit fails after the episode.

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
git config --global push.autoSetupRemote true   # optional: plain `git push` publishes new branches
```

### Step 2 — Create an empty private repository online

On github.com, choose **New repository**, name it e.g. `autocalibrator`, and
select **Private**. Leave *Add a README*, *.gitignore* and *license*
**unticked**; otherwise your first push is rejected. Copy the HTTPS URL.
GitLab works the same; only the URL differs.

### Step 3 — Connect the existing repository and push it

```bash
cd "C:/Users/manas.mejari/switchdrive/2026 research/0AutoCalibratorApp/Final code"
git remote add origin https://github.com/<you>/autocalibrator.git
git push -u origin main
```

The first push opens a browser window to sign in (Git Credential Manager).

### Step 4 — Clone outside SWITCHdrive, on the PC that runs CARLA

Syncing `.git` and the large `.venv` through SWITCHdrive is slow and can
corrupt the repository. Work in a normal local folder instead:

```bash
git clone https://github.com/<you>/autocalibrator.git C:/dev/autocalibrator
cd C:/dev/autocalibrator
```

From now on, work only in the clone. `Final code` can stay as an archive; its
`.venv` can be deleted, because `uv sync` recreates it.

### Step 5 — Environment

```bash
uv sync
setx ANTHROPIC_API_KEY "sk-ant-..."
```

If `uv sync` fails with *"Missing expected target directory for Python minor
version link"*, run `uv sync --python 3.10.21` once. After `setx`, open a new
terminal. Start the CARLA 0.9.16 server, then check:

```bash
uv run prepare.py --check-carla
```

You should see `[ok] CARLA server 0.9.16 at localhost:2000`.

---

## 3. Baseline run (once, on `main`)

Skip this part if `results.tsv` on `main` already has a `baseline` row.

```bash
git switch main
uv run train.py --baseline
git push
```

What happens:
- the script loads Town01 if CARLA shows another map;
- it drives the route once with the frozen baseline parameters (no LLM);
- it prints the metrics;
- it saves the plot to `runs/main/plots/iteration_000.png`;
- it commits `iter 000 baseline: ...` on `main`.

Every preference branch starts from these metrics. Add `--headless` to skip
the CARLA window/follow camera. `--force` re-records the baseline (only
before any preference branch exists).

---

## 4. One preference loop (repeat for each preference)

### Step 6 — Create the branch from `main`

```bash
git switch -c pref/fast-gen01 main
```

### Step 7 — Tune

Either in the terminal (type one sentence per round, `done` to stop):

```bash
uv run train.py --interactive
```

or in the browser app:

```bash
uv run gui/app.py
```

In the app, check that the *Experiment branch* card shows `pref/fast-gen01`
(you can also create the branch there with **Switch / create**). Then use
**Ask the agent** → **Apply & run next iteration**. Every round is committed
automatically, whether it was kept or reverted.

### Step 8 — Push (the app never pushes)

```bash
git push -u origin pref/fast-gen01   # first time; afterwards just: git push
```

### Step 9 — Optional final test

```bash
uv run test.py
git push
```

### Step 10 — Look at the result

```bash
git log --oneline main..pref/fast-gen01     # the rounds
git diff main pref/fast-gen01 -- params/    # what changed in the controller
uv run summarize.py                         # table across all branches
```

---

## 5. Next steps

| I want to… | Do this |
|---|---|
| tune another preference | `git switch -c pref/cautious-gen01 main`, then Steps 7–10 |
| retry a preference | a new branch from `main` (`pref/fast-gen02`); never rewrite old branches |
| continue a branch on another PC | `git fetch`, `git switch pref/fast-gen01`, `git pull`, keep tuning. One PC per branch at a time; push before switching PCs |
| mark a finished result | `git tag fast-final pref/fast-gen01` and `git push origin fast-final` |
| change controller code or baseline params | only on `main`, before new branches: edit → `uv run prepare.py --refresh-manifest` → `git add -A` → `git commit -m "..."` → `uv run train.py --baseline --force` → `git push` |

---

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| Commit failed after a round ("Please tell me who you are") | Do Step 1, then `git add -A` and `git commit -m "iter NNN (recovered)"`. The results were already written; nothing is lost. |
| First push rejected ("fetch first") | The online repository wasn't empty. Recreate it without README/.gitignore/license, then push again. |
| "You are on 'main'…" | Tuning is blocked on `main`; do Step 6. |
| "params/ has uncommitted edits" | `git restore params` to discard, or commit them as a manual change. |
| `summarize.py` shows only `main` on a fresh clone | It lists local branches only. Pass remote names: `uv run summarize.py main origin/pref/fast-gen01` |
| Plots missing on another PC | `runs/` is deliberately not in git; plots stay where the episode ran. |
| "Baseline requires an empty traffic scene" | Another script spawned vehicles in CARLA. Stop it, or restart CARLA. |

**Rules of thumb:**
- Never tune on `main`.
- Use one branch per preference, always created from `main`.
- Let `train.py` or the app commit; don't hand-edit `params/`.
- Push after every session.
- Don't run the app and `train.py` at the same time (one CARLA client).
- Restart the app after using `train.py`, so its history panel is current.
