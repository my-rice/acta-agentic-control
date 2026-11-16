# Crazyflie Goal-Tracking Human-Guided Tuning Protocol

This folder contains the material used to run human-guided controller tuning on a four-Crazyflie goal-tracking task. The goal of the project is to tune a fixed performance-boosting IMC-REN controller that makes the drones reach assigned targets while avoiding inter-drone collisions, obstacles, and room boundaries.

---

## 1. The Task

### Plant

- **Platform**: four Bitcraze Crazyflie 2 quadrotors modeled in MuJoCo and simulated through MJX in JAX.
- **Physical model**: the plant dynamics are defined by `assets/mjcf/crazyflies4_medium.xml` and stepped directly by MJX. The controller does not use or learn a separate dynamics model.
- **State per drone**:

  $$
  x_i = [p_i^\top, q_i^\top, v_i^\top, \omega_i^\top]^\top,
  $$

  where $p_i = [x,y,z]$ is position, $q_i = [q_w,q_x,q_y,q_z]$ is orientation as a quaternion, $v_i = [v_x,v_y,v_z]$ is linear velocity, and $\omega_i = [\omega_x,\omega_y,\omega_z]$ is angular velocity.
- **Full state dimension**: $4 \times 13 = 52$.
- **Input per drone**: collective thrust, roll command, pitch command, and yaw-rate command.
- **Full policy-control dimension**: $4 \times 4 = 16$. A fixed quadrotor attitude mixer maps these commands to four rotor thrusts per drone; its geometry and rotor limits are part of the plant.

### Episode

The episode is a medium-difficulty two-way multi-agent crossing task. Two Crazyflies start near each side of a bounded 3D room and must reach assigned target positions on the opposite side while:

- avoiding the other drones;
- avoiding soft ellipsoid hazards;
- passing through broad gate openings between box-obstacle pillars;
- staying within the room bounds;
- remaining stable under fixed velocity disturbances.

The initial states and disturbances vary according to fixed benchmark distributions. The target states, room bounds, obstacles, collision geometry, and rollout horizon are fixed by the task configuration.

### Baseline controller

The baseline is a default configuration of the fixed PBC/REN controller family implemented in `src/`. Its loss weights, gains, and controller, loss, and training parameters are those declared in `config/candidate_config.yaml`. At each MJX rollout step, the flat plant state is extracted from `qpos` and `qvel`, and the REN receives the IMC residual between the real and nominal-prediction states; the prestabilizer uses target-state error. The REN produces a policy-space correction, which is combined with the commands from a fixed-form quadrotor position prestabilizer. The policy command is squashed inside fixed bounds, converted to rotor thrusts by the attitude mixer, and applied to the physical plant.

### Metrics

Training minimizes a robust objective over rollout costs composed of the existing state-tracking, terminal state-tracking, control-effort, pairwise-distance, ellipsoid-obstacle, box-obstacle, and room-boundary terms. The supported robust objectives include mean cost, CVaR, a softmax/log-mean-exp surrogate, and empirical worst case.

Validation reports fixed physical diagnostics, including non-finite rollouts, collisions, obstacle violations and margins, final goal distance, and a fixed benchmark score. The reported `mean_cost` depends on the candidate's tunable loss weights and is therefore not a fixed cross-candidate measure. These measurements provide evidence for human evaluation; they do not promote a candidate automatically.

---

## 2. Files

| File            | Role                                                                                                                 | Editable                     |
| --------------- | -------------------------------------------------------------------------------------------------------------------- | ---------------------------- |
| `prepare.py`  | Defines and prepares the fixed task, benchmark, and evaluation protocol.                                             | **No**                 |
| `config/candidate_config.yaml` | The tunable candidate: controller, loss, and training parameters within policy.                            | **Yes, within policy** |
| `model.py`    | Protected candidate schema, validation, and system-config materialization; reads `config/candidate_config.yaml`.            | **No**                 |
| `train.py`    | Runs one configured training and validation experiment.                                                              | **No**                 |
| `campaign/workflow.py` | Authoritative campaign gate: reports blockers, validates lifecycle transitions, and identifies the next safe action. | **No**                 |
| `test.py`     | Runs the held-out final evaluation after the search has ended.                                                       | **No**                 |

---

## 3. What Is Frozen and What Is Tunable

The detailed and authoritative boundary is the tunability policy `tunability_policy.md`. The summary below does not grant permission beyond that policy.

### Frozen — never change these

- The MuJoCo/MJX plant, task configuration, number of drones, state and control definitions, actuator limits, mixer geometry, and policy-control bounds.
- The initial and target states, rollout horizon, disturbances, room bounds, obstacles, collision geometry, and safety definitions.
- The PBC/REN controller family and its structural elements, including the nominal model, controller-input block types, prestabilizer mode, control squash, and attitude-mixer interface.
- The training, validation, and held-out-test distributions; seeds, rollout counts, time budgets, fixed measurements, benchmark score, guardrails, evidence-selection rules, and human decision boundaries.
- `prepare.py`, `campaign/workflow.py`, and `test.py`, together with the protected validation, scoring, guardrail, evidence, archival, and decision logic used by `train.py`.
- The role of `train.py` as a single-experiment trainer. Do not turn it into an autonomous multi-candidate loop.

### Tunable — only within policy

Candidate changes are limited to the controller, loss, and training surfaces explicitly marked tunable in `tunability_policy.md`. These currently include:

- selection and parameters of the existing robust objectives;
- permitted REN dimensions, initialization, output shaping, and conditioning of existing controller inputs;
- permitted prestabilizer and attitude-mixer gains, and the policy-control margin;
- weights of existing loss terms and state-tracking coordinates;
- permitted optimizer, batching, accumulation and gradient-clipping settings. The 7,200-second cap, disabled early stopping, and nonbinding epoch ceiling are frozen.

These changes belong in `config/candidate_config.yaml`. `model.py` is protected schema/validation/materialization code, not a place to add default values. File-level editability does not authorize changes to protected logic, adding controller-input or cost-term types, replacing the controller family, replacing MJX rollouts, or introducing a learned dynamics model. Any broader change requires an explicit revision of `tunability_policy.md` before it is used in a candidate.

---

## 4. Setting Up a New Experiment

Dependencies are declared in `pyproject.toml` and pinned in `uv.lock`. Install [uv](https://docs.astral.sh/uv/), then run the following commands from `nanodrone/`. The local configuration is the default, `--experiment crazyflies4_medium` remains an alias, and `--config PATH` selects another campaign location.

Set up Python 3.12 and the CPU environment for preparation and evaluation:

```bash
uv sync --locked --python 3.12
```

On a machine with a compatible NVIDIA driver, create the separate CUDA 12 training environment:

```bash
UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --locked --python 3.12 --extra cuda12
```

CPU commands use `.venv`; GPU training commands set `UV_PROJECT_ENVIRONMENT=.venv-gpu` and pass `--extra cuda12`. Both environments include imageio/FFmpeg, Pillow and timezone data.

Headless video rendering also needs a system OpenGL backend. On Debian/Ubuntu, install OSMesa with `sudo apt-get install libosmesa6` and select `MUJOCO_GL=osmesa` for CPU rendering. A machine with a working EGL-capable driver can instead use `MUJOCO_GL=egl`.

Work through these steps with the user before the first candidate iteration.

1. **Agree on a run tag** and create a dedicated branch named `autoresearch/<tag>` from the intended starting commit.
2. **Read the in-scope material**: this `PROGRAM.md`, `tunability_policy.md`, `prepare.py`, `config/candidate_config.yaml`, `model.py`, `train.py`, `campaign/workflow.py`, the experiment configuration, and the current behavioral goals in `config/goals.yaml`. At the start of every resumed campaign session, reread the current goals and run workflow status before choosing an action; goal updates may have changed the active priorities since the previous session.
3. **Verify the environment and assets**. Run commands from the `nanodrone/` task directory, use the `.venv` environment for preparation and evaluation tooling, and use `.venv-gpu` with the `cuda12` extra for training. Training requires CUDA by default and must fail rather than silently fall back to a slow CPU run. For an intentional local CPU debugging run only, set `ACTA_TRAINING_PLATFORM=cpu`. The Crazyflie meshes under `assets/crazyflie_meshes` must be present and their source revision must be recorded.
4. **Initialize fresh campaign state and verify baseline readiness**:

   ```bash
   uv run --locked python prepare.py --experiment crazyflies4_medium
   uv run --locked python -m campaign.initialize_baseline --experiment crazyflies4_medium --check-ready
   ```
5. **Run the unchanged default configuration as `run_000`, promote it as the initial incumbent, and package its evidence**:

   ```bash
   env XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.70 UV_PROJECT_ENVIRONMENT=.venv-gpu uv run --locked --extra cuda12 python train.py --experiment crazyflies4_medium
   uv run --locked python -m campaign.initialize_baseline --experiment crazyflies4_medium --promote-run run_000
   uv run --locked python -m campaign.evidence.review --experiment crazyflies4_medium --baseline-run run_000 --select-only
   uv run --locked python -m campaign.evidence.review --experiment crazyflies4_medium --baseline-run run_000 --package-review
   uv run --locked python -m campaign.evidence.review --experiment crazyflies4_medium --baseline-run run_000 --package-videos
   uv run --locked python -m campaign.feedback.feedback --experiment crazyflies4_medium --baseline-run run_000 --print-prompt
   uv run --locked python -m campaign.feedback.feedback --experiment crazyflies4_medium --baseline-run run_000 --print-schema
   uv run --locked python -m campaign.feedback.feedback --experiment crazyflies4_medium --baseline-run run_000 --raw-feedback-file <feedback_raw.md> --structured-feedback-file <feedback.json>
   ```

The baseline must use `config/candidate_config.yaml` and `train.py` exactly as the branch starts. After presenting the baseline evidence, stop for human feedback. Preserve the exact response in the raw-feedback file, create the separate structured record from it, and validate/store both with the final command above. Baseline feedback and any resulting goal update must be recorded and resolved before preparing `run_001`.

Use `prepare.py --force` only when intentionally starting a fresh campaign. It clears the selected experiment's existing runs, incumbents, feedback, ledgers, and working artifacts and restores `config/goals.yaml` from `config/goals.initial.yaml`; creating a new Git branch does not isolate those files. When resuming an existing campaign, run workflow status and continue from the recorded state, do not rerun the reset sequence.

---

## 5. The Experiment Loop

`campaign/workflow.py` is the authoritative campaign gate. Run it at the start of every iteration and whenever work is resumed. Do not infer the next step from individual artifacts or bypass a reported blocker. Training repeats the workflow preflight internally, so calling `train.py` directly cannot bypass the proposal, incumbent, goal-version, Git-state, or lifecycle checks.

All commands below run from the `nanodrone/` task directory and target `crazyflies4_medium`. Replace `run_NNN` with the run ID reported by the tooling.

### One candidate iteration

1. **Check the campaign and Git state.** Confirm the active branch and working tree, then ask the workflow gate for the next safe action:

   ```bash
   git status --short --branch
   uv run --locked python -m campaign.workflow --experiment crazyflies4_medium --status
   ```

   Resolve every listed blocker before continuing.
2. **Prepare exactly one candidate proposal.** Base it on the current behavioral goals, incumbent, archived evidence, validated human feedback, and registered extensions. The proposal must contain these sections:

   - behavioral issue;
   - relevant feedback;
   - hypothesis;
   - candidate change;
   - expected visible effect;
   - expected diagnostics;
   - possible regressions.

   Register the proposal with the workflow gate:

   ```bash
   uv run --locked python -m campaign.workflow --experiment crazyflies4_medium --prepare-candidate --proposal-file artifacts/working/proposal.md
   ```

   `artifacts/working/proposal.md` and the generated `artifacts/working/pending_proposal.md` are working inputs and must not be committed. `uv run --locked python -m campaign.workflow --post-train run_NNN` archives the durable proposal with the run.
3. **Implement and commit the candidate.** Change only the surfaces allowed by `tunability_policy.md`. One candidate is one coherent hypothesis, not necessarily one scalar change. Commit every non-baseline candidate before training, and do not combine unrelated changes in the same run.
4. **Run the training preflight.** It verifies the pending proposal, next run ID, goal version, incumbent, blockers, and committed candidate files:

   ```bash
   uv run --locked python -m campaign.workflow --experiment crazyflies4_medium --preflight-train
   ```
5. **Train exactly one candidate** using the command authorized by the preflight:

   ```bash
   env XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.70 UV_PROJECT_ENVIRONMENT=.venv-gpu uv run --locked --extra cuda12 python train.py --experiment crazyflies4_medium
   ```

   `train.py` trains and validates the fixed folds, archives one immutable run, applies guardrails, and stops. It never promotes the candidate. Reaching a fold's training-time budget is a normal recorded stopping condition when a usable checkpoint exists; it does not waive archive or checkpoint validity requirements.
6. **Attach the proposal and check the run result**:

   ```bash
   uv run --locked python -m campaign.workflow --experiment crazyflies4_medium --post-train run_NNN
   ```

   If guardrails report `invalid`, inspect `artifacts/runs/run_NNN/guardrails.json`, stop, and ask the human whether to retry or abandon the run. An invalid run cannot be reviewed or promoted. A `pass` establishes archive and protocol validity, finite outputs, and control-bound compliance; it does not establish collision-free behavior, satisfaction of human preferences, or stability for the selected gains.
7. **Preflight and build paired review evidence** only for a guardrail-passing run:

   ```bash
   uv run --locked python -m campaign.workflow --experiment crazyflies4_medium --preflight-review run_NNN
   uv run --locked python -m campaign.evidence.review --experiment crazyflies4_medium --candidate-run run_NNN --select-only
   uv run --locked python -m campaign.evidence.review --experiment crazyflies4_medium --candidate-run run_NNN --package-review
   uv run --locked python -m campaign.evidence.review --experiment crazyflies4_medium --candidate-run run_NNN --package-videos
   ```

   Scores, costs, and diagnostics are evidence; they do not determine acceptance. Costs use each controller's own loss definition and are not directly comparable after loss weights change.
8. **Enter the human-feedback boundary** only after the report and required videos are complete:

   ```bash
   uv run --locked python -m campaign.workflow --experiment crazyflies4_medium --mark-awaiting-feedback run_NNN
   uv run --locked python -m campaign.feedback.feedback --experiment crazyflies4_medium --candidate-run run_NNN --print-prompt
   ```

   Stop and wait for the human. Present the evidence neutrally; do not infer a preference, explain apparent causes, announce compliance, or convert diagnostics into feedback unless the human explicitly asks.
9. **Validate and store the feedback.** Preserve the exact human response in a scratch Markdown file, create a separate structured JSON file, and keep human observations separate from agent interpretations. The schema can be printed before constructing the JSON:

   ```bash
   uv run --locked python -m campaign.feedback.feedback --experiment crazyflies4_medium --candidate-run run_NNN --print-schema
   uv run --locked python -m campaign.feedback.feedback --experiment crazyflies4_medium --candidate-run run_NNN --raw-feedback-file <raw_feedback.md> --structured-feedback-file <feedback.json>
   ```

   Clarify ambiguous or contradictory feedback before storing it. Default `human_confidence` to `medium` unless the human clearly shows lower or higher confidence. Do not ask the human for evidence IDs, timestamps, confidence labels, or details that the repository state and tooling can supply unless the human offers them or they are genuinely blocking. Do not act on unvalidated feedback.
10. **Apply the decision derived from the validated feedback**:

    ```bash
    uv run --locked python -m campaign.feedback.decide --experiment crazyflies4_medium --candidate-run run_NNN --apply
    ```

    `accept` promotes the candidate. `reject` and `mixed` retain the incumbent. Both similar controllers and mixed trade-offs result in a `mixed` decision. `needs_more_evidence` also retains the incumbent and keeps the same run open for another review. `goal_changed` is a separate flag and may accompany any controller decision, including `accept`; it blocks the next candidate until the goal update is resolved. Do not continue from rejected, mixed, invalid, or more-evidence candidate code unless the human explicitly authorizes that parent.
11. **Resolve every conditional blocker** recorded by the decision:

    - If more evidence is required, package the requested supported evidence without retraining, print the revised prompt, and repeat the feedback and decision steps:

      ```bash
      uv run --locked python -m campaign.workflow --experiment crazyflies4_medium --package-requested-evidence run_NNN
      uv run --locked python -m campaign.feedback.feedback --experiment crazyflies4_medium --candidate-run run_NNN --print-prompt
      ```
    - If confirmed feedback changes behavioral goals, prepare the structured goal patch, validate and archive it, and then apply it:

      ```bash
      uv run --locked python -m campaign.feedback.goal_update --experiment crazyflies4_medium --candidate-run run_NNN --patch-file <goal_patch.json> --propose
      uv run --locked python -m campaign.feedback.goal_update --experiment crazyflies4_medium --candidate-run run_NNN --patch-file <goal_patch.json> --apply
      ```

      Material behavioral-preference changes increment `goal_version`. Physical targets and the evaluation protocol remain fixed; a requested task change requires a new campaign. Decisions made under an earlier goal version are not reinterpreted under the updated goals.
    - If confirmed feedback authorizes a recurring diagnostic or proxy extension, register its structured specification:

      ```bash
      uv run --locked python -m campaign.feedback.extension --experiment crazyflies4_medium --candidate-run run_NNN --extension-file <extension.json>
      ```

      Registration records permission only; it does not implement the extension or override `tunability_policy.md`. A new trainable proxy requires an explicit policy revision.
12. **Return to the workflow gate.** A new proposal may be prepared only after any approved extension has been registered and status reports no unresolved feedback, decision, goal-update, invalid-run, or incomplete-run blocker:

    ```bash
    uv run --locked python -m campaign.workflow --experiment crazyflies4_medium --status
    ```

### Recovery and supplementary evidence

- Reuse completed fold results only when the workflow status identifies the run and the human asks to continue it. Incomplete training cannot be resumed exactly (optimizer state is not retained); the runner blocks warm starts. Preserve the failed attempt before resolving recovery:

  ```bash
  env XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.70 UV_PROJECT_ENVIRONMENT=.venv-gpu uv run --locked --extra cuda12 python train.py --experiment crazyflies4_medium --resume-run run_NNN
  ```
- Resolve an invalid or incomplete run only after the human chooses recovery. A retry requires a revised proposal and creates a new run; it does not overwrite the failed archive:

  ```bash
  uv run --locked python -m campaign.workflow --experiment crazyflies4_medium --resolve-run run_NNN --recovery-action retry --reason-file <reason.md>
  uv run --locked python -m campaign.workflow --experiment crazyflies4_medium --resolve-run run_NNN --recovery-action abandon --reason-file <reason.md>
  ```
- A human-requested one-off diagnostic may be produced from allowed archived validation data and saved under `artifacts/runs/run_NNN/evidence/ad_hoc/<feedback-id-or-slug>/`. Registration is needed only when the diagnostic should become recurring evidence or a proxy.
- Never run `prepare.py --force` between iterations, and never run or inspect `test.py` or held-out test artifacts during the search.

`results.tsv` is the compact campaign ledger maintained by the tooling. `search_journal.md` records the candidate change, hypothesis, result, evidence, feedback, decision, and safe next step. Check Git status before editing, before training, and before reporting.

---

## 6. Evidence Generation

Every baseline and every guardrail-passing candidate receives a review package built from its archived validation rollouts. Selection is deterministic and configuration-limited; examples must never be hand-picked to support a preferred decision.

### Paired comparison

Candidate evidence is compared with the current incumbent using the same fold, validation seed, rollout index, initial state, and disturbance. The evidence layer verifies this pairing before packaging the review.

The report presents aggregate behavior first and then a bounded set of focused examples.

The baseline package is single-controller evidence instead.

### Standard review package

The evidence directory for a run contains:

- `selection.json`, recording each selected rollout and its selection basis;
- `manifest.json`, recording run identities, goal version, pairing status, source artifacts, evidence IDs, review revision, and video status;
- `report.md`, the human-facing summary of validation diagnostics, aggregate behavior, focused examples, plots, and available videos;
- aggregate and focused plots covering goal convergence, settling, success, robustness, trajectories, inter-drone and obstacle clearance, controls, control smoothness, and learning curves when available;
- videos for the required examples, rendered with consistent camera and trace settings; candidate reviews show matched Candidate and Incumbent scenarios, while the baseline review shows the Baseline controller alone.

The report and manifest are the entry points for review. For broader campaign navigation, start with `artifacts/incumbents/current.json` and the relevant run's `run.json`; consult the feedback and decision events selected by `current_feedback_id` and `current_decision_feedback_id` in `run.json` when decision history is needed. Raw arrays and working evaluation directories should be inspected only when a reported artifact or diagnostic requires it. A review package is complete only when its report, manifest, and all configured required videos are present.

Human-facing material labels the two controllers only as **Candidate** and **Incumbent** and presents measurements neutrally. Benchmark scores, rollout costs, diagnostic thresholds, and evidence categories may guide inspection but do not decide which controller is preferred. Held-out test data is never part of campaign evidence.

### Supplemental evidence

When the human cannot decide from the standard package, supported requested evidence is added to a new review revision for the same run without retraining. New items retain unique evidence IDs and remain tied to archived validation data.

A one-off human-requested plot, video, table, or statistic may be saved under `artifacts/runs/run_NNN/evidence/ad_hoc/<feedback-id-or-slug>/` and shown immediately. Registration is required only when an addition should become part of future standard packages or be used as a recurring proxy. Any trainable proxy still requires the explicit contract revision defined by `tunability_policy.md`.

---

## 7. Logging Results

### `results.tsv`

`results.tsv` is the compact, tab-separated campaign ledger. Baseline-promotion and decision tooling append its rows; do not manually rewrite existing entries. It contains one baseline row and one row for each candidate after a terminal decision:

| Column                  | Meaning                                                                                                      |
| ----------------------- | ------------------------------------------------------------------------------------------------------------ |
| `iteration`           | Numeric run index, with the baseline recorded as iteration`0`.                                             |
| `commit`              | Git commit that produced the controller.                                                                     |
| `goal_version`        | Behavioral-goal version under which the run was reviewed.                                                    |
| `incumbent_run`       | Incumbent after the recorded decision.                                                                       |
| `guardrail_status`    | Archive and protocol validity result.                                                                        |
| `human_decision`      | `baseline`, `accept`, `reject`, `mixed`, or another explicitly supported terminal decision. |
| `feedback_id`         | Validated feedback event supporting the entry.                                                               |
| `val_benchmark_score` | Fixed validation benchmark score, recorded as diagnostic evidence.                                           |
| `val_mean_cost`       | Mean validation rollout cost under that candidate's loss definition.                                         |
| `description`         | Short controller-configuration or decision summary.                                                          |

A `needs_more_evidence` event does not receive a final row until the additional review and resulting decision are complete. Validation scores and costs remain diagnostic, and held-out test results must never be added to this ledger.

### `search_journal.md`

`search_journal.md` is the explanatory record of the campaign. Its entries should allow a reader to follow the search without reconstructing it from Git diffs or raw artifacts. For each candidate it records:

- what changed;
- the hypothesis and relevant prior user feedback;
- what happened during training and validation;
- the evidence presented to the human;
- the exact feedback event and resulting decision;
- any goal update or approved extension;
- the incumbent and safe next step.

The tooling appends journal events with links to the relevant archived artifacts and avoids duplicating an event that has already been recorded. Human observations must remain distinct from agent interpretations.

### Run archives and logs

Each `artifacts/runs/run_NNN/` directory is the immutable record for one run, including its configuration, summaries, guardrails, proposal, evidence, feedback, and decision artifacts as they become available. Training logs are saved per fold and copied into the run archive as `folds/fold_N/train.log`.

### Artifact Discipline

Read generated artifacts only when a command, blocker, or traceback points to them.

Primary state:

- `artifacts/incumbents/current.json`
- `artifacts/runs/run_NNN/run.json`
- `artifacts/runs/run_NNN/guardrails.json`
- `artifacts/runs/run_NNN/seed_validation_summary.json`
- `artifacts/runs/run_NNN/evidence/reviews/review_NNN/manifest.json`
- `artifacts/runs/run_NNN/evidence/reviews/review_NNN/report.md`
- `artifacts/runs/run_NNN/feedback_events/feedback_NNNN/feedback.json`
- `artifacts/runs/run_NNN/decision_events/feedback_NNNN.json`
- `results.tsv`
- `search_journal.md`

Secondary artifacts:

- `artifacts/working/logs/`
- `artifacts/working/generated_configs/`
- `artifacts/working/checkpoints/`
- `artifacts/working/cached_data/`
- `artifacts/working/eval/validation/`

Forbidden during search:

- `artifacts/working/eval/test/`
- held-out test summaries or metrics

Read summaries before raw logs. Do not browse entire artifact directories or binary arrays without a specific reason.

---

## 8. Commits and Preserving the Incumbent

### Candidate commits

The baseline is tied to the branch's starting commit. For every later run, commit the candidate changes in `config/candidate_config.yaml` before training. The training preflight requires the candidate config and `train.py` to be clean, and `train.py` records the exact Git `HEAD` in the run archive. That commit is the reproducible source identity of the controller being evaluated.

Keep each candidate commit limited to one coherent hypothesis and the files allowed by `tunability_policy.md`. Review the full working tree so unrelated changes are not included. Once a run refers to a commit, do not amend, rebase away, or otherwise rewrite that commit.

### Campaign-record commits

Commit the compact, tracked campaign record after the corresponding lifecycle step is complete. For a terminal candidate decision, this includes the updated `results.tsv` and `search_journal.md`, the run's tracked metadata, proposal, summaries, guardrails, evidence, feedback and decision records, and—when the candidate is accepted—the updated incumbent pointer. Keep the recorded run ID and decision clear in the commit message.

A `needs_more_evidence` decision leaves the same run open. Additional evidence, feedback, and the eventual terminal decision remain attached to that run; do not record it as a completed candidate or start a replacement candidate while the workflow reports the blocker.

### Preserving the incumbent

The authoritative incumbent is resolved through `artifacts/incumbents/current.json`, which stores a goal-version reference to `goal_vNNN.json`. The versioned record identifies controller checkpoints inside the selected immutable `artifacts/runs/run_NNN/` archive.

An accepted candidate normally supplies the source state for the next proposal. A rejected, mixed, invalid, or still-open candidate does not replace the incumbent and must not become the next parent unless the human explicitly authorizes that choice. Before implementing the next candidate, ensure that `config/candidate_config.yaml` reflects the authorized parent rather than merely the most recently trained code.

---

## 9. Suggested Search Strategy

1. Start from the highest-priority behavioral issue identified in the current goals and validated human feedback. Use the paired evidence to distinguish failures in goal reaching and settling, inter-drone separation, obstacle or boundary clearance, and robustness, then propose a mechanism that could explain the observed behavior. Do not choose candidates by benchmark score or rollout cost alone.
2. While the behavior remains far from acceptable, test materially different mechanisms across the surfaces allowed by `tunability_policy.md`—for example loss and state weighting, robust-objective choice, REN capacity or shaping, prestabilizer and mixer gains, or training settings. One candidate may change several coupled parameters when they form one coherent, reviewable hypothesis.
3. Once an accepted candidate establishes a promising direction, preserve its gains and refine it with narrower changes. Use single-variable tests or small adjustments when they can resolve a specific uncertainty; if repeated local refinements only exchange settling performance for safety, switch to a different evidence-supported mechanism rather than continuing to nudge the same lever.

---

## 10. Human-in-the-Loop Operation

This campaign runs one candidate at a time under human selection. The agent may form a policy-compliant hypothesis, implement and train the candidate, run the required checks, and package its evidence without requesting approval at every intermediate step unless the proposed change is materially ambiguous or unusually broad. It must never promote a candidate or begin another iteration before the current human-review boundary has been resolved.

### Responsibilities and decision boundaries

- The agent owns candidate proposals, permitted code changes, workflow execution, artifact preservation, neutral evidence presentation, and faithful recording of human feedback.
- The human owns behavioral priorities, the choice between Candidate and Incumbent, requests for more evidence, goal revisions, approval of recurring diagnostics or proxies, recovery decisions for invalid or incomplete runs, and the decision to end the campaign.
- At `awaiting_feedback`, present the completed report and required videos, state relevant artifact facts neutrally, and stop. Scores, costs, guardrails, and diagnostics may support the review but cannot substitute for the human decision.
- Clarify feedback only when ambiguity or contradiction would change the decision or the next safe action. Once feedback is validated, apply it through the decision tooling and resolve every resulting workflow blocker before proceeding.

### Ending the campaign

There is no automatic metric threshold, iteration cap, or no-improvement rule that ends the search. The human decides when to stop. At that point, the run resolved through `artifacts/incumbents/current.json` and its versioned incumbent record is the final human-selected controller.

Held-out testing may be run only after that selection is final. Its results are for final reporting: they must not replace the incumbent or guide further tuning within the completed campaign. Any search resumed after inspecting held-out results must begin as a new campaign.

Run the primary final evaluation on the human-selected incumbent:

```bash
uv run --locked python test.py --experiment crazyflies4_medium --target incumbent
```

Optional post-search diagnostic comparisons may evaluate the best validation-benchmark run or a specifically named archived run:

```bash
uv run --locked python test.py --experiment crazyflies4_medium --target best_by_benchmark
uv run --locked python test.py --experiment crazyflies4_medium --target specific_run --run-id run_NNN
```

Label these diagnostic targets separately. They must not select a new incumbent, and held-out results must not be added to proposals, `results.tsv`, or `search_journal.md`.
