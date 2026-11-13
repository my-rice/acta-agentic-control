# Multi-Quadrotor Crossing with a REN Controller (Human-Guided)

An application of the "agentic AI research loop" framework to learning-based multi-robot control, where **candidates are selected by a human operator** rather than by a scalar metric.

## Task

Four Bitcraze Crazyflie 2.0 quadrotors, simulated in MuJoCo/MJX, start on both sides of a bounded 3D room and must cross it to specifc target positions on the opposite side. Along the way they must avoid each other, six floating ellipsoidal hazards, and three box pillars, and stay inside the room boundaries. Each episode lasts 9 s.

The controller is a fixed performance-boosting IMC-REN controller: a recurrent equilibrium network adds a correction to a fixed quadrotor position prestabilizer. It is trained in JAX by backpropagating a robust rollout cost through the simulated closed loop. The agent has no need to edit code directly: it tunes the parameters in `config/candidate_config.yaml` (loss and state weights, robust objective, REN size and shaping, prestabilizer and mixer gains, optimizer settings) within the limits of [tunability_policy.md](./tunability_policy.md). Full description, protocol, and rules are in [PROGRAM.md](./PROGRAM.md) (the contract).

**Metrics.** This is a *qualitative* tuning benchmark, **no metric decides acceptance**. Each candidate is trained on one fold and validated on 3 × 80 rollouts from fixed validation seeds. The human operator then compares it with the incumbent on paired evidence: the same initial states and disturbances, statistics, plots and videos. The tooling reports these frozen physical diagnostics, all read off the simulated trajectories and independent of the candidate's loss weights:

- `val_benchmark_score` (lower is better): a fixed weighted sum of non-finite rollouts, inter-drone collisions, ellipsoid and pillar violations, negative obstacle margins, time to goal, and final goal distance (mean and max). It is logged as diagnostic evidence only, it is not used by the agent to accept/reject candidates.
- **Settling**: the percentage of episodes in which all four drones end within 0.12 m of their targets and stay there, plus the median settling time (capped at 9 s).
- **Violations**: the time steps in which two drones are closer than 0.1125 m, a drone's center lies inside an ellipsoid, or a drone enters a pillar enlarged by its radius plus a 0.012 m clearance.
- **Safe success**: the percentage of episodes that settle with zero violations and never leave the room.
- **Effort**: the policy command effort, the RMS rotor-thrust deviation from hover, and the rotor-thrust rate.

`val_mean_cost` uses the candidate's own loss weights, so it is not comparable across candidates once the weights change.

## Human-in-the-loop

Each iteration is driven by the workflow gate `campaign/workflow.py`, which reports blockers and the next safe command. The agent:

1. writes a proposal (behavioral issue, relevant feedback, hypothesis, change, expected effects, possible regressions), commits the candidate config, and trains exactly one run;
2. checks the guardrails (archive validity, finite outputs, control bounds), then packages a paired Candidate vs. Incumbent review: `report.md`, plots, and videos of deterministically selected examples;
3. stops and waits for the operator's free-form feedback, stores it verbatim alongside a structured record, and applies the decision: `accept`, `reject`, `mixed`, or `needs_more_evidence`. Goal updates and requests for new recurring evidence are recorded through dedicated commands.

Only an `accept` replaces the incumbent. `reject`, `mixed`keep the current incumbent and help the agent making conclusions about the configuration that was run; they do not automatically invalidate proposals with similar hypotheses or parameter changes.

There is no iteration cap: the operator decides when the campaign ends, and only then is the held-out test run.

## Files

| File                                                                                                              | Role                                                                    | Editable by the agent                                     |
| ----------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- | --------------------------------------------------------- |
| [config/candidate_config.yaml](./config/candidate_config.yaml)                                                     | The candidate: controller, loss, and training parameters                | Yes, within [tunability_policy.md](./tunability_policy.md) |
| [config/goals.yaml](./config/goals.yaml)                                                                           | Current behavioral goals (reset from `goals.initial.yaml`)            | Only through the goal-update tooling                      |
| [prepare.py](./prepare.py), [config/qualitative_config.yaml](./config/qualitative_config.yaml), [assets/](./assets/) | Frozen task: plant, scene, seeds, protocol, benchmark score             | No                                                        |
| [model.py](./model.py), [src/](./src/)                                                                              | Frozen controller family, MJX rollout, losses, training, and evaluation | No                                                        |
| [train.py](./train.py)                                                                                             | Single-run trainer: trains, validates, archives, applies guardrails     | No                                                        |
| [campaign/](./campaign/)                                                                                           | Workflow gate, evidence packaging, feedback, and decision tooling       | No                                                        |
| [test.py](./test.py)                                                                                               | Held-out final evaluation (never used to decide)                        | No                                                        |
| [PROGRAM.md](./PROGRAM.md), [tunability_policy.md](./tunability_policy.md)                                          | The protocol and the frozen/tunable boundary                            | No                                                        |

The campaign records (`results.tsv`, `search_journal.md`) and the compact run archives are tracked by Git and committed after each decision. These archives include each run's proposal, guardrails, summaries, review report and manifest, feedback and decision events, checkpoints, and the incumbent pointer in `artifacts/incumbents/`. Plots, videos, logs, and raw evaluation arrays under `artifacts/` stay untracked.

## Setup

Requires Python 3.12 and, for training, a CUDA 12 GPU. Install the CPU environment, used for preparation, evidence, and evaluation:

```bash
uv sync --locked --python 3.12
```

Install the separate GPU environment used for training:

```bash
UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --locked --python 3.12 --extra cuda12
```

Headless video rendering needs an OpenGL backend: `MUJOCO_GL=egl` with a working GPU driver, or `MUJOCO_GL=osmesa` after `sudo apt-get install libosmesa6`.

Initialize fresh campaign state and check that the baseline can run:

```bash
uv run --locked python prepare.py --experiment crazyflies4_medium
uv run --locked python -m campaign.initialize_baseline --experiment crazyflies4_medium --check-ready
```

## Run

Ask the workflow gate for the campaign state and the next safe command:

```bash
uv run --locked python -m campaign.workflow --experiment crazyflies4_medium --status
```

Train one run (the baseline `run_000` first, then one candidate per iteration):

```bash
env XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.70 UV_PROJECT_ENVIRONMENT=.venv-gpu uv run --locked --extra cuda12 python train.py --experiment crazyflies4_medium
```

Training fails rather than silently falling back to CPU. For a deliberate CPU debug run, set `ACTA_TRAINING_PLATFORM=cpu`. The full per-iteration command sequence (promotion, review packaging, feedback, decision) is in [PROGRAM.md](./PROGRAM.md).

**After** the operator ends the campaign, evaluate the human-selected incumbent on the held-out set (reporting only). This may be done by the agent or by operator, as decided by the latter:

```bash
uv run --locked python test.py --experiment crazyflies4_medium --target incumbent
```
