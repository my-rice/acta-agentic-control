# ACTA: Autonomous Controller Tuning Agent

Code and experiment records for the paper *Agentic Controller Design from Quantitative and Natural-Language Feedback*.

ACTA is an **agentic framework for controller tuning**: an LLM coding agent (e.g. Claude Code or Codex) edits a controller's implementation, synthesizes and evaluates it in closed loop, records the result, and keeps or discards the change. The desired behaviour is given either as a scalar validation metric (*quantitative* tuning) or as plain-language feedback from a human operator (*qualitative* tuning). The task, the evaluation pipeline and the held-out test stay frozen, out of the agent's reach.
Each benchmark's `PROGRAM.md` defines the exact loop, including whether the agent runs fully autonomously or pauses for human feedback at each iteration, and is authoritative over this README.

This applies the idea behind [Andrej Karpathy's autoresearch](https://github.com/karpathy/autoresearch) and [ASIA](https://github.com/dariopi/ASIA) (autonomous system identification) to control applications, such as robotic platforms.

## Benchmarks

Each control problem lives in its own **self-contained benchmark folder** with its own robot model, controller definition, training loop, and agent protocol.

Case studies in the paper:

- [`orca_inhand/`](./orca_inhand): **Orcahand in-hand reorientation**: tune a reinforcement-learning controller (PPO) for a fixed, palm-up Orcahand that must rotate a held cube to target yaw angles without dropping it, in MuJoCo via [`mjlab`](https://github.com/mujocolab/mjlab). Quantitative tuning, run both autonomously and with a human in the loop, and compared with random search and Bayesian optimization ([`baselines/`](./baselines)).
- [`carla_overtake/`](./carla_overtake): **Overtaking in CARLA**: tune a path planner and an MPC from a driver's plain-English feedback. Qualitative tuning.
- [`nanodrone/`](./nanodrone): **Multi-quadrotor crossing**: tune a REN-based neural controller for four Crazyflie quadrotors from an operator's free-form feedback on paired evidence. Qualitative tuning.

Additional benchmarks (simpler tasks, not reported in the paper):

- [`cartpole/`](./cartpole): **Cartpole swing-up + stabilization**: tune a sampling-based MPC (MPPI) that must swing a cart-pole up and hold it upright, in MuJoCo.
- [`orca/`](./orca): **Orcahand grasp regulation**: tune a PPO controller for a fixed-base Orcahand that must grasp a small object and bring it to a commanded target position.

Other folders:

- [`baselines/`](./baselines): random search and TPE sweeps used as the parametric-search reference.
- [`paper/`](./paper): scripts and pointers that reproduce every figure and table of the paper.

## Experiment branches

`master` holds the benchmarks at their initial (baseline) configuration. Each tuning campaign runs on its own branch, where every candidate is one commit and `results.tsv` / `search_journal.md` record the outcome, so the branch is the full audit trail of the search.

| Branch | Campaign |
|---|---|
| `orca_inhand_auto/exp01` | `orca_inhand`, autonomous (paper §5.1.1) |
| `orca_inhand_tuning/exp04` | `orca_inhand`, human-in-the-loop (paper §5.1.2) |
| `baselines/exp01` | random search and TPE sweeps (paper §5.1.1) |
| `carla_overtake/paper/fast` | `carla_overtake`, fast driver (paper §5.2) |
| `carla_overtake/paper/cautious` | `carla_overtake`, cautious driver (paper §5.2) |
| `carla_overtake/pref/*` | further `carla_overtake` sessions with different driver preferences |
| `nanodrone_tuning/exp01` | `nanodrone`, human-guided (paper §5.3) |
| `cartpole_tuning/exp02` | `cartpole` (not in the paper) |
| `orca_tracking_tuning/exp03` | `orca` grasp regulation (not in the paper) |

Earlier development campaigns are kept as `archive/*` tags (`git tag -l 'archive/*'`).

## Repository Organization

The `cartpole`, `orca` and `orca_inhand` folders follow the same structure (`carla_overtake` and `nanodrone` have their own README describing their layout):

| File | Role |
|---|---|
| `prepare.py` | Defines the task (robot, object, command), all fixed constants (seeds, sim config), the training config, and the metric. |
| `model.py` | Defines the controller, e.g. reward shaping, observations, action config, and low-level gains. |
| `train.py` | Runs one simulation experiment. |
| `test.py` | Held-out final evaluation. |
| `PROGRAM.md` | The authoritative document: the task description, the metric, what is frozen vs. free, and the instructions for the experimentation loop. |
| `view_policy.py` | Viewing utility: live viewer, or the headless mp4 rendered at every iteration. |

Supporting files: a folder `README.md`, `pyproject.toml` + `uv.lock` (dependencies), and the per-experiment records `results.tsv`, `search_journal.md` and `videos/`.

## Typical Workflow

Install [uv](https://docs.astral.sh/uv/) if it is not already available, following the official documentation.

Move into the benchmark folder you want to run, for example:

```bash
cd cartpole
```

Sync the project environment:

```bash
uv sync
```

Run a one-shot pass to verify that the setup is working:

```bash
uv run python train.py
```

Specify your autonomous experimentation loop in plain English in the the folder's local `PROGRAM.md`.

Use your AI agent (e.g. Claude Code or Codex) from inside the selected benchmark folder. Read that folder's `PROGRAM.md` first: it is authoritative and defines the loop, including whether the agent runs autonomously or **pauses for your feedback at each iteration** (some benchmarks, such as `orca_inhand`, are human-in-the-loop and must stop after every iteration). 
Set the agent's permissions accordingly.
Then start it with the (suggested) prompt in [How to Call the AI Agent](#how-to-call-the-ai-agent), modifying it if necessary for the specific problem.

When the loop is finished, evaluate on the held-out test set:

```bash
uv run python test.py
```

Review the three experiment records:

- `results.tsv`: the validation metric and the controller/modeling choices tried at each iteration;
- `search_journal.md`: a plain-English explanation of what was done at each iteration, why, and what to try next;
- `videos/`: one mp4 per iteration, starting from `iter_00_baseline.mp4` (the default configuration). 
All of them are rendered from the same evaluation seed and camera, so playing them in order shows qualitatively how the behavior improved over the search, which the metric alone cannot convey.

## How to Call the AI Agent

From inside the benchmark folder, give the agent a prompt such as:

> Read `PROGRAM.md` and start a new experiment cycle, following its loop exactly. Follow the instructions contained in `PROGRAM.md`. Do the setup first, then per run apply one experimental change to `model.py` / `train.py`, run training, read the metric from `run.log`, commit the change, record this iteration's video into `videos/`, log the result to `results.tsv` and `search_journal.md`, and keep or discard based on the validation metric. Keep commentary minimal and do not create any loop script: `train.py` must remain a single-run trainer.

For a human-in-the-loop benchmark, the agent should complete the setup, run the baseline, present the result, and then **stop and wait** for the user feedback before choosing and running the next change.

## Notes

- Each benchmark folder is independent and self-contained; run and version it on its own.

## Credits

Built on the agentic-research pattern of [karpathy/autoresearch](https://github.com/karpathy/autoresearch) and [dariopi/ASIA](https://github.com/dariopi/ASIA).

## License

MIT.
