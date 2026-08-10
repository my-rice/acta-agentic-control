# Cartpole Swing-Up with MPPI

An application of the "agentic AI research loop" framework to classical control.

## Task

A minimal standalone MuJoCo cart-pole model starts with the pole hanging down and must swing it up and
stabilize it upright, cart near centre, for the final 2 s of a 10 s episode, 
controlled by MPPI. Full description, protocol, and rules in
[PROGRAM.md](./PROGRAM.md).

![alt text](./assets/images/image.png)

**Metric.** Maximize `val_success_rate`, that is the fraction of 20 fixed initial
conditions held upright within a range of [-0.05, 0.05] rad and near centre [-0.5, 0.5] m for the final 2 s of
the 10 s episode. A run counts only if `val_feasible`: mean planning time per step is less than or equal to 20 ms. The
agent's goal is to maximize `val_success_rate` while keeping `val_feasible` true.

## Files

| File | Role | Editable by the agent |
|---|---|---|
| [prepare.py](./prepare.py) | Fixed constants, initial conditions, and the ground-truth scorer | No |
| [assets/cartpole/](./assets/cartpole/) | Vendored standalone cart-pole model | No |
| [model.py](./model.py) | The controller: `PARAMS` + MPPI logic + cost form | Yes |
| [train.py](./train.py) | Single-run driver (scores `PARAMS` on the validation ICs) | No |
| [test.py](./test.py) | Held-out final evaluation (never used to decide) | No |
| [view_policy.py](./view_policy.py) | Live viewer / offline mp4 of the controller | No (utility) |
| [PROGRAM.md](./PROGRAM.md) | The task description and the autonomous-loop protocol the agent follows | — |

The experiment records (`results.tsv`, `search_journal.md`) and the
per-iteration `videos/` are tracked by Git and committed with each experiment.
`run.log` and `checkpoints/` stay git-untracked.

## Setup

Set up the project environment and install the dependencies:

```bash
uv sync

uv run python train.py
```

Record a video of the current controller (headless):

```bash
MUJOCO_GL=egl uv run python view_policy.py --render videos/iter_00_baseline.mp4
```

Run the held-out evaluation with a viewer to visualize the final controller:

```bash
uv run python test.py --viewer
```
