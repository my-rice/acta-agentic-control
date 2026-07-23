# Agentic AI for Control

An **agentic AI framework for controller tuning**: an LLM coding agent (e.g.
Claude Code / Codex) is given a plain-English description of the control problem, evaluation protocol, and a
fixed metric, it autonomously searches for a better controller. The agent edits
the code, runs training, reads the metric, records the result, commits, and
decides to keep or discard, repeating on its own.

This applies the idea behind
[Andrej Karpathy's autoresearch](https://github.com/karpathy/autoresearch) and
[ASIA](https://github.com/dariopi/ASIA) (autonomous system identification) to
control applications, such as robotic platforms.

## Repository

Each control problem lives in its own **self-contained benchmark folder** with
its own robot model, controller definition, training loop, and agent protocol:

- [`orca/`](./orca) — **Orcahand grasp regulation**: tune a reinforcement-learning
  controller (PPO) for a fixed-base Orcahand that must grasp a small object and
  bring it to a commanded target position, simulated in MuJoCo via
  [`mjlab`](https://github.com/mjlab).
- [`cartpole/`](./cartpole) — **Cartpole swing-up + stabilization**: tune a
  sampling-based MPC (MPPI) that must swing a cart-pole up and hold it upright, in MuJoCo.

## Repository Organization

Every benchmark folder follows the same structure and contains:

| File | Role |
|---|---|
| `prepare.py` | Defines the task (robot, object, command), all fixed constants (seeds, sim config), the training config, and the metric. |
| `model.py` | Defines the controller, e.g. reward shaping, observations, action config, and low-level gains. |
| `train.py` | Runs one simulation experiment. |
| `test.py` | Held-out final evaluation. |
| `PROGRAM.md` | The protocol with the instructions for the autonomous experimentation loop. |

Supporting files: a `<task>_description.md` (the problem statement), a folder `README.md`, `pyproject.toml` + `uv.lock` (dependencies), and the git-untracked runtime logs `results.tsv` and `search_journal.md`.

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

Use your AI agent (e.g. Claude Code or Codex) from inside the selected benchmark folder, with permissions disabled so it can run autonomously. Then start the loop
with the (suggested) prompt in [How to Call the AI Agent](#how-to-call-the-ai-agent),
modifying it if necessary for the specific problem.

When the loop is finished, evaluate on the held-out test set:

```bash
uv run python test.py
```

Review the two runtime outputs:

- `results.tsv` — the validation metric and the controller/modeling choices tried
  at each iteration;
- `search_journal.md` — a plain-English explanation of what was done at each
  iteration, why, and what to try next.

## How to Call the AI Agent

From inside the benchmark folder, give the agent a prompt such as:

> Have a look at `PROGRAM.md` and start a new autonomous experiment cycle. Do the
> setup first, then keep going autonomously following the instructions contained: read the
> metric from `run.log`, apply one experimental change to `model.py` / `train.py`
> per run, commit it, log the result to `results.tsv` and `search_journal.md`,
> and keep or discard based on the validation metric. Keep commentary minimal and
> do not create any loop script — `train.py` must remain a single-run trainer.

## Notes

- Each benchmark folder is independent and self-contained; run and version it on its own.

## Credits

Built on the agentic-research pattern of
[karpathy/autoresearch](https://github.com/karpathy/autoresearch) and
[dariopi/ASIA](https://github.com/dariopi/ASIA).

## License

MIT.
