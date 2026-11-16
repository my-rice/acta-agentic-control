# Program — rules for a preference-tuning loop

The ASIA-style `PROGRAM.md`: the rules of a tuning loop, for you or for an AI
coding agent (Claude Code, Codex) that you ask to run one. The LLM that
proposes parameters is a separate API call inside `train.py`; its
instructions are `agent_prompt.md`, not this file. Human instructions are in
`README.md`.

## Goal

Tune the fixed path planner + MPC (`stack/`) to a human's driving preference,
by changing only the 21 bounded parameters in `params/`. A round is **kept**
when the car reaches the finish without contact, otherwise **reverted**.
Pace, comfort and solver feasibility are measured, not gated: the human
judges whether the preference was met.

## Files

- Read-only: `prepare.py`, `model.py`, `train.py`, `test.py`, `agent.py`,
  `agent_prompt.md`, `stack/`.
- Written only by `train.py` / `test.py` / the app: `params/`, `results.tsv`,
  `journal.md`, `memory.md`, `retained.json`, `records/`, `test_results.tsv`.
- `manifest.json` stores hashes of the read-only files; `train.py` warns if
  they change.

## Branches

- `main`: baseline parameters + baseline run (iteration 0). No tuning here.
- `pref/<name>`: one loop, created from `main`, one commit per round.

## Setting up a loop

1. On `main`, `results.tsv` must contain the `baseline` row. If not, run
   `uv run train.py --baseline`.
2. Agree on a branch name with the user, then run
   `git switch -c pref/<name> main`. The branch must not exist yet.
3. Check that `git status` shows `params/` clean.

## The loop

- One round = one call: `uv run train.py --feedback "<sentence>"`, or
  `uv run train.py --script <persona>` for a fixed sentence from
  `feedback_scripts.json`.
- Use the human's own words. Do not name parameters on their behalf.
- Accept the proposal; the keep/revert rule decides.
- After a revert, give the same sentence again.
- Never edit `params/` by hand on a loop branch.
- Stop when the human is satisfied (or at the end of the script).
- Then, optionally, run `uv run test.py` once.

## Rules for an AI coding agent

- Modify no files yourself. Only `uv run train.py ...` and `uv run test.py`
  write, and they commit their own outputs.
- Run one round at a time and wait for it to finish (a CARLA episode takes
  minutes).
- Report one line per round: iteration, keep/revert, parameter changes.
- Stop and report on a non-operational baseline, or if a round fails twice
  (`agent_failed` / `episode_failed`).
