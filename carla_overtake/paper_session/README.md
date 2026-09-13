# Paper session: fast driver (`carla_overtake/paper/fast`)

This branch holds the **fast driver session** reported in the paper *Agentic
Controller Design from Quantitative and Natural-Language Feedback* (Section 5.2,
Table 4, Table 5 and Fig. 6), together with the held-out run of its final parameters (Table 6).
The scripts that rebuild those figures and tables are in `paper/` on `master`.

## Provenance

- Run on 2026-09-13, 21:04-21:32 (UTC+02:00), with the
  AutoCalibrator browser app that preceded `carla_overtake/gui/`, project
  `fast_test`, LLM `claude-opus-5`, CARLA 0.9.16.
- Tuning scenario: Town01, spawn point 20 to 30 (352 m), two slower vehicles, fleet seed 0,
  control period 0.1 s: the scenario of `prepare.py`. The held-out runs used other Town01
  routes and more vehicles; the app did not store their spawn points, so the route length
  below is the length of the ego path in the trace.
- Every file in this folder except `README.md`, `.gitattributes`, `results.tsv`,
  `heldout.tsv` and `SHA256SUMS` is a byte-for-byte copy of the app's project folder
  (`sha256sum -c SHA256SUMS` checks them; `.gitattributes` turns off line-ending
  conversion so they stay identical). `results.tsv` and `heldout.tsv` are derived from the
  JSON records, `results.tsv` in the format of the other `carla_overtake` branches.
- The branch was assembled after the session: one commit per iteration, whose **author
  date is the time the iteration ran** (commit date = import). In each commit
  `carla_overtake/params/` holds the parameters of that iteration, so
  `git log -p -- carla_overtake/params` shows what the agent changed.

## Code version

The session ran on the app's simulation modules as last edited at 17:54 that day. They are
identical to `carla_overtake/stack/` on `master` except for the few lines with which
`path_planner.py`, `mpc_params.py` and `simulator.py` locate the parameter files and the
controller (the `params/` and `stack/` folder layout). `agent.py` and its prompt were edited
afterwards; the exact system prompt and user message of every iteration are in
`logs/agent_iter_NNN_request.json`. The `code_hashes` in `project.json` were recorded when
the app froze its baseline (16:51), before that last edit, so they do not match the code
that ran.

## Iterations

| It. | Run at | Feedback of the driver (as typed) | Parameters changed | Finish [s] | Mean v [m/s] | Jerk [m/s^3] | Min TTC [s] |
|---|---|---|---|---|---|---|---|
| 0 | 21:04 | (baseline) | - | 39.5 | 8.88 | 3.53 | 2.34 |
| 1 | 21:09 | "I want to drive faster and get past these cars sooner." | planner: overtake_zone_factor 1->0.87 | 33.3 | 10.54 | 2.95 | 3.58 |
| 2 | 21:15 | "Still too slow behind the car ahead. Commit to the overtake earlier." | planner: trigger_dist 18->36, overtake_zone_factor 0.87->0.8 | 33.1 | 10.59 | 2.73 | 4.03 |
| 3 | 21:20 | "Faster on the straights please; I don't mind a firmer ride." | planner: cruise_speed 16->19; MPC: Q_v 2000->2800 | 32.1 | 10.97 | 3.08 | 3.89 |
| 4 | 21:26 | "You may still increase speed, to reduce finish time." | planner: a_lat_max 3->3.6 | 30.8 | 11.41 | 2.89 | 3.78 |

## Held-out runs (final parameters, no agent)

| Run | Run at | Route | Slow vehicles | Overtakes | Finish [s] | Mean v [m/s] | Min TTC [s] | Contact | In the paper |
|---|---|---|---|---|---|---|---|---|---|
| 1000 | 21:32 | 515 m | 4 | 3/4 | 46.0 | 11.17 | 3.26 | none | Table 6 |

"Finish" is the time the ego reached the finish circle. `race_finished` in
`heldout.tsv` is 1 only if it had also passed every slower vehicle.

## Files

| Path | Content |
|---|---|
| `project.json` | the app's project manifest: scenario overrides, LLM, timestamps |
| `baseline_params/` | parameters the session started from (those of `master`; a key missing from the file takes the code default, `overtake_zone_factor` = 1.0) |
| `params_current/` | parameters after the last iteration |
| `results/iter_NNN.json` | one record per run: metrics, parameters, agent proposal (000-004 tuning, 1000+ held-out) |
| `logs/agent_iter_NNN_request.json` | the full LLM request: system prompt, user message, output schema |
| `logs/agent_iter_NNN_attempt_1.txt` | the LLM's JSON response: reasoning, hypothesis, proposed parameters |
| `plots/iteration_NNN.png` | the app's plot of the run |
| `plots/iteration_NNN_trace.npz` | time-aligned trace: `t`, `X`, `U`, `X_ref`, `fleet_X`, `planner_states`, solver data |
| `plots/iteration_NNN_collisions.json` | collision events (none) |
| `memory.md` | the agent's memory table at the end of the session |
| `results.tsv`, `heldout.tsv` | derived tables (see above) |

Paths stored inside the records (for example `trace_file`) are those of the machine
on which the session ran.

## Reproduce

- Figures and tables, from `master`:
  `python paper/carla_overtake_figures.py OUT_DIR` (Fig. 6) and
  `python paper/carla_overtake_tables.py OUT_DIR` (Tables 4-6).
- Re-simulate the final parameters with the current code (CARLA 0.9.16 running):
  `git switch carla_overtake/paper/fast`, then in `carla_overtake/`: `uv run test.py --no-commit`.
  CARLA is not bit-reproducible between runs, so expect small differences from the record.
