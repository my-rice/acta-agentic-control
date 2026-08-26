"""FINAL-ONLY evaluation for the cartpole swing-up + stabilization benchmark.

Scores the current `model.PARAMS` on a HELD-OUT batch of initial conditions
(different seed and a larger set than the validation batch). This is for
monitoring / final reporting ONLY — it must NEVER be used to decide which
controller to keep (that decision uses `val_cartpole_score` from train.py, subject
to feasibility). Analogue of ASIA's / orca's `test.py`.

Run:
    uv run python test.py             # headless held-out scoring
    uv run python test.py --viewer    # watch the controller live on the test ICs
"""

from __future__ import annotations

import argparse

import prepare
from model import build_controller


def main() -> dict | None:
    parser = argparse.ArgumentParser(description="Held-out evaluation of the cartpole controller.")
    parser.add_argument("--viewer", action="store_true",
                        help="Watch the controller run closed-loop in a live viewer (inspection only).")
    args = parser.parse_args()

    ics = prepare.build_ics(prepare.TEST_IC_SEED, prepare.N_TEST_ICS)

    if args.viewer:
        prepare.rollout_with_viewer(build_controller, ics, prepare.MPPI_BASE_SEED)
        return None

    result = prepare.score_controller(build_controller, ics, prepare.MPPI_BASE_SEED)

    print("Held-out test summary")
    print(f"test_cartpole_score  : {result['cartpole_score']:.4f}")
    print(f"test_success_rate    : {result['success_rate']:.4f}")
    print(f"test_feasible        : {result['feasible']}")
    print(f"test_mean_cost       : {result['mean_cost']:.4f}")
    print(f"test_time_to_upright : {result['mean_time_to_upright']:.4f}")
    print(f"test_plan_time_ms    : {result['mean_plan_time_ms']:.3f} "
          f"(budget {result['control_period_ms']:.1f} ms)")
    return result


if __name__ == "__main__":
    main()
