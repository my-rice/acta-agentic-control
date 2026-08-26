from __future__ import annotations

import json

import prepare
from model import PARAMS, build_controller


def main() -> dict:
    print("New Run started")

    ics = prepare.build_ics(prepare.IC_SEED, prepare.N_VAL_ICS)
    result = prepare.score_controller(build_controller, ics, prepare.MPPI_BASE_SEED)

    prepare.RUN_POINTER.parent.mkdir(parents=True, exist_ok=True)
    prepare.RUN_POINTER.write_text(
        json.dumps({"params": PARAMS, "val": result}, indent=2),
        encoding="utf-8",
    )

    print("")
    print("Cross-validation summary (frozen validation ICs)")
    print(f"val_cartpole_score   : {result['cartpole_score']:.4f}")    # <- selection metric, SECONDS (minimize)
    print(f"val_feasible         : {result['feasible']}")              # keep ONLY if True
    print(f"val_success_rate     : {result['success_rate']:.4f}")      # report
    print(f"val_mean_cost        : {result['mean_cost']:.4f}")         # report (term of the score)
    print(f"val_time_to_upright  : {result['mean_time_to_upright']:.4f}")  # report
    print(f"val_plan_time_ms     : {result['mean_plan_time_ms']:.3f} "
          f"(budget {result['control_period_ms']:.1f} ms)")
    return result


if __name__ == "__main__":
    main()
