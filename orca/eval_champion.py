"""Score a SAVED checkpoint on the held-out batch and print the composite.

Final reporting only -- never used to decide which controller to keep.  `test.py`
scores whatever the last `train.py` run left behind; this scores an explicit file,
which is what `best_model/` needs.  Evaluation path, seed and batch are identical
to `test.py`: it is the same `prepare.score_checkpoint` call.

    uv run --no-sync python eval_champion.py best_model/model_399.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import prepare
from train import build_agent_cfg
from model import build_controller


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--json", type=Path, default=Path("champion_heldout.json"))
    args = ap.parse_args()
    if not args.checkpoint.exists():
        raise SystemExit(f"no checkpoint at {args.checkpoint}")

    result = prepare.score_checkpoint(
        prepare.build_env_cfg(build_controller()), build_agent_cfg(),
        str(args.checkpoint), prepare.TEST_SEED, prepare.TEST_NUM_ENVS)

    print("Held-out evaluation of a saved checkpoint")
    print(f"checkpoint        : {args.checkpoint}")
    print(f"test_track_score  : {result['track_score']:.6f}")
    print(f"test_track_rmse   : {result['track_rmse']:.6f}")
    print(f"test_hold_vel_rmse: {result['hold_vel_rmse']:.6f}")
    print(f"test_hold_rmse    : {result['hold_rmse']:.6f}")
    print(f"test_settle_time  : {result['settle_time']:.6f}")
    print(f"test_success      : {result['success_rate']:.6f}")
    args.json.write_text(json.dumps(
        {"checkpoint": str(args.checkpoint),
         **{k: float(v) for k, v in result.items() if isinstance(v, (int, float))}},
        indent=2))
    print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
