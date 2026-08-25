"""FINAL-ONLY evaluation for the Orcahand grasp-regulation benchmark.

Scores the checkpoint produced by the most recent `train.py` run on a HELD-OUT
seed (different object/target samples and a larger env batch than the
validation eval). This is for monitoring / final reporting ONLY — it must NEVER
be used to decide which controller to keep (that decision uses `val_pose_error`
from train.py). Analogue of ASIA's `test.py`.

Run:
    uv run python test.py
"""

from __future__ import annotations

import json

import prepare
from train import build_agent_cfg
from model import build_controller


def main() -> dict:
    if not prepare.RUN_POINTER.exists():
        raise FileNotFoundError(
            f"No run pointer at {prepare.RUN_POINTER}. Run `python train.py` first."
        )
    pointer = json.loads(prepare.RUN_POINTER.read_text(encoding="utf-8"))
    checkpoint = pointer["checkpoint"]

    env_cfg = prepare.build_env_cfg(build_controller())
    agent_cfg = build_agent_cfg()

    result = prepare.score_checkpoint(
        env_cfg, agent_cfg, checkpoint, prepare.TEST_SEED, prepare.TEST_NUM_ENVS
    )

    print("Held-out test summary")
    print(f"checkpoint      : {checkpoint}")
    # `track_score` is the composite SELECTION metric, `track_rmse` only its first
    # term (score = track_rmse + HOLD_VEL_LAMBDA * hold_vel_rmse).  Printing the
    # rmse alone made the held-out result incomparable with every validation
    # number recorded during a search; both terms are printed now so the held-out
    # composite can be reconstructed.  Evaluation itself is unchanged --
    # score_checkpoint already returned these.
    print(f"test_track_score  : {result['track_score']:.6f}")
    print(f"test_track_rmse   : {result['track_rmse']:.6f}")
    print(f"test_hold_vel_rmse: {result['hold_vel_rmse']:.6f}")
    print(f"test_hold_rmse  : {result['hold_rmse']:.6f}")
    print(f"test_settle_time: {result['settle_time']:.6f}")
    print(f"test_success    : {result['success_rate']:.6f}")
    return result


if __name__ == "__main__":
    main()
