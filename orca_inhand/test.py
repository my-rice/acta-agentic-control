"""FINAL-ONLY evaluation for the Orcahand in-hand reorientation benchmark.

Scores the checkpoint produced by the most recent `train.py` run on a HELD-OUT
seed (different goal/cube samples and a larger env batch than the validation
eval). This is for monitoring / final reporting ONLY — it must NEVER be used to
decide which controller to keep (that decision uses `val_reorient_score` from
train.py).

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
    print(f"checkpoint         : {checkpoint}")
    print(f"test_reorient_score: {result['reorient_score']:.6f}")
    print(f"test_orient_rmse   : {result['orient_rmse']:.6f}")
    print(f"test_hold_err      : {result['hold_err']:.6f}")
    print(f"test_drop_rate     : {result['drop_rate']:.6f}")
    print(f"test_success       : {result['success_rate']:.6f}")
    print(f"test_settle_time   : {result['settle_time']:.6f}")
    return result


if __name__ == "__main__":
    main()
