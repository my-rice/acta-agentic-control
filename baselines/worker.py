"""Run ONE baseline trial, in the task's own venv, in a fresh process.

Invoked by baselines.py as

    <task>/.venv/bin/python baselines/worker.py <spec.json>

with cwd = the task directory, because `prepare`, `model` and `train` are
top-level modules there.  Reads the spec, applies the sampled parameters to live
objects (never by editing source), runs the same path `train.py` runs, and writes
the metrics to `out.json`.

Two things are deliberately NOT done:
  * `train.main()` is never called -- it permanently mutates `prepare.SEED` and
    writes `checkpoints/last_run.json`, which `test.py` and `record_video.py` read.
  * `prepare.make_log_dir()` is never called -- it hardcodes `<task>/logs/`, and
    baseline artifacts must stay under `baselines/results/`.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path


def apply_phase1(params: dict, space: dict, model, train) -> None:
    """Module-level values, applied BEFORE build_controller()/build_agent_cfg().

    All three are dereferenced inside those functions, so pre-mutation is what
    reaches the controller.
    """
    for name, value in params.items():
        target = space[name]["target"]
        kind = target[0]
        if kind == "config_pars":
            train.config_pars[target[1]] = value
        elif kind == "model_attr":
            if not hasattr(model, target[1]):
                raise AttributeError(f"model has no attribute {target[1]!r}")
            setattr(model, target[1], value)
        elif kind == "params":            # cartpole: MPPIController snapshots dict(PARAMS)
            if target[1] not in model.PARAMS:
                raise KeyError(f"model.PARAMS has no key {target[1]!r}")
            model.PARAMS[target[1]] = value


def apply_phase2(params: dict, space: dict, controller: dict) -> None:
    """Mutations on the dict returned by build_controller(), before build_env_cfg().

    Every cfg object in that dict is an unfrozen dataclass and build_env_cfg
    assigns the same objects onto the env cfg (the deepcopy happens later, inside
    train_once), so these land.
    """
    for name, value in params.items():
        target = space[name]["target"]
        kind = target[0]
        if kind == "reward_weight":
            controller["rewards"][target[1]].weight = value
        elif kind == "reward_param":
            controller["rewards"][target[1]].params[target[2]] = value
        elif kind == "obs_noise":
            term = controller["observations"][target[1]].terms[target[2]]
            # Replace rather than mutate: NoiseCfg memoises a tensor per device on
            # first use, so an in-place edit can be silently ignored.
            term.noise = type(term.noise)(n_min=-abs(value), n_max=abs(value))
        elif kind == "actuator_attr":
            setattr(controller["actuators"][target[1]], target[2], value)


def run_ppo(spec: dict) -> dict:
    import prepare
    import train
    import model

    params, space = spec["params"], spec["space"]
    allowed = (prepare.SEED,) + tuple(prepare.CONFIRM_SEEDS)
    if spec["seed"] not in allowed:
        raise ValueError(f"seed {spec['seed']} is not in the allowed set {allowed}")

    apply_phase1(params, space, model, train)
    controller = model.build_controller()
    apply_phase2(params, space, controller)

    env_cfg = prepare.build_env_cfg(controller)
    agent_cfg = train.build_agent_cfg()
    # train_once overrides seed/num_envs/num_steps/max_iterations but not
    # save_interval.  Raising it suppresses the 8 intermediate checkpoints
    # (~40 MB/run) while the unconditional final save still writes the last one --
    # BUT only use it if it is verified inert: mjlab exports ONNX on save, and a
    # tracing forward pass would perturb the RNG stream and change training.
    # spec["save_interval"] = null keeps the stock value.
    if spec.get("save_interval") is not None:
        agent_cfg.save_interval = spec["save_interval"]

    prepare.SEED = spec["seed"]          # train_once reads the module global
    ckpt = prepare.train_once(env_cfg, agent_cfg, spec["log_dir"])
    metrics = prepare.score_checkpoint(env_cfg, agent_cfg, ckpt,
                                       prepare.EVAL_SEED, prepare.EVAL_NUM_ENVS)
    return {"metrics": dict(metrics), "checkpoint": str(ckpt)}


def run_ppo_test(spec: dict) -> dict:
    """Score an existing checkpoint on the HELD-OUT batch.

    Replicates what `test.py` does without importing it: test.py rebuilds env_cfg
    from the current `model.py`, which for a baseline candidate is the wrong
    config, and it is frozen so it cannot be parameterised.
    """
    import prepare
    import train
    import model

    apply_phase1(spec["params"], spec["space"], model, train)
    controller = model.build_controller()
    apply_phase2(spec["params"], spec["space"], controller)
    env_cfg = prepare.build_env_cfg(controller)
    agent_cfg = train.build_agent_cfg()
    metrics = prepare.score_checkpoint(env_cfg, agent_cfg, spec["checkpoint"],
                                       prepare.TEST_SEED, prepare.TEST_NUM_ENVS)
    return {"metrics": dict(metrics), "checkpoint": spec["checkpoint"]}


def run_cartpole_test(spec: dict) -> dict:
    """Re-score the champion on the held-out ICs (TEST_IC_SEED, N_TEST_ICS)."""
    import prepare
    import model

    apply_phase1(spec["params"], spec["space"], model, None)
    ics = prepare.build_ics(prepare.TEST_IC_SEED, prepare.N_TEST_ICS)
    metrics = prepare.score_controller(model.build_controller, ics, prepare.MPPI_BASE_SEED)
    return {"metrics": dict(metrics), "checkpoint": None}


def run_cartpole(spec: dict) -> dict:
    import prepare
    import model

    apply_phase1(spec["params"], spec["space"], model, None)
    ics = prepare.build_ics(prepare.IC_SEED, prepare.N_VAL_ICS)
    metrics = prepare.score_controller(model.build_controller, ics, prepare.MPPI_BASE_SEED)
    return {"metrics": dict(metrics), "checkpoint": None}


def main() -> int:
    spec = json.loads(Path(sys.argv[1]).read_text())
    sys.path.insert(0, os.getcwd())      # prepare/model/train are top-level modules
    out = {"status": "fail", "metrics": {}, "error": None, "traceback": None}
    t0 = time.time()
    try:
        cart, test = spec["task"] == "cartpole", spec.get("mode") == "test"
        runner = {(True, False): run_cartpole, (True, True): run_cartpole_test,
                  (False, False): run_ppo, (False, True): run_ppo_test}[(cart, test)]
        out.update(runner(spec))
        out["status"] = "ok"
    except BaseException as exc:                       # noqa: BLE001 -- record everything
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()
        print(out["traceback"], file=sys.stderr, flush=True)
    finally:
        out["wall_s"] = round(time.time() - t0, 1)
        Path(spec["out_json"]).write_text(json.dumps(out, indent=2, default=str))
    return 0 if out["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
