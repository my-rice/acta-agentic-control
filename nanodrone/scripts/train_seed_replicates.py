"""Train and evaluate extra training-seed replicates of the paper controllers.

Run from nanodrone. Each replicate retrains one archived candidate (rounds 0, 7
and 12) with the same candidate, protocol and 2 h budget as the campaign run;
only the training seed changes (101 in the campaign; 102 and 103 here).

  check   compare the configuration rebuilt by the current code with the archive
  train   train missing replicates on the GPU, one process per replicate
          (use .venv-gpu with the cuda12 extra, as for train.py)
  record  evaluate every replicate on the paper's validation, held-out and
          sensitivity jobs on CPU and write their references into
          config/paper_reproduction.json for scripts/reproduce_paper.py

Replicates are archived in artifacts/seed_replicates/run_NNN/train_seed_S/ with
the same files as a campaign fold. The campaign records are never modified.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK))

RUNS = ("run_000", "run_007", "run_012")
TRAIN_SEEDS = (102, 103)
ARCHIVED_FILES = ("controller.eqx", "controller.eqx.meta.json", "fold_result.json",
                  "system_config.json", "training_progress.json")
# Keys that name machine-, run- or attempt-specific locations rather than settings.
LOCATION_KEYS = {"base_path", "checkpoint_path", "eval_path", "log_dir", "generated_config_dir",
                 "launch_environment", "xml_path", "base_system_config_path", "system_config_path",
                 "save_path", "progress_path", "learning_curve_path"}


def read_json(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def replicate_dir(run, seed):
    return TASK / "artifacts/seed_replicates" / run / f"train_seed_{seed}"


def replicate_key(run, seed):
    return f"{run}/train_seed_{seed}"


def archived_setup(run, seed):
    """Rebuild the campaign run's candidate, protocol and fold, changing only the training seed."""
    import prepare
    from campaign.candidate_schema import ALLOWED_CONTROLLER_INPUTS, validate_candidate_config
    from campaign.utils import resolve_cli_config_path

    archive = TASK / "artifacts/runs" / run
    candidate = read_json(archive / "candidate.json")
    # Archived candidates may name controller inputs this system does not have; they never reached
    # the controller, which check() confirms on the system config.
    for field in ("controller_input_scales", "controller_input_clips"):
        candidate[field] = {key: value for key, value in candidate[field].items()
                            if key in ALLOWED_CONTROLLER_INPUTS}
    validate_candidate_config(candidate)
    general_config = prepare.build_config_pars_general(resolve_cli_config_path(experiment=None, config=None))
    protocol = read_json(archive / "protocol.json")
    rebuilt = json.loads(json.dumps(general_config))
    # The guarded-key list only names what the campaign protected; the values themselves are compared.
    for key in sorted((set(protocol) | set(rebuilt)) - LOCATION_KEYS - {"immutable_protocol_keys"}):
        require(protocol.get(key) == rebuilt.get(key), f"{run}: protocol differs from the archive: {key}")
    [fold] = [prepare.FoldSpec.from_config(fold) for fold in protocol["folds"]]
    require(fold.train_seed == 101 and seed != fold.train_seed, f"{run}: unexpected training seed")
    return candidate, general_config, prepare.FoldSpec(fold.name, int(seed), fold.validation_seeds)


def check(run, seed):
    """Require that the current code rebuilds the archived system and training configuration."""
    from model import apply_candidate_to_system_config, train_config_kwargs

    candidate, general_config, fold = archived_setup(run, seed)
    archive = TASK / "artifacts/runs" / run / "folds" / fold.name
    base = read_json(general_config["base_system_config_path"])
    require(apply_candidate_to_system_config(base, candidate) == read_json(archive / "system_config.json"),
            f"{run}: generated system config differs from the archive")
    archived = read_json(archive / "controller.eqx.meta.json")["train_config"]
    rebuilt = train_config_kwargs(candidate=candidate, general_config=general_config, fold=fold,
                                  system_config_path="", save_path="")
    require(archived["seed"] == 101 and rebuilt["seed"] == seed, f"{run}: unexpected training seed")
    for key, value in rebuilt.items():
        if key not in LOCATION_KEYS | {"seed"}:
            require(value == archived[key], f"{run}: training setting differs from the archive: {key}")
    print(f"{replicate_key(run, seed)}: candidate, protocol, system config and training settings "
          f"match {run}; training seed {fold.train_seed} instead of 101.", flush=True)


def train(run, seed):
    from campaign.fold_runner import train_one_fold
    from campaign.runtime import configure_training_environment, load_pbc_train_module, training_environment_log_line
    from campaign.utils import atomic_write_json
    from src.paper_metrics import checkpoint_sha256, pool_evaluations

    require(not (replicate_dir(run, seed) / "sha256.json").exists(), f"Already archived: {replicate_key(run, seed)}")
    check(run, seed)
    candidate, general_config, fold = archived_setup(run, seed)
    working = TASK / "artifacts/working/seed_replicates" / run / f"train_seed_{seed}"
    for key, name in (("checkpoint_path", "checkpoints"), ("eval_path", "eval"),
                      ("log_dir", "logs"), ("generated_config_dir", "generated_configs")):
        general_config[key] = str(working / name)
        Path(general_config[key]).mkdir(parents=True, exist_ok=True)
    general_config["launch_environment"] = configure_training_environment()
    print(training_environment_log_line(general_config["launch_environment"]), flush=True)
    result = train_one_fold(fold, general_config=general_config, pbc_train=load_pbc_train_module(),
                            candidate=candidate)

    # Archive the fold like the campaign does; validation bundles stay local (ignored by Git).
    source = Path(result["checkpoint_path"]).parent
    target = replicate_dir(run, seed)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".replicate_", dir=target.parent))
    try:
        for name in ARCHIVED_FILES:
            origin = Path(result["system_config_path"]) if name == "system_config.json" else source / name
            shutil.copy2(origin, staging / name)
        shutil.copytree(result["eval_dir"], staging / "validation_eval")
        paper = pool_evaluations(sorted((staging / "validation_eval").glob("seed_*")))
        require(paper["checkpoint_sha256"] == checkpoint_sha256(staging / "controller.eqx"),
                "Validation evaluations do not belong to the trained controller.")
        atomic_write_json(staging / "paper_metrics.json", paper)
        atomic_write_json(staging / "sha256.json", {name: checkpoint_sha256(staging / name)
                                                    for name in ARCHIVED_FILES})
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(f"Archived {target.relative_to(TASK)}", flush=True)


def paper_jobs(recipe):
    """The paper's per-controller validation, held-out and sensitivity jobs, for every replicate."""
    from src.paper_evaluations import JOB_SETTINGS

    jobs = []
    for run in RUNS:
        number = run.split("_")[1]
        for seed in TRAIN_SEEDS:
            key = replicate_key(run, seed)
            for job in recipe["jobs"]:
                if job["run_id"] != run:
                    continue
                split, _number, eval_seed = job["id"].split("/")
                if split == "validation":
                    directory = replicate_dir(run, seed).relative_to(TASK) / f"validation_eval/seed_{eval_seed}"
                elif split == "heldout":
                    directory = Path("artifacts/working/eval/test/seed_replicates") / key / f"seed_{eval_seed}"
                else:
                    directory = Path("artifacts/working/eval/sensitivity") / split / "seed_replicates" / key / f"seed_{eval_seed}"
                fields = {name: job[name] for name in JOB_SETTINGS}
                jobs.append(dict(id=f"{split}/{number}/{seed}/{eval_seed}", run_id=key, **fields,
                                 directory=str(directory)))
    return jobs


def record():
    """Evaluate all replicate jobs with the paper's CPU command and store their references."""
    from src.paper_evaluations import ARRAY_FILES, evaluation_command, install_evaluation, load_recipe
    from src.paper_metrics import checkpoint_sha256

    recipe_path = TASK / "config/paper_reproduction.json"
    recipe = load_recipe(TASK)
    controllers = {}
    for run in RUNS:
        for seed in TRAIN_SEEDS:
            checkpoint = replicate_dir(run, seed) / "controller.eqx"
            require(checkpoint.is_file(), f"Missing replicate: {checkpoint}")
            controllers[replicate_key(run, seed)] = dict(
                checkpoint=str(Path("..") / checkpoint.relative_to(TASK)),
                checkpoint_sha256=checkpoint_sha256(checkpoint))
    jobs = paper_jobs(recipe)
    with tempfile.TemporaryDirectory(prefix="crazyflie_replicates_") as temporary:
        workspace = Path(temporary)
        env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="false",
                   XLA_PYTHON_CLIENT_PREALLOCATE="false", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        for number, job in enumerate(jobs, 1):
            destination = workspace / job["directory"]
            print(f"Evaluating {number}/{len(jobs)}: {job['id']} ({job['n_rollouts']} episodes)", flush=True)
            result = subprocess.run(evaluation_command(TASK, recipe, job, destination, controllers[job["run_id"]]), cwd=TASK, env=env,
                                    capture_output=True, text=True)
            require(result.returncode == 0, f"Evaluation failed for {job['id']}:\n{result.stdout[-4000:]}{result.stderr[-4000:]}")
            paper = read_json(destination / "paper_metrics.json")
            require(paper["checkpoint_sha256"] == controllers[job["run_id"]]["checkpoint_sha256"],
                    f"Evaluation checkpoint mismatch: {job['id']}")
            job.update(
                reference_summary=paper["summary"],
                reference_array_sha256={name: checkpoint_sha256(destination / name) for name in ARRAY_FILES})
            target = TASK / job["directory"]
            if target.exists():
                # Validation bundles written during training must equal the paper's CPU evaluation.
                for name in ARRAY_FILES:
                    require(checkpoint_sha256(target / name) == job["reference_array_sha256"][name],
                            f"Training-time evaluation differs from the paper evaluation: {job['id']} {name}")
            else:
                from campaign.utils.metrics import add_time_to_goal_metrics
                add_time_to_goal_metrics(read_json(destination / "eval_summary.json"), output_dir=destination,
                                         system_config_path=destination / "system_config.json",
                                         general_config={"time_to_goal_radius": .12, "time_to_goal_failure_value": "t_end"})
                install_evaluation(destination, target)
    recipe = read_json(recipe_path)
    recipe["seed_replicates"] = dict(train_seeds=list(TRAIN_SEEDS), controllers=controllers, jobs=jobs)
    recipe_path.write_text(json.dumps(recipe, indent=2) + "\n")
    print(f"Recorded {len(jobs)} replicate evaluations in {recipe_path.relative_to(TASK)}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("check", "train", "record"))
    parser.add_argument("--runs", nargs="+", default=RUNS, choices=RUNS)
    parser.add_argument("--seeds", nargs="+", type=int, default=TRAIN_SEEDS, choices=TRAIN_SEEDS)
    args = parser.parse_args(argv)
    # Seed-major order: an interrupted batch still leaves complete seeds for every controller.
    pairs = [(run, seed) for seed in args.seeds for run in args.runs]
    if args.command == "record":
        record()
    elif args.command == "check":
        for run, seed in pairs:
            check(run, seed)
    elif len(pairs) == 1:
        train(*pairs[0])
    else:
        for run, seed in pairs:
            if (replicate_dir(run, seed) / "sha256.json").exists():
                print(f"Skipping archived {replicate_key(run, seed)}", flush=True)
                continue
            # A fresh process per replicate, as each campaign run had.
            subprocess.run([sys.executable, "-B", __file__, "train", "--runs", run, "--seeds", str(seed)],
                           cwd=TASK, check=True)


if __name__ == "__main__":
    main()
