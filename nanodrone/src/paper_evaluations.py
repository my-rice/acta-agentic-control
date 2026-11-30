"""Reference CPU evaluation, bundle reuse and transactional publication for paper reproduction."""
from __future__ import annotations

from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
from src.paper_metrics import checkpoint_sha256, episode_metrics, summarize
from campaign.utils.metrics import add_time_to_goal_metrics

ARRAY_FILES = ("trajectories.npy", "controls.npy", "actuator_controls.npy", "costs.npy",
               "initial_states.npy", "disturbances.npy")
JOB_SETTINGS = ("seed", "n_rollouts", "batch_size", "position_std_scale", "disturbance_std_scale",
                "resample_infeasible_initials")


def read_json(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def task_path(task, relative):
    path = (task / "config" / relative).resolve()
    require(not Path(relative).is_absolute() and path.is_relative_to(task.resolve()),
            f"Paper input must be relative to the task: {relative}")
    return path


def load_recipe(task):
    recipe = read_json(task / "config/paper_reproduction.json")
    require(recipe["schema_version"] == 1 and recipe["backend"] == "cpu" and
            recipe["steps"] == 360 and recipe["dt_seconds"] == .025,
            "Unsupported paper reproduction protocol.")
    for package, expected in recipe["versions"].items():
        require(version(package) == expected,
                f"Paper reproduction requires {package}=={expected}; found {version(package)}. Run uv sync --locked.")
    for relative, digest in recipe["input_sha256"].items():
        path = task_path(task, relative)
        require(path.is_file(), f"Missing paper input: {path}")
        require(checkpoint_sha256(path) == digest, f"Paper input hash mismatch: {path}")
    require(sys.version_info[:2] == (3, 12), "Paper reproduction requires Python 3.12.")
    require(set(recipe["controllers"]) == {f"run_{n:03d}" for n in range(13)},
            "Paper reproduction requires checkpoints for rounds 0-12.")
    for run, record in recipe["controllers"].items():
        checkpoint = task_path(task, record["checkpoint"])
        require(checkpoint == (task / f"artifacts/runs/{run}/folds/fold_1/controller.eqx").resolve() and
                checkpoint_sha256(checkpoint) == record["checkpoint_sha256"],
                f"Paper checkpoint identity mismatch: {run}")
    jobs = recipe["jobs"]
    require(len(jobs) == 51 and sum(j["n_rollouts"] for j in jobs) == 5424,
            "Paper reproduction requires 51 jobs and 5,424 rollouts.")
    identifiers, directories = set(), set()
    expected = {(f"validation/{n:03d}/{s}", 80, 12, 1., 1., False)
                for n in range(13) for s in (201, 202, 203)}
    expected |= {(f"heldout/{n:03d}/1901", 192, 6, 1., 1., False) for n in (0, 7, 12)}
    expected |= {(f"{case}/{n:03d}/1901", 192, 6, ps, ds, True)
                 for case, ps, ds in (("position_4x", 4., 1.), ("disturbance_1p25x", 1., 1.25),
                                      ("combined_4x_1p25x", 4., 1.25)) for n in (0, 7, 12)}
    actual = set()
    for job in jobs:
        relative = Path(job["directory"])
        require(not relative.is_absolute() and ".." not in relative.parts and relative.parts[0] == "artifacts",
                f"Invalid paper evaluation destination: {relative}")
        require(job["id"] not in identifiers and str(relative) not in directories,
                f"Duplicate paper evaluation job: {job['id']}")
        identifiers.add(job["id"]); directories.add(str(relative))
        actual.add((job["id"], job["n_rollouts"], job["batch_size"], job["position_std_scale"],
                    job["disturbance_std_scale"], job["resample_infeasible_initials"]))
        require(job["seed"] == int(job["id"].rsplit("/", 1)[1]) and
                job["run_id"] == f"run_{int(job['id'].split('/')[1]):03d}",
                f"Job seed or checkpoint binding mismatch: {job['id']}")
    require(actual == expected, "Paper jobs differ from the fixed evaluation design.")
    if "seed_replicates" in recipe:
        validate_replicates(task, recipe)
    return recipe


def validate_replicates(task, recipe):
    """Replicates repeat the per-controller paper jobs for each extra training seed."""
    replicates = recipe["seed_replicates"]
    seeds = replicates["train_seeds"]
    keys = {f"run_{n:03d}/train_seed_{seed}" for n in (0, 7, 12) for seed in seeds}
    require(seeds and 101 not in seeds and set(replicates["controllers"]) == keys,
            "Seed replicates must cover rounds 0, 7 and 12 for every extra training seed.")
    for key, record in replicates["controllers"].items():
        checkpoint = task_path(task, record["checkpoint"])
        require(checkpoint == (task / f"artifacts/seed_replicates/{key}/controller.eqx").resolve() and
                checkpoint_sha256(checkpoint) == record["checkpoint_sha256"],
                f"Replicate checkpoint identity mismatch: {key}")
    design = {(job["id"].split("/")[0], job["run_id"], *(job[name] for name in JOB_SETTINGS))
              for job in recipe["jobs"] if job["run_id"] in ("run_000", "run_007", "run_012")}
    expected = {(split, f"{run}/train_seed_{seed}", *settings) for split, run, *settings in design for seed in seeds}
    actual, directories = set(), set()
    for job in replicates["jobs"]:
        relative = Path(job["directory"])
        require(not relative.is_absolute() and ".." not in relative.parts and relative.parts[0] == "artifacts" and
                str(relative) not in directories, f"Invalid replicate evaluation destination: {relative}")
        directories.add(str(relative))
        split, number, seed, eval_seed = job["id"].split("/")
        require(job["run_id"] == f"run_{number}/train_seed_{seed}" and job["seed"] == int(eval_seed),
                f"Replicate job binding mismatch: {job['id']}")
        actual.add((split, job["run_id"], *(job[name] for name in JOB_SETTINGS)))
    require(len(actual) == len(replicates["jobs"]) and actual == expected,
            "Replicate jobs differ from the paper evaluation design.")


def evaluation_jobs(recipe):
    """Every paper job with its checkpoint record: the campaign controllers, then any replicates."""
    replicates = recipe.get("seed_replicates", {"jobs": [], "controllers": {}})
    controllers = {**recipe["controllers"], **replicates["controllers"]}
    return [(job, controllers[job["run_id"]]) for job in recipe["jobs"] + replicates["jobs"]]


def evaluation_command(task, recipe, job, destination, controller):
    # Set CPU affinity before importing JAX in the child. The caller's affinity
    # and environment remain unchanged; all samples are drawn before micro-batching.
    bootstrap = ("import os,runpy\n"
                 "if hasattr(os,'sched_getaffinity'): os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])\n"
                 "runpy.run_module('src.evaluate',run_name='__main__')")
    command = [sys.executable, "-B", "-c", bootstrap,
               "--xml_path", str(task_path(task, recipe["xml"])),
               "--checkpoint_path", str(task_path(task, controller["checkpoint"])),
               "--n_rollouts", str(job["n_rollouts"]), "--eval_batch_size", str(job["batch_size"]),
               "--seed", str(job["seed"]), "--output_dir", str(destination)]
    if job["resample_infeasible_initials"] or job["position_std_scale"] != 1 or job["disturbance_std_scale"] != 1:
        command.extend(["--initial_position_std_scale", str(job["position_std_scale"]),
                        "--disturbance_std_scale", str(job["disturbance_std_scale"])])
    if job["resample_infeasible_initials"]:
        command.append("--resample_infeasible_initials")
    return command


def validate_evaluation(directory, job, checkpoint_hash):
    arrays = {name: np.load(directory / name, allow_pickle=False) for name in ARRAY_FILES}
    count = job["n_rollouts"]
    require(arrays["trajectories.npy"].shape == (count, 360, 52) and
            arrays["controls.npy"].shape == (count, 360, 16) and
            arrays["actuator_controls.npy"].shape == (count, 360, 16) and
            arrays["initial_states.npy"].shape == (count, 52) and
            arrays["disturbances.npy"].shape == (count, 360, 24) and
            arrays["costs.npy"].shape == (count,), f"Invalid evaluation shapes: {job['id']}")
    for name, values in arrays.items():
        require(np.isfinite(values).all(), f"Nonfinite {name}: {job['id']}")
        require(checkpoint_sha256(directory / name) == job["reference_array_sha256"][name],
                f"Regenerated {name} differs from the reference CPU result: {job['id']}")
    config = read_json(directory / "system_config.json")
    episodes = episode_metrics(arrays["trajectories.npy"], arrays["controls.npy"], config, dt=.025, radius=.12)
    summary = summarize(episodes)
    paper = read_json(directory / "paper_metrics.json")
    require(paper == dict(episodes=episodes, summary=summary, checkpoint_sha256=checkpoint_hash),
            f"Evaluator metric/checkpoint mismatch: {job['id']}")
    require(summary == job["reference_summary"], f"Paper metrics differ from reference: {job['id']}")
    with np.load(directory / "diagnostics.npz", allow_pickle=False) as diagnostics:
        require(all(np.isfinite(diagnostics[name]).all() for name in diagnostics.files),
                f"Nonfinite control diagnostics: {job['id']}")
    return {"id": job["id"], "n_rollouts": count, "summary": summary, "reference_arrays_identical": True}


def regenerate(task, workspace, recipe):
    env = os.environ.copy()
    env.update(JAX_PLATFORMS="cpu", JAX_ENABLE_X64="false", PYTHONDONTWRITEBYTECODE="1",
               XLA_PYTHON_CLIENT_PREALLOCATE="false", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", JAX_ENABLE_COMPILATION_CACHE="true",
               JAX_COMPILATION_CACHE_DIR=str(workspace / "jax_cache"),
               JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0",
               MPLCONFIGDIR=str(workspace / "matplotlib"))
    logs = workspace / "logs"; logs.mkdir()
    records = []
    jobs = evaluation_jobs(recipe)
    for number, (job, controller) in enumerate(jobs, 1):
        checkpoint = controller["checkpoint_sha256"]
        target = task / job["directory"]
        if target.exists():
            # Existing bundles are reused only when their arrays and metrics match the reference.
            started = time.monotonic()
            require(target.is_dir(), f"Paper evaluation is not a directory: {target}")
            record = validate_evaluation(target, job, checkpoint)
            record.update(reused=True, elapsed_seconds=time.monotonic() - started)
            records.append(record)
            print(f"Reused {number}/{len(jobs)}: {job['id']} (verified in {record['elapsed_seconds']:.1f}s)", flush=True)
            continue
        destination = workspace / job["directory"]
        log = logs / (job["id"].replace("/", "_") + ".log")
        print(f"Evaluating {number}/{len(jobs)}: {job['id']} ({job['n_rollouts']} episodes)", flush=True)
        started = time.monotonic()
        with log.open("w") as stream:
            result = subprocess.run(evaluation_command(task, recipe, job, destination, controller), cwd=task,
                                    env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Evaluation failed for {job['id']} (exit {result.returncode}):\n{log.read_text()[-6000:]}")
        record = validate_evaluation(destination, job, checkpoint)
        add_time_to_goal_metrics(read_json(destination / "eval_summary.json"), output_dir=destination,
                                 system_config_path=destination / "system_config.json",
                                 general_config={"time_to_goal_radius": .12, "time_to_goal_failure_value": "t_end"})
        install_evaluation(destination, target)
        record.update(reused=False, elapsed_seconds=time.monotonic() - started)
        records.append(record)
        print(f"Verified {job['id']} in {record['elapsed_seconds']:.1f}s", flush=True)
    return records


def install_evaluation(source, target):
    """Copy a verified bundle to its job directory without leaving partial copies."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".paper_eval_", dir=target.parent))
    try:
        shutil.copytree(source, temporary, dirs_exist_ok=True)
        require(not target.exists(), f"Evaluation appeared during installation: {target}")
        temporary.rename(target)
    finally:
        if temporary.exists(): shutil.rmtree(temporary)


def validate_finished_outputs(staged, skip_videos, seed_tables=False):
    expected = {"paper_figures/nanodrone_trajs.pdf", "paper_figures/nanodrone_3metric_progress.pdf",
                "paper_figures/nanodrone_dialogue_trace.pdf",
                "paper_figures/nanodrone_results.txt", "paper_figures/nanodrone_sensitivity.txt"}
    if seed_tables:
        expected |= {"paper_figures/nanodrone_results_seeds.txt", "paper_figures/nanodrone_sensitivity_seeds.txt"}
    if not skip_videos:
        expected |= {"paper_figures/nanodrone_scene.png", "paper_figures/nanodrone_hardcase_stills.pdf"}
        expected |= {f"paper_videos/nanodrone_heldout_{case}_{controller}.mp4"
                     for case in ("representative", "hard_case") for controller in ("baseline", "final")}
    actual = {str(p.relative_to(staged)) for p in staged.rglob("*") if p.is_file()}
    require(actual == expected and all((staged / name).stat().st_size > 0 for name in expected),
            f"Incomplete paper outputs; missing={sorted(expected - actual)}, extra={sorted(actual - expected)}")
    if not skip_videos:
        for path in sorted((staged / "paper_videos").glob("*.mp4")):
            validate_video(path)


def validate_video(path):
    """Decode the complete clip before replacing any published output."""
    import imageio_ffmpeg
    frames = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        metadata = next(frames)
        count = sum(1 for _ in frames)
        require(count == 360 and metadata["size"] == (1920, 1080) and
                metadata["fps"] == 40 and abs(metadata["duration"] - 9.) < .001,
                f"Incomplete paper video: {path} ({count} frames, {metadata})")
    finally:
        frames.close()


def publish_outputs(staged, target):
    """Prepare every file, then replace with rollback if any publication step fails."""
    files = sorted(p for p in staged.rglob("*") if p.is_file())
    prepared, backups, installed = {}, {}, []
    try:
        for source in files:
            destination = target / source.relative_to(staged)
            destination.parent.mkdir(parents=True, exist_ok=True)
            require(not destination.exists() or destination.is_file(), f"Output is not a file: {destination}")
            handle = tempfile.NamedTemporaryFile(prefix=".paper_new_", dir=destination.parent, delete=False)
            handle.close(); temporary = Path(handle.name)
            prepared[destination] = temporary
            shutil.copy2(source, temporary)
            if destination.exists():
                handle = tempfile.NamedTemporaryFile(prefix=".paper_old_", dir=destination.parent, delete=False)
                handle.close(); backup = Path(handle.name)
                backups[destination] = backup; shutil.copy2(destination, backup)
        for destination, temporary in prepared.items():
            os.replace(temporary, destination); installed.append(destination)
    except BaseException:
        for destination in reversed(installed):
            if destination in backups: os.replace(backups[destination], destination)
            else: destination.unlink(missing_ok=True)
        raise
    finally:
        for path in (*prepared.values(), *backups.values()): path.unlink(missing_ok=True)
