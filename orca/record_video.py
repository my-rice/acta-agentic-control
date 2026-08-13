from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # must precede the mujoco import

HERE = Path(__file__).resolve().parent
TILE_COLS, TILE_ROWS = 5, 3
GRID = HERE / "checkpoints" / "video_grid.png"  # git-ignored scratch space
EPISODES = 2  # view_policy.py's default; pinned so videos stay comparable


def die(msg: str) -> None:
    sys.exit(f"record_video.py: {msg}")


def target_from_results() -> tuple[int, str, Path]:
    """This iteration's number, status and output path, from results.tsv."""
    path = HERE / "results.tsv"
    if not path.exists():
        die(f"no results.tsv in {HERE}")
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        missing = {"iter", "status", "video"} - set(reader.fieldnames or ())
        if missing:
            die(f"results.tsv header lacks: {', '.join(sorted(missing))}")
        rows = [r for r in reader if any((v or "").strip() for v in r.values())]
    if not rows:
        die("results.tsv holds only its header - append this iteration's row first")

    row = rows[-1]
    iteration = (row["iter"] or "").strip()
    status = (row["status"] or "").strip()
    video = (row["video"] or "").strip()
    if not iteration.isdigit():
        die(f"last results.tsv row has a non-numeric iter: {iteration!r}")
    expected = f"videos/iter_{int(iteration):02d}_{status}.mp4"
    if video != expected:
        die(f"last row says video={video!r}, but iter={iteration} status={status} "
            f"means {expected!r}")
    return int(iteration), status, HERE / video


def seed_a_checkpoint() -> str:
    """The checkpoint of this iteration's seed-A run, seed A being prepare.SEED."""
    import prepare

    last_run = HERE / "checkpoints" / f"last_run_s{prepare.SEED}.json"
    if not last_run.exists():
        die(f"{last_run.name} not found - has the seed-A run of this iteration finished?")
    checkpoint = json.loads(last_run.read_text())["checkpoint"]
    if not Path(checkpoint).exists():
        die(f"checkpoint named in {last_run.name} does not exist: {checkpoint}")
    return checkpoint


def contact_sheet(video: Path) -> None:
    """Best-effort frame tile, to judge the run without replaying the video."""
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(video)],
            capture_output=True, text=True, check=True)
        stride = max(1, int(probe.stdout.strip()) // (TILE_COLS * TILE_ROWS))
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
             "-vf", rf"select='not(mod(n\,{stride}))',scale=420:-1,"
                    rf"tile={TILE_COLS}x{TILE_ROWS}",
             "-frames:v", "1", str(GRID)], check=True)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"record_video.py: no contact sheet ({exc})")
    else:
        print(f"record_video.py: contact sheet -> {GRID.relative_to(HERE)}")


def main() -> None:
    os.chdir(HERE)
    iteration, status, video = target_from_results()
    checkpoint = seed_a_checkpoint()
    if video.exists():
        print(f"record_video.py: {video.name} exists, re-rendering it")
    video.parent.mkdir(parents=True, exist_ok=True)
    print(f"record_video.py: recording iter {iteration} ({status}) -> {video.name}")

    import prepare
    import view_policy

    view_policy.render_video(str(video), checkpoint, prepare.DEVICE, EPISODES)
    contact_sheet(video)


if __name__ == "__main__":
    main()
