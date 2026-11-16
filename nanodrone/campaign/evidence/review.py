from __future__ import annotations

import argparse
import json
from typing import Any

from campaign.evidence.constants import BASELINE_RUN_ID
from campaign.evidence.package import (
    package_baseline_review,
    package_requested_evidence,
    package_review,
)
from campaign.evidence.selection import (
    select_baseline_evidence,
    select_evidence,
)
from campaign.evidence.videos import (
    package_baseline_videos,
    package_videos,
)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select and package qualitative review evidence.")
    parser.add_argument("--experiment", help="Experiment name: crazyflies4_medium.")
    parser.add_argument("--config", help="Path to a qualitative_config.yaml file.")
    parser.add_argument("--candidate-run", help="Candidate run ID, e.g. run_001.")
    parser.add_argument("--baseline-run", default=None, help="Baseline run ID for baseline-only review, normally run_000.")
    parser.add_argument("--select-only", action="store_true", help="Only select evidence and write selection.json.")
    parser.add_argument("--package-review", action="store_true", help="Package selected review evidence and write manifest/report.")
    parser.add_argument("--package-requested-evidence", action="store_true", help="Append evidence requested by structured feedback.")
    parser.add_argument("--package-videos", action="store_true", help="Render required review videos and update manifest/report.")
    parser.add_argument("--video-dry-run", action="store_true", help="Plan review videos without rendering or writing manifest changes.")
    args = parser.parse_args()
    if args.config is not None and args.experiment is not None:
        parser.error("Use either --config or --experiment, not both.")
    from campaign.utils import resolve_cli_config_path
    args.config = str(resolve_cli_config_path(experiment=args.experiment, config=args.config))
    return args


def main() -> dict[str, Any]:
    """CLI entry point: run exactly one review stage (select, package review, requested evidence, or videos) for a candidate or baseline run."""
    args = parse_args()
    selected_actions = sum(bool(flag) for flag in (args.select_only, args.package_review, args.package_videos, args.package_requested_evidence))
    if selected_actions != 1:
        raise SystemExit("Choose exactly one of --select-only, --package-review, --package-requested-evidence, or --package-videos.")
    if args.video_dry_run and not args.package_videos:
        raise SystemExit("--video-dry-run is only valid with --package-videos.")
    if args.baseline_run is not None:
        if args.candidate_run is not None:
            raise SystemExit("Use either --candidate-run or --baseline-run, not both.")
        if args.package_requested_evidence:
            raise SystemExit("--package-requested-evidence is only valid for candidate runs.")
        baseline_run = str(args.baseline_run)
        if args.package_review:
            result = package_baseline_review(baseline_run_id=baseline_run, config_path=args.config)
        elif args.package_videos:
            result = package_baseline_videos(baseline_run_id=baseline_run, config_path=args.config, dry_run=bool(args.video_dry_run))
        else:
            result = select_baseline_evidence(baseline_run_id=baseline_run, config_path=args.config)
    else:
        if args.candidate_run is None:
            raise SystemExit(f"Provide --candidate-run run_NNN or --baseline-run {BASELINE_RUN_ID}.")
        if args.select_only:
            result = select_evidence(candidate_run_id=str(args.candidate_run), config_path=args.config)
        elif args.package_review:
            result = package_review(candidate_run_id=str(args.candidate_run), config_path=args.config)
        elif args.package_requested_evidence:
            result = package_requested_evidence(candidate_run_id=str(args.candidate_run), config_path=args.config)
        else:
            result = package_videos(
                candidate_run_id=str(args.candidate_run),
                config_path=args.config,
                dry_run=bool(args.video_dry_run),
            )
    from campaign.utils.cli import bind_config_commands
    result = bind_config_commands(result, args.config)
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


if __name__ == "__main__":
    main()
