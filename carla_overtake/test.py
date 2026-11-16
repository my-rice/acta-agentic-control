"""
test.py — OPTIONAL final test: one run of the tuned parameters, no agent.

    uv run test.py                 # one episode on the tuning scenario, committed
    uv run test.py --headless      # same, without the CARLA window
    uv run test.py --no-commit     # record it but do not commit

Nothing is changed or rolled back: the CURRENT params/ of the checked-out
branch are simulated once and the result is appended to test_results.tsv and
records/test_NN.json, tagged with the commit whose parameters were used.
Use it once, when you are happy with the tuning.
"""
import argparse
import sys
from pathlib import Path

import prepare
import model
import train
from train import console


def run_test(label='final', repeats=1, headless=False, commit=True, overrides=None,
             live=False, on_run=None):
    """Simulate the current params `repeats` times (default once).

    `overrides` replaces the tuning scenario (the GUI passes the scenario set
    in its Scenario card); `on_run(record)` is called after each episode.
    """
    dirty = train.params_dirty()
    params_commit = train.head_commit() + ('+dirty' if dirty else '')
    entries = []
    for _ in range(max(int(repeats), 1)):
        run = len(train.read_tsv(prepare.TEST_TSV)) + 1
        cfg = prepare.make_config(overrides, live=live, headless=headless)
        console.rule(f'[bold]Test run {run} ({label})[/bold]  '
                     f'({train.current_branch() or "no git"})')
        try:
            # Plots are numbered 1000+ so they never overwrite iteration plots.
            _, metrics, plot = train.run_episode(cfg, 1000 + run)
            ok, reason = prepare.candidate_acceptable(metrics)
            status = 'pass' if ok else 'fail'
            plot = str(Path(plot).relative_to(prepare.ROOT))
        except Exception as exc:
            console.print(f'[red]Episode failed: {exc}[/red]')
            metrics, ok, reason, status, plot = None, False, f'{type(exc).__name__}: {exc}', 'error', None
        if metrics:
            train.display_metrics(metrics, f'Test run {run} - {status.upper()}')
        entry = {'kind': 'test', 'label': label, 'run': run, 'iteration': 1000 + run,
                 'status': status, 'accepted': ok, 'reason': reason,
                 'created': train._now(), 'branch': train.current_branch(),
                 'params_commit': params_commit, 'scenario': prepare.scenario_of(cfg),
                 'params': model.load().as_dict(), 'metrics': metrics, 'plot': plot}
        train.write_record(f'test_{run:02d}', entry)
        train.append_test(run, label, status, metrics, params_commit)
        entries.append(entry)
        if on_run:
            on_run(entry)
    if commit and entries:
        last = entries[-1]
        train.commit_outputs(f"test {label}: {last['status']}"
                             + (f" - {train._headline(last['metrics'])}" if last['metrics'] else '')
                             + (' (params dirty!)' if dirty else ''))
    return entries


def main():
    ap = argparse.ArgumentParser(description='One final test run of the current params.')
    ap.add_argument('--label', default='final', help='free label stored with the run')
    ap.add_argument('--headless', action='store_true', help='no CARLA window / camera')
    ap.add_argument('--no-commit', action='store_true')
    args = ap.parse_args()
    if train.params_dirty():
        console.print('[yellow]params/ has uncommitted edits; the run is tagged '
                      '"+dirty".[/yellow]')
    from simulator import cleanup_carla
    try:
        run_test(args.label, 1, args.headless, not args.no_commit)
    except KeyboardInterrupt:
        console.print('\n[yellow]Interrupted.[/yellow]')
        sys.exit(130)
    finally:
        cleanup_carla()


if __name__ == '__main__':
    main()
