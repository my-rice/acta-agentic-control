"""
test.py — held-out validation of the CURRENT branch's parameters. No agent,
no parameter change, no rollback (the ASIA `test.py` counterpart).

    uv run test.py                          # every defined scenario in prepare.py
    uv run test.py --scenario V1            # one scenario, VALIDATION_REPEATS runs
    uv run test.py --scenario tuning -n 3   # baseline variance (run this on main)

Scenarios are defined in prepare.VALIDATION_SCENARIOS (V3/V4 must be filled in
first). Each run writes records/val_<scenario>_<k>.json and one row of
validation.tsv, tagged with the commit whose params/ were evaluated; the batch
is then committed. Do not use validation results to steer the calibration.
"""
import argparse
import sys

import prepare
import model
import train
from train import console


def run_validation(scenario, repeats=None, headless=False, commit=True, overrides=None,
                   live=False, on_run=None):
    """Run `repeats` episodes of one validation scenario on the current params.
    `overrides` replaces the scenario definition (the GUI passes its own)."""
    if overrides is None:
        overrides = prepare.VALIDATION_SCENARIOS.get(scenario)
    if overrides is None:
        console.print(f"[yellow]Scenario {scenario} is not defined in "
                      "prepare.VALIDATION_SCENARIOS - skipped.[/yellow]")
        return []
    repeats = int(repeats or prepare.VALIDATION_REPEATS)
    dirty = train.params_dirty()
    params_commit = train.head_commit() + ('+dirty' if dirty else '')
    done = [r for r in train.read_tsv(prepare.VALIDATION_TSV) if r.get('scenario') == scenario]
    entries = []
    for k in range(len(done) + 1, len(done) + repeats + 1):
        cfg = prepare.make_config(overrides, live=live, headless=headless)
        number = 1000 + len(train.read_tsv(prepare.VALIDATION_TSV))
        console.rule(f'[bold]Validation {scenario} #{k}[/bold]  ({train.current_branch() or "no git"})')
        try:
            _, metrics, plot = train.run_episode(cfg, number)
            ok, reason = prepare.candidate_acceptable(metrics)
            status = 'pass' if ok else 'fail'
            plot = str(plot)
        except Exception as exc:
            console.print(f'[red]Episode failed: {exc}[/red]')
            metrics, ok, reason, status, plot = None, False, f'{type(exc).__name__}: {exc}', 'error', None
        if metrics:
            train.display_metrics(metrics, f'Validation {scenario} #{k} - {status.upper()}')
        entry = {'kind': 'validation', 'scenario': scenario, 'repeat': k,
                 'status': status, 'accepted': ok, 'reason': reason,
                 'iteration': number, 'created': train._now(),
                 'branch': train.current_branch(), 'params_commit': params_commit,
                 'scenario_config': prepare.scenario_of(cfg),
                 'params': model.load().as_dict(), 'metrics': metrics, 'plot': plot}
        train.write_record(f'val_{scenario}_{k:02d}', entry)
        train.append_validation(scenario, k, status, metrics, params_commit)
        entries.append(entry)
        if on_run:
            on_run(entry)
    if commit and entries:
        passed = sum(e['status'] == 'pass' for e in entries)
        train.commit_outputs(f'validation {scenario} x{len(entries)}: {passed} pass'
                             + (' (params dirty!)' if dirty else ''))
    return entries


def main():
    ap = argparse.ArgumentParser(description='Held-out validation of the current params.')
    ap.add_argument('--scenario', action='append',
                    help='scenario name (repeatable); default: all defined V* scenarios')
    ap.add_argument('-n', '--repeats', type=int, default=None,
                    help=f'runs per scenario (default {prepare.VALIDATION_REPEATS})')
    ap.add_argument('--headless', action='store_true', help='no CARLA window / camera')
    ap.add_argument('--no-commit', action='store_true')
    args = ap.parse_args()

    names = args.scenario or [k for k, v in prepare.VALIDATION_SCENARIOS.items()
                              if k.startswith('V')]
    unknown = [n for n in names if n not in prepare.VALIDATION_SCENARIOS]
    if unknown:
        console.print(f"[red]Unknown scenario(s): {', '.join(unknown)}. Defined: "
                      f"{', '.join(prepare.VALIDATION_SCENARIOS)}[/red]")
        sys.exit(2)
    if train.params_dirty():
        console.print('[yellow]params/ has uncommitted edits; results are tagged '
                      '"+dirty".[/yellow]')
    from simulator import cleanup_carla
    try:
        for name in names:
            run_validation(name, args.repeats, args.headless, not args.no_commit)
    except KeyboardInterrupt:
        console.print('\n[yellow]Interrupted.[/yellow]')
        sys.exit(130)
    finally:
        cleanup_carla()


if __name__ == '__main__':
    main()
