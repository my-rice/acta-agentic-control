"""
summarize.py — compare preference branches without checking them out.

    uv run summarize.py                        # main + every pref/* branch
    uv run summarize.py pref/fast-gen01 pref/cautious-gen01
    uv run summarize.py --out runs/summary.md  # also write the report to a file

For each branch it reads results.tsv, test_results.tsv and params/*.json straight
from git (`git show <branch>:<file>`) and prints
  1. baseline -> final retained metrics per branch (the paper's Table),
  2. the parameter diff of each branch against main,
  3. the per-iteration log (status, changes, feedback),
  4. the optional final test run(s).
"""
import argparse
import csv
import io
import json
import sys

import prepare
from train import git, in_git_repo

HEADLINE = ['race_time_s', 'mean_v', 'max_v', 'rms_jerk', 'rms_steer_rate',
            'rms_speed_err', 'min_ttc_s', 'min_clear_m', 'gate_blocked', 'overtakes']


def show(branch, path):
    return git('show', f'{branch}:{path}', check=False)


def tsv(branch, path):
    text = show(branch, path)
    return list(csv.DictReader(io.StringIO(text), delimiter='\t')) if text else []


def params(branch):
    out = {}
    for name in ('planner_params.json', 'mpc_params.json'):
        try:
            out.update(json.loads(show(branch, f'params/{name}') or '{}'))
        except ValueError:
            pass
    return out


def branches(requested):
    if requested:
        return requested
    names = git('for-each-ref', '--format=%(refname:short)', 'refs/heads').splitlines()
    pref = sorted(n for n in names if n.startswith(prepare.PREFERENCE_BRANCH_PREFIX))
    return ([prepare.BASELINE_BRANCH] if prepare.BASELINE_BRANCH in names else []) + pref


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _pct(a, b):
    a, b = _num(a), _num(b)
    if a is None or b is None or abs(a) < 1e-12:
        return ''
    return f' ({100 * (b - a) / abs(a):+.0f}%)'


def report(names):
    out = []
    base_params = params(prepare.BASELINE_BRANCH)

    out.append('## Baseline -> final retained\n')
    out.append('| branch | iters (kept/total) | ' + ' | '.join(HEADLINE) + ' |')
    out.append('|---|---|' + '---|' * len(HEADLINE))
    for b in names:
        rows = tsv(b, 'results.tsv')
        base = next((r for r in rows if r.get('status') == 'baseline'), None)
        kept = [r for r in rows if r.get('status') in ('baseline', 'keep')]
        final = kept[-1] if kept else None
        tuning = [r for r in rows if r.get('status') != 'baseline']
        n_keep = sum(r.get('status') == 'keep' for r in tuning)
        cells = []
        for c in HEADLINE:
            if not final:
                cells.append('-')
            elif base is None or final is base:
                cells.append(final.get(c, '-'))
            else:
                cells.append(f"{base.get(c, '-')} -> {final.get(c, '-')}{_pct(base.get(c), final.get(c))}")
        out.append(f'| {b} | {n_keep}/{len(tuning)} | ' + ' | '.join(cells) + ' |')

    out.append('\n## Parameters changed vs main\n')
    for b in names:
        if b == prepare.BASELINE_BRANCH:
            continue
        p = params(b)
        diff = [f'{k} {base_params.get(k)} -> {v}' for k, v in p.items() if base_params.get(k) != v]
        out.append(f"- **{b}**: {', '.join(diff) if diff else '(none)'}")

    out.append('\n## Iteration log\n')
    for b in names:
        rows = tsv(b, 'results.tsv')
        if not rows:
            continue
        out.append(f'### {b}\n')
        out.append('| iter | status | race [s] | mean v | jerk | min TTC | changes | feedback |')
        out.append('|---|---|---|---|---|---|---|---|')
        for r in rows:
            out.append(f"| {r.get('iter')} | {r.get('status')} | {r.get('race_time_s')} | "
                       f"{r.get('mean_v')} | {r.get('rms_jerk')} | {r.get('min_ttc_s')} | "
                       f"{r.get('changes')} | {r.get('feedback')} |")
        out.append('')

    out.append('## Final test runs\n')
    out.append('| branch | run | label | status | race [s] | mean v | jerk | min TTC | params commit |')
    out.append('|---|---|---|---|---|---|---|---|---|')
    for b in names:
        for r in tsv(b, 'test_results.tsv'):
            out.append(f"| {b} | {r.get('run')} | {r.get('label')} | {r.get('status')} | "
                       f"{r.get('race_time_s')} | {r.get('mean_v')} | {r.get('rms_jerk')} | "
                       f"{r.get('min_ttc_s')} | {r.get('params_commit')} |")
    return '\n'.join(out) + '\n'


def main():
    ap = argparse.ArgumentParser(description='Compare preference branches.')
    ap.add_argument('branches', nargs='*')
    ap.add_argument('--out', help='also write the markdown report to this file')
    args = ap.parse_args()
    if not in_git_repo():
        print('summarize.py needs the git repository (see README).')
        sys.exit(2)
    text = report(branches(args.branches))
    sys.stdout.reconfigure(encoding='utf-8')
    print(text)
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as stream:
            stream.write(text)


if __name__ == '__main__':
    main()
