"""
train.py — ONE calibration step per call (the ASIA single-run trainer).

    uv run train.py --baseline                      # iteration 0 (run on `main`)
    uv run train.py --feedback "Drive faster."      # one human-feedback round
    uv run train.py --script fast                   # next line of a fixed persona script
    uv run train.py --script fast --all             # the whole script, one commit per line
    uv run train.py --auto                          # metric-derived feedback (no human)
    uv run train.py --interactive                   # type feedback until 'done'

One feedback round =
    retained metrics + feedback --LLM--> bounded parameter proposal
    --model.validate--> write params/ --CARLA episode--> retention gate
    --> keep (params stay) | revert (params restored)
    --> records/iter_NNN.json, results.tsv, journal.md, memory.md, retained.json
    --> git commit on the current preference branch.

Git conventions (see README.md):
  * `main` holds the frozen baseline parameters and the baseline run (iter 0);
  * every preference loop is its own branch `pref/<persona>-<tag>` created from
    `main`; each calibration step is one commit on it, kept OR reverted, so the
    branch history is the complete, replayable experiment log.
Calibration steps on `main` are refused (use --allow-main to override).
"""
import argparse
import csv
import datetime as _dt
import json
import math
import os
import re
import subprocess
import sys
import traceback
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
# Saved figures use the object-oriented API (Figure + implicit Agg canvas),
# not pyplot, so no GUI toolkit is ever initialised from a worker thread.
from matplotlib.figure import Figure
import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

import prepare
import model

console = Console()

DEFAULT_MODEL = os.environ.get('AUTOCAL_MODEL', 'claude-opus-5')

# Per-iteration parameter-change limit. 0 = no limit (default).
# CAROVERTAKE_MAX_CHANGES=3 restores the old sparse regime for an ablation.
MAX_PARAM_CHANGES_PER_ITERATION = int(os.environ.get('CAROVERTAKE_MAX_CHANGES', '0') or 0)

# Files a calibration step writes, i.e. what each commit contains.
TRACKED_OUTPUTS = [prepare.PARAMS_DIR, prepare.RESULTS_TSV, prepare.JOURNAL_MD,
                   prepare.MEMORY_MD, prepare.RETAINED_JSON, prepare.RECORDS_DIR,
                   prepare.TEST_TSV]


class StepError(RuntimeError):
    """A precondition of a calibration step is not met (nothing was run)."""


# ── Git ───────────────────────────────────────────────────────────────────────

def git(*args, check=True):
    proc = subprocess.run(['git', *args], cwd=prepare.ROOT, capture_output=True,
                          text=True, encoding='utf-8', errors='replace')
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def in_git_repo():
    try:
        return git('rev-parse', '--is-inside-work-tree', check=False) == 'true'
    except FileNotFoundError:
        return False


def current_branch():
    if not in_git_repo():
        return None
    return git('rev-parse', '--abbrev-ref', 'HEAD', check=False) or None


def head_commit():
    return git('rev-parse', '--short', 'HEAD', check=False) if in_git_repo() else ''


def branch_slug(branch=None):
    branch = branch if branch is not None else (current_branch() or 'no-git')
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', branch).strip('._') or 'default'


def params_dirty():
    """Uncommitted edits to params/ (hand edits break attribution)."""
    if not in_git_repo():
        return False
    return bool(git('status', '--porcelain', '--', str(prepare.PARAMS_DIR), check=False))


def commit_outputs(message):
    """Commit ONLY the calibration outputs; anything else stays as it was."""
    if not in_git_repo():
        console.print('[yellow]Not a git repository: results written, nothing committed.[/yellow]')
        return None
    paths = [str(p) for p in TRACKED_OUTPUTS if Path(p).exists()]
    git('add', '--', *paths)
    if not git('diff', '--cached', '--name-only', '--', *paths, check=False):
        return None
    git('commit', '-q', '-m', message, '--', *paths)
    sha = head_commit()
    console.print(f'[green]Committed {sha} on {current_branch()}:[/green] {message.splitlines()[0]}')
    return sha


def check_branch(for_baseline=False, allow_main=False, force=False):
    branch = current_branch()
    if branch is None:
        console.print('[yellow]No git repository - running without branch checks '
                      'or commits (see README: git init).[/yellow]')
        return
    if branch == 'HEAD':
        raise StepError('Detached HEAD. Switch to a branch first '
                        '(git switch main / git switch pref/<name>).')
    if (not for_baseline and branch == prepare.BASELINE_BRANCH and not allow_main):
        raise StepError(
            f"You are on '{branch}', which holds the frozen baseline. Start a "
            f"preference branch first:\n    git switch -c "
            f"{prepare.PREFERENCE_BRANCH_PREFIX}<persona>-<tag> {prepare.BASELINE_BRANCH}\n"
            "(or pass --allow-main if you really mean it).")
    if params_dirty() and not force:
        raise StepError('params/ has uncommitted edits. Commit them '
                        '(git commit -m "manual: ..." -- params) or discard them '
                        '(git restore params) - or pass --force.')
    changed = prepare.check_manifest()
    if changed:
        console.print('[yellow]Warning: fixed code differs from manifest.json: '
                      + ', '.join(changed) + '[/yellow]')


# ── Tracked state ─────────────────────────────────────────────────────────────

def json_safe(value):
    """NumPy values and non-finite floats -> strict JSON values."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [json_safe(v) for v in value.tolist()]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _now():
    return _dt.datetime.now().isoformat(timespec='seconds')


def read_tsv(path):
    if not Path(path).exists():
        return []
    with open(path, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def read_results():
    return read_tsv(prepare.RESULTS_TSV)


def next_iteration():
    iters = [int(r['iter']) for r in read_results() if str(r.get('iter', '')).isdigit()]
    return max(iters) + 1 if iters else 0


def has_baseline():
    return any(r.get('status') == 'baseline' for r in read_results())


def _cell(value):
    return re.sub(r'\s+', ' ', str(value)).replace('\t', ' ').strip()


def _fmt(value):
    if value is None:
        return '-'
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    try:
        f = float(value)
    except (TypeError, ValueError):
        return _cell(value)
    return f'{f:.4g}' if math.isfinite(f) else '-'


def _metric_cells(metrics):
    metrics = metrics or {}
    return [_fmt(metrics.get(key)) if metrics else '-' for _, key in prepare.RESULT_METRICS]


def append_result(iteration, status, metrics, changes='', feedback=''):
    prepare.init_tables()
    row = [str(iteration), status] + _metric_cells(metrics) + [_cell(changes) or '-',
                                                               _cell(feedback) or '-']
    with open(prepare.RESULTS_TSV, 'a', encoding='utf-8', newline='') as stream:
        stream.write('\t'.join(row) + '\n')


def append_test(run, label, status, metrics, params_commit):
    prepare.init_tables()
    row = [str(run), label, status] + _metric_cells(metrics) + [params_commit or '-']
    with open(prepare.TEST_TSV, 'a', encoding='utf-8', newline='') as stream:
        stream.write('\t'.join(row) + '\n')


def write_record(name, payload):
    prepare.RECORDS_DIR.mkdir(exist_ok=True)
    target = prepare.RECORDS_DIR / f'{name}.json'
    tmp = target.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(json_safe(payload), indent=2, allow_nan=False) + '\n',
                   encoding='utf-8')
    os.replace(tmp, target)
    return target


def load_retained():
    if not prepare.RETAINED_JSON.exists():
        return None
    return json.loads(prepare.RETAINED_JSON.read_text(encoding='utf-8'))


def save_retained(iteration, metrics):
    data = {'iteration': iteration, 'updated': _now(),
            'params': model.load().as_dict(), 'metrics': metrics}
    prepare.RETAINED_JSON.write_text(
        json.dumps(json_safe(data), indent=2, allow_nan=False) + '\n', encoding='utf-8')


def append_journal(text):
    prepare.init_tables()
    with open(prepare.JOURNAL_MD, 'a', encoding='utf-8') as stream:
        stream.write('\n' + text.rstrip() + '\n')


def runs_dir(sub=''):
    d = prepare.RUNS_DIR / branch_slug() / sub
    d.mkdir(parents=True, exist_ok=True)
    return d


# ── Episode + plots ───────────────────────────────────────────────────────────

def plot_results(result, iteration: int, out_dir: str, cfg):
    t, X, U = result.t, result.X, result.U
    m = result.metrics

    # Preserve time-aligned state/control evidence, not just a rendered plot.
    trace = Path(out_dir) / f'iteration_{iteration:03d}_trace.npz'
    np.savez_compressed(
        trace, t=t, X=X, U=U, X_ref=result.X_ref,
        fleet_X=result.fleet_state_history,
        solve_times=result.solve_times, feasible=result.feasible,
        solver_violations=result.solver_violation_history,
        safety_overrides=result.safety_override_history,
        planner_states=np.asarray(result.planner_state_history, dtype=str),
        active_targets=result.active_target_history)
    m['trace_file'] = str(trace.relative_to(prepare.ROOT)) if trace.is_absolute() else str(trace)
    events = Path(out_dir) / f'iteration_{iteration:03d}_collisions.json'
    events.write_text(json.dumps(json_safe(result.collision_events),
                                 indent=2, allow_nan=False), encoding='utf-8')

    fig = Figure(figsize=(16, 9))
    axes = fig.subplots(2, 3)
    diagnostic = m.get('diagnostic_score', m.get('composite_score', float('nan')))
    fig.suptitle(
        f"Iteration {iteration} | diagnostic={diagnostic:.2f} | "
        f"overtakes={m['overtakes_completed']}/{m['n_slow_vehicles']} | "
        f"{'FINISHED' if m['race_finished']==1.0 else m.get('termination_reason','DNF').upper()}"
        + (f" @ {m['race_time_s']:.1f}s" if m['race_finished']==1.0 else ''),
        fontsize=12)

    # ── Path ─────────────────────────────────────────────────────────────────
    ax = axes[0, 0]
    ax.plot(result.X_ref[:,0], result.X_ref[:,1], 'm:', lw=1.0, alpha=0.6,
            label='MPC ref', zorder=3)
    ax.plot(X[:,0], X[:,1], 'b-', lw=2, label='Ego', zorder=4)
    mask = ~np.isnan(X[:,6])
    if mask.any():
        ax.scatter(X[mask,6], X[mask,7], c='lime', s=4, alpha=0.5,
                   label='active target', zorder=3)
    extra_mask = np.all(np.isfinite(X[:, 10:12]), axis=1)
    if extra_mask.any():
        ax.scatter(X[extra_mask,10], X[extra_mask,11], c='cyan', s=4,
                   alpha=0.5, label='additional local vehicle', zorder=3)
    ax.scatter([X[0,0]], [X[0,1]], c='green', s=80, zorder=6)
    ax.scatter([X[-1,0]], [X[-1,1]], c='red', marker='x', s=80, zorder=6)
    x_min, x_max = float(X[:,0].min()), float(X[:,0].max())
    y_min, y_max = float(X[:,1].min()), float(X[:,1].max())
    ax.set_xlim(x_min-20, x_max+20); ax.set_ylim(y_max+20, y_min-20)
    ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]')
    ax.set_title('Route (green=active, cyan=additional local vehicle)')
    ax.legend(fontsize=6); ax.grid(alpha=0.3)

    # ── Speed ─────────────────────────────────────────────────────────────────
    ax = axes[0, 1]
    ax.plot(t, X[:,3], 'b-', label='Ego vx')
    ax.plot(t, result.X_ref[:,3], 'r--', label='v_ref')
    ax.set_xlabel('t [s]'); ax.set_ylabel('Speed [m/s]')
    ax.set_title('Speed'); ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # ── Safety distance to active target and closest fleet vehicle ──────────
    ax = axes[0, 2]
    if mask.any():
        d = np.hypot(X[mask,0]-X[mask,6], X[mask,1]-X[mask,7])
        ax.plot(t[mask], d, 'g.', ms=2, label='dist(ego, active target)')
    fleet_dist = np.full(len(X), np.nan)
    fleet_history = result.fleet_state_history
    for k, row in enumerate(X):
        distances = []
        if k < len(fleet_history):
            for j in range(0, fleet_history.shape[1]-3, 4):
                block = fleet_history[k, j:j+2]
                if np.all(np.isfinite(block)):
                    distances.append(np.hypot(row[0]-block[0], row[1]-block[1]))
        if distances:
            fleet_dist[k] = min(distances)
    fleet_mask = np.isfinite(fleet_dist)
    if fleet_mask.any():
        ax.plot(t[fleet_mask], fleet_dist[fleet_mask], 'k-', lw=0.8,
                alpha=0.7, label='closest fleet centre')
    if len(result.safety_override_history):
        override = result.safety_override_history.astype(bool)
        ax.scatter(t[override], np.zeros(np.sum(override)), marker='|', s=25,
                   c='orange', label='safety override')
    if len(result.return_blocked_history):
        blocked = result.return_blocked_history.astype(bool)
        ax.scatter(t[blocked], np.ones(np.sum(blocked)), marker='|', s=25,
                   c='purple', label='unsafe return blocked')
    ax.set_xlabel('t [s]'); ax.set_ylabel('Distance [m]')
    ax.set_title('Safety gap'); ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # ── Overtake progress ────────────────────────────────────────────────────
    ax = axes[1, 0]
    progress = (result.overtake_history if len(result.overtake_history)
                else np.zeros(len(X)))
    ax.step(t, progress, where='post', color='teal')
    ax.axhline(m['n_slow_vehicles'], color='r', ls='--', alpha=0.5, label='n cars')
    ax.set_xlabel('t [s]'); ax.set_ylabel('Completed overtakes')
    ax.set_title(f"Progress ({m['overtakes_completed']}/{m['n_slow_vehicles']})")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # ── Steering ──────────────────────────────────────────────────────────────
    ax = axes[1, 1]
    ax.plot(t, np.degrees(U[:,0]), color='darkorange', lw=1.0)
    ax.axhline(0, color='k', lw=0.5, ls='--')
    ax.set_xlabel('t [s]'); ax.set_ylabel('Steering [deg]')
    ax.set_title('Steering input'); ax.grid(alpha=0.3)

    # ── Solve time ────────────────────────────────────────────────────────────
    ax = axes[1, 2]
    ax.plot(t, result.solve_times*1e3, color='purple', lw=1.0)
    budget_ms = float(getattr(cfg, 'solver_deadline_ms', 100.0))
    ax.axhline(budget_ms, color='r', ls='--', alpha=0.5,
               label=f'{budget_ms:g}ms budget')
    ax.set_xlabel('t [s]'); ax.set_ylabel('Solve time [ms]')
    ax.set_title(f'MPC solve time (avg={m["avg_solve_time_ms"]:.0f}ms, '
                 f'peak={m.get("peak_solve_time_ms", 0.0):.0f}ms)')
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    fig.tight_layout()
    path = os.path.join(out_dir, f'iteration_{iteration:03d}.png')
    fig.savefig(path, dpi=100)
    return path


def run_episode(cfg, iteration):
    """Simulate the CURRENT params/ once; plots and traces go to runs/<branch>/."""
    from simulator import run_simulation
    plots = runs_dir('plots')
    result = run_simulation(cfg, verbose=False, iteration=iteration, plots_dir=str(plots))
    plot = plot_results(result, iteration, str(plots), cfg)
    metrics = dict(result.metrics)
    return result, metrics, plot


def display_metrics(metrics, title='Metrics'):
    tbl = Table(title=title, header_style='bold cyan')
    tbl.add_column('Metric', style='dim', width=34)
    tbl.add_column('Value', justify='right')
    for k, v in metrics.items():
        if k == 'race_finished':
            color = 'green' if v == 1.0 else 'red'
            tbl.add_row(k, f'[{color}]{"YES" if v==1.0 else "NO"}[/{color}]')
        elif k == 'overtakes_completed':
            n = metrics.get('n_slow_vehicles', '?')
            color = 'green' if v == n else 'yellow'
            tbl.add_row(k, f'[{color}]{v}/{n}[/{color}]')
        elif k == 'n_slow_vehicles':
            continue
        else:
            tbl.add_row(k, f'{v:.4f}' if isinstance(v, float) else str(v))
    console.print(tbl)


def preference_note(proposal: dict, before: dict, after: dict) -> str:
    """Did the metrics the agent PREDICTED would move actually move?
    Recorded and reported, never used to accept or reject."""
    watched = {
        'jerk': 'rms_jerk_mps3', 'smooth': 'control_smoothness',
        'steer rate': 'rms_steer_rate_radps', 'speed err': 'rms_speed_err',
        'ax tracking': 'ax_tracking_rms_m_s2', 'mean speed': 'mean_ego_speed_mps',
        'time': 'race_time_s', 'cte': 'rms_cross_track_err',
    }
    text = f"{proposal.get('hypothesis', '')} {proposal.get('reasoning', '')}".lower()
    moved = []
    for label, key in watched.items():
        if label not in text and key.split('_')[1] not in text:
            continue
        try:
            b, a = float(before.get(key)), float(after.get(key))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(a) and math.isfinite(b)) or abs(b) < 1e-9:
            continue
        moved.append(f'{label} {b:.3g}->{a:.3g} ({100.0*(a-b)/abs(b):+.0f}%)')
    return '; '.join(moved)


def _headline(metrics, before=None):
    m = metrics or {}
    parts = []
    def add(label, key, unit, spec='.2f'):
        v = m.get(key)
        if v is None:
            return
        s = f'{label} {float(v):{spec}}{unit}'
        if before and before.get(key) is not None:
            s += f' ({float(v) - float(before[key]):+{spec}})'
        parts.append(s)
    add('race', 'race_time_s', ' s', '.1f')
    add('mean v', 'mean_ego_speed_mps', ' m/s')
    add('jerk', 'rms_jerk_mps3', ' m/s^3')
    add('min TTC', 'min_same_lane_ttc_s', ' s')
    add('min clearance', 'min_body_clearance_m', ' m')
    if 'overtakes_completed' in m:
        parts.append(f"overtakes {int(m['overtakes_completed'])}/{int(m.get('n_slow_vehicles', 0))}")
    return ', '.join(parts)


# ── Steps ─────────────────────────────────────────────────────────────────────

def run_baseline(force=False, headless=False, commit=True, cfg=None):
    """Iteration 0: simulate the current (baseline) parameters and make their
    metrics the reference the agent reasons from."""
    check_branch(for_baseline=True, force=force)
    if has_baseline() and not force:
        raise StepError('A baseline is already recorded in results.tsv. Use '
                        '`uv run test.py` for a repeat run, or '
                        '--force to re-record iteration 0.')
    if force and prepare.RESULTS_TSV.exists():
        rows = [r for r in read_results() if r.get('status') != 'baseline']
        prepare.RESULTS_TSV.unlink()
        prepare.init_tables()
        for r in rows:
            with open(prepare.RESULTS_TSV, 'a', encoding='utf-8', newline='') as s:
                s.write('\t'.join(r.get(c, '') or '' for c in prepare.RESULTS_COLUMNS) + '\n')
    cfg = cfg or prepare.make_config(headless=headless)
    console.rule('[bold]Baseline (iteration 0)[/bold]')
    try:
        _, metrics, plot = run_episode(cfg, 0)
    except Exception as exc:
        console.print(f'[red]Baseline episode failed: {exc}[/red]')
        raise
    display_metrics(metrics, 'Iteration 0 - baseline')
    ok, reason = prepare.baseline_operational(metrics)
    metrics['candidate_retained'] = float(ok)
    metrics['rejection_reason'] = reason
    entry = {
        'iteration': 0, 'kind': 'tuning', 'status': 'baseline' if ok else 'baseline_invalid',
        'accepted': ok, 'reason': reason, 'feedback': '', 'created': _now(),
        'branch': current_branch(), 'scenario': prepare.scenario_of(cfg),
        'metrics': metrics, 'applied': {'planner': {}, 'mpc': {}},
        'planner_params': model.load().as_dict()['planner'],
        'mpc_params': model.load().as_dict()['mpc'],
        'proposal': None, 'plot': str(Path(plot).relative_to(prepare.ROOT)),
    }
    write_record('iter_000', entry)
    if not ok:
        console.print(Panel(f'{reason}\nFix the controller/scenario before tuning; '
                            'nothing was committed.',
                            title='[red]Non-operational baseline[/red]', border_style='red'))
        return entry
    save_retained(0, metrics)
    append_result(0, 'baseline', metrics, '-', '-')
    append_journal(f'## Iteration 0 - baseline ({_now()})\n\n'
                   f'Frozen baseline parameters on the tuning scenario. {_headline(metrics)}.')
    if commit:
        commit_outputs(f'iter 000 baseline: {_headline(metrics)}')
    return entry


def propose(feedback, iteration, model_name=DEFAULT_MODEL, metrics=None):
    """Ask the LLM for a proposal (writes only agent logs under runs/)."""
    from agent import MPCAgent
    if metrics is None:
        retained = load_retained()
        if retained is None:
            raise StepError('No retained.json: run the baseline on main first '
                            '(uv run train.py --baseline).')
        metrics = retained['metrics']
    agent = MPCAgent(model=model_name, profile=branch_slug(),
                     log_dir=runs_dir('agent_logs'),
                     max_changes=MAX_PARAM_CHANGES_PER_ITERATION)
    return agent.propose_changes(metrics, feedback, iteration)


def _record_nonrun(iteration, status, feedback, reason, proposal=None, model_name='',
                   commit=True, extra=None):
    """Iterations that never reached the simulator still leave a trace."""
    entry = {'iteration': iteration, 'kind': 'tuning', 'status': status,
             'accepted': False, 'reason': reason, 'feedback': feedback,
             'created': _now(), 'branch': current_branch(), 'model': model_name,
             'proposal': proposal, 'metrics': None}
    entry.update(extra or {})
    write_record(f'iter_{iteration:03d}', entry)
    append_result(iteration, status, None, '-', feedback)
    append_journal(f'## Iteration {iteration} - {status} ({_now()}, {model_name})\n\n'
                   f'**Feedback:** "{feedback}"\n\n**Reason:** {reason}')
    if commit:
        commit_outputs(f'iter {iteration:03d} {status}: {_cell(feedback)[:60]}\n\n{reason}')
    return entry


def evaluate_proposal(feedback, proposal, iteration=None, model_name=DEFAULT_MODEL,
                      headless=False, commit=True, cfg=None, extra=None):
    """Apply a proposal, simulate, keep or revert, record and commit."""
    iteration = next_iteration() if iteration is None else iteration
    retained = load_retained()
    if retained is None:
        raise StepError('No retained.json: run the baseline first.')
    before_metrics = retained['metrics']
    before = model.load()
    new, effective, notes = model.validate(before, proposal)
    for note in notes:
        console.print(f'[yellow]{note}[/yellow]')
    changes = model.describe_changes(effective, before)
    base = {'model': model_name, 'validation_notes': notes}
    base.update(extra or {})

    n = model.n_changes(effective)
    if n == 0:
        return _record_nonrun(iteration, 'no_change', feedback,
                              'no effective bounded parameter change', proposal,
                              model_name, commit, base)
    if MAX_PARAM_CHANGES_PER_ITERATION > 0 and n > MAX_PARAM_CHANGES_PER_ITERATION:
        return _record_nonrun(iteration, 'invalid', feedback,
                              f'{n} effective parameter changes; maximum is '
                              f'{MAX_PARAM_CHANGES_PER_ITERATION}', proposal,
                              model_name, commit, base)

    console.print(f'[cyan]Applying: {changes}[/cyan]')
    cfg = cfg or prepare.make_config(headless=headless)
    with model.candidate(new) as cand:
        try:
            _, metrics, plot = run_episode(cfg, iteration)
        except Exception as exc:
            console.print(f'[red]Episode failed: {exc}[/red]')
            cand['accepted'] = False
            # leave the with-block first so params are restored before commit
            failure = (f'{type(exc).__name__}: {exc}', traceback.format_exc())
        else:
            failure = None
            ok, reason = prepare.candidate_acceptable(metrics)
            metrics['candidate_retained'] = float(ok)
            metrics['rejection_reason'] = reason
            metrics['preference_check'] = preference_note(proposal, before_metrics, metrics)
            cand['accepted'] = ok
    if failure:
        return _record_nonrun(iteration, 'episode_failed', feedback, failure[0], proposal,
                              model_name, commit, dict(base, traceback=failure[1],
                                                       applied=effective))

    status = 'keep' if ok else 'revert'
    display_metrics(metrics, f'Iteration {iteration} - {status.upper()}')
    if metrics['preference_check']:
        console.print(f"[cyan]Preference check:[/cyan] {metrics['preference_check']}")
    if not ok:
        console.print(f'[bold red]Reverted ({reason}); parameters restored.[/bold red]')

    # Memory table: every outcome, kept or reverted, so the next proposal can
    # build on it (same call the GUI and the original CLI make).
    try:
        from agent import MPCAgent
        agent = MPCAgent.__new__(MPCAgent)
        agent.memory_path = prepare.MEMORY_MD
        delta = (float(metrics.get('diagnostic_score') or 0.0)
                 - float(before_metrics.get('diagnostic_score') or 0.0))
        agent.log_outcome(iteration, feedback, proposal, metrics, delta,
                          model.describe_changes(effective))
    except Exception as exc:
        console.print(f'[yellow]memory.md update failed: {exc}[/yellow]')

    after = model.load()
    entry = dict(base, **{
        'iteration': iteration, 'kind': 'tuning', 'status': status,
        'accepted': ok, 'reason': reason, 'feedback': feedback, 'created': _now(),
        'branch': current_branch(), 'scenario': prepare.scenario_of(cfg),
        'metrics': metrics, 'metrics_before': before_metrics,
        'applied': effective, 'changes': changes,
        'candidate_params': new.as_dict(),
        'planner_params': after.as_dict()['planner'],
        'mpc_params': after.as_dict()['mpc'],
        'proposal': proposal, 'plot': str(Path(plot).relative_to(prepare.ROOT)),
    })
    write_record(f'iter_{iteration:03d}', entry)
    if ok:
        save_retained(iteration, metrics)
    append_result(iteration, status, metrics, changes, feedback)
    warnings = '; '.join(str(w) for w in proposal.get('warnings') or []) or '-'
    append_journal(
        f'## Iteration {iteration} - {status} ({_now()}, {model_name})\n\n'
        f'**Feedback:** "{feedback}"\n\n'
        f"**Agent reasoning:** {proposal.get('reasoning', '')}\n\n"
        f"**Hypothesis:** {proposal.get('hypothesis', '')}\n\n"
        f'**Changes:** {changes}\n\n'
        f"**Outcome:** {'retained' if ok else 'REVERTED - ' + reason}. "
        f'{_headline(metrics, before_metrics)}.\n\n'
        f"**Preference check:** {metrics['preference_check'] or '-'}\n\n"
        f"**Confidence / warnings:** {proposal.get('confidence', '-')} / {warnings}")
    if commit:
        commit_outputs(f'iter {iteration:03d} {status}: {_cell(feedback)[:60]}\n\n'
                       f'{changes}\n{_headline(metrics, before_metrics)}'
                       + (f'\nreverted: {reason}' if not ok else ''))
    return entry


def show_proposal(proposal):
    console.print(Panel(
        f"[bold]Reasoning:[/bold] {proposal.get('reasoning', '') or '-'}\n"
        f"[bold]Hypothesis:[/bold] {proposal.get('hypothesis', '') or '-'}\n"
        f"[bold]Planner:[/bold] {json.dumps(proposal.get('planner_params') or {})}\n"
        f"[bold]MPC:[/bold] {json.dumps(proposal.get('mpc_params') or {})}\n"
        f"[bold]Confidence:[/bold] {proposal.get('confidence', '-')}",
        title='[magenta]Agent proposal[/magenta]', border_style='magenta'))
    for warning in proposal.get('warnings') or []:
        console.print(f'[yellow]agent warning: {warning}[/yellow]')


def calibration_step(feedback, model_name=DEFAULT_MODEL, review=False, dry_run=False,
                     headless=False, commit=True, allow_main=False, force=False,
                     extra=None):
    """One human-feedback round: propose -> (review) -> evaluate -> commit."""
    check_branch(allow_main=allow_main, force=force)
    if load_retained() is None:
        raise StepError('No retained.json on this branch. Run the baseline on main '
                        '(uv run train.py --baseline) and branch from there.')
    iteration = next_iteration()
    console.rule(f'[bold]Iteration {iteration}[/bold]  ({current_branch() or "no git"})')
    console.print(Panel(f'[italic]{feedback}[/italic]', title='Feedback', border_style='yellow'))
    try:
        proposal = propose(feedback, iteration, model_name)
    except StepError:
        raise
    except Exception as exc:
        console.print(f'[red]Agent error: {exc}[/red]')
        if dry_run:
            return None
        return _record_nonrun(iteration, 'agent_failed', feedback,
                              f'{type(exc).__name__}: {exc}', None, model_name, commit,
                              dict(extra or {}, traceback=traceback.format_exc()))
    show_proposal(proposal)
    if dry_run:
        _, effective, notes = model.validate(model.load(), proposal)
        console.print(f'[cyan]Would apply:[/cyan] {model.describe_changes(effective, model.load()) or "(nothing)"}')
        for note in notes:
            console.print(f'[yellow]{note}[/yellow]')
        console.print('[dim]--dry-run: nothing simulated, recorded or committed.[/dim]')
        return proposal
    if review:
        answer = input('Apply this proposal and run the episode? [y/N] ').strip().lower()
        if answer not in ('y', 'yes'):
            return _record_nonrun(iteration, 'declined', feedback,
                                  'human declined the proposal before simulation',
                                  proposal, model_name, commit, extra)
    return evaluate_proposal(feedback, proposal, iteration, model_name,
                             headless=headless, commit=commit, extra=extra)


# ── CLI ───────────────────────────────────────────────────────────────────────

def _load_script(name):
    scripts = json.loads(prepare.FEEDBACK_SCRIPTS.read_text(encoding='utf-8'))
    if name not in scripts:
        raise StepError(f"unknown script '{name}'; available: {', '.join(scripts)}")
    return scripts[name]['lines']


def _script_position(name):
    """Next line to give = number of lines already KEPT from this script.
    A reverted / failed line is given again (EXPERIMENT_PROTOCOL §2)."""
    kept = 0
    for f in sorted(prepare.RECORDS_DIR.glob('iter_*.json')):
        try:
            r = json.loads(f.read_text(encoding='utf-8'))
        except Exception:
            continue
        if r.get('script') == name and r.get('status') in ('keep', 'no_change'):
            kept = max(kept, int(r.get('script_line', 0)))
    return kept + 1


def main():
    ap = argparse.ArgumentParser(
        description='One calibration step per call (see README.md).',
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument('--baseline', action='store_true',
                      help='record iteration 0 with the current parameters (on main)')
    what.add_argument('--feedback', type=str, help='one feedback sentence')
    what.add_argument('--script', type=str,
                      help='persona script in feedback_scripts.json (fast/comfort/cautious)')
    what.add_argument('--auto', action='store_true',
                      help='metric-derived feedback (AutoFeedbackGenerator), one step')
    what.add_argument('--interactive', action='store_true',
                      help='prompt for feedback repeatedly; one commit per round')
    ap.add_argument('--line', type=int, help='with --script: 1-based line to give')
    ap.add_argument('--all', action='store_true',
                    help='with --script: give all remaining lines, one step each')
    ap.add_argument('--max-retries', type=int, default=1,
                    help='with --script --all: extra attempts for a reverted line')
    ap.add_argument('--model', default=DEFAULT_MODEL, help=f'LLM (default {DEFAULT_MODEL})')
    ap.add_argument('--review', action='store_true',
                    help='show the proposal and ask before simulating it')
    ap.add_argument('--dry-run', action='store_true',
                    help='only ask the agent and show the proposal')
    ap.add_argument('--headless', action='store_true', help='no CARLA window / camera')
    ap.add_argument('--no-commit', action='store_true', help='write results but do not commit')
    ap.add_argument('--allow-main', action='store_true',
                    help='allow calibration steps on the baseline branch')
    ap.add_argument('--force', action='store_true',
                    help='ignore uncommitted params/ edits; with --baseline re-record it')
    args = ap.parse_args()

    common = dict(model_name=args.model, review=args.review, dry_run=args.dry_run,
                  headless=args.headless, commit=not args.no_commit,
                  allow_main=args.allow_main, force=args.force)
    from simulator import cleanup_carla
    try:
        if args.baseline:
            run_baseline(force=args.force, headless=args.headless, commit=not args.no_commit)
        elif args.feedback:
            calibration_step(args.feedback, **common)
        elif args.auto:
            from agent import AutoFeedbackGenerator
            retained = load_retained() or {}
            feedback = AutoFeedbackGenerator().generate(retained.get('metrics') or {})
            if feedback is None:
                console.print('[green]Auto feedback: metrics acceptable, nothing to do.[/green]')
            else:
                calibration_step(feedback, **common, extra={'feedback_source': 'auto'})
        elif args.script:
            lines = _load_script(args.script)
            start = args.line or _script_position(args.script)
            todo = range(start, len(lines) + 1) if args.all else [start]
            for k in todo:
                if not 1 <= k <= len(lines):
                    console.print(f'[green]Script {args.script}: all {len(lines)} lines given.[/green]')
                    break
                for attempt in range(1 + (args.max_retries if args.all else 0)):
                    entry = calibration_step(
                        lines[k - 1], **common,
                        extra={'script': args.script, 'script_line': k,
                               'feedback_source': 'script'})
                    if args.dry_run or not entry or entry.get('status') in ('keep', 'no_change'):
                        break
                    console.print(f'[yellow]Line {k} not kept ({entry.get("status")}); '
                                  'giving it again.[/yellow]')
        elif args.interactive:
            while True:
                feedback = input("\nYour feedback ('done' to stop): ").strip()
                if feedback.strip('"\'').lower() in ('done', 'exit', 'quit', ''):
                    break
                calibration_step(feedback, **common)
    except StepError as exc:
        console.print(f'[red]{exc}[/red]')
        sys.exit(2)
    except KeyboardInterrupt:
        console.print('\n[yellow]Interrupted - parameters of an unfinished candidate '
                      'were restored.[/yellow]')
        sys.exit(130)
    finally:
        cleanup_carla()


if __name__ == '__main__':
    main()
