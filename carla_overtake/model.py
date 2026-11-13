"""
model.py — the calibratable model: a FIXED planner + MPC stack and its
bounded parameter set.

The ASIA counterpart of `model.py`. In ASIA the agent rewrites the model code;
here the code is fixed (stack/path_planner.py, stack/mpc_controller.py) and
the agent may only move the 21 bounded numbers stored in

    params/planner_params.json   12 planner / reference-governor parameters
    params/mpc_params.json        9 MPC cost / horizon parameters

Those two files are the model's "weights". Git tracks them, so
`git diff main pref/<name> -- params/` is exactly what a preference loop
changed, and every commit on a preference branch is one calibration step.

This module is the single gateway to those files:
    load() / save()               read / write both files
    validate(current, proposal)   bounds, integer and invariant checks
    candidate(new)                write a candidate, roll back unless accepted
    diff(a, b), print_table(ps)   reporting

Usage (inspection only):
    uv run model.py               # print current parameters with bounds
"""
import contextlib
import json
import os
from dataclasses import asdict, dataclass

import prepare  # noqa: F401  (puts stack/ on sys.path)
import mpc_params as mp
import path_planner as pp

PLANNER_BOUNDS = pp.PARAM_BOUNDS
MPC_BOUNDS = mp.MPC_PARAM_BOUNDS
PLANNER_FILE = pp.PARAMS_FILE
MPC_FILE = mp.MPC_PARAMS_FILE


@dataclass
class ParameterSet:
    planner: pp.PlannerParams
    mpc: mp.MPCParams

    def as_dict(self):
        return {'planner': asdict(self.planner), 'mpc': asdict(self.mpc)}


def load() -> ParameterSet:
    """Current parameters (clipped to bounds, invariant enforced)."""
    return ParameterSet(pp.load_params(), mp.load_mpc_params())


def _write_json(path, data):
    # Same content as pp.save_params / mp.save_mpc_params, plus a trailing
    # newline and LF endings so git diffs of params/ stay clean.
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8', newline='\n') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')
    os.replace(tmp, path)


def save(ps: ParameterSet):
    _write_json(PLANNER_FILE, asdict(ps.planner))
    _write_json(MPC_FILE, asdict(ps.mpc))


def validate(current: ParameterSet, proposal: dict):
    """Validate an agent proposal against the hard bounds.

    Returns (new_set, effective, notes) where `effective` is
    {'planner': {...}, 'mpc': {...}} holding only keys whose value actually
    changes, and `notes` lists every clip / drop / invariant fix.
    """
    new_p, applied_p, notes_p = pp.validate_update(
        current.planner, (proposal or {}).get('planner_params') or {})
    new_m, applied_m, notes_m = mp.validate_mpc_update(
        current.mpc, (proposal or {}).get('mpc_params') or {})
    effective = {
        'planner': {k: v for k, v in applied_p.items()
                    if abs(float(getattr(current.planner, k)) - float(v)) > 1e-12},
        'mpc': {k: v for k, v in applied_m.items()
                if abs(float(getattr(current.mpc, k)) - float(v)) > 1e-12},
    }
    notes = [f'planner: {n}' for n in notes_p] + [f'MPC: {n}' for n in notes_m]
    return ParameterSet(new_p, new_m), effective, notes


def n_changes(effective: dict) -> int:
    return len(effective.get('planner') or {}) + len(effective.get('mpc') or {})


def describe_changes(effective: dict, before: ParameterSet = None) -> str:
    """'planner: cruise_speed 16->19; MPC: Q_v 2000->2800'"""
    parts = []
    for group, label, attr in (('planner', 'planner', 'planner'), ('mpc', 'MPC', 'mpc')):
        items = []
        for k, v in (effective.get(group) or {}).items():
            if before is not None:
                items.append(f'{k} {getattr(getattr(before, attr), k):g}->{v:g}')
            else:
                items.append(f'{k}={v:g}')
        if items:
            parts.append(f'{label}: ' + ', '.join(items))
    return '; '.join(parts)


@contextlib.contextmanager
def candidate(new: ParameterSet):
    """Write `new` to params/, and restore the previous files unless the body
    sets state['accepted'] = True. A `finally` covers exceptions, Ctrl+C and
    failures in logging/plotting between the episode and the decision."""
    saved = {path: open(path, 'rb').read() for path in (PLANNER_FILE, MPC_FILE)}
    state = {'accepted': False}
    save(new)
    try:
        yield state
    finally:
        if not state['accepted']:
            for path, data in saved.items():
                with open(path, 'wb') as stream:
                    stream.write(data)


def diff(a: ParameterSet, b: ParameterSet) -> dict:
    """{'planner': {key: (a, b)}, 'mpc': {...}} for keys that differ."""
    da, db = a.as_dict(), b.as_dict()
    return {g: {k: (da[g][k], db[g][k]) for k in da[g] if da[g][k] != db[g][k]}
            for g in ('planner', 'mpc')}


def table_lines(ps: ParameterSet):
    lines = ['  planner (params/planner_params.json)']
    for k, (lo, hi) in PLANNER_BOUNDS.items():
        lines.append(f'    {k:<22}{getattr(ps.planner, k):>10g}   [{lo:g}, {hi:g}]')
    lines.append('  MPC (params/mpc_params.json)')
    for k, (lo, hi) in MPC_BOUNDS.items():
        lines.append(f'    {k:<22}{getattr(ps.mpc, k):>10g}   [{lo:g}, {hi:g}]')
    lines.append('  invariant: trigger_dist >= 1.5*acc_safe_d')
    return lines


def print_table(ps: ParameterSet):
    print('\n'.join(table_lines(ps)))


if __name__ == '__main__':
    print_table(load())
