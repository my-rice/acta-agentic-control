"""Bounded numerical parameters for the fixed MPC implementation.

The tuning agent may propose values for these fields.  It may not rewrite
``mpc_controller.py`` or change hard actuator/obstacle constraints.
"""
import json
import math
import os
from dataclasses import asdict, dataclass, fields

import numpy as np

# Final-code layout: see path_planner.PARAMS_FILE.
MPC_PARAMS_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               'params', 'mpc_params.json')

MPC_PARAM_BOUNDS = {
    'N':          (6, 20),
    'Q_cte':      (5.0, 500.0),
    'Q_psi':      (5.0, 300.0),
    'Q_v':        (100.0, 5000.0),
    'R_steer':    (0.1, 100.0),
    'R_acc':      (0.01, 20.0),
    'dR_steer':   (100.0, 20000.0),
    'dR_acc':     (0.1, 200.0),
    'obstacle_W': (500.0, 20000.0),
}

# obstacle_W's floor (500) is the safety limit; the raise-only ratchet that
# used to sit on top of it is gone so a driver who accepts closer passing
# can be served. Kept as an empty set for importers.
NON_DECREASING_SAFETY_PARAMS = set()


@dataclass
class MPCParams:
    N: int = 10
    Q_cte: float = 60.0
    Q_psi: float = 30.0
    Q_v: float = 1500.0
    R_steer: float = 8.0
    R_acc: float = 0.3
    dR_steer: float = 6000.0
    dR_acc: float = 10.0
    obstacle_W: float = 2500.0


def _coerce(name, value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f'{name} must be finite')
    lo, hi = MPC_PARAM_BOUNDS[name]
    number = float(np.clip(number, lo, hi))
    return int(round(number)) if name == 'N' else number


def load_mpc_params(path: str = MPC_PARAMS_FILE) -> MPCParams:
    params = MPCParams()
    if not os.path.exists(path):
        return params
    try:
        with open(path, encoding='utf-8') as stream:
            data = json.load(stream)
        if not isinstance(data, dict):
            return params
        for field in fields(MPCParams):
            if field.name in data:
                try:
                    setattr(params, field.name,
                            _coerce(field.name, data[field.name]))
                except (TypeError, ValueError):
                    pass
    except (OSError, ValueError, TypeError):
        pass
    return params


def save_mpc_params(params: MPCParams, path: str = MPC_PARAMS_FILE):
    temporary = path + '.tmp'
    with open(temporary, 'w', encoding='utf-8') as stream:
        json.dump(asdict(params), stream, indent=2, allow_nan=False)
    os.replace(temporary, path)


def ensure_mpc_params_file(path: str = MPC_PARAMS_FILE) -> MPCParams:
    if not os.path.exists(path):
        params = MPCParams()
        save_mpc_params(params, path)
        return params
    return load_mpc_params(path)


def validate_mpc_update(current: MPCParams, update: dict):
    """Return ``(new_params, applied, notes)`` for an agent proposal."""
    params = MPCParams(**asdict(current))
    applied, notes = {}, []
    for name, value in (update or {}).items():
        if name not in MPC_PARAM_BOUNDS:
            notes.append(f"dropped unknown MPC parameter '{name}'")
            continue
        try:
            proposed = float(value)
            bounded = _coerce(name, proposed)
        except (TypeError, ValueError):
            notes.append(f"dropped invalid MPC parameter '{name}'={value!r}")
            continue
        if float(bounded) != proposed:
            lo, hi = MPC_PARAM_BOUNDS[name]
            notes.append(f'bounded {name}: {proposed:g} -> {bounded:g} '
                         f'(bounds [{lo:g}, {hi:g}])')
        setattr(params, name, bounded)
        applied[name] = bounded
    return params, applied, notes
