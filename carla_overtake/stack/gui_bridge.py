"""Telemetry hub shared between the simulation thread and the web server.

The simulation is driven by the UNMODIFIED copies of simulator.py /
carla_interface.py / path_planner.py / mpc_controller.py in this folder. The
only seam is live_plot.LivePlotter: simulator._get_live_plotter() imports it by
name, so the shim in this folder is picked up instead of the matplotlib one and
publishes frames here. No simulation code needed changing.
"""
import json
import math
import queue
import threading
import time

_LOCK = threading.Lock()
_SUBSCRIBERS = []              # list[queue.Queue]
_STATE = {
    'phase': 'idle',           # idle | running | done | error
    'iteration': 0,
    'message': '',
    'metrics': None,
    'proposal': None,
    'history': [],             # one entry per completed iteration
    'route': None,
    'progress': 0.0,
}


def subscribe():
    q = queue.Queue(maxsize=2000)
    with _LOCK:
        _SUBSCRIBERS.append(q)
    return q


def unsubscribe(q):
    with _LOCK:
        if q in _SUBSCRIBERS:
            _SUBSCRIBERS.remove(q)


def publish(kind, payload):
    msg = json.dumps({'kind': kind, 'payload': payload, 'ts': time.time()},
                     allow_nan=False, default=_safe)
    with _LOCK:
        dead = []
        for q in _SUBSCRIBERS:
            try:
                q.put_nowait(msg)
            except queue.Full:
                dead.append(q)
        for q in dead:
            _SUBSCRIBERS.remove(q)


def _safe(o):
    try:
        f = float(o)
        return f if math.isfinite(f) else None
    except Exception:
        return str(o)


def set_state(**kw):
    with _LOCK:
        _STATE.update(kw)
    publish('state', snapshot())


def snapshot():
    with _LOCK:
        return dict(_STATE)


def reset_episode():
    set_state(phase='idle', message='', metrics=None, proposal=None,
              route=None, progress=0.0)
