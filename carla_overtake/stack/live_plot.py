"""Drop-in replacement for the matplotlib LivePlotter.

Same constructor and method signatures simulator.py expects
(LivePlotter(cfg, iteration) / .set_iteration() / .update() / .close()), but it
streams telemetry to the browser instead of drawing. Keeping the interface
identical is what lets the simulation modules stay byte-identical copies.
"""
import math

import numpy as np

import gui_bridge


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


class LivePlotter:
    def __init__(self, cfg, iteration: int = 0):
        self.cfg = cfg
        self.iteration = int(iteration)
        self._sent = 0
        self._route_sent = False
        self.deadline_ms = float(getattr(cfg, 'solver_deadline_ms', 100.0))

    def set_iteration(self, iteration: int):
        self.iteration = int(iteration)
        self._sent = 0
        self._route_sent = False

    # -- one-time route geometry ------------------------------------------
    def _send_route(self):
        if self._route_sent:
            return
        try:
            import simulator
            itf = getattr(simulator, '_carla_interface', None)
            wps = list(getattr(itf, 'waypoints', []) or [])
            if wps:
                gui_bridge.set_state(route=[[_f(w[0]), _f(w[1])] for w in wps])
                self._route_sent = True
        except Exception:
            pass

    def update(self, t, X, U, X_ref, solve_times, planner_states, overtakes):
        self._send_route()
        n = len(t)
        if n <= self._sent:
            return
        lo = self._sent
        frames = []
        for k in range(lo, n):
            row = X[k]
            others = []
            # columns 6.. are (x, y, yaw, vx) per visible vehicle
            for idx in range(6, len(row) - 3, 4):
                vals = row[idx:idx + 4]
                if np.all(np.isfinite(vals)):
                    others.append([_f(vals[0]), _f(vals[1]),
                                   _f(vals[2]), _f(vals[3])])
            frames.append({
                't': _f(t[k]),
                'x': _f(row[0]), 'y': _f(row[1]), 'yaw': _f(row[2]),
                'v': _f(row[3]),
                'v_ref': _f(X_ref[k][3]),
                'ref_x': _f(X_ref[k][0]), 'ref_y': _f(X_ref[k][1]),
                'steer': _f(U[k][0]), 'accel': _f(U[k][1]),
                'solve_ms': _f(solve_times[k] * 1e3),
                'state': str(planner_states[k]) if k < len(planner_states) else '',
                'overtakes': int(overtakes[k]),
                'others': others,
            })
        self._sent = n
        # Coalesce into one message so the browser gets whole batches.
        gui_bridge.publish('telemetry', frames)

    def close(self):
        pass
