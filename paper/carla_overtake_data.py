"""Records of the two carla_overtake paper sessions, read from their git branches.

Shared by carla_overtake_figures.py (Fig. 6) and carla_overtake_tables.py (Tables 4-6).

  carla_overtake/paper/fast      fast driver,     4 feedback sentences
  carla_overtake/paper/cautious  cautious driver, 5 feedback sentences

On each branch, carla_overtake/paper_session/ holds the browser-app project of the
session: results/iter_NNN.json (000.. tuning, 1000+ held-out) and
plots/iteration_NNN_trace.npz. Nothing is checked out: files are read with `git show`.
"""
from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
FOLDER = "carla_overtake/paper_session"
BRANCHES = {"fast": "carla_overtake/paper/fast", "cautious": "carla_overtake/paper/cautious"}
TABLE6_RUN = 1000          # the held-out run of each session reported in Table 6


def _ref(branch: str) -> str:
    """The local branch if there is one, else origin/<branch> (a fresh clone)."""
    for ref in (branch, f"origin/{branch}"):
        p = subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
                           cwd=REPO, capture_output=True)
        if p.returncode == 0:
            return ref
    raise FileNotFoundError(f"branch {branch} not found locally or as origin/{branch}; "
                            "run `git fetch`")


def _show(ref: str, path: str) -> bytes:
    p = subprocess.run(["git", "show", f"{ref}:{FOLDER}/{path}"], cwd=REPO, capture_output=True)
    if p.returncode != 0:
        raise FileNotFoundError(f"{FOLDER}/{path} not found at {ref}")
    return p.stdout


class Session:
    """One paper session: its records by iteration number, and its traces."""

    def __init__(self, name: str):
        self.name = name
        self.ref = _ref(BRANCHES[name])
        names = subprocess.run(["git", "ls-tree", "--name-only", f"{self.ref}:{FOLDER}/results"],
                               cwd=REPO, capture_output=True, text=True, check=True).stdout.split()
        self.records = {}
        for n in names:
            rec = json.loads(_show(self.ref, f"results/{n}"))
            self.records[int(rec["iteration"])] = rec
        self.tuning = sorted(i for i, r in self.records.items() if r["kind"] == "tuning")
        self.heldout = sorted(i for i, r in self.records.items() if r["kind"] == "validation")

    def metrics(self, i: int) -> dict:
        return self.records[i]["metrics"]

    def params(self, i: int) -> dict:
        return {"planner": self.records[i]["planner_params"], "mpc": self.records[i]["mpc_params"]}

    def trace(self, i: int):
        return np.load(io.BytesIO(_show(self.ref, f"plots/iteration_{i:03d}_trace.npz")),
                       allow_pickle=False)


def first_pass(trace) -> tuple[float, float] | None:
    """Time [s] and route position [m] (ego path length) at which the first lane change
    out of the ego lane starts, or None if the run never overtakes."""
    st = trace["planner_states"]
    starts = [i for i in range(len(st)) if st[i] == "LC_LEFT" and (i == 0 or st[i - 1] != "LC_LEFT")]
    if not starts:
        return None
    i = starts[0]
    xy = trace["X"][: i + 1, :2]
    return float(trace["t"][i]), float(np.sum(np.hypot(*np.diff(xy, axis=0).T)))


def path_length(trace) -> float:
    """Length [m] of the ego path, i.e. of the route driven."""
    xy = trace["X"][:, :2]
    return float(np.sum(np.hypot(*np.diff(xy, axis=0).T)))


def finish_time(trace) -> float:
    """Time [s] at which the ego reached the finish circle (the last trace sample)."""
    return float(trace["t"][-1])
