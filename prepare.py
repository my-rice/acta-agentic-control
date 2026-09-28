"""
prepare.py — FIXED experiment protocol. Read-only during experiments.

The ASIA counterpart of `prepare.py`: everything that must be identical for
every preference branch lives here, so that two branches can only differ in
their parameter files (params/*.json) and in the feedback they were given.

It defines
  * the repository layout (where params, records, logs and plots go);
  * the frozen TUNING scenario (Town01, spawn 20 -> 100, 2 slow cars, seed 0)
    and the held-out VALIDATION scenarios V1..V4;
  * the retention gate (`candidate_acceptable`) and the baseline sanity check;
  * the results.tsv / validation.tsv column layout;
  * the provenance manifest (SHA-256 of every fixed module).

Run it once after cloning / `uv sync`:

    uv run prepare.py                  # check environment, write manifest.json
    uv run prepare.py --check-carla    # ...and connect to the CARLA server
    uv run prepare.py --spawn-points   # print Town spawn points and exit

Everything else imports it: `import prepare` also puts stack/ on sys.path, so
`import simulator`, `import path_planner`, ... work from the repo root.
"""
import argparse
import datetime as _dt
import hashlib
import importlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

# ── Layout ────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent
STACK_DIR = ROOT / 'stack'            # fixed control stack (planner, MPC, CARLA)
if str(STACK_DIR) not in sys.path:
    sys.path.insert(0, str(STACK_DIR))

PARAMS_DIR = ROOT / 'params'          # TRACKED: the only thing the agent changes
RECORDS_DIR = ROOT / 'records'        # TRACKED: one JSON per iteration / validation
RUNS_DIR = ROOT / 'runs'              # IGNORED: plots, traces, raw agent logs
RESULTS_TSV = ROOT / 'results.tsv'    # TRACKED: one row per calibration iteration
VALIDATION_TSV = ROOT / 'validation.tsv'  # TRACKED: one row per validation run
JOURNAL_MD = ROOT / 'journal.md'      # TRACKED: human-readable iteration notes
MEMORY_MD = ROOT / 'memory.md'        # TRACKED: the agent's own iteration table
RETAINED_JSON = ROOT / 'retained.json'  # TRACKED: metrics of the retained params
MANIFEST_JSON = ROOT / 'manifest.json'  # TRACKED: code hashes + scenario
AGENT_PROMPT_MD = ROOT / 'agent_prompt.md'  # system prompt of the LLM calibrator
FEEDBACK_SCRIPTS = ROOT / 'feedback_scripts.json'

BASELINE_BRANCH = 'main'
PREFERENCE_BRANCH_PREFIX = 'pref/'

# Every file whose content defines the experiment. A change to any of them
# after the baseline was recorded breaks the "same controller, different
# parameters" claim, so manifest.json stores their hashes.
FIXED_MODULES = [
    'stack/mpc_controller.py', 'stack/path_planner.py', 'stack/simulator.py',
    'stack/carla_interface.py', 'stack/config.py', 'stack/mpc_params.py',
    'stack/vehicle_limits.py', 'stack/actor_ownership.py',
    'prepare.py', 'model.py', 'train.py', 'agent.py', 'agent_prompt.md',
]

# ── Scenarios ─────────────────────────────────────────────────────────────────
# Overrides applied on top of stack/config.py's Config() defaults.

TUNING_SCENARIO = {
    'carla_map': 'Town01',
    'race_start_spawn_idx': 20,
    'race_end_spawn_idx': 100,
    'n_slow_vehicles': 2,
    'first_gap_m': 10.0,
    'slow_spacing_m': 80.0,
    'slow_speed_min': 4.0,
    'slow_speed_max': 8.0,
    'initial_speed': 4.0,
    'fleet_seed': 0,
    'dt': 0.1,
}

# Held-out validation (EXPERIMENT_PROTOCOL §4). Parameters are evaluated as-is,
# no agent. V3/V4 need a second, far-apart spawn pair on the same Town: pick
# one with `uv run prepare.py --spawn-points`, fill it in on `main` BEFORE the
# preference branches are created, and commit. Scenarios left as None are
# skipped by test.py with a message.
VALIDATION_SCENARIOS = {
    'tuning': dict(TUNING_SCENARIO),                              # variance
    'V1': dict(TUNING_SCENARIO, fleet_seed=1),                    # new fleet draw
    'V2': dict(TUNING_SCENARIO, n_slow_vehicles=4),               # bigger fleet
    'V3': None,   # e.g. dict(TUNING_SCENARIO, race_start_spawn_idx=?, race_end_spawn_idx=?)
    'V4': None,   # e.g. dict(<V3>, n_slow_vehicles=4)
}
VALIDATION_REPEATS = 3

# ── Result tables ─────────────────────────────────────────────────────────────

# (column, metric key) — metric key None means the column is filled by train.py.
RESULT_METRICS = [
    ('race_time_s', 'race_time_s'),
    ('mean_v', 'mean_ego_speed_mps'),
    ('max_v', 'max_ego_speed_mps'),
    ('rms_jerk', 'rms_jerk_mps3'),
    ('rms_steer_rate', 'rms_steer_rate_radps'),
    ('rms_speed_err', 'rms_speed_err'),
    ('min_ttc_s', 'min_same_lane_ttc_s'),
    ('min_clear_m', 'min_body_clearance_m'),
    ('gate_blocked', 'overtake_trigger_blocked_steps'),
    ('overtakes', 'overtakes_completed'),
    ('collisions', 'collision_count'),
]
RESULTS_COLUMNS = (['iter', 'status'] + [c for c, _ in RESULT_METRICS]
                   + ['changes', 'feedback'])
VALIDATION_COLUMNS = (['scenario', 'repeat', 'status'] + [c for c, _ in RESULT_METRICS]
                      + ['params_commit'])

# Statuses written to results.tsv
#   baseline        iteration 0 on the frozen baseline parameters
#   keep            candidate reached the finish without contact -> retained
#   revert          candidate failed the retention gate -> parameters rolled back
#   no_change       agent proposal had no effective bounded change
#   agent_failed    API / parsing failure
#   episode_failed  CARLA / simulator exception (parameters rolled back)


# ── Config ────────────────────────────────────────────────────────────────────

def make_config(overrides=None, live=False, headless=False):
    """Config() + the given scenario overrides (default: the tuning scenario)."""
    from config import Config
    cfg = Config()
    for key, value in dict(TUNING_SCENARIO if overrides is None else overrides).items():
        if not hasattr(cfg, key):
            raise KeyError(f'unknown Config field in scenario: {key}')
        setattr(cfg, key, value)
    cfg.live_plot = bool(live)
    if headless:
        cfg.show_window = False
        cfg.follow_camera = False
    return cfg


def scenario_of(cfg):
    """The scenario fields of a Config, for the records."""
    return {k: getattr(cfg, k) for k in TUNING_SCENARIO}


# ── Retention gate (unchanged from the GUI project's train.py) ────────────────

def candidate_acceptable(metrics: dict):
    """Retention gate: did the car do the job without hitting anything?

    Kept: collision sensor active, no sensor contact, no footprint overlap,
    finish reached (any number of overtakes). Solver feasibility, comfort and
    pace are telemetry, not gates -- the human judges the preference.
    """
    if metrics.get('collision_sensor_available', 0.0) < 0.5:
        return False, 'collision sensor unavailable, so safety cannot be verified'
    if int(metrics.get('collision_count', 0)) > 0:
        return False, f"collision: {int(metrics['collision_count'])} event(s)"
    if metrics.get('collision_proxy', 0.0) > 0.5:
        return False, ('body overlap: min_body_clearance='
                       f"{metrics.get('min_body_clearance_m', 0.0):.3f} m")
    overtakes = int(metrics.get('overtakes_completed', 0))
    total = int(metrics.get('n_slow_vehicles', 0))
    reached = metrics.get('finish_reached', 0.0) >= 0.5
    termination = str(metrics.get('termination_reason', '?'))
    if not reached and termination != 'time_limit_user':
        return False, (f'did not reach the finish ({overtakes}/{total} overtakes, '
                       f'termination={termination})')
    return True, ''


def baseline_operational(metrics: dict):
    """A stalled or unsafe baseline is an invalid starting point for tuning."""
    elapsed = float(metrics.get('episode_time_s', 0.0))
    mean_speed = float(metrics.get('mean_ego_speed_mps', 0.0))
    progress = float(metrics.get('route_progress_fraction', 0.0))
    if elapsed >= 10.0 and mean_speed < 0.5 and progress < 0.02:
        return False, (f'ego stalled: mean speed={mean_speed:.3f}m/s, '
                       f'route progress={progress:.4f}')
    return candidate_acceptable(metrics)


# ── Provenance ────────────────────────────────────────────────────────────────

def code_hashes():
    out = {}
    for rel in FIXED_MODULES:
        path = ROOT / rel
        if path.exists():
            # Normalise line endings so a Windows/Linux checkout hashes equally.
            data = path.read_bytes().replace(b'\r\n', b'\n')
            out[rel] = hashlib.sha256(data).hexdigest()[:16]
    return out


def check_manifest():
    """Return the list of fixed files whose hash differs from manifest.json."""
    if not MANIFEST_JSON.exists():
        return ['manifest.json missing (run `uv run prepare.py`)']
    try:
        recorded = json.loads(MANIFEST_JSON.read_text(encoding='utf-8'))['code_hashes']
    except Exception:
        return ['manifest.json unreadable']
    now = code_hashes()
    return sorted(k for k in set(recorded) | set(now) if recorded.get(k) != now.get(k))


def write_manifest():
    try:
        carla_version = importlib.metadata.version('carla')
    except Exception:
        carla_version = None
    data = {
        'created': _dt.datetime.now().isoformat(timespec='seconds'),
        'python': platform.python_version(),
        'carla_package': carla_version,
        'code_hashes': code_hashes(),
        'tuning_scenario': TUNING_SCENARIO,
        'validation_scenarios': VALIDATION_SCENARIOS,
    }
    MANIFEST_JSON.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    return data


def init_tables():
    """Create empty tracked tables if they do not exist yet."""
    if not RESULTS_TSV.exists():
        RESULTS_TSV.write_text('\t'.join(RESULTS_COLUMNS) + '\n', encoding='utf-8')
    if not VALIDATION_TSV.exists():
        VALIDATION_TSV.write_text('\t'.join(VALIDATION_COLUMNS) + '\n', encoding='utf-8')
    if not JOURNAL_MD.exists():
        JOURNAL_MD.write_text('# Calibration journal\n', encoding='utf-8')
    RECORDS_DIR.mkdir(exist_ok=True)
    RUNS_DIR.mkdir(exist_ok=True)


# ── CLI ───────────────────────────────────────────────────────────────────────

def _check_imports():
    ok = True
    for name in ('numpy', 'scipy', 'matplotlib', 'rich', 'anthropic'):
        try:
            importlib.import_module(name)
            print(f'  [ok] {name}')
        except ImportError as exc:
            ok = False
            print(f'  [MISSING] {name}: {exc}')
    try:
        import carla  # noqa: F401
        print(f"  [ok] carla {importlib.metadata.version('carla')}")
    except Exception as exc:
        ok = False
        print(f'  [MISSING] carla: {exc}')
    return ok


def _check_carla_server():
    import carla
    cfg = make_config()
    client = carla.Client(cfg.carla_host, int(cfg.carla_port))
    client.set_timeout(10.0)
    world = client.get_world()
    print(f'  [ok] CARLA server {client.get_server_version()} at '
          f'{cfg.carla_host}:{cfg.carla_port}, map {world.get_map().name}')


def _print_spawn_points():
    from carla_interface import CarlaInterface
    cfg = make_config()
    itf = CarlaInterface.__new__(CarlaInterface)
    itf.slow_vehicles, itf._slow_wp_idx, itf._slow_target_v = [], [], []
    itf._active_idx = None
    itf.n_overtakes_completed = 0
    itf.race_finished = False
    itf.race_finish_t = None
    itf.cfg = cfg
    itf.vehicle = None
    itf._connect()
    itf._setup_world()
    itf.print_spawn_points()
    itf.cleanup()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--check-carla', action='store_true',
                    help='also connect to the running CARLA server')
    ap.add_argument('--spawn-points', action='store_true',
                    help='print the spawn-point table of the tuning Town and exit')
    ap.add_argument('--refresh-manifest', action='store_true',
                    help='rewrite manifest.json even if it exists (only on main, '
                         'only when you deliberately changed the fixed code)')
    args = ap.parse_args()

    if args.spawn_points:
        _print_spawn_points()
        return

    print('Environment')
    imports_ok = _check_imports()
    if args.check_carla:
        try:
            _check_carla_server()
        except Exception as exc:
            print(f'  [FAIL] CARLA server: {exc}')

    print('\nParameters (params/)')
    import model
    model.print_table(model.load())

    init_tables()
    if not MANIFEST_JSON.exists() or args.refresh_manifest:
        write_manifest()
        print(f'\nWrote {MANIFEST_JSON.name} (code hashes of {len(FIXED_MODULES)} fixed files).')
    else:
        changed = check_manifest()
        if changed:
            print('\n[WARNING] fixed code differs from manifest.json: ' + ', '.join(changed))
            print('          Results are only comparable across branches that share '
                  'the same fixed code.')
        else:
            print('\nmanifest.json matches the fixed code.')
    if not imports_ok:
        print('\nSome packages are missing - run `uv sync`.')
        sys.exit(1)


if __name__ == '__main__':
    main()
