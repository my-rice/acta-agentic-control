"""CarOvertake GUI - standard-library web server, no extra packages.

    uv run gui/app.py        # then open http://127.0.0.1:8000

Git-aware version of the original GUI. A "project" is now a git branch:
  * the active project is the branch that is checked out;
  * "Create / open" with a name switches to that branch, or creates
    pref/<name> from main when it does not exist yet;
  * every baseline / agent iteration / final test run goes through the SAME
    functions as the CLI (train.run_baseline, train.evaluate_proposal,
    test.run_test), so it lands in records/, results.tsv, journal.md,
    memory.md and one git commit - exactly like `uv run train.py`.
The browser side (static/, templates/) is unchanged apart from wording.
"""
import json
import mimetypes
import os
import queue
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import matplotlib                                              # noqa: E402
matplotlib.use('Agg')
import prepare                                                 # noqa: E402  (adds stack/)
import gui_bridge                                              # noqa: E402

PORT = int(os.environ.get('CAROVERTAKE_GUI_PORT', '8000'))
TOWNS = ['Town01', 'Town02', 'Town03', 'Town04', 'Town05']
MODELS = [
    ['claude-opus-5', 'Claude Opus 5 - most capable (default)'],
    ['claude-sonnet-5', 'Claude Sonnet 5 - faster, cheaper'],
    ['claude-haiku-4-5', 'Claude Haiku 4.5 - fastest'],
    ['claude-opus-4-8', 'Claude Opus 4.8'],
    ['claude-sonnet-4-6', 'Claude Sonnet 4.6'],
]

# Scenario knobs surfaced in the UI; the rest of Config keeps its defaults.
CONFIG_FIELDS = [
    ['carla_map', 'Town', 'select'],
    ['carla_host', 'CARLA host', 'text'],
    ['carla_port', 'CARLA port', 'int'],
    ['race_start_spawn_idx', 'Start spawn idx', 'int'],
    ['race_end_spawn_idx', 'Finish spawn idx', 'int'],
    ['n_slow_vehicles', 'Slow cars', 'int'],
    ['first_gap_m', 'First gap [m]', 'float'],
    ['slow_spacing_m', 'Car spacing [m]', 'float'],
    ['slow_speed_min', 'Fleet speed min [m/s]', 'float'],
    ['slow_speed_max', 'Fleet speed max [m/s]', 'float'],
    ['initial_speed', 'Ego initial speed [m/s]', 'float'],
    ['episode_steps', 'Episode steps (floor)', 'int'],
    ['max_episode_s', 'Stop after [s] (0 = route budget)', 'float'],
    ['dt', 'dt [s]', 'float'],
    ['fleet_seed', 'Fleet seed', 'int'],
    ['show_window', 'CARLA window', 'bool'],
    ['follow_camera', 'Follow camera', 'bool'],
]

_RUN_LOCK = threading.Lock()
_WORKER = None
_SESSION = {
    'cfg_overrides': {}, 'model': MODELS[0][0], 'api_key': '',
    'iteration': 0, 'last_result': None,
}


# -- helpers ------------------------------------------------------------------

def _train():
    import train
    return train


def _scenario():
    """Tuning scenario + whatever the user changed in the Scenario card."""
    return dict(prepare.TUNING_SCENARIO, **_SESSION['cfg_overrides'])


def _build_cfg():
    cfg = prepare.make_config({k: v for k, v in _scenario().items()
                               if k in prepare.TUNING_SCENARIO}, live=True)
    for key, value in _SESSION['cfg_overrides'].items():
        if hasattr(cfg, key):
            setattr(cfg, key, value)
    return cfg


def _scenario_changed():
    cfg = _build_cfg()
    return {k: getattr(cfg, k) for k, v in prepare.TUNING_SCENARIO.items()
            if getattr(cfg, k) != v}


def _plain(d):
    out = {}
    for k, v in (d or {}).items():
        out[k] = v if isinstance(v, (int, float, str, bool, type(None))) else str(v)
    return out


def _gui_entry(record):
    """records/*.json -> the history-row shape static/app.js renders."""
    plot = record.get('plot')
    if plot:
        plot = '/' + str(plot).replace('\\', '/').lstrip('/')
    return {
        'iteration': (999 + int(record['run'])) if record.get('kind') == 'test'
                     else record.get('iteration', 0),
        'feedback': record.get('feedback', '') or record.get('label', ''),
        'accepted': bool(record.get('accepted')),
        'reason': record.get('reason') or record.get('status', ''),
        # static/app.js renders non-tuning rows as 'test #(iteration-999)'.
        'kind': 'tuning' if record.get('kind', 'tuning') == 'tuning' else 'validation',
        'metrics': _plain(record.get('metrics')),
        'applied': record.get('applied') or {'planner': {}, 'mpc': {}},
        'proposal': record.get('proposal'),
        'plot': plot,
    }


def _load_history():
    entries = []
    for f in sorted(prepare.RECORDS_DIR.glob('*.json')):
        try:
            entries.append(json.loads(f.read_text(encoding='utf-8')))
        except Exception:
            pass
    entries.sort(key=lambda r: (r.get('kind') != 'tuning', int(r.get('iteration') or 0)))
    return [_gui_entry(r) for r in entries if r.get('metrics') or r.get('kind') == 'tuning']


def _apply_params(planner_update=None, mpc_update=None):
    """Manual edit from the Parameters card, through the same validators."""
    import model
    current = model.load()
    new, effective, notes = model.validate(
        current, {'planner_params': planner_update or {}, 'mpc_params': mpc_update or {}})
    if model.n_changes(effective):
        model.save(new)
        train = _train()
        text = model.describe_changes(effective, current)
        train.append_journal(f'## Manual parameter edit (GUI, {train._now()})\n\n{text}\n\n'
                             'Not an agent proposal; the retained metrics no longer '
                             'describe these parameters until the next run.')
        train.commit_outputs(f'manual: {text}')
    return effective, notes


# -- projects = git branches ----------------------------------------------------

def _branch_row(name):
    train = _train()
    text = train.git('show', f'{name}:results.tsv', check=False)
    runs = max(len(text.splitlines()) - 1, 0) if text else 0
    return {'slug': name, 'name': name, 'created': None, 'model': None, 'runs': runs}


def _list_projects():
    train = _train()
    if not train.in_git_repo():
        return []
    names = train.git('for-each-ref', '--format=%(refname:short)', 'refs/heads').splitlines()
    ordered = ([prepare.BASELINE_BRANCH] if prepare.BASELINE_BRANCH in names else []) + sorted(
        n for n in names if n != prepare.BASELINE_BRANCH)
    return [_branch_row(n) for n in ordered]


def _reload_state(message=None):
    train = _train()
    retained = train.load_retained()
    _SESSION['iteration'] = max(train.next_iteration() - 1, 0)
    _SESSION['last_result'] = ({'iteration': retained.get('iteration'),
                                'metrics': retained.get('metrics')} if retained else None)
    history = _load_history()
    branch = train.current_branch() or '(no git)'
    gui_bridge.set_state(
        phase='idle', proposal=None, route=None, history=history,
        metrics=_plain((_SESSION['last_result'] or {}).get('metrics')) or None,
        iteration=_SESSION['iteration'],
        message=message or ('Branch "%s": %d tuning iteration(s), %s.'
                            % (branch, _SESSION['iteration'],
                               'baseline recorded' if retained else
                               'no baseline yet - press Run baseline (on main)')))
    return {'name': branch, 'slug': branch}


def _open_project(name):
    """Switch to (or create) the branch for `name`."""
    train = _train()
    name = str(name).strip()
    if not train.in_git_repo():
        raise RuntimeError('not a git repository - see README (git init)')
    names = train.git('for-each-ref', '--format=%(refname:short)', 'refs/heads').splitlines()
    if name in names:
        branch = name
    else:
        slug = train.branch_slug(name.split('/', 1)[1] if name.startswith(
            prepare.PREFERENCE_BRANCH_PREFIX) else name)
        branch = prepare.PREFERENCE_BRANCH_PREFIX + slug
    if branch == train.current_branch():
        return _reload_state()
    dirty = train.git('status', '--porcelain', '--', *[str(p) for p in train.TRACKED_OUTPUTS],
                      check=False)
    if dirty:
        raise RuntimeError('uncommitted changes in params/ or the result files - '
                           'commit or restore them before switching branches')
    if branch in names:
        train.git('switch', branch)
        msg = None
    else:
        train.git('switch', '-c', branch, prepare.BASELINE_BRANCH)
        msg = f'Created {branch} from {prepare.BASELINE_BRANCH}. Type feedback to start.'
    return _reload_state(msg)


def _load_scripts():
    try:
        return json.loads(prepare.FEEDBACK_SCRIPTS.read_text(encoding='utf-8'))
    except Exception:
        return {}


# -- jobs (run on the worker thread) --------------------------------------------

def _finish(record, message):
    entry = _gui_entry(record)
    history = gui_bridge.snapshot()['history'] + [entry]
    gui_bridge.set_state(phase='done', metrics=entry['metrics'] or None, history=history,
                         iteration=entry['iteration'] if entry['kind'] == 'tuning'
                         else _SESSION['iteration'], message=message)


def _cleanup():
    try:
        from simulator import cleanup_carla
        cleanup_carla()
    except Exception:
        pass


def _job_baseline():
    train = _train()
    try:
        cfg = _build_cfg()
        if not train.has_baseline():
            gui_bridge.set_state(phase='running', iteration=0, message='Running baseline...',
                                 metrics=None, route=None)
            record = train.run_baseline(cfg=cfg)
            if record.get('accepted'):
                _SESSION['iteration'] = 0
                _SESSION['last_result'] = {'iteration': 0, 'metrics': record['metrics']}
            _finish(record, 'Baseline recorded and committed.' if record.get('accepted')
                    else 'Baseline NOT operational: ' + record.get('reason', ''))
        else:
            # Iteration 0 exists: a re-run of the current parameters is logged
            # as a test run ('rerun'); it never replaces the retained metrics.
            gui_bridge.set_state(phase='running', message='Re-running current parameters...',
                                 metrics=None, route=None)
            import test
            records = test.run_test('rerun', overrides=_scenario(), live=True)
            _finish(records[-1], 'Baseline already recorded - logged as test run "rerun".')
    except Exception as exc:
        gui_bridge.set_state(phase='error', message='%s: %s' % (type(exc).__name__, exc))
        traceback.print_exc()
    finally:
        _cleanup()


def _job_test(n):
    import test
    try:
        label = 'final' if not _scenario_changed() else 'final-custom-scenario'

        def progress(record):
            _finish(record, 'Test run #%d: %s' % (record['run'], record['status'].upper()))
        gui_bridge.set_state(phase='running', message='Final test run...',
                             metrics=None, route=None)
        test.run_test(label, n, overrides=_scenario(), live=True, on_run=progress)
    except Exception as exc:
        gui_bridge.set_state(phase='error', message='%s: %s' % (type(exc).__name__, exc))
        traceback.print_exc()
    finally:
        _cleanup()


def _job_apply(feedback, proposal):
    train = _train()
    try:
        iteration = train.next_iteration()
        gui_bridge.set_state(phase='running', iteration=iteration,
                             message='Applying proposal, running iteration %d...' % iteration,
                             metrics=None, route=None)
        extra = {'feedback_source': 'gui'}
        if _scenario_changed():
            extra['scenario_note'] = 'GUI scenario differs from the tuning scenario'
        record = train.evaluate_proposal(feedback or '', proposal, iteration,
                                         model_name=_SESSION['model'], cfg=_build_cfg(),
                                         extra=extra)
        _SESSION['iteration'] = iteration
        if record.get('status') == 'keep':
            _SESSION['last_result'] = {'iteration': iteration, 'metrics': record['metrics']}
        msg = {'keep': 'Retained - parameters kept and committed.',
               'revert': 'Reverted - ' + (record.get('reason') or ''),
               }.get(record.get('status'), '%s - %s' % (record.get('status'), record.get('reason')))
        _finish(record, msg)
    except Exception as exc:
        gui_bridge.set_state(phase='error', message='%s: %s' % (type(exc).__name__, exc))
        traceback.print_exc()
    finally:
        _cleanup()


def _job_ask(feedback):
    train = _train()
    try:
        gui_bridge.set_state(phase='running', message='Asking the agent...')
        if _SESSION['api_key']:
            os.environ['ANTHROPIC_API_KEY'] = _SESSION['api_key']
        proposal = train.propose(feedback, train.next_iteration(), _SESSION['model'])
        gui_bridge.set_state(phase='done', proposal=proposal,
                             message='Proposal ready - review, then apply.')
    except Exception as exc:
        gui_bridge.set_state(phase='error',
                             message='Agent error: %s: %s' % (type(exc).__name__, exc))
        traceback.print_exc()


def _start(target, *args):
    global _WORKER
    with _RUN_LOCK:
        if _WORKER is not None and _WORKER.is_alive():
            return False, 'a job is already running'
        _WORKER = threading.Thread(target=target, args=args, daemon=True)
        _WORKER.start()
        return True, ''


def _branch_guard():
    """Agent iterations are refused on main, as in the CLI."""
    train = _train()
    try:
        train.check_branch()
    except train.StepError as exc:
        return (str(exc).splitlines()[0] + ' Type a name in the Experiment branch '
                'card and press Switch / create.')
    if train.load_retained() is None:
        return 'No baseline on this branch yet: run the baseline on main first.'
    return ''


# -- HTTP ---------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def _send(self, code, body=b'', ctype='application/json'):
        if isinstance(body, str):
            body = body.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, default=str), 'application/json')

    def _read_body(self):
        n = int(self.headers.get('Content-Length') or 0)
        return json.loads(self.rfile.read(n) or b'{}')

    def _file(self, path, ctype=None, base=None):
        path = Path(path).resolve()
        if base is not None and Path(base).resolve() not in path.parents:
            return self._send(404, b'not found', 'text/plain')
        if not path.exists() or not path.is_file():
            return self._send(404, b'not found', 'text/plain')
        ctype = ctype or (mimetypes.guess_type(str(path))[0] or 'application/octet-stream')
        return self._send(200, path.read_bytes(), ctype)

    def _bootstrap(self):
        import model
        cfg = _build_cfg()
        ps = model.load().as_dict()
        train = _train()
        fields = [{'name': n, 'label': l, 'kind': k, 'value': getattr(cfg, n, None)}
                  for n, l, k in CONFIG_FIELDS]
        branch = train.current_branch() or '(no git)'
        retained = train.load_retained()
        return {
            'config_fields': fields, 'towns': TOWNS, 'models': MODELS,
            'planner_bounds': {k: list(v) for k, v in model.PLANNER_BOUNDS.items()},
            'mpc_bounds': {k: list(v) for k, v in model.MPC_BOUNDS.items()},
            'planner_params': ps['planner'], 'mpc_params': ps['mpc'],
            'model': _SESSION['model'], 'api_key_set': bool(_SESSION['api_key']),
            'project': {'slug': branch, 'name': branch},
            'projects': _list_projects(),
            'scripts': _load_scripts(),
            'baseline': ({'created': 'on this branch (iter %s, %s)'
                          % (retained.get('iteration'), retained.get('updated'))}
                         if retained else None),
            'state': gui_bridge.snapshot(),
        }

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ('/', '/index.html'):
            return self._file(HERE / 'templates' / 'index.html', 'text/html')
        if path.startswith('/static/'):
            return self._file(HERE / path.lstrip('/'), base=HERE / 'static')
        if path.startswith('/runs/'):
            return self._file(ROOT / path.lstrip('/'), base=prepare.RUNS_DIR)
        if path == '/api/bootstrap':
            return self._json(self._bootstrap())
        if path == '/api/stream':
            return self._stream()
        return self._send(404, b'not found', 'text/plain')

    def _stream(self):
        q = gui_bridge.subscribe()
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('Connection', 'keep-alive')
        self.end_headers()
        try:
            self.wfile.write(b': connected\n\n')
            self.wfile.flush()
            gui_bridge.publish('state', gui_bridge.snapshot())
            while True:
                try:
                    msg = q.get(timeout=15)
                    self.wfile.write(('data: %s\n\n' % msg).encode('utf-8'))
                except queue.Empty:
                    self.wfile.write(b': keepalive\n\n')
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError, ValueError):
            pass
        finally:
            gui_bridge.unsubscribe(q)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            body = self._read_body()
        except Exception:
            return self._json({'error': 'bad json'}, 400)
        busy = _WORKER is not None and _WORKER.is_alive()

        if path == '/api/config':
            _SESSION['cfg_overrides'].update(body.get('config') or {})
            _SESSION['model'] = body.get('model') or _SESSION['model']
            if body.get('api_key'):
                _SESSION['api_key'] = body['api_key']
            return self._json({'ok': True, 'config': _SESSION['cfg_overrides'],
                               'model': _SESSION['model'],
                               'api_key_set': bool(_SESSION['api_key'])})

        if path == '/api/params':
            if busy:
                return self._json({'ok': False, 'error': 'finish the running job first'}, 409)
            import model
            try:
                applied, notes = _apply_params(body.get('planner_params'),
                                               body.get('mpc_params'))
            except Exception as exc:
                return self._json({'ok': False, 'error': str(exc)}, 500)
            ps = model.load().as_dict()
            return self._json({'ok': True, 'applied': applied,
                               'notes': [str(x) for x in notes],
                               'planner_params': ps['planner'], 'mpc_params': ps['mpc']})

        if path == '/api/run':
            gui_bridge.reset_episode()
            if bool(body.get('validate')):
                repeats = max(1, min(int(body.get('repeats') or 1), 20))
                ok, err = _start(_job_test, repeats)
            else:
                ok, err = _start(_job_baseline)
            return self._json({'ok': ok, 'error': err})

        if path == '/api/project':
            name = (body.get('name') or '').strip()
            if not name:
                return self._json({'ok': False, 'error': 'branch name required'}, 400)
            if busy:
                return self._json({'ok': False, 'error': 'finish the running job first'}, 409)
            try:
                project = _open_project(name)
            except Exception as exc:
                return self._json({'ok': False, 'error': str(exc)}, 409)
            return self._json({'ok': True, 'project': project, 'projects': _list_projects()})

        if path == '/api/baseline/freeze':
            return self._json({'ok': False, 'error': 'The baseline is the main branch: '
                               'edit params/ on main and commit.'}, 400)

        if path == '/api/export':
            import summarize
            out = prepare.RUNS_DIR / 'summary.md'
            prepare.RUNS_DIR.mkdir(exist_ok=True)
            out.write_text(summarize.report(summarize.branches([])), encoding='utf-8')
            return self._json({'ok': True, 'md': str(out), 'csv': ''})

        if path == '/api/feedback':
            feedback = (body.get('feedback') or '').strip()
            if not feedback:
                return self._json({'ok': False, 'error': 'empty feedback'}, 400)
            refused = _branch_guard()
            if refused:
                return self._json({'ok': False, 'error': refused})
            ok, err = _start(_job_ask, feedback)
            return self._json({'ok': ok, 'error': err})

        if path == '/api/apply_and_run':
            refused = _branch_guard()
            if refused:
                return self._json({'ok': False, 'error': refused})
            gui_bridge.reset_episode()
            ok, err = _start(_job_apply, body.get('feedback'), body.get('proposal') or {})
            return self._json({'ok': ok, 'error': err})

        return self._json({'error': 'unknown endpoint'}, 404)


def main():
    _reload_state()
    server = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)
    url = 'http://127.0.0.1:%d' % PORT
    print('  CarOvertake GUI  ->  %s' % url)
    print('  repository: %s   branch: %s' % (ROOT, _train().current_branch()))
    try:
        webbrowser.open(url)
    except Exception:
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\n  stopping...')
        server.shutdown()


if __name__ == '__main__':
    main()
