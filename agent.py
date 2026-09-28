"""Parameter-only agent for human-preference MPC/path-planner tuning.

The agent receives current bounded parameters, metrics, and qualitative human
feedback. It may propose JSON parameter updates only; executable source code is
never accepted from the model.

Final-code layout: the system prompt is agent_prompt.md, the memory table is
memory.md (tracked by git, so each preference branch has its own history), and
every request/response is logged under runs/<branch>/agent_logs/.
"""

import json
import math
import re
from pathlib import Path
from typing import Optional

from rich.console import Console

import prepare
import path_planner as pp
import mpc_params as mp

console = Console()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _read(path: str) -> str:
    try:
        with open(path, encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        return ''


def _param_properties(bounds: dict, integer_keys=frozenset()) -> dict:
    """JSON-schema properties for one bounded parameter surface.

    Numeric constraints (minimum/maximum) are NOT part of the structured-output
    schema subset and return a 400, so each bound is carried in `description`
    instead -- the same thing the SDKs do when they strip those keywords. The
    authoritative clipping still happens in path_planner/mpc_params on load.
    """
    properties = {}
    for name, (low, high) in bounds.items():
        properties[name] = {
            'type': 'integer' if name in integer_keys else 'number',
            'description': f'allowed range {low} to {high} inclusive',
        }
    return properties


def _build_output_schema() -> dict:
    """Response schema derived from the live parameter bounds.

    Every object sets additionalProperties=false (required by the API), so the
    model physically cannot invent a parameter key -- the failure mode the old
    free-text JSON path could only detect after the fact. Individual parameters
    are deliberately NOT in `required`: a proposal changes only some keys,
    so each surface must be free to come back as a subset, or as {}.
    """
    return {
        'type': 'object',
        'properties': {
            'reasoning': {
                'type': 'string',
                'description': 'ONE short sentence (max ~25 words): what you '
                               'changed and why.'},
            'hypothesis': {
                'type': 'string',
                'description': 'ONE short sentence (max ~25 words): expected '
                               'effect on the metrics.'},
            'planner_params': {
                'type': 'object',
                'description': 'Reference-governor parameters to change. Omit '
                               'a key to leave it unchanged; {} leaves the '
                               'planner untouched.',
                'properties': _param_properties(pp.PARAM_BOUNDS),
                'additionalProperties': False},
            'mpc_params': {
                'type': 'object',
                'description': 'MPC cost/horizon parameters to change. Omit a '
                               'key to leave it unchanged; {} leaves the MPC '
                               'untouched.',
                'properties': _param_properties(mp.MPC_PARAM_BOUNDS,
                                                integer_keys={'N'}),
                'additionalProperties': False},
            'preference_interpretation': {
                'type': 'object',
                'properties': {
                    'goals': {'type': 'array', 'items': {'type': 'string'}},
                    'accepted_tradeoffs': {'type': 'array',
                                           'items': {'type': 'string'}},
                    'hard_constraints_acknowledged': {
                        'type': 'array', 'items': {'type': 'string'}},
                },
                'required': ['goals', 'accepted_tradeoffs',
                             'hard_constraints_acknowledged'],
                'additionalProperties': False},
            'confidence': {
                'type': 'number',
                'description': 'Confidence from 0 to 1.'},
            'warnings': {
                'type': 'array', 'items': {'type': 'string'},
                'description': 'Any concerns; may be empty.'},
        },
        'required': ['reasoning', 'hypothesis', 'planner_params', 'mpc_params',
                     'preference_interpretation', 'confidence', 'warnings'],
        'additionalProperties': False,
    }


# ── Agent class ───────────────────────────────────────────────────────────────

class MPCAgent:

    HARD_SAFETY_POLICY = (
        "Hard policy (never trade against driver preference): no collision, "
        "no road departure, and no knowingly infeasible controller command. "
        "Speed, overtake time, tracking, and comfort are soft objectives. "
        "The diagnostic/composite score is telemetry, not the optimization goal."
    )

    RESPONSE_FORMAT = (
        "\n\n---\n\n"
        "## Response Format\n\n"
        "Respond with ONLY a single JSON object — no markdown code fences, "
        "no prose before or after it. It must have these keys:\n"
        '  "reasoning": ONE short sentence — what you changed and why '
        "(max ~25 words)\n"
        '  "hypothesis": ONE short sentence — expected effect on the '
        "metrics (max ~25 words)\n"
        '  "planner_params": object — reference-governor parameters '
        "to change, e.g. {\"lc_length\": 14.0}. Allowed keys ONLY: "
        "cruise_speed, trigger_dist, acc_safe_d, acc_gain, lc_length, "
        "return_lc_length, pass_clear_dist, return_front_gap, a_lat_max, a_long_max, "
        "overtake_zone_factor (scale on the straight road the corner gate needs "
        "before a pass may START; below 1 = accept tighter passes for a driver "
        "who wants to go fast, above 1 = wait for more room), "
        "overtake_enabled. IMPORTANT: trigger_dist does NOT disable "
        "overtaking — it only shifts WHEN it starts (larger = EARLIER, at a "
        "bigger gap). To honor \"don't overtake / just follow\", set "
        "overtake_enabled: 0.0 — that is the ONLY parameter that suppresses "
        "overtaking unconditionally; a high overtake_zone_factor only delays a "
        "pass until the road ahead allows it. Values "
        "are clipped to the hard bounds shown in the context; the safety "
        "invariant trigger_dist >= 1.5*acc_safe_d is enforced automatically. "
        "acc_safe_d, pass_clear_dist and return_front_gap set the following and "
        "return spacing; their hard floors are the safety limit, so a faster "
        "driver may lower them within bounds and a cautious one raise them. "
        "Use {} to leave the planner unchanged.\n"
        '  "mpc_params": object — numerical MPC parameters to change. '
        "Allowed keys ONLY: N, Q_cte, Q_psi, Q_v, R_steer, R_acc, "
        "dR_steer, dR_acc, obstacle_W. Use {} "
        "to leave MPC unchanged. Across planner_params and mpc_params combined "
        "you may change as many keys as the feedback genuinely warrants; change "
        "only keys that serve it, since every change is recorded and judged "
        "against the outcome.\n"
        '  "preference_interpretation": object with keys "goals" (list), '
        '"accepted_tradeoffs" (list), and "hard_constraints_acknowledged" '
        '(list). Do not invent preferences not stated by the human.\n'
        '  "confidence": a number from 0 to 1\n'
        '  "warnings": a list of any concerns (may be empty)\n')

    def __init__(self, model: str = 'claude-opus-5', profile: str = 'default',
                 log_dir=None, memory_path=None, max_changes: int = 0):
        # Imported here, not at module scope: the SDK is only needed once an
        # agent is actually instantiated, so offline_checks.py and
        # `train.py --spawn-points` run without it installed.
        import anthropic
        self.client = anthropic.Anthropic()
        self.model  = model
        # 0 = no limit (the prompt's default). >0 only in the sparse-change
        # ablation (CAROVERTAKE_MAX_CHANGES), where train.py rejects larger
        # proposals -- so the agent is told the limit in the user message.
        self.max_changes = int(max_changes or 0)
        safe_profile = re.sub(r'[^A-Za-z0-9_.-]+', '_', profile).strip('._') or 'default'
        self.profile = safe_profile
        self.log_dir = Path(log_dir or (prepare.RUNS_DIR / safe_profile / 'agent_logs'))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.memory_path = Path(memory_path or prepare.MEMORY_MD)
        self._output_schema = _build_output_schema()
        # agent_prompt.md (the GUI project's program.md, verbatim) provides
        # the complete domain context (task, architecture, and the
        # path-planner/MPC parameter tables with feedback-to-parameter
        # guidance); the response-format instructions are appended
        # unconditionally since it never specifies the output schema itself.
        program = _read(str(prepare.AGENT_PROMPT_MD))
        safety = "\n\n## Non-negotiable policy\n" + self.HARD_SAFETY_POLICY
        self._system = (program + safety + self.RESPONSE_FORMAT) if program else (
            "You are an MPC calibration engineer. Propose bounded numerical "
            "parameter updates only." + safety + self.RESPONSE_FORMAT)

    # ── Build user message ────────────────────────────────────────────────────

    def _build_message(self, metrics: dict, feedback: str,
                       iteration: int) -> str:
        parts = []

        # Memory (what agent already knows / tried)
        memory = _read(str(self.memory_path))
        if memory:
            parts += ['=== MEMORY (iteration history) ===', memory, '']

        # Current planner parameters (agent-tunable, with hard bounds)
        try:
            cur = pp.load_params()
            parts.append('=== CURRENT PLANNER PARAMETERS '
                         '(tunable via "planner_params") ===')
            for k, (lo, hi) in pp.PARAM_BOUNDS.items():
                parts.append(f'  {k:<18}= {getattr(cur, k):<8g} '
                             f'bounds [{lo:g}, {hi:g}]')
            parts.append('  invariant: trigger_dist >= 1.5*acc_safe_d '
                         '(enforced automatically)')
            parts.append('')
        except Exception:
            pass

        # Current numerical MPC parameters (fixed controller implementation)
        try:
            cur_mpc = mp.load_mpc_params()
            parts.append('=== CURRENT MPC PARAMETERS '
                         '(tunable via "mpc_params") ===')
            for key, (lo, hi) in mp.MPC_PARAM_BOUNDS.items():
                parts.append(f'  {key:<18}= {getattr(cur_mpc, key):<8g} '
                             f'bounds [{lo:g}, {hi:g}]')
            parts.append('  hard actuator and obstacle constraints are fixed')
            parts.append('')
        except Exception:
            pass

        # Metrics
        parts.append('=== SIMULATION METRICS ===')
        for k, v in metrics.items():
            parts.append(f'  {k:<30}: {v:.4f}' if isinstance(v, float)
                         else f'  {k}: {v}')

        # Human feedback
        parts += ['', f'=== HUMAN FEEDBACK (iteration {iteration}) ===',
                  feedback, '',
                  'Treat this feedback as the desired direction on the '
                  'speed/comfort/tracking trade-off. Metrics are evidence, '
                  'not a scalar objective. Make the smallest attributable '
                  'change that moves '
                  'toward the preference while respecting '
                  'the hard safety policy. Return ONLY the JSON object.']
        if self.max_changes > 0:
            parts += ['', f'EXPERIMENT LIMIT: in this experiment you may change '
                          f'at most {self.max_changes} parameter keys in total '
                          'across planner_params and mpc_params (this overrides '
                          '"as many keys as the feedback warrants"). A proposal '
                          'with more effective changes is rejected without being '
                          'simulated.']

        return '\n'.join(parts)

    # ── Parse response ────────────────────────────────────────────────────────

    @staticmethod
    def _extract_json_obj(s: str) -> str:
        """Return the first balanced {...} object in s (tolerates preamble/
        postamble prose around the JSON, which strict json.loads cannot)."""
        start = s.find('{')
        if start == -1:
            return s
        depth = 0
        in_str = False
        escape = False
        for i in range(start, len(s)):
            c = s[i]
            if in_str:
                if escape:
                    escape = False
                elif c == '\\':
                    escape = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == '{':
                    depth += 1
                elif c == '}':
                    depth -= 1
                    if depth == 0:
                        return s[start:i + 1]
        return s[start:]  # unbalanced (likely truncated) — let json.loads report it

    def _parse(self, raw: str) -> dict:
        for attempt in [
            lambda s: json.loads(s),
            lambda s: json.loads(re.sub(r'```(?:json)?|```', '', s).strip()),
            lambda s: json.loads(self._extract_json_obj(s)),
        ]:
            try:
                result = attempt(raw)
                if not isinstance(result, dict):
                    raise TypeError('top-level response must be an object')
                allowed = {
                    'reasoning', 'hypothesis', 'confidence', 'warnings',
                    'planner_params', 'mpc_params',
                    'preference_interpretation',
                }
                ignored = sorted(set(result)-allowed)
                result.setdefault('reasoning', '')
                result.setdefault('hypothesis', '')
                result.setdefault('confidence', 0.5)
                result.setdefault('warnings', [])
                result.setdefault('planner_params', {})
                result.setdefault('mpc_params', {})
                result.setdefault('preference_interpretation', {})
                if not isinstance(result['warnings'], list):
                    result['warnings'] = [str(result['warnings'])]
                if ignored:
                    result['warnings'].append(
                        'ignored unsupported response keys: ' + ', '.join(ignored))
                if not isinstance(result['planner_params'], dict):
                    result['planner_params'] = {}
                    result['warnings'].append('non-object planner_params dropped')
                if not isinstance(result['mpc_params'], dict):
                    result['mpc_params'] = {}
                    result['warnings'].append('non-object mpc_params dropped')
                if not isinstance(result['preference_interpretation'], dict):
                    result['preference_interpretation'] = {}
                try:
                    confidence = float(result['confidence'])
                    if not math.isfinite(confidence):
                        raise ValueError
                    result['confidence'] = float(min(1.0, max(0.0, confidence)))
                except (TypeError, ValueError):
                    result['confidence'] = 0.0
                return result
            except Exception:
                pass

        # All parse strategies failed — log the raw text so the failure is
        # diagnosable instead of a silent None.
        failure_path = self.log_dir / 'last_agent_response.txt'
        try:
            with open(failure_path, 'w', encoding='utf-8') as f:
                f.write(raw)
        except OSError:
            pass
        console.print(f'[red]JSON parse failed — raw response saved to '
                      f'{failure_path}[/red]')
        return {'reasoning': 'Parse failed',
                'hypothesis': '', 'confidence': 0.0,
                'warnings': ['parse failed'], 'planner_params': {},
                'mpc_params': {},
                'preference_interpretation': {}}

    # ── Log outcome to memory ─────────────────────────────────────────────────

    MAX_LOG_ROWS = 15   # keep memory.md bounded over long sessions

    @staticmethod
    def _fmt(v, spec='.2f'):
        """Crash-safe numeric formatting (a missing metric must not abort
        the iteration — previously '?' hit an f-string float spec)."""
        try:
            return format(float(v), spec)
        except (TypeError, ValueError):
            return '?'

    @staticmethod
    def _cell(s: str, width: Optional[int] = None) -> str:
        """Sanitise free text for a one-line markdown table cell."""
        clean = str(s).replace('\n', ' ').replace('|', '/').strip()
        return clean if width is None else clean[:width]

    def log_outcome(self, iteration: int, feedback: str, result: dict,
                    metrics: dict, score_delta: float = 0.0,
                    planner_note: str = ''):
        """Called by train.py after the new parameters are simulated: the
        row pairs the change with the metrics it actually produced. The log
        is capped at MAX_LOG_ROWS most recent rows so memory.md stays
        bounded. planner_note contains a compact summary of applied
        planner/MPC parameter changes."""
        change = str(result.get('reasoning', ''))
        if planner_note:
            change = f'{change} [{planner_note}]'
        passed = metrics.get('overtakes_completed', 0)
        total = metrics.get('n_slow_vehicles', '?')
        retained = metrics.get('candidate_retained', 0.0) >= 0.5
        elapsed = (metrics.get('race_time_s')
                   if metrics.get('race_finished', 0.0) == 1.0
                   else metrics.get('episode_time_s'))
        # A bare FAIL could not distinguish "you crashed the car" from "one
        # solver step out of 784 was tight", and never said the parameters had
        # been reverted -- so the next proposal silently restarted from the
        # retained baseline. Both are spelled out now.
        if retained:
            verdict = 'KEPT'
        else:
            reason = str(metrics.get('rejection_reason', '') or 'see results JSON')
            verdict = f'REVERTED ({reason})'
        pref = str(metrics.get('preference_check', '') or '')
        row = (f"| {iteration} | "
               f"{self._fmt(metrics.get('composite_score'))} "
               f"({'+' if score_delta >= 0 else ''}{self._fmt(score_delta)}) | "
               f"{passed}/{total} | "
               f"{self._cell(verdict, 90)} | "
               f"{self._fmt(elapsed, '.1f')}s | "
               f"{self._fmt(metrics.get('mean_ego_speed_mps'), '.2f')} | "
               f"{self._fmt(metrics.get('rms_speed_err'), '.3f')} | "
               f"{self._fmt(metrics.get('rms_jerk_mps3'), '.2f')} | "
               f"{self._fmt(metrics.get('rms_steer_rate_radps'), '.3f')} | "
               f"{self._fmt(metrics.get('rms_cross_track_err'))} | "
               f"{self._cell(feedback)} | "
               f"{self._cell(change, 320)} | "
               f"{self._cell(pref, 160)} |")

        mem   = _read(str(self.memory_path))
        lines = mem.splitlines()
        try:
            h   = next(i for i, l in enumerate(lines)
                       if l.strip().startswith('## Iteration Log'))
            sep = next(i for i in range(h, len(lines))
                       if lines[i].lstrip().startswith('|---'))
        except StopIteration:
            lines += ['', row]          # degraded fallback: plain append
        else:
            end = sep + 1               # walk past existing data rows
            while end < len(lines) and lines[end].lstrip().startswith('|'):
                end += 1
            lines.insert(end, row)      # chronological, INSIDE the table
            n_rows = end + 1 - (sep + 1)
            if n_rows > self.MAX_LOG_ROWS:          # drop oldest rows
                del lines[sep + 1: sep + 1 + (n_rows - self.MAX_LOG_ROWS)]

        with open(self.memory_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')

    # ── Propose changes ───────────────────────────────────────────────────────

    def propose_changes(self, metrics: dict,
                        feedback: str,
                        iteration: int = 0) -> dict:

        user_msg = self._build_message(metrics, feedback, iteration)
        with open(self.log_dir / f'agent_iter_{iteration:03d}_request.json',
                  'w', encoding='utf-8') as stream:
            json.dump({'model': self.model, 'max_tokens': 16000,
                       'sampling': 'API default (temperature not settable)',
                       'output_schema': self._output_schema,
                       'system': self._system, 'user': user_msg},
                      stream, indent=2)

        def response_text(response):
            chunks = []
            for block in getattr(response, 'content', []) or []:
                value = getattr(block, 'text', None)
                if isinstance(value, str):
                    chunks.append(value)
                elif isinstance(block, dict) and isinstance(block.get('text'), str):
                    chunks.append(block['text'])
            return '\n'.join(chunks).strip()

        def call(messages, attempt):
            try:
                # No temperature/top_p: the anthropic 1.x SDK removed the
                # sampling parameters from messages.create() (they are also
                # rejected by the current model family), so passing
                # temperature=0 raises TypeError.
                #
                # output_config.format makes the response shape a hard
                # guarantee rather than something _parse() has to recover:
                # valid JSON, no markdown fence, no invented parameter key.
                # max_tokens is well above the old 2000 because claude-opus-5
                # runs adaptive thinking by default and those tokens count
                # against the same budget.
                response = self.client.messages.create(
                    model=self.model, max_tokens=16000,
                    system=self._system, messages=messages,
                    output_config={'format': {'type': 'json_schema',
                                              'schema': self._output_schema}})
                raw_text = response_text(response)
                with open(self.log_dir /
                          f'agent_iter_{iteration:03d}_attempt_{attempt}.txt',
                          'w', encoding='utf-8') as stream:
                    stream.write(raw_text)
                if getattr(response, 'stop_reason', None) == 'max_tokens':
                    console.print('[red]Response hit max_tokens; JSON may be '
                                  'truncated.[/red]')
                if not raw_text:
                    raise RuntimeError('agent returned no text content')
                return raw_text
            except Exception as exc:
                error_path = (self.log_dir /
                              f'agent_iter_{iteration:03d}_attempt_{attempt}.error.txt')
                error_path.write_text(f'{type(exc).__name__}: {exc}\n',
                                      encoding='utf-8')
                raise

        messages = [{'role': 'user', 'content': user_msg}]
        try:
            raw = call(messages, 1)
        except Exception as first_error:
            console.print(f'[yellow]Agent call failed ({first_error}); retrying '
                          'once...[/yellow]')
            raw = call(messages, 2)
        result = self._parse(raw)

        # A planner-only or MPC-only proposal is valid. Retry only when neither
        # parameter surface contains a usable change.
        if not result.get('mpc_params') and not result.get('planner_params'):
            console.print('[yellow]No usable change returned — retrying once...[/yellow]')
            retry = ('Return one valid JSON object with a non-empty '
                     'planner_params or mpc_params object. Parameter updates '
                     'only; no source code, markdown, or preamble.')
            raw2 = call([{'role': 'user', 'content': user_msg},
                         {'role': 'assistant', 'content': raw},
                         {'role': 'user', 'content': retry}], 3)
            second = self._parse(raw2)
            if second.get('mpc_params') or second.get('planner_params'):
                result = second

        # NOTE: memory is updated by train.py via log_outcome() AFTER the
        # new parameter set has actually been simulated — never here, and
        # never on a parse failure.
        return result


# ── Auto-feedback generator ───────────────────────────────────────────────────

class AutoFeedbackGenerator:
    """Generates qualitative feedback from metrics when no human is present."""

    def generate(self, metrics: dict) -> Optional[str]:
        issues = []
        n_cars = int(metrics.get('n_slow_vehicles', 1))
        n_passed = int(metrics.get('overtakes_completed', 0))
        if n_passed < n_cars:
            issues.append(f'Only {n_passed}/{n_cars} vehicles were overtaken.')
        if metrics.get('race_finished', 0.0) < 0.5:
            issues.append('The race was not finished.')
        if (metrics.get('collision_count', 0) > 0
                or metrics.get('collision_proxy', 0.0) > 0.5):
            issues.append('A hard collision-safety condition failed.')
        elif metrics.get('min_same_lane_ttc_s', 999.0) < 1.5:
            issues.append('Minimum same-lane TTC was too small.')
        if metrics.get('rms_cross_track_err', 0) > 2.0:
            issues.append('The path tracking was poor — large CTE.')
        if metrics.get('control_smoothness', 0) > 0.5:
            issues.append('The steering was jerky during the lane change.')
        if metrics.get('solver_deadline_miss_rate', 0.0) > 0.05:
            issues.append('The MPC frequently missed its real-time solve budget.')
        if not issues:
            return None    # signals train.py that --auto can stop
        return ' '.join(issues)
