"""Mechanism counters of a dev run, their comparison with a base run, and pass or fail rules over them.

A config is judged on counters that were written down before its run. report.py holds about half of them per task;
the others come from the trace here, so that every counter has one definition. The run directories are the ones
tools/kaggle_eval.py leaves, and nothing is written inside them.

Times are seconds since the agent loop started (report.prompt_ts). Counted calls are those report.is_counted accepts,
in issue order. A source edit is a counted call for which frontier.is_source_edit is true, with the graded patch
deciding which paths are source. The verify class looks at counted run_command calls issued after the first source
edit, since a call the budget gate refused ran nothing.

A mean over no session is None. Comparison with a base uses the tasks both runs have; a counter that is a mean over
the sessions that have a value uses only the tasks where both runs have it.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import frontier
import report

SECONDS = ('agent_s', 'edit_s', 'after_edit_s', 'over_limit_s', 'failed_edit_attempts_s')
PAIRED = ('edit_call', 'edit_s', 'after_edit_calls', 'after_edit_s', 'over_limit_s', 'compactions')
REPORT_FIELDS = ('end', 'resolved', 'agent_s', 'no_edit', 'compactions', 'failed_edit_attempts', 'failed_edit_attempts_s')
RULE_ON = ('value', 'diff', 'ratio')
PYTHON = re.compile(r'python[\d.]*')
GREPS = ('grep', 'egrep', 'fgrep', 'rg')
GREP_VALUES = ('-e', '--regexp', '-f', '--file', '-m', '--max-count', '-A', '-B', '-C', '--include', '--exclude',
               '--exclude-dir')
READS = ('cat', 'head', 'tail', 'nl', 'less', 'more')
TEST_FILE = re.compile(r'test_.*\.py|.*_test\.py')


class CountersError(ValueError):
    pass


@dataclass
class Rule:
    name: str
    counter: str
    on: str
    max: float | None = None
    min: float | None = None


@dataclass
class RunData:
    label: str
    sessions: list[dict]
    tokens_per_s: float | None
    health: str


def _words_after_wrappers(words: list[str]) -> list[str]:
    # The same prefixes report.pytest_args skips; it does not expose them.
    while words:
        if words[0] in report.COMMAND_WRAPPERS or re.match(r'\w+=', words[0]):
            words = words[1:]
        elif words[0] == 'timeout':
            words = words[1:]
            while words and words[0].startswith('-'):
                flag, words = words[0], words[1:]
                if flag in ('-s', '-k') and words:
                    words = words[1:]
            if words and words[0][:1].isdigit():
                words = words[1:]
        else:
            break
    return words


def _runs_check(command: str) -> bool:
    for words in report.shell_segments(command):
        words = _words_after_wrappers(words)
        if (words and PYTHON.fullmatch(words[0].rsplit('/', 1)[-1])
                and report.pytest_args(shlex.join(words)) is None):
            return True
    return False


def _is_test_path(word: str) -> bool:
    word = word.removeprefix('./').removeprefix('/workspace/')
    if word.startswith('-'):
        return False
    *folders, name = word.rstrip('/').split('/') if word.rstrip('/') else ['']
    # A bare tests or tests/ is a directory given to grep, a bare test is more likely a search word.
    return (any(f in ('tests', 'test') for f in folders) or name == 'tests'
            or TEST_FILE.fullmatch(name) is not None)


def _grep_args(words: list[str]) -> list[str] | None:
    """The words after the grep of a search command, or None when the segment is not one."""
    if words[0] in GREPS:
        return words[1:]
    if words[0] != 'git':
        return None
    i = 1
    while i < len(words) and (words[i].startswith('-') or words[i] == 'grep'):
        if words[i] == 'grep':
            return words[i + 1:]
        i += 2 if words[i] in ('-C', '-c') else 1
    return None


def _candidates(words: list[str], search: bool) -> list[str]:
    out, skip = [], False
    for prev, word in zip([''] + words, words):
        if skip or prev.endswith('>'):
            skip = False
        elif word.startswith('-'):
            skip = search and word in GREP_VALUES
        else:
            out.append(word)
    if search and not any(w in ('-e', '--regexp', '-f', '--file') or w.startswith(('--regexp=', '--file='))
                          for w in words):
        # With no -e or -f option the first word is the pattern, which is text and not a file.
        out = out[1:]
    return out


def _looks_at_tests(call: dict) -> bool:
    if call['name'] == 'read_file':
        return _is_test_path(str(call['args'].get('filepath') or ''))
    if call['name'] != 'run_command':
        return False
    for words in report.shell_segments(str(call['args'].get('command') or '')):
        words = _words_after_wrappers(words)
        if not words:
            continue
        name = words[0].rsplit('/', 1)[-1]
        search = _grep_args([name, *words[1:]])
        if search is not None:
            candidates = _candidates(search, True)
        elif name in READS or (name == 'sed' and not any(w.startswith(('-i', '--in-place')) for w in words)):
            candidates = _candidates(words[1:], False)
        else:
            continue
        if any(map(_is_test_path, candidates)):
            return True
    return False


def _verify(after: list[dict], source: set[str]) -> str:
    pytest_seen = check_seen = False
    for c in after:
        if c['name'] != 'run_command' or frontier.is_source_edit(c, source) or report.scripted_edit(c) is not None:
            continue
        command = str(c['args'].get('command') or '')
        runs_pytest, runs_check = report.pytest_args(command) is not None, _runs_check(command)
        if runs_pytest and runs_check:
            return 'joint'
        pytest_seen |= runs_pytest
        check_seen |= runs_check
    if pytest_seen and check_seen:
        return 'separate'
    return 'single' if pytest_seen or check_seen else 'none'


def session_values(row: dict, events: list[dict], patch_paths: set[str], max_calls: int | None) -> dict:
    tid = row['id']
    start = report.prompt_ts(events)
    if start is None:
        raise CountersError(f'task {tid} has no agent loop start in its trace')
    outcomes = report.tool_outcomes(events)
    counted = [c for c in outcomes if report.is_counted(c)]
    if any(c['call_ts'] is None for c in counted):
        raise CountersError(f'task {tid} has a counted call without a timestamp in its trace')
    counted.sort(key=lambda c: c['call_ts'])
    source = frontier.source_paths(patch_paths)
    edits = [i for i, c in enumerate(counted) if frontier.is_source_edit(c, source)]
    thinking = [e for e in events if e['type'] == 'thinking']
    out = {'id': tid, **{k: row[k] for k in REPORT_FIELDS},
           'output_tokens': sum(s['completion'] for s in report.model_steps(events)),
           'thoughts': len(thinking), 'thought_chars': sum(len(str(e.get('content') or '')) for e in thinking),
           'counted_calls': len(counted), 'edit_call': None, 'edit_s': None,
           'submits': sum(1 for c in outcomes if c['name'] == 'submit_patch'),
           'after_edit_calls': None, 'after_edit_s': None, 'verify': None, 'over_limit_s': None,
           'stale_submit': False, 'test_look': False}
    out['test_look'] = any(_looks_at_tests(c) for c in (counted[:edits[0]] if edits else counted))
    if edits:
        first, last = counted[edits[0]], counted[edits[-1]]
        out['edit_call'] = edits[0]
        out['edit_s'] = first['call_ts'] - start
        out['verify'] = _verify(counted[edits[0] + 1:], source)
        # A submit issued before the last edit grades the earlier patch only if the session is cut off.
        submitted = [c['call_ts'] for c in outcomes if c['name'] == 'submit_patch' and c['call_ts'] is not None]
        out['stale_submit'] = bool(submitted) and max(submitted) <= last['call_ts']
        if last['ts'] is not None:
            later = [c for c in outcomes if c['name'] == 'submit_patch' and c['call_ts'] is not None
                     and c['call_ts'] > last['ts']]
            if later:
                first_submit = min(later, key=lambda c: c['call_ts'])
                out['after_edit_calls'] = sum(1 for c in counted[edits[-1] + 1:]
                                              if c['call_ts'] < first_submit['call_ts'])
                out['after_edit_s'] = first_submit['call_ts'] - last['ts']
    if max_calls is not None and len(counted) >= max_calls and row['agent_s'] is not None:
        answered = counted[max_calls - 1]['ts']
        out['over_limit_s'] = 0.0 if answered is None else max(0.0, row['agent_s'] - (answered - start))
    return out


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _total(values: list[float]) -> float | None:
    return sum(values) if values else None


def run_counters(sessions: list[dict], tokens_per_s: float | None) -> dict:
    def known(field: str) -> list:
        return [s[field] for s in sessions if s[field] is not None]

    verify = [s['verify'] for s in sessions]
    sessions_verified = sum(v in ('joint', 'separate', 'single') for v in verify)
    thoughts = sum(s['thoughts'] for s in sessions)
    over = known('over_limit_s')
    return {
        'tasks': len(sessions), 'resolved': sum(bool(s['resolved']) for s in sessions),
        'no_source_edit': sum(s['edit_call'] is None for s in sessions),
        'empty_patch': sum(s['no_edit'] is True for s in sessions),
        'no_submit': sum(s['submits'] == 0 for s in sessions),
        'turn_cap_sessions': sum(s['end'] == 'turn_cap' for s in sessions),
        'time_cap_sessions': sum(s['end'] == 'time_cap' for s in sessions),
        'stale_submits': sum(s['stale_submit'] for s in sessions),
        'test_look_sessions': sum(s['test_look'] for s in sessions),
        'agent_s': _mean(known('agent_s')), 'output_tokens': _mean([s['output_tokens'] for s in sessions]),
        'thought_chars': sum(s['thought_chars'] for s in sessions) / thoughts if thoughts else None,
        'edit_call': _mean(known('edit_call')), 'edit_s': _mean(known('edit_s')),
        'after_edit_calls': _mean(known('after_edit_calls')), 'after_edit_s': _mean(known('after_edit_s')),
        'verify_sessions': sessions_verified, 'verify_joint': verify.count('joint'),
        'verify_joint_share': verify.count('joint') / sessions_verified if sessions_verified else None,
        'compactions': _mean(known('compactions')),
        'failed_edit_attempts': _total(known('failed_edit_attempts')),
        'failed_edit_attempts_s': _total(known('failed_edit_attempts_s')),
        'over_limit_sessions': len(over), 'over_limit_s': _mean(over), 'tokens_per_s': tokens_per_s,
    }


COUNTERS = tuple(run_counters([], None))


def _scaled(values: dict, factor: float) -> dict:
    return {k: v * factor if k in SECONDS and v is not None else v for k, v in values.items()}


def _diff_ratio(base: float | None, this: float | None) -> tuple[float | None, float | None]:
    if base is None or this is None:
        return None, None
    return this - base, (this / base if base else None)


def _row(name: str, n: int | None, base, this) -> dict:
    diff, ratio = _diff_ratio(base, this)
    return {'counter': name, 'n': n, 'base': base, 'this': this, 'diff': diff, 'ratio': ratio}


def solo(sessions: list[dict], tokens_per_s: float | None) -> list[dict]:
    values = run_counters(sessions, tokens_per_s)
    return [_row(name, sum(s[name] is not None for s in sessions) if name in PAIRED else None, None, values[name])
            for name in COUNTERS]


def compare(base: list[dict], this: list[dict], base_tps: float | None, this_tps: float | None,
            scale: bool) -> list[dict]:
    shared = {s['id'] for s in base} & {s['id'] for s in this}
    base, this = ([s for s in side if s['id'] in shared] for side in (base, this))
    factor = this_tps / base_tps if scale and this_tps and base_tps else 1.0
    base_all = run_counters(base, base_tps)
    this_all = _scaled(run_counters(this, this_tps), factor)
    rows = []
    for name in COUNTERS:
        if name not in PAIRED:
            rows.append(_row(name, None, base_all[name], this_all[name]))
            continue
        mine = {t['id']: t[name] for t in this}
        both = {b['id'] for b in base if b[name] is not None and mine[b['id']] is not None}
        base_pair = run_counters([s for s in base if s['id'] in both], base_tps)[name]
        this_pair = _scaled(run_counters([s for s in this if s['id'] in both], this_tps), factor)[name]
        rows.append(_row(name, len(both), base_pair, this_pair))
    return rows


def _read_json(path: Path) -> object:
    if not path.is_file():
        raise CountersError(f'missing file {path}')
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise CountersError(f'cannot read {path}: {" ".join(str(exc).split())}') from exc


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_rules(path: Path) -> list[Rule]:
    data = _read_json(path)
    if not isinstance(data, dict) or not isinstance(data.get('rules'), list):
        raise CountersError(f'{path} needs an object with a "rules" list')
    rules = []
    for i, raw in enumerate(data['rules'], start=1):
        where = f'{path} rule {i}'
        if not isinstance(raw, dict) or not isinstance(raw.get('name'), str) or not raw['name']:
            raise CountersError(f'{where} needs a name')
        if raw.get('counter') not in COUNTERS:
            raise CountersError(f'{where} ({raw["name"]}) names an unknown counter {raw.get("counter")!r}')
        if raw.get('on') not in RULE_ON:
            raise CountersError(f'{where} ({raw["name"]}) needs "on" to be one of {", ".join(RULE_ON)}')
        bounds = {k: raw[k] for k in ('max', 'min') if k in raw}
        if not bounds or not all(_number(v) for v in bounds.values()):
            raise CountersError(f'{where} ({raw["name"]}) needs a numeric max or min')
        rules.append(Rule(raw['name'], raw['counter'], raw['on'], bounds.get('max'), bounds.get('min')))
    return rules


def apply_rule(rule: Rule, rows: dict[str, dict]) -> dict:
    quantity = rows[rule.counter]['this' if rule.on == 'value' else rule.on]
    if quantity is None:
        verdict = 'UNKNOWN'
    else:
        inside = (rule.max is None or quantity <= rule.max) and (rule.min is None or quantity >= rule.min)
        verdict = 'PASS' if inside else 'FAIL'
    return {'name': rule.name, 'counter': rule.counter, 'on': rule.on, 'quantity': quantity, 'max': rule.max,
            'min': rule.min, 'verdict': verdict}


def _locate(run_dir: Path) -> Path:
    if not run_dir.is_dir():
        raise CountersError(f'missing run directory {run_dir}')
    results = report.locate(run_dir)
    if results is None:
        raise CountersError(f'no task_results.jsonl or run_meta.json under {run_dir}')
    return results


def load_run(run_dir: Path, ids: list[str] | None = None) -> RunData:
    results = _locate(run_dir)
    try:
        rep = report.build_report(run_dir, None, [])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise CountersError(f'cannot build the report of {run_dir}: {type(exc).__name__} {exc}') from exc
    rows = {row['id']: row for row in rep['tasks']}
    missing = [i for i in ids or () if i not in rows]
    if missing:
        raise CountersError(f'{rep["run"]["label"]} lacks task ids: {" ".join(missing)}')
    max_calls = (rep['run']['budgets'] or {}).get('max_tool_calls')
    sessions = []
    for tid in ids if ids is not None else rows:
        stem = tid.replace('/', '__')
        trace = report.read_json(results / 'traces' / f'trace_{stem}.json')
        if not isinstance(trace, dict):
            raise CountersError(f'task {tid} has no readable trace in {results / "traces"}')
        patch = results / 'patches' / f'{stem}.patch'
        # Same reading of the patch as frontier._load_task, which is private.
        patch_paths = set(report.patch_spans(patch.read_text())) if patch.is_file() else set()
        sessions.append(session_values(rows[tid], report.trace_events(trace), patch_paths, max_calls))
    return RunData(str(rep['run']['label']), sessions, rep['speed']['output_tokens_per_s_total'],
                   rep['health']['verdict'])


def read_ids(path: Path) -> list[str]:
    if not path.is_file():
        raise CountersError(f'missing file {path}')
    try:
        return list(dict.fromkeys(path.read_text(encoding='utf-8').split()))
    except (OSError, ValueError) as exc:
        raise CountersError(f'cannot read {path}: {exc}') from exc


def _fmt(value: object, ratio: bool = False) -> str:
    if value is None:
        return '-'
    if isinstance(value, int):
        return str(value)
    return f'{value:.3f}' if ratio else f'{value:.2f}'


def _table(rows: list[dict], with_base: bool) -> list[str]:
    head = f'{"counter":<24} {"n":>3} {"base":>10} {"this":>10} {"diff":>10} {"ratio":>8}' if with_base \
        else f'{"counter":<24} {"n":>3} {"this":>10}'
    lines = [head]
    for r in rows:
        n = '' if r['n'] is None else r['n']
        if with_base:
            lines.append(f'{r["counter"]:<24} {n:>3} {_fmt(r["base"]):>10} {_fmt(r["this"]):>10} '
                         f'{_fmt(r["diff"]):>10} {_fmt(r["ratio"], True):>8}')
        else:
            lines.append(f'{r["counter"]:<24} {n:>3} {_fmt(r["this"]):>10}')
    return lines


def _rule_line(r: dict) -> str:
    bounds = ' '.join(f'{k} {r[k]:g}' for k in ('min', 'max') if r[k] is not None)
    quantity = _fmt(r['quantity'], r['on'] == 'ratio')
    return f'{r["name"]}  {r["counter"]} {r["on"]} = {quantity}  [{bounds}]  {r["verdict"]}'


def _run_roots(run_dir: Path) -> list[Path]:
    output = _locate(run_dir).parent
    roots = [run_dir, output]
    if output.name == 'output':
        roots.append(output.parent)
    return roots


def _inside(path: Path, run_dirs: list[Path]) -> bool:
    return any(path.resolve().is_relative_to(d.resolve()) for d in run_dirs)


def run_tool(args: argparse.Namespace) -> int:
    run_dir, base_dir = Path(args.run_dir), Path(args.base) if args.base else None
    if args.scale_seconds and base_dir is None:
        raise CountersError('--scale-seconds needs --base')
    rules = load_rules(Path(args.rules)) if args.rules else None
    ids = read_ids(Path(args.tasks)) if args.tasks else None
    if args.json:
        guarded = [d for given in (run_dir, base_dir) if given for d in _run_roots(given)]
        if _inside(Path(args.json), guarded):
            raise CountersError(f'--json {args.json} is inside a run directory, which this tool never writes to')
    this = load_run(run_dir, ids)
    base = load_run(base_dir, ids) if base_dir else None
    sessions, base_sessions = this.sessions, base.sessions if base else None
    notes = []
    if base:
        here, there = [s['id'] for s in this.sessions], [s['id'] for s in base.sessions]
        for label, own, other in (('only in this run', here, there), ('only in base', there, here)):
            if any(i not in other for i in own):
                notes.append(f'{label}: {" ".join(i for i in own if i not in other)}')
    factor = None
    if args.scale_seconds:
        if not this.tokens_per_s or not base.tokens_per_s:
            raise CountersError('--scale-seconds needs the output token speed of both runs')
        factor = this.tokens_per_s / base.tokens_per_s
    if base:
        rows = compare(base_sessions, sessions, base.tokens_per_s, this.tokens_per_s, args.scale_seconds)
        used = rows[0]['this']
    else:
        rows = solo(sessions, this.tokens_per_s)
        used = len(sessions)
    runs = [f'{this.label} ({this.health}, {_fmt(this.tokens_per_s)} output tokens/s)']
    if base:
        runs.append(f'base {base.label} ({base.health}, {_fmt(base.tokens_per_s)} output tokens/s)')
    print(f'{"; ".join(runs)}; {used} tasks')
    for note in notes:
        print(note)
    if factor is not None:
        print(f'seconds scaled by {factor:.4f} (this run output tokens/s over the base run\'s)')
    print('\n'.join(_table(rows, base is not None)))
    code, verdicts = 0, None
    if rules is not None:
        sick = [r for r in (this, base) if r is not None and r.health != 'healthy']
        for r in sick:
            print(f'rules not applied: {r.label} is not healthy')
        if sick:
            code = 1
        else:
            by_counter = {r['counter']: r for r in rows}
            verdicts = [apply_rule(rule, by_counter) for rule in rules]
            print('\n'.join(_rule_line(v) for v in verdicts))
            tally = [sum(v['verdict'] == k for v in verdicts) for k in ('PASS', 'FAIL', 'UNKNOWN')]
            print(f'PASS {tally[0]}, FAIL {tally[1]}, UNKNOWN {tally[2]}')
    if args.json:
        payload = {'run': this.label, 'base': base.label if base else None, 'scale_factor': factor,
                   'counters': run_counters(sessions, this.tokens_per_s),
                   'base_counters': run_counters(base_sessions, base.tokens_per_s) if base else None,
                   'comparison': rows, 'rules': verdicts, 'sessions': sessions, 'base_sessions': base_sessions}
        try:
            Path(args.json).write_text(json.dumps(payload, indent=2) + '\n')
        except OSError as exc:
            raise CountersError(f'cannot write {args.json}: {exc}') from exc
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Mechanism counters of a dev run, compared with a base run.')
    ap.add_argument('run_dir', help='run directory, for example results/kaggle/31b-v3-dev40')
    ap.add_argument('--base', help='base run directory to compare with')
    ap.add_argument('--tasks', help='text file of task ids; both runs are restricted to them')
    ap.add_argument('--scale-seconds', action='store_true', help='scale this run\'s seconds by the speed ratio')
    ap.add_argument('--rules', help='JSON rules file')
    ap.add_argument('--json', help='write counters, comparison, verdicts and sessions here, outside the run dirs')
    try:
        return run_tool(ap.parse_args(argv))
    except CountersError as exc:
        print(f'counters: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
