"""Replay a measured dev run under lower time caps and call limits (the cap and call frontier).

A competition run has 12 hours for about 120 tasks, so a config is judged by what it solves under limits that fit.
The dev run was measured at one cap C0 and one call limit K0; this tool asks, from the traces alone, what the same
sessions would have given at a lower cap C and call limit K. It reads the run directory that tools/kaggle_eval.py
leaves and writes nothing inside it.

Per task, in seconds since the agent loop started (the task prompt event, report.prompt_ts):
- The counted calls (report.is_counted) in issue order number n. The call limit K cuts a session only if n > K: a
  session with n <= K never met a refusal at K and ends as it really did. When it cuts, the replayed end is the
  response time of the K-th counted call. After the limit the real harness keeps the loop alive until the model
  stops calling tools, so that end is a lower bound on the cost of a limit; --extra-turn adds the time to the next
  model event.
  --call-tail-s adds the measured length of that tail (52 s on 31b-v3-dev40).
- The harness also has max_turns, a cap on model calls. A cap of T cuts a session that has at least T model steps (a
  model event with prompt tokens) at the time the T-th step is complete, and the tool call of that step is refused.
  A cap at or above the run's measured max_turns changes nothing.
- Replayed agent time is min(real agent_s, 60 * C, end under K, end under T) and the task total is duration_s -
  agent_s plus it.
- A task is kept when it was resolved in the real run and its last source edit is counted call K or earlier and was
  issued before 60 * C and before the end under T. It assumes that a session cut after its last edit is graded on the
  same patch, which is optimistic for a patch that a later check would have changed. An unresolved task is never kept.
- A session ended by the time cap or the turn cap is graded on its last submit_patch if it made one, so a source edit
  after the last submit before the end is lost (stale). The call limit does not do this: submit_patch still works.
- The projection is (startup + hidden_tasks * factor * mean + 3 * sd * sqrt(hidden_tasks)) / 3600 with the sample
  standard deviation, as tools/timing.py takes it.

The replay at the run's own cap and call limit must give the real resolved count and the real mean duration; if it
does not, the traces or the edit detection do not describe the run and no grid is printed.

The last source edit is the last successful edit_file or write_file on a path of the graded patch, a scripted edit
that report.py recognises, or a successful run_command that writes (sed -i, tee, a redirect, ...) and names a path of
the patch. report.py documents that it does not see sed -i and python3 -c, hence the last rule. Protected paths and
paths under tests/ are not source. A root-level file of the patch is source only when the patch changes a file that
existed (a deleted or renamed one too): a root-level file the patch creates is a scratch script. Some repositories
keep their source at the root (python-semver's semver.py).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import report
import timing

REPO_ROOT = Path(__file__).resolve().parent.parent
SCORED_RUNS = REPO_ROOT / 'data' / 'scored_runs.json'
BASE_CAPS = (3.0, 3.5, 3.75, 4.0, 4.25, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0)
CALLS_FIRST, CALLS_STEP = 16, 4

WRITE = re.compile(r"sed\s+(?:-[A-Za-z]*i|--in-place)|perl\s+-[A-Za-z]*i|\btee\b|open\([^)]*['\"][wax][bt+]?['\"]|"
                   r"write_text\(|git\s+apply")


class FrontierError(ValueError):
    pass


@dataclass
class Edit:
    issue: float
    rank: int


@dataclass
class Task:
    id: str
    resolved: bool
    agent_s: float
    duration_s: float
    responses: list[float]
    model_times: list[float]
    last_edit: Edit | None
    steps: list[float] = field(default_factory=list)
    submits: list[float] = field(default_factory=list)


@dataclass
class Run:
    label: str
    tasks: list[Task]
    startup_s: float
    cap_min: float
    max_calls: int
    max_turns: int | None = None


@dataclass
class Cell:
    cap_min: float
    calls: int
    kept: int
    mean_s: float
    sd_s: float
    time_share: float
    call_share: float
    projected_h: float
    under_limit: bool
    lost: list[dict]
    turns: int | None = None
    turn_share: float = 0.0


def _read_json(path: Path) -> object:
    if not path.is_file():
        raise FrontierError(f'missing file {path}')
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise FrontierError(f'cannot read {path}: {" ".join(str(exc).split())}') from exc


def created_paths(text: str) -> set[str]:
    """The files the patch creates (new file mode, copy from or --- /dev/null), named as report.patch_spans names
    them, in git diffs and bare ---/+++ diffs."""
    created: set[str] = set()
    path = None
    old_null = False
    left = None
    for line in (text or '').splitlines():
        # Hunk lines are skipped by their counts, since a changed line can read like a header.
        if left is not None:
            tag = line[:1]
            if tag in (' ', '-', '+', '\\'):
                left = (left[0] - (tag in ' -'), left[1] - (tag in ' +'))
                if left[0] <= 0 and left[1] <= 0:
                    left = None
                continue
            left = None
        match = report.GIT_HEADER.match(line)
        if match:
            path, old_null = match.group(2), False
        elif line.startswith(('new file mode', 'copy from ')) and path is not None:
            created.add(path)
        elif line.startswith('--- '):
            old_null = report.diff_path(line[4:]) == '/dev/null'
        elif line.startswith('+++ '):
            new_path = report.diff_path(line[4:])
            if new_path != '/dev/null' and old_null:
                created.add(new_path)
        elif (m := report.HUNK.match(line)) is not None:
            left = (int(m.group(2) or 1), int(m.group(4) or 1))
    return created


def source_paths(patch_paths: set[str], created: set[str] | None = None) -> set[str]:
    """With created None (no patch text) every root-level path counts as created, so none is source."""
    return {p for p in patch_paths if not report.is_protected(p) and not p.startswith('tests/')
            and ('/' in p or (created is not None and p not in created))}


def is_source_edit(call: dict, source: set[str]) -> bool:
    if not call['ok']:
        return False
    if call['name'] in report.EDIT_TOOLS:
        path = report.workspace_path(call['args'].get('filepath'))
        return not report.is_protected(path) and path in source
    if call['name'] != 'run_command':
        return False
    if report.edit_written(call) and report.source_edit_call(call['name'], call['args'], source, call['result']):
        return True
    command = str(call['args'].get('command') or '')
    return any(_names(command, p) for p in source)


def _names(command: str, p: str) -> bool:
    """Whether a writing command names source path p. A root-level name is matched whole, since it is often the
    tail of another name (semver.py in test_semver.py)."""
    if '/' in p:
        return p in command and bool(WRITE.search(command) or re.search(r">>?\s*['\"]?\S*" + re.escape(p), command))
    whole = r"(?:/workspace/|\./)?" + re.escape(p) + r"(?![\w-]|\.\w)"
    return bool(re.search(r"(?<![\w./-])" + whole, command) and
                (WRITE.search(command) or re.search(r">>?\s*['\"]?" + whole, command)))


def _load_task(out: Path, row: dict) -> Task:
    tid = row['id']
    trace = _read_json(out / 'results' / 'traces' / f'trace_{tid}.json')
    events = report.trace_events(trace)
    start = report.prompt_ts(events)
    if start is None or row['agent_s'] is None:
        raise FrontierError(f'task {tid} has no agent loop start, it cannot be replayed')
    patch_file = out / 'results' / 'patches' / f'{tid.replace("/", "__")}.patch'
    patch_text = patch_file.read_text() if patch_file.is_file() else ''
    source = source_paths(set(report.patch_spans(patch_text)), created_paths(patch_text))
    counted = [c for c in report.tool_outcomes(events) if report.is_counted(c)]
    if any(c['call_ts'] is None for c in counted):
        raise FrontierError(f'task {tid} has a counted call without a timestamp in its trace')
    counted.sort(key=lambda c: c['call_ts'])
    steps: list[float] = []
    for e in events:
        if e['type'] in report.MODEL_EVENTS and (e.get('usage') or {}).get('prompt_tokens'):
            steps.append(e['ts'] - start)
        elif e['type'] == 'tool_call' and steps and e.get('ts'):
            steps[-1] = max(steps[-1], e['ts'] - start)
    submits = [c['call_ts'] - start for c in report.tool_outcomes(events)
               if c['name'] == 'submit_patch' and c['call_ts'] is not None]
    edits = [Edit(c['call_ts'] - start, rank) for rank, c in enumerate(counted, start=1) if is_source_edit(c, source)]
    return Task(
        id=tid, resolved=bool(row['resolved']), agent_s=float(row['agent_s']), duration_s=float(row['duration_s']),
        # A call with no response was cut by the session end; it never answers inside any replayed session.
        responses=[math.inf if c['ts'] is None else c['ts'] - start for c in counted],
        model_times=sorted(e['ts'] - start for e in events if e['type'] in report.MODEL_EVENTS and e.get('ts')),
        last_edit=edits[-1] if edits else None, steps=steps, submits=submits)


def load_run(out: Path) -> Run:
    if not out.is_dir():
        raise FrontierError(f'missing run directory {out}')
    try:
        rep = _read_json(out / 'report.json')
        meta = _read_json(out / 'timing_meta.json')
        tasks = [_load_task(out, row) for row in rep['tasks']]
        return Run(label=str(meta['label']), tasks=tasks, startup_s=float(meta['vllm_startup_s'] + meta['pre_vllm_s']),
                   cap_min=float(meta['budgets']['max_time_minutes']), max_calls=int(meta['budgets']['max_tool_calls']),
                   max_turns=None if meta['budgets'].get('max_turns') is None else int(meta['budgets']['max_turns']))
    except (KeyError, TypeError, AttributeError) as exc:
        raise FrontierError(f'unexpected structure in {out}: {type(exc).__name__} {exc}') from exc


def _end_under_limit(task: Task, calls: int, extra_turn: bool, tail_s: float = 0.0) -> float:
    if len(task.responses) <= calls:
        return math.inf
    answered = task.responses[calls - 1]
    if extra_turn:
        following = next((m for m in task.model_times if m > answered + 1e-6), None)
        answered += following - answered if following is not None else 0.0
    return answered + tail_s


def _end_under_turns(task: Task, turns: int | None, max_turns: int | None) -> float:
    if turns is None or (max_turns is not None and turns >= max_turns) or len(task.steps) < turns:
        return math.inf
    return task.steps[turns - 1]


def _stale(task: Task, end: float) -> bool:
    """The graded patch is the last submitted one, so a source edit after the last submit before the end is lost."""
    inside = [s for s in task.submits if s < end]
    return bool(inside) and task.last_edit is not None and inside[-1] < task.last_edit.issue


def _lost(task: Task, cap_s: float, calls: int, under_t: float, cut_s: float, stale: bool) -> dict:
    edit = task.last_edit
    if edit is None:
        return {'id': task.id, 'cut_by': 'no edit', 'cut_s': round(cut_s, 1), 'last_edit_s': None, 'last_edit_call': None}
    by = [name for name, hit in (('time', edit.issue >= cap_s), ('calls', edit.rank > calls),
                                 ('turns', edit.issue >= under_t)) if hit]
    return {'id': task.id, 'cut_by': '+'.join(by) or 'stale', 'cut_s': round(cut_s, 1), 'last_edit_s': round(edit.issue, 1),
            'last_edit_call': edit.rank}


def replay(tasks: Sequence[Task], startup_s: float, cap_min: float, calls: int, factor: float,
           extra_turn: bool = False, limit_h: float = timing.PROJECTION_LIMIT_H, *, turns: int | None = None,
           max_turns: int | None = None, call_tail_s: float = 0.0) -> Cell:
    if len(tasks) < 2:
        raise FrontierError('the standard deviation needs at least two tasks')
    cap_s = 60 * cap_min
    totals, kept, by_time, by_calls, by_turns, lost = [], 0, 0, 0, 0, []
    for t in tasks:
        under_k = _end_under_limit(t, calls, extra_turn, call_tail_s)
        under_t = _end_under_turns(t, turns, max_turns)
        end = min(t.agent_s, cap_s, under_k, under_t)
        totals.append(t.duration_s - t.agent_s + end)
        hit_time = cap_s <= min(t.agent_s, under_k, under_t)
        hit_turns = under_t <= min(t.agent_s, cap_s, under_k)
        by_time += hit_time
        by_turns += hit_turns
        by_calls += under_k < min(t.agent_s, cap_s, under_t)
        if not t.resolved:
            continue
        # submit_patch still works after the call limit, so only the time cap and the turn cap make an edit stale
        stale = min(cap_s, under_t) < min(t.agent_s, under_k) and _stale(t, end)
        if (t.last_edit is not None and t.last_edit.rank <= calls and t.last_edit.issue < min(cap_s, under_t)
                and not stale):
            kept += 1
        else:
            lost.append(_lost(t, cap_s, calls, under_t, end, stale))
    mean, sd = statistics.fmean(totals), statistics.stdev(totals)
    hidden = timing.HIDDEN_TASKS
    projected = (startup_s + hidden * factor * mean + 3 * sd * math.sqrt(hidden)) / 3600
    return Cell(cap_min, calls, kept, mean, sd, by_time / len(tasks), by_calls / len(tasks), projected,
                projected < limit_h, lost, turns, by_turns / len(tasks))


def kept_ids(tasks: Sequence[Task], cell: Cell) -> set[str]:
    """The ids of the tasks a cell keeps, for the TASKS it was replayed on: the resolved tasks it did not lose."""
    lost = {x['id'] for x in cell.lost}
    return {t.id for t in tasks if t.resolved and t.id not in lost}


def frontier(cells: Sequence[Cell]) -> list[Cell]:
    best: dict[int, Cell] = {}
    for c in cells:
        if c.under_limit and (c.kept not in best or c.projected_h < best[c.kept].projected_h):
            best[c.kept] = c
    return [best[k] for k in sorted(best, reverse=True)]


def default_caps(measured: float) -> list[float]:
    return sorted({c for c in BASE_CAPS if c < measured} | {measured})


def default_calls(measured: int) -> list[int]:
    return sorted({*range(CALLS_FIRST, measured, CALLS_STEP), measured})


def _show(turns: int | None) -> str:
    return '-' if turns is None else str(turns)


def self_check(run: Run, factor: float) -> str | None:
    """None when the replay at the run's own limits reproduces the real run, else what differs."""
    real = replay(run.tasks, run.startup_s, run.cap_min, run.max_calls, factor, turns=run.max_turns,
                  max_turns=run.max_turns)
    real_resolved = sum(t.resolved for t in run.tasks)
    real_mean = statistics.fmean(t.duration_s for t in run.tasks)
    problems = []
    if real.kept != real_resolved:
        bare = [t.id for t in run.tasks if t.resolved and t.last_edit is None]
        problems.append(f'replay keeps {real.kept} but {real_resolved} resolved')
        if bare:
            problems.append('resolved with no detected source edit: ' + ', '.join(bare))
    if abs(real.mean_s - real_mean) > 0.01:
        problems.append(f'replay mean {real.mean_s:.2f} s but mean duration_s is {real_mean:.2f} s')
    if problems:
        return 'self-check failed at (%g min, %d calls, %s turns): %s' % (
            run.cap_min, run.max_calls, _show(run.max_turns), '; '.join(problems))
    return None


def _numbers(text: str, name: str, integer: bool) -> list[float]:
    values = []
    for part in text.split(','):
        try:
            value = int(part) if integer else float(part)
        except ValueError:
            raise FrontierError(f'{name} needs positive {"whole " if integer else ""}numbers, got {part!r}') from None
        if not math.isfinite(value) or value <= 0:
            raise FrontierError(f'{name} needs positive {"whole " if integer else ""}numbers, got {part!r}')
        values.append(value)
    return values


def _one_number(text: str, name: str) -> float:
    values = _numbers(text, name, False)
    if len(values) != 1:
        raise FrontierError(f'{name} takes one number, got {text!r}')
    return values[0]


def _tail(text: str | None) -> float:
    if text is None:
        return 0.0
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0:
        raise FrontierError(f'--call-tail-s needs a number of seconds that is not negative, got {text!r}')
    return value


def _factor(arg: str | None) -> tuple[float, str]:
    if arg is not None:
        return _one_number(arg, '--hidden-factor'), '--hidden-factor'
    try:
        floor = timing.hidden_factor_floor(_read_json(SCORED_RUNS))
    except timing.TimingError as exc:
        raise FrontierError(f'{SCORED_RUNS}: {exc}') from exc
    return floor.value, f'floor from scored run {floor.ref}' if floor.ref else 'floor, no scored run implies more'


def _table(cells: Sequence[Cell]) -> list[str]:
    lines = [f'{"C":>5} {"K":>3} {"T":>3} {"kept":>4} {"mean s":>7} {"sd s":>6} {"time":>6} {"calls":>6} {"turns":>6} '
             f'{"proj h":>7}  under']
    for c in cells:
        lines.append(f'{c.cap_min:>5g} {c.calls:>3} {_show(c.turns):>3} {c.kept:>4} {c.mean_s:>7.1f} {c.sd_s:>6.1f} '
                     f'{c.time_share:>6.3f} {c.call_share:>6.3f} {c.turn_share:>6.3f} {c.projected_h:>7.2f}  '
                     f'{"yes" if c.under_limit else "no"}')
    return lines


def run_tool(args: argparse.Namespace) -> int:
    out = Path(args.run_dir)
    caps = _numbers(args.caps, '--caps', False) if args.caps else None
    calls = [int(k) for k in _numbers(args.calls, '--calls', True)] if args.calls else None
    turns = [int(t) for t in _numbers(args.turns, '--turns', True)] if args.turns else None
    limit_h = _one_number(args.limit_h, '--limit-h') if args.limit_h else timing.PROJECTION_LIMIT_H
    tail_s = _tail(args.call_tail_s)
    factor, source = _factor(args.hidden_factor)
    if args.json and Path(args.json).resolve().is_relative_to(out.resolve()):
        raise FrontierError(f'--json {args.json} is inside the run directory {out}, which this tool never writes to')
    run = load_run(out)
    # The traces cannot say what a looser limit than the measured one would have given.
    for cap in caps or ():
        if cap > run.cap_min:
            raise FrontierError(f'--caps {cap:g} is above the cap the run was measured at, {run.cap_min:g} min')
    for k in calls or ():
        if k > run.max_calls:
            raise FrontierError(f'--calls {k} is above the call limit the run was measured at, {run.max_calls} calls')
    for t in turns or ():
        if run.max_turns is not None and t > run.max_turns:
            raise FrontierError(f'--turns {t} is above the turn cap the run was measured at, {run.max_turns} turns')
    startup = f'{run.startup_s:g}'
    print(f'{run.label}: {len(run.tasks)} tasks, startup {startup} s, hidden factor {factor:g} ({source}), '
          f'limit {limit_h:g} h, measured at {run.cap_min:g} min, {run.max_calls} calls and {_show(run.max_turns)} turns')
    problem = self_check(run, factor)
    if problem:
        print(problem, file=sys.stderr)
        return 1
    real = replay(run.tasks, run.startup_s, run.cap_min, run.max_calls, factor)
    print(f'self-check: ok, replay at ({run.cap_min:g} min, {run.max_calls} calls) keeps {real.kept} of '
          f'{sum(t.resolved for t in run.tasks)} resolved, mean {real.mean_s:.2f} s')
    cells = [replay(run.tasks, run.startup_s, c, k, factor, args.extra_turn, limit_h, turns=t, max_turns=run.max_turns,
                    call_tail_s=tail_s)
             for c in (caps or default_caps(run.cap_min)) for k in (calls or default_calls(run.max_calls))
             for t in (turns or [run.max_turns])]
    print('\n'.join(_table(cells)))
    best = frontier(cells)
    print('frontier, lowest projection for each kept count under the limit:' if best else
          'frontier: no cell is under the limit')
    for c in best:
        print(f'  kept {c.kept}: C={c.cap_min:g} K={c.calls} T={_show(c.turns)} mean {c.mean_s:.1f} s projected {c.projected_h:.2f} h')
    if args.json:
        payload = {'run': str(out), 'label': run.label, 'hidden_factor': factor, 'limit_h': limit_h,
                   'extra_turn': args.extra_turn, 'call_tail_s': tail_s, 'cells': [vars(c) for c in cells]}
        try:
            Path(args.json).write_text(json.dumps(payload, indent=2) + '\n')
        except OSError as exc:
            raise FrontierError(f'cannot write {args.json}: {exc}') from exc
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Replay a dev run under lower time caps and call limits.')
    ap.add_argument('run_dir', help='run output directory, for example results/kaggle/31b-v3-dev40/output')
    ap.add_argument('--caps', help='comma-separated caps in minutes')
    ap.add_argument('--calls', help='comma-separated call limits')
    ap.add_argument('--turns', help='comma-separated caps on model turns (max_turns); default is the measured one')
    ap.add_argument('--call-tail-s', help='seconds added to a session cut by the call limit; 52 s was measured on '
                    '31b-v3-dev40, so the default 0 understates a call limit')
    ap.add_argument('--hidden-factor', help='scorer to dev per-task time; default is the floor from the scored runs')
    ap.add_argument('--limit-h', help='projection limit in hours')
    ap.add_argument('--extra-turn', action='store_true', help='add one more model turn after the call limit')
    ap.add_argument('--json', help='write the cells and the lost tasks here, outside the run directory')
    try:
        return run_tool(ap.parse_args(argv))
    except FrontierError as exc:
        print(f'frontier: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
