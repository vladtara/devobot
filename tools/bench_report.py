"""Paired reading of several served runs on one task list (the test bench of 2026-11-17).

  python tools/bench_report.py LABEL [LABEL ...] [--control LABEL ...] [--pair A B ...] [--controls A B ...]
      [--subset FILE] [--runs-dir DIR]

Each LABEL is a served run of tools/kaggle_teacher.py, read from RUNS_DIR/LABEL/output/ARM/sessions.jsonl and
calls.jsonl; ARM is the run's one served arm (run_meta.json), or the only folder there with a sessions.jsonl, or
given as LABEL:ARM. One table, one row per label:

  tasks       sessions that ran (not skipped)
  resolved    sessions the hidden tests passed
  patch       sessions whose final patch is not empty
  submit      sessions that ended by submit_patch before any limit (kaggle_teacher.session_ending 'submitted')
  cap         sessions that ended at the time cap
  calls       model calls of the agent, all sessions
  edit_s      median seconds from the start of a session's first model call to the end of its first call that asks
              for edit_file or write_file, over the sessions that asked for one
  no_edit     sessions that never asked for edit_file or write_file
  2k_calls    agent calls with 2,000 or more output tokens

A second table, the counters of the bench rule (.docs/sdd/2026-11-17-bench/rule.md):

  long_s      seconds per session spent in agent calls with more than 1,000 output tokens
  empty       sessions whose final patch is empty
  2src        sessions whose final patch (results/s*/patches/TASK.patch) touches two or more source files: .py files
              outside tests/, testing/ and test_*.py or *_test.py
  cut         agent calls cut by the thinking budget: output tokens at least the budget minus 2, the budget read
              per call from its sent parameters (extra_body.thinking_token_budget); an upper bound, since a long
              answer after a short thought counts too
  cut_pct     cut as a share of the agent calls, in percent
  budget      the thinking budgets sent, '-' when none
  calls/s     agent calls per session

Then per pair of labels (each --pair, and every label against each --control, and the controls against each other)
the tasks resolved in one and not the other, with their ids, and the exact two-sided sign test p on those
discordant pairs. Only tasks that ran in both are paired; a session with a model error still counts as unresolved,
so the health line under the table says how many there were.

--controls A B (two or more draws of one config) reads every other label against each control, on the tasks that
ran in the label and in every control: b (resolved by the label only), c (by the control only) and the exact
two-sided sign test on b and c, per control; then the label's resolved count minus the mean of the controls' counts,
with each control-to-control difference beside it as the yardstick of the draw noise. No test is made against a
per-task mean of the controls: with two draws, "above the mean" and "below the mean" are not equally likely under
no difference (a task resolved with probability p lands above with p(1-p)(1+p) and below with p(1-p)(2-p)).
--subset FILE keeps only the task ids of FILE in every table and pairing.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

from kaggle_teacher import RUNS_DIR, check_label, read_rows, served_arm, session_ending, tool_names

EDIT_TOOLS = ('edit_file', 'write_file')
LONG_CALL = 2000
SLOW_CALL = 1000
TEST_PATH = re.compile(r'(^|/)(tests?|testing)/|(^|/)test_|_test\.py$')


def arm_dir(runs_dir: Path, spec: str) -> tuple[str, Path]:
    label, _, arm = spec.partition(':')
    check_label(label)
    out = runs_dir / label / 'output'
    if not arm:
        try:
            meta = json.loads((out / 'run_meta.json').read_text())
        except (OSError, ValueError):
            meta = {}
        served = (meta.get('run_cfg') or {}).get('served')
        if served:
            arm = served_arm(served['model'])['name']
        else:
            found = sorted(p.parent.name for p in out.glob('*/sessions.jsonl'))
            if len(found) != 1:
                raise SystemExit(f'{label}: {len(found)} arms with a sessions.jsonl under {out}; give LABEL:ARM')
            arm = found[0]
    check_label(arm)
    path = out / arm
    if not (path / 'sessions.jsonl').is_file():
        raise SystemExit(f'{label}: no {path / "sessions.jsonl"}; pull it first')
    return label, path


def source_files(patch_text: str) -> set[str]:
    files = set(re.findall(r'^diff --git a/(\S+) b/', patch_text, flags=re.M))
    return {f for f in files if f.endswith('.py') and not TEST_PATH.search(f)}


def patch_sources(path: Path, task: str) -> int:
    found = sorted(path.glob(f'results/s*/patches/{task}.patch'))
    if not found:
        return 0
    return len(source_files(found[0].read_text(errors='replace')))


def thinking_budget(call: dict) -> int | None:
    return (((call.get('sent_params') or {}).get('extra_body') or {}).get('thinking_token_budget')) or None


def out_tokens(call: dict) -> int:
    return (call.get('usage') or {}).get('completion_tokens') or 0


def session_rows(path: Path) -> list[dict]:
    calls = read_rows(path / 'calls.jsonl')
    by_session: dict[tuple, list[dict]] = {}
    for call in calls:
        by_session.setdefault((call.get('task'), call.get('sample', 0)), []).append(call)
    rows = []
    for session in read_rows(path / 'sessions.jsonl'):
        own = sorted(by_session.get((session['task'], session.get('sample', 0)), []), key=lambda c: c.get('call', 0))
        agent = [c for c in own if c.get('kind', 'agent') == 'agent']
        starts = [c['end_ts'] - c['latency_s'] for c in agent if c.get('end_ts') is not None
                  and c.get('latency_s') is not None]
        first_edit = next((c for c in agent if any(n in EDIT_TOOLS for n in tool_names(c))), None)
        edit_s = None
        if first_edit is not None and starts and first_edit.get('end_ts') is not None:
            edit_s = round(first_edit['end_ts'] - min(starts), 1)
        patch_chars = session.get('patch_chars')
        rows.append({
            'task': session['task'], 'sample': session.get('sample', 0), 'ran': not session.get('skipped'),
            'resolved': bool(session.get('resolved')), 'ending': session_ending(session, agent),
            'patch': bool(patch_chars), 'model_calls': len(agent), 'edit_asked': first_edit is not None,
            'edit_s': edit_s,
            'long_calls': sum(((c.get('usage') or {}).get('completion_tokens') or 0) >= LONG_CALL for c in agent),
            'length_calls': sum((c.get('response_record') or {}).get('finish_reason') == 'length' for c in agent),
            'model_error': bool(session.get('model_error')),
            'slow_s': sum(c.get('latency_s') or 0 for c in agent if out_tokens(c) > SLOW_CALL),
            'cut_calls': sum(1 for c in agent if thinking_budget(c) and out_tokens(c) >= thinking_budget(c) - 2),
            'budgets': sorted({b for b in map(thinking_budget, agent) if b}),
            'sources': patch_sources(path, session['task'])})
    return rows


def arm_totals(rows: list[dict]) -> dict:
    ran = [r for r in rows if r['ran']]
    edits = [r['edit_s'] for r in ran if r['edit_s'] is not None]
    return {'tasks': len(ran), 'resolved': sum(r['resolved'] for r in ran), 'patch': sum(r['patch'] for r in ran),
            'submit': sum(r['ending'] == 'submitted' for r in ran), 'cap': sum(r['ending'] == 'time cap' for r in ran),
            'calls': sum(r['model_calls'] for r in ran),
            'edit_s': round(statistics.median(edits), 1) if edits else None,
            'no_edit': sum(not r['edit_asked'] for r in ran), 'long_calls': sum(r['long_calls'] for r in ran),
            'not_run': len(rows) - len(ran), 'model_errors': sum(r['model_error'] for r in ran),
            'no_call': sum(r['model_calls'] == 0 for r in ran), 'length_calls': sum(r['length_calls'] for r in ran)}


def extra_totals(rows: list[dict]) -> dict:
    ran = [r for r in rows if r['ran']]
    n = len(ran)
    calls = sum(r['model_calls'] for r in ran)
    cut = sum(r['cut_calls'] for r in ran)
    return {'slow_s': round(sum(r['slow_s'] for r in ran) / n, 1) if n else None,
            'empty': sum(not r['patch'] for r in ran), 'multi_src': sum(r['sources'] >= 2 for r in ran),
            'cut': cut, 'cut_pct': round(100 * cut / calls, 1) if calls else None,
            'budgets': sorted({b for r in ran for b in r['budgets']}),
            'calls_per_session': round(calls / n, 1) if n else None}


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided sign test (McNemar exact) on the discordant pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def resolved_by_task(rows: list[dict], label: str) -> dict[str, bool]:
    out: dict[str, bool] = {}
    for r in rows:
        if r['ran']:
            if r['task'] in out:
                raise SystemExit(f'{label}: more than one session of {r["task"]}; pairing needs one per task')
            out[r['task']] = r['resolved']
    return out


def pair(a: dict[str, bool], b: dict[str, bool]) -> dict:
    shared = [t for t in a if t in b]
    only_a = sorted(t for t in shared if a[t] and not b[t])
    only_b = sorted(t for t in shared if b[t] and not a[t])
    return {'paired': len(shared), 'both': sum(a[t] and b[t] for t in shared), 'only_a': only_a, 'only_b': only_b,
            'p': sign_test(len(only_a), len(only_b)),
            'unpaired': sorted(set(a).symmetric_difference(b))}


def against_controls(x: dict[str, bool], controls: dict[str, dict[str, bool]]) -> dict:
    shared = [t for t in x if all(t in c for c in controls.values())]
    names = list(controls)
    counts = {n: sum(controls[n][t] for t in shared) for n in names}
    resolved = sum(x[t] for t in shared)
    mean = sum(counts.values()) / len(names)
    own = {t: x[t] for t in shared}
    return {'paired': len(shared), 'resolved': resolved, 'counts': counts, 'mean': mean,
            'difference': resolved - mean,
            'pairs': {n: pair(own, {t: controls[n][t] for t in shared}) for n in names},
            'noise': [(a, b, counts[a] - counts[b]) for i, a in enumerate(names) for b in names[i + 1:]]}


def read_subset(path: Path) -> set[str]:
    try:
        return {line.strip() for line in path.read_text().splitlines() if line.strip()}
    except OSError as exc:
        raise SystemExit(f'--subset {path}: {exc}')


def pairs_to_read(labels: list[str], controls: list[str], given: list[list[str]]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for a, b in [tuple(p) for p in given] + [(l, c) for c in controls for l in labels if l not in controls] + \
            [(controls[i], controls[j]) for i in range(len(controls)) for j in range(i + 1, len(controls))]:
        if (a, b) not in out:
            out.append((a, b))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('labels', nargs='+', help='served run labels, LABEL or LABEL:ARM')
    ap.add_argument('--control', action='append', default=[], help='a label to pair every other label against')
    ap.add_argument('--pair', nargs=2, action='append', default=[], metavar=('A', 'B'))
    ap.add_argument('--controls', nargs='+', default=[], metavar='LABEL',
                    help='two or more control draws; every other label is read against each and their mean')
    ap.add_argument('--subset', type=Path, help='a file of task ids; every table holds only those tasks')
    ap.add_argument('--runs-dir', type=Path, default=RUNS_DIR)
    args = ap.parse_args(argv)
    if len(args.controls) == 1:
        ap.error('--controls takes two or more labels; pair against one with --control')

    specs = list(dict.fromkeys(args.labels + args.control + [x for p in args.pair for x in p] + args.controls))
    subset = read_subset(args.subset) if args.subset else None
    if subset is not None:
        print(f'subset {args.subset}: {len(subset)} task ids; every table below holds only those tasks\n')
    rows = {}
    for spec in specs:
        label, path = arm_dir(args.runs_dir, spec)
        rows[spec] = [r for r in session_rows(path) if subset is None or r['task'] in subset]
    totals = {spec: arm_totals(r) for spec, r in rows.items()}

    width = max(len(s) for s in specs + ['arm'])
    print(f'{"arm":{width}s}  tasks  resolved  patch  submit  cap  calls  edit_s  no_edit  2k_calls')
    for spec, t in totals.items():
        edit = f'{t["edit_s"]:.1f}' if t['edit_s'] is not None else '-'
        print(f'{spec:{width}s}  {t["tasks"]:5d}  {t["resolved"]:8d}  {t["patch"]:5d}  {t["submit"]:6d}  '
              f'{t["cap"]:3d}  {t["calls"]:5d}  {edit:>6s}  {t["no_edit"]:7d}  {t["long_calls"]:8d}')
    for spec, t in totals.items():
        print(f'health {spec}: {t["not_run"]} not run, {t["model_errors"]} with a model error, {t["no_call"]} '
              f'without a model call, {t["length_calls"]} calls at the length limit')

    width = max(len(s) for s in specs + ['arm'])
    print(f'\n{"arm":{width}s}  long_s  empty  2src   cut  cut_pct  budget     calls/s')
    for spec, r in rows.items():
        e = extra_totals(r)
        slow = f'{e["slow_s"]:.1f}' if e['slow_s'] is not None else '-'
        pct = f'{e["cut_pct"]:.1f}' if e['cut_pct'] is not None else '-'
        budgets = ','.join(str(b) for b in e['budgets']) or '-'
        per = f'{e["calls_per_session"]:.1f}' if e['calls_per_session'] is not None else '-'
        print(f'{spec:{width}s}  {slow:>6s}  {e["empty"]:5d}  {e["multi_src"]:4d}  {e["cut"]:4d}  {pct:>7s}  '
              f'{budgets:9s}  {per:>7s}')

    by_task = {spec: resolved_by_task(r, spec) for spec, r in rows.items()}
    for a, b in pairs_to_read(args.labels, args.control, args.pair):
        r = pair(by_task[a], by_task[b])
        print(f'\n{a} against {b}: {r["paired"]} paired tasks, {r["both"]} resolved by both, '
              f'{len(r["only_a"])} only by {a}, {len(r["only_b"])} only by {b}, sign test p {r["p"]:.3f}')
        print(f'  only {a}: {", ".join(r["only_a"]) or "-"}')
        print(f'  only {b}: {", ".join(r["only_b"]) or "-"}')
        if r['unpaired']:
            print(f'  ran in one only, not paired: {", ".join(r["unpaired"])}')
    if args.controls:
        for spec in [s for s in specs if s not in args.controls]:
            r = against_controls(by_task[spec], {c: by_task[c] for c in args.controls})
            counts = ', '.join(f'{c} {n}' for c, n in r['counts'].items())
            noise = ', '.join(f'{a} minus {b} {d:+d}' for a, b, d in r['noise'])
            print(f'\n{spec} against the controls on {r["paired"]} tasks that ran in all: {spec} resolved '
                  f'{r["resolved"]}; {counts}; mean {r["mean"]:g}; difference {r["difference"]:+g}; '
                  f'control against control: {noise}')
            for c, q in r['pairs'].items():
                print(f'  against {c}: b {len(q["only_a"])}, c {len(q["only_b"])}, sign test p {q["p"]:.3f}; '
                      f'only {spec}: {", ".join(q["only_a"]) or "-"}; only {c}: {", ".join(q["only_b"]) or "-"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
