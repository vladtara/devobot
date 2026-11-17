"""Paired reading of several served runs on one task list (the test bench of 2026-11-17).

  python tools/bench_report.py LABEL [LABEL ...] [--control LABEL ...] [--pair A B ...] [--runs-dir DIR]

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

Then per pair of labels (each --pair, and every label against each --control, and the controls against each other)
the tasks resolved in one and not the other, with their ids, and the exact two-sided sign test p on those
discordant pairs. Only tasks that ran in both are paired; a session with a model error still counts as unresolved,
so the health line under the table says how many there were.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from kaggle_teacher import RUNS_DIR, check_label, read_rows, served_arm, session_ending, tool_names

EDIT_TOOLS = ('edit_file', 'write_file')
LONG_CALL = 2000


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
            'model_error': bool(session.get('model_error'))})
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
    ap.add_argument('--runs-dir', type=Path, default=RUNS_DIR)
    args = ap.parse_args(argv)

    specs = list(dict.fromkeys(args.labels + args.control + [x for p in args.pair for x in p]))
    rows = {}
    for spec in specs:
        label, path = arm_dir(args.runs_dir, spec)
        rows[spec] = session_rows(path)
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

    by_task = {spec: resolved_by_task(r, spec) for spec, r in rows.items()}
    for a, b in pairs_to_read(args.labels, args.control, args.pair):
        r = pair(by_task[a], by_task[b])
        print(f'\n{a} against {b}: {r["paired"]} paired tasks, {r["both"]} resolved by both, '
              f'{len(r["only_a"])} only by {a}, {len(r["only_b"])} only by {b}, sign test p {r["p"]:.3f}')
        print(f'  only {a}: {", ".join(r["only_a"]) or "-"}')
        print(f'  only {b}: {", ".join(r["only_b"]) or "-"}')
        if r['unpaired']:
            print(f'  ran in one only, not paired: {", ".join(r["unpaired"])}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
