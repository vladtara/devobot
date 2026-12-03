"""Blind review test: start patches taken from recorded sessions, and the reading of a review run on them.

  python tools/review_select.py select LABEL [LABEL ...] --out DIR [--key FILE] [--runs-dir DIR]
  python tools/review_select.py report --key FILE [--review LABEL ...] [--verify LABEL ...]
      [--start-dir DIR] [--runs-dir DIR]

select reads each LABEL as tools/bench_report.py does (RUNS_DIR/LABEL/output/ARM, LABEL or LABEL:ARM) and takes
every session that ran and whose graded patch (results/s<sample>/patches/<task>.patch) changes at least one
non-test Python source file (bench_report.source_files). DIR, which must be new or empty, is what
`tools/kaggle_teacher.py run --start-patches DIR` reads. It gets:

  <task_id>.s<N>.patch   the patch, byte for byte. N counts the task's patches from 0 in the order of the labels,
                         without gaps: a task with a patch in the first and the third label has .s0 and .s1.
  tasks.samples<M>.txt   the tasks with exactly M patches, one id per line.

A run with --samples M starts the samples 0 to M-1 of every task of its list and refuses a session without a file,
so each list is one run: `--tasks DIR/tasks.samples<M>.txt --samples M`. Together the lists give every patch
exactly one session; a list per sample index would start the lower indexes again. DIR holds nothing that names a
label or a verdict. The key (default DIR.key.NOT-UPLOADED.json, next to DIR and never inside it) maps task and N
to the label, the session's sample there, the original verdict, and the sha256 and size of the patch. A patch that
is not UTF-8 is left out, because the run tool refuses the folder for it. select prints the patches by original
verdict per sample index.

report pairs every session of the pulled runs with a key entry: by start_patch_sha256 when the session row holds
it and one entry of the task has that sha256, else by task and sample; it needs --review, --verify or both.
--verify takes verify-only runs of the same start patches and prints how many reproduce their original verdict,
and lists the others. --review takes the review runs. A key entry with sessions in more than one run of a kind is
warned about and read from the first run named. With --verify, the control rule applies: a start patch whose
verify-only verdict differs from its original verdict is listed and left out of every count of the review. The
counts, split by original verdict:

  skipped or model error   sessions the kernel skipped (the reason is listed) or that ended in a model error;
                           they are in no row below
  rescued                  failed originally, resolved now, and the final patch is not the start patch
  broken                   passed originally, unresolved now, and the final patch is not the start patch
  verdict changed with an unchanged patch
                           the verdict differs and the final patch is the start patch: the verification moved,
                           the review did nothing, so it is neither a rescue nor a break
  unchanged failing, unchanged passing
                           the verdict is the original one
  final equals start       sessions whose final patch (results/s<N>/patches/<task>.patch of the review run) is the
                           start patch, compared without the 'index' lines; --start-dir names the folder of start
                           patches when it is not where select wrote it
  seconds, model calls     medians per session; the seconds are the session row's, which hold the workspace
                           setup and the verification beside the agent
  by distinct start patch  two samples of a task can hold the same patch, so rescued and broken are also counted
                           over distinct task and sha256: a patch counts once, rescued or broken when any of its
                           sessions is

No message text and no patch text is printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

from bench_report import arm_dir, source_files
from kaggle_teacher import RUNS_DIR, read_rows

KEY_SUFFIX = '.key.NOT-UPLOADED.json'
VERDICTS = ('failed', 'passed')


def default_key(out: Path) -> Path:
    return out.parent / (out.name + KEY_SUFFIX)


def prepare_out(out: Path, key: Path) -> None:
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit(f'{out} exists and is not an empty folder; give a new folder')
    if out.resolve() in key.resolve().parents:
        raise SystemExit(f'the key {key} would lie inside {out}, the folder that is uploaded')
    out.mkdir(parents=True, exist_ok=True)


def sample_lists(counts: dict[str, int], max_lists: int | None = None) -> dict[int, list[str]]:
    """Tasks grouped into runs: {samples of the run: its tasks}, each task in one list. Without a limit a list
    holds the tasks with exactly that many patches. With max_lists, at most that many lists, chosen so that the
    fewest sessions repeat a patch: a task then runs the samples of its list, more than its own patches."""
    by_count: dict[int, list[str]] = {}
    for task, n in sorted(counts.items()):
        by_count.setdefault(n, []).append(task)
    levels = sorted(by_count)
    if max_lists is None or len(levels) <= max_lists:
        return {n: by_count[n] for n in levels}

    def repeats(i: int, j: int) -> int:
        return sum((levels[j - 1] - levels[m]) * len(by_count[levels[m]]) for m in range(i, j))

    # best[g][j]: the fewest repeated sessions for the first j levels in g lists, and where the last list starts.
    best = [[(float('inf'), 0)] * (len(levels) + 1) for _ in range(max_lists + 1)]
    best[0][0] = (0, 0)
    for g in range(1, max_lists + 1):
        for j in range(1, len(levels) + 1):
            best[g][j] = min(((best[g - 1][i][0] + repeats(i, j), i) for i in range(j)), key=lambda c: c[0])
    lists, j = {}, len(levels)
    for g in range(max_lists, 0, -1):
        i = best[g][j][1]
        lists[levels[j - 1]] = sorted(t for m in range(i, j) for t in by_count[levels[m]])
        j = i
    return dict(sorted(lists.items()))


def write_lists(out: Path, lists: dict[int, list[str]]) -> dict[str, int]:
    written = {}
    for samples, tasks in lists.items():
        name = f'tasks.samples{samples}.txt'
        (out / name).write_text(''.join(f'{t}\n' for t in tasks))
        written[name] = len(tasks)
    return written


def collect(runs_dir: Path, specs: list[str]) -> tuple[dict[str, list[dict]], dict]:
    """Per task its source patches in the order of the labels, and what was left out."""
    by_task: dict[str, list[dict]] = {}
    left = {'not_run': 0, 'no_patch_file': 0, 'no_source_file': 0, 'not_utf8': 0}
    for spec in specs:
        _, path = arm_dir(runs_dir, spec)
        for session in read_rows(path / 'sessions.jsonl'):
            if session.get('skipped'):
                left['not_run'] += 1
                continue
            sample = session.get('sample', 0)
            patch = path / 'results' / f's{sample}' / 'patches' / f'{session["task"]}.patch'
            if not patch.is_file():
                left['no_patch_file'] += 1
                continue
            data = patch.read_bytes()
            try:
                text = data.decode('utf-8')
            except UnicodeDecodeError:
                left['not_utf8'] += 1
                continue
            if not source_files(text):
                left['no_source_file'] += 1
                continue
            by_task.setdefault(session['task'], []).append({
                'run': spec, 'source_sample': sample, 'resolved': bool(session.get('resolved')), 'data': data})
    return by_task, left


def cmd_select(args: argparse.Namespace) -> int:
    out = args.out
    key_path = args.key or default_key(out)
    by_task, left = collect(args.runs_dir, args.labels)
    prepare_out(out, key_path)
    entries = []
    for task in sorted(by_task):
        for n, item in enumerate(by_task[task]):
            (out / f'{task}.s{n}.patch').write_bytes(item['data'])
            entries.append({'task': task, 'sample': n, 'run': item['run'], 'source_sample': item['source_sample'],
                            'resolved': item['resolved'], 'sha256': hashlib.sha256(item['data']).hexdigest(),
                            'bytes': len(item['data'])})
    lists = write_lists(out, sample_lists({task: len(items) for task, items in by_task.items()}))
    key_path.write_text(json.dumps({'kind': 'review-test', 'runs': args.labels, 'start_dir': str(out.resolve()),
                                    'lists': lists, 'entries': entries}, indent=1) + '\n')

    print(f'{len(entries)} start patches of {len(by_task)} tasks from {len(args.labels)} runs; left out: '
          f'{left["not_run"]} sessions not run, {left["no_patch_file"]} without a patch file, '
          f'{left["no_source_file"]} without a non-test Python source file, {left["not_utf8"]} not UTF-8')
    print('sample  failed  passed  total')
    for n in sorted({e['sample'] for e in entries}):
        own = [e for e in entries if e['sample'] == n]
        passed = sum(e['resolved'] for e in own)
        print(f'{n:6d}  {len(own) - passed:6d}  {passed:6d}  {len(own):5d}')
    passed = sum(e['resolved'] for e in entries)
    print(f'{"all":>6s}  {len(entries) - passed:6d}  {passed:6d}  {len(entries):5d}')
    shas: dict[tuple, int] = {}
    for e in entries:
        shas[(e['task'], e['sha256'])] = shas.get((e['task'], e['sha256']), 0) + 1
    print(f'{sum(n - 1 for n in shas.values())} patches repeat another patch of their task byte for byte')
    for name, n in lists.items():
        samples = name[len('tasks.samples'):-len('.txt')]
        print(f'{out / name}: {n} tasks, run with --samples {samples} ({n * int(samples)} sessions)')
    print(f'start patches in {out}; key, not for upload: {key_path}')
    return 0


def read_key(path: Path, kind: str) -> dict:
    try:
        key = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise SystemExit(f'--key {path}: {exc}')
    if not isinstance(key, dict) or key.get('kind') != kind:
        raise SystemExit(f'--key {path}: not a key of kind {kind}')
    return key


def pair_sessions(entries: list[dict], runs_dir: Path, specs: list[str]) -> tuple[list[tuple], list[str]]:
    """(entry, session row, arm folder) for every session of the runs that has a key entry, and the others."""
    by_place = {(e['task'], e['sample']): e for e in entries}
    by_sha: dict[tuple, list[dict]] = {}
    for e in entries:
        by_sha.setdefault((e['task'], e['sha256']), []).append(e)
    paired, unknown = [], []
    for spec in specs:
        _, path = arm_dir(runs_dir, spec)
        for session in read_rows(path / 'sessions.jsonl'):
            task, sample = session['task'], session.get('sample', 0)
            sha = session.get('start_patch_sha256')
            same = by_sha.get((task, sha), []) if sha else []
            # Two samples of a task can hold the same patch; the sample then says which entry the session is.
            entry = same[0] if len(same) == 1 else by_place.get((task, sample))
            if entry is None or (sha and entry['sha256'] != sha):
                unknown.append(f'{spec} {task} s{sample}')
            else:
                paired.append((entry, session, path))
    return paired, unknown


def verdict(resolved: bool) -> str:
    return VERDICTS[bool(resolved)]


def without_index(text: str) -> str:
    # The blob ids of an 'index' line differ when another git writes the same change.
    return '\n'.join(line for line in text.splitlines() if not line.startswith('index ')).strip()


def final_equals_start(entry: dict, session: dict, path: Path, start_dir: Path) -> bool | None:
    start = start_dir / f'{entry["task"]}.s{entry["sample"]}.patch'
    final = path / 'results' / f's{session.get("sample", 0)}' / 'patches' / f'{session["task"]}.patch'
    if start.is_file() and not final.is_file() and session.get('patch_chars') == 0:
        # A session that ended with an empty patch has no patch file.
        return False
    if not start.is_file() or not final.is_file():
        return None
    return without_index(start.read_text(errors='replace')) == without_index(final.read_text(errors='replace'))


def median(values: list) -> str:
    values = [v for v in values if v is not None]
    return f'{statistics.median(values):g}' if values else '-'


def first_sessions(paired: list[tuple]) -> tuple[dict[tuple, tuple], list[str]]:
    """The first session of each key entry, in the order the runs were named, and the entries with more."""
    first, more = {}, {}
    for entry, session, path in paired:
        place = (entry['task'], entry['sample'])
        if place in first:
            more[place] = more.get(place, 1) + 1
        else:
            first[place] = (entry, session, path)
    return first, [f'{task} s{sample}: {n} sessions, the first is used' for (task, sample), n in more.items()]


def verify_reading(entries: list[dict], runs_dir: Path, specs: list[str]) -> dict:
    paired, unknown = pair_sessions(entries, runs_dir, specs)
    first, doubles = first_sessions(paired)
    same, differs, skipped, places = 0, [], [], set()
    for place, (entry, session, _) in first.items():
        if session.get('skipped'):
            skipped.append(f'{entry["task"]} s{entry["sample"]}: {session["skipped"]}')
        elif bool(session.get('resolved')) == entry['resolved']:
            same += 1
        else:
            places.add(place)
            differs.append(f'{entry["task"]} s{entry["sample"]}: {verdict(entry["resolved"])} in {entry["run"]}, '
                           f'{verdict(session.get("resolved"))} now')
    return {'same': same, 'differs': differs, 'differ_places': places, 'skipped': skipped, 'unknown': unknown,
            'doubles': doubles, 'not_verified': len(entries) - len(first)}


def review_reading(entries: list[dict], runs_dir: Path, specs: list[str], start_dir: Path,
                   left_out: frozenset = frozenset()) -> dict:
    """The review sessions by original verdict. LEFT_OUT are the (task, sample) of start patches whose verify-only
    verdict differs from the original one: no count holds them."""
    paired, unknown = pair_sessions(entries, runs_dir, specs)
    first, doubles = first_sessions(paired)
    rows = {v: {'sessions': 0, 'out': 0, 'flipped_changed': 0, 'flipped_same': 0, 'flipped_unknown': 0,
                'unchanged': 0, 'equal': 0, 'equal_unknown': 0, 'seconds': [], 'calls': [], 'patches': set(),
                'flipped_patches': set()} for v in VERDICTS}
    out_lines, left_lines = [], []
    for place, (entry, session, path) in first.items():
        if place in left_out:
            left_lines.append(f'{entry["task"]} s{entry["sample"]}')
            continue
        row = rows[verdict(entry['resolved'])]
        row['sessions'] += 1
        if session.get('skipped') or session.get('model_error'):
            row['out'] += 1
            out_lines.append(f'{entry["task"]} s{entry["sample"]}: '
                             f'{"skipped " + str(session["skipped"]) if session.get("skipped") else "model error"}')
            continue
        patch = (entry['task'], entry['sha256'])
        row['patches'].add(patch)
        equal = final_equals_start(entry, session, path, start_dir)
        if equal is None:
            row['equal_unknown'] += 1
        else:
            row['equal'] += equal
        if bool(session.get('resolved')) == entry['resolved']:
            row['unchanged'] += 1
        elif equal:
            # The same patch with another verdict is the verification, not the review.
            row['flipped_same'] += 1
        elif equal is None:
            row['flipped_unknown'] += 1
        else:
            row['flipped_changed'] += 1
            row['flipped_patches'].add(patch)
        row['seconds'].append(session.get('seconds'))
        row['calls'].append(session.get('llm_calls') if session.get('llm_calls') is not None
                            else session.get('calls'))
    return {'rows': rows, 'out_lines': out_lines, 'left_lines': left_lines, 'unknown': unknown, 'doubles': doubles,
            'no_session': len(entries) - len(first)}


def cmd_report(args: argparse.Namespace) -> int:
    key = read_key(args.key, 'review-test')
    entries = key['entries']
    passed = sum(e['resolved'] for e in entries)
    print(f'key {args.key}: {len(entries)} start patches, {len(entries) - passed} failed and {passed} passed '
          f'originally')
    left_out = frozenset()
    if args.verify:
        v = verify_reading(entries, args.runs_dir, args.verify)
        left_out = frozenset(v['differ_places'])
        checked = v['same'] + len(v['differs'])
        print(f'\nverify-only: {v["same"]} of {checked} start patches reproduce their original verdict; '
              f'{len(v["skipped"])} skipped, {v["not_verified"]} without a session')
        for name in ('differs', 'skipped'):
            for line in v[name]:
                print(f'  {name}: {line}')
        for line in v['doubles']:
            print(f'  WARNING, more than one verify-only session: {line}')
        for line in v['unknown']:
            print(f'  no key entry: {line}')
    if not args.review:
        return 0
    r = review_reading(entries, args.runs_dir, args.review, Path(args.start_dir or key['start_dir']), left_out)
    f, p = r['rows']['failed'], r['rows']['passed']
    if args.verify:
        print(f'\n{len(r["left_lines"])} review sessions left out of every count below, the verify-only verdict of '
              f'their start patch differs from the original: {", ".join(r["left_lines"]) or "-"}')
    else:
        print('\nno verify-only run given: no start patch is left out for a verdict that does not reproduce')
    print('\nreview run, by original verdict                 failed  passed')
    print(f'sessions                                        {f["sessions"]:6d}  {p["sessions"]:6d}')
    print(f'skipped or model error                          {f["out"]:6d}  {p["out"]:6d}')
    print(f'rescued (failed, now resolved, patch changed)   {f["flipped_changed"]:6d}  {"-":>6s}')
    print(f'broken (passed, now unresolved, patch changed)  {"-":>6s}  {p["flipped_changed"]:6d}')
    print(f'verdict changed with an unchanged patch         {f["flipped_same"]:6d}  {p["flipped_same"]:6d}')
    if f['flipped_unknown'] or p['flipped_unknown']:
        print(f'verdict changed, patches not compared           {f["flipped_unknown"]:6d}  '
              f'{p["flipped_unknown"]:6d}')
    print(f'unchanged failing                               {f["unchanged"]:6d}  {"-":>6s}')
    print(f'unchanged passing                               {"-":>6s}  {p["unchanged"]:6d}')
    print(f'final equals start                              {f["equal"]:6d}  {p["equal"]:6d}')
    print(f'median seconds                                  {median(f["seconds"]):>6s}  {median(p["seconds"]):>6s}')
    print(f'median model calls                              {median(f["calls"]):>6s}  {median(p["calls"]):>6s}')
    print(f'by distinct start patch (task and sha256): rescued {len(f["flipped_patches"])} of '
          f'{len(f["patches"])} failed, broken {len(p["flipped_patches"])} of {len(p["patches"])} passed')
    if f['equal_unknown'] or p['equal_unknown']:
        print(f'final patch or start patch not found, not compared: {f["equal_unknown"]} failed, '
              f'{p["equal_unknown"]} passed')
    print(f'{r["no_session"]} start patches without a session in the review runs')
    for line in r['doubles']:
        print(f'  WARNING, more than one review session: {line}')
    for line in r['out_lines']:
        print(f'  not counted: {line}')
    for line in r['unknown']:
        print(f'  no key entry: {line}')
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('select', help='write the start patches, the task lists and the key')
    s.add_argument('labels', nargs='+', help='recorded runs, LABEL or LABEL:ARM, in the order of the sample indexes')
    s.add_argument('--out', type=Path, required=True, help='new folder for --start-patches')
    s.add_argument('--key', type=Path, help=f'key file outside --out (default OUT{KEY_SUFFIX})')
    s.add_argument('--runs-dir', type=Path, default=RUNS_DIR)
    s.set_defaults(fn=cmd_select)
    r = sub.add_parser('report', help='read a review run, and a verify-only run, against the key')
    r.add_argument('--key', type=Path, required=True)
    r.add_argument('--review', nargs='+', default=[], metavar='LABEL', help='pulled review runs')
    r.add_argument('--verify', nargs='+', default=[], metavar='LABEL', help='pulled verify-only runs')
    r.add_argument('--start-dir', help='folder of the start patches (default: where select wrote them)')
    r.add_argument('--runs-dir', type=Path, default=RUNS_DIR)
    r.set_defaults(fn=cmd_report)
    args = ap.parse_args(argv)
    if args.cmd == 'report' and not args.review and not args.verify:
        ap.error('report needs --review, --verify or both')
    return args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
