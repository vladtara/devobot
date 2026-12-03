"""Offline check of the locate skill script against the pre-fix snapshots of a task list.

  python -I tools/locate_check.py --work DIR [--tasks results/bench/bench-big-first72.txt]
                                  [--script candidates/bench-loc5/skills/locate/scripts/locate.py]
                                  [--audit .docs/research/2026-11-18-win/file-rank-audit.tsv] [--out FILE.tsv]

For each task it unpacks the snapshot into its own new directory under --work (a directory that is already there
is used as it stands), then runs the script there four times as a separate isolated interpreter: the full ranking
for the title alone, the full ranking for the whole statement, the default output and the evidence output for the
title alone. A task is a hit when a Python file of the reference patch that exists in the snapshot is among the
first five paths. Both outputs must show exactly the first five paths of the title ranking, so the two modes have
one hit count. The reference patch is read for scoring only and never reaches the script.

The snapshots are other people's code: nothing in them is run, and this tool and the script only read them. Run it
with -I so that no path of the snapshot or of the environment can add a module.

With --audit it also compares the first reference rank of each task with the proposal's own measurement.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / 'results' / 'bench' / 'bench-big-first72.txt'
SCRIPT = ROOT / 'candidates' / 'bench-loc5' / 'skills' / 'locate' / 'scripts' / 'locate.py'
DATA = Path('/home/kreng/data/train')
TOP = 5
# One argument of a command line holds at most 128 KiB on Linux.
MAX_TEXT_BYTES = 100_000
HEADER = re.compile(r'^locate: \d+ of (\d+) source files')
SHOWN = re.compile(r'^\d+\. (\S+?\.py)(?::| |$)')
COLUMNS = ['task', 'source_files', 'reference_files', 'rank_title', 'rank_statement', 'seconds_default',
           'seconds_evidence', 'chars_default', 'chars_evidence', 'callers', 'tests']


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def read_rows(path: Path, ids: list[str], field: str) -> dict[str, str]:
    wanted = set(ids)
    out = {}
    with path.open() as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row['instance_id'] in wanted:
                    out[row['instance_id']] = row[field]
    missing = [i for i in ids if i not in out]
    if missing:
        raise SystemExit(f'{len(missing)} tasks are not in {path}: {missing[:3]}')
    return out


def split_statement(statement: str) -> tuple[str, str]:
    title, _, body = statement.strip().partition('\n')
    return title.strip(), body.encode()[:MAX_TEXT_BYTES].decode('utf-8', 'ignore')


def patch_files(patch: str) -> list[str]:
    """Python files a patch touches, by the pre-fix name."""
    return sorted({m.group(1) for m in re.finditer(r'^diff --git a/(\S+) b/\S+$', patch, re.M)
                   if m.group(1).endswith('.py')})


def unpack(archive: Path, dest: Path) -> Path:
    """Unpack into a directory that did not exist; a finished one is reused. The data filter refuses links and
    names that would leave the directory."""
    if dest.exists():
        return dest
    part = dest.with_name(dest.name + '.part')
    if part.exists():
        raise SystemExit(f'{part} is left over from an interrupted run: remove it and run again')
    part.mkdir(parents=True)
    with tarfile.open(archive) as tar:
        tar.extractall(part, filter='data')
    part.rename(dest)
    return dest


def run_script(script: Path, repo: Path, args: list[str]) -> tuple[str, float]:
    started = time.perf_counter()
    done = subprocess.run([sys.executable, '-I', str(script), *args], cwd=repo, capture_output=True, text=True,
                          timeout=300)
    seconds = time.perf_counter() - started
    if done.returncode != 0 or done.stderr.strip():
        raise SystemExit(f'the script must exit 0 with an empty stderr; in {repo.name} it gave '
                         f'{done.returncode}: {done.stderr.strip()[:300]}')
    return done.stdout.rstrip('\n'), seconds


def first_rank(ranked: list[str], references: list[str]) -> int:
    """1-based place of the first reference file in the ranking, 0 when none is ranked."""
    wanted = set(references)
    return next((n for n, path in enumerate(ranked, 1) if path in wanted), 0)


def paths_of(output: str) -> list[str]:
    return [] if output.startswith('locate: no result') else output.splitlines()


def check_task(task: str, statement: str, gold: str, script: Path, snapshots: Path, work: Path) -> dict:
    repo = unpack(snapshots / f'{task}.tgz', work / task)
    title, body = split_statement(statement)
    references = [p for p in patch_files(gold) if (repo / p).is_file()]
    by_title = paths_of(run_script(script, repo, ['--title', title, '--paths', '0'])[0])
    by_statement = paths_of(run_script(script, repo, ['--title', title, '--text', body, '--paths', '0'])[0])
    default, seconds_default = run_script(script, repo, ['--title', title])
    evidence, seconds_evidence = run_script(script, repo, ['--title', title, '--mode', 'evidence'])
    for mode, output in (('default', default), ('evidence', evidence)):
        shown = [m.group(1) for m in map(SHOWN.match, output.splitlines()) if m]
        if shown != by_title[:TOP]:
            raise SystemExit(f'{task}: the {mode} output shows {shown}, the ranking starts {by_title[:TOP]}')
    header = HEADER.match(default)
    return {'task': task, 'source_files': int(header.group(1)) if header else 0,
            'reference_files': len(references), 'rank_title': first_rank(by_title, references),
            'rank_statement': first_rank(by_statement, references),
            'seconds_default': round(seconds_default, 3), 'seconds_evidence': round(seconds_evidence, 3),
            'chars_default': len(default), 'chars_evidence': len(evidence),
            'callers': len(re.findall(r'^  caller of ', evidence, re.M)),
            'tests': len(re.findall(r'^  test of ', evidence, re.M))}


def hits(rows: list[dict], field: str, within: int) -> int:
    return sum(1 for row in rows if 0 < row[field] <= within)


def read_audit(path: Path, dataset: str = 'pool72') -> dict[str, dict]:
    with path.open(newline='') as handle:
        return {row['task']: row for row in csv.DictReader(handle, delimiter='\t') if row['dataset'] == dataset}


def audit_lines(rows: list[dict], audit: dict[str, dict]) -> list[str]:
    """How the first reference rank of each task compares with the audit file, for both queries."""
    out = []
    pairs = (('statement', 'rank_statement', 'first_reference_rank'),
             ('title', 'rank_title', 'title_only_first_reference_rank'))
    shared = [row for row in rows if row['task'] in audit]
    for label, mine, theirs in pairs:
        def place(row: dict) -> int:
            value = audit[row['task']][theirs]
            return int(value) if value.isdigit() else 0
        same_rank = sum(1 for row in shared if row[mine] == place(row))
        same_hit = sum(1 for row in shared if (0 < row[mine] <= TOP) == (0 < place(row) <= TOP))
        gained = [row['task'] for row in shared if 0 < row[mine] <= TOP and not 0 < place(row) <= TOP]
        lost = [row['task'] for row in shared if not 0 < row[mine] <= TOP and 0 < place(row) <= TOP]
        out.append(f'audit, {label} query, {len(shared)} shared tasks: audit first place '
                   f'{sum(1 for row in shared if place(row) == 1)}, audit first five '
                   f'{sum(1 for row in shared if 0 < place(row) <= TOP)}; same rank {same_rank}, same first-five '
                   f'outcome {same_hit}')
        out.append(f'  in the first five here and not in the audit: {", ".join(gained) or "none"}')
        out.append(f'  in the first five in the audit and not here: {", ".join(lost) or "none"}')
    files = sum(1 for row in shared if str(row['source_files']) == audit[row['task']]['source_files_searched'])
    out.append(f'audit, source files searched: same count on {files} of {len(shared)} tasks')
    return out


def summary_lines(rows: list[dict]) -> list[str]:
    total = len(rows)
    out = [f'tasks: {total}; with a reference Python file in the snapshot: '
           f'{sum(1 for row in rows if row["reference_files"])}']
    for label, field in (('title alone', 'rank_title'), ('whole statement', 'rank_statement')):
        out.append(f'{label}: first place {hits(rows, field, 1)} of {total}, first five {hits(rows, field, TOP)} '
                   f'of {total}')
    for label, field in (('default', 'seconds_default'), ('evidence', 'seconds_evidence')):
        slow = sorted(rows, key=lambda row: -row[field])[:3]
        out.append(f'seconds, {label} mode: median {statistics.median(row[field] for row in rows):.2f}; slowest '
                   + ', '.join(f'{row["task"]} {row[field]:.2f}' for row in slow))
    for label, field in (('default', 'chars_default'), ('evidence', 'chars_evidence')):
        out.append(f'characters, {label} mode: median {statistics.median(row[field] for row in rows):.0f}, '
                   f'maximum {max(row[field] for row in rows)}')
    out.append(f'evidence mode: {sum(1 for row in rows if row["callers"])} tasks with a caller shown, '
               f'{sum(1 for row in rows if row["tests"])} with a test shown')
    return out


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--work', type=Path, required=True, help='directory for the unpacked snapshots')
    parser.add_argument('--tasks', type=Path, default=TASKS)
    parser.add_argument('--script', type=Path, default=SCRIPT)
    parser.add_argument('--snapshots', type=Path, default=DATA / 'snapshots')
    parser.add_argument('--rows', type=Path, default=DATA / 'tasks_pr.jsonl')
    parser.add_argument('--gold', type=Path, default=DATA / 'gold.jsonl')
    parser.add_argument('--audit', type=Path)
    parser.add_argument('--out', type=Path, help='per-task table, tab separated')
    args = parser.parse_args(argv)
    ids = read_ids(args.tasks)
    statements = read_rows(args.rows, ids, 'problem_statement')
    gold = read_rows(args.gold, ids, 'patch')
    script = args.script.resolve()
    rows = [check_task(task, statements[task], gold[task], script, args.snapshots, args.work) for task in ids]
    if args.out:
        write_rows(args.out, rows)
    lines = summary_lines(rows)
    if args.audit:
        lines += audit_lines(rows, read_audit(args.audit))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
