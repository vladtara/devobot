"""List the sound pool tasks that no bench or served run has used, spread over their projects.

  bench_fresh.py [--seed 20261119] [--out results/bench/bench-fresh.txt]

A task is used when it stands in any task list of results/bench (every *.txt except the output file and the
lists cut from it, whose names begin with its name) or in a
served run's list (results/teacher/serve-*.tasks.txt). The tasks left are ordered in rounds: the projects are
shuffled with the seed, and round k takes the k-th remaining task of each project in that order, so every head of
the file covers as many projects as it can. Most of these projects have other tasks in earlier lists; the file is
fresh by task, not by project.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from bench_lists import POOL, ROOT, SHOWN, SOUND, family, read_lines

BENCH = ROOT / 'results' / 'bench'


def used_tasks(bench_dir: Path, shown_dir: Path, out: Path) -> set[str]:
    used: set[str] = set()
    # Lists cut from the output (bench-fresh-cap4.txt) would otherwise make a second run drop their tasks.
    for path in sorted(bench_dir.glob('*.txt')):
        if path.resolve() != out.resolve() and not path.name.startswith(out.stem):
            used |= set(read_lines(path))
    for path in sorted(shown_dir.glob('serve-*.tasks.txt')):
        used |= set(read_lines(path))
    return used


def fresh(sound: list[str], repo: dict[str, str], used: set[str], seed: int) -> list[str]:
    tasks: dict[str, list[str]] = {}
    for task in sound:
        if task not in used:
            tasks.setdefault(family(repo[task]), []).append(task)
    rng = random.Random(seed)
    order = sorted(tasks)
    rng.shuffle(order)
    for project in order:
        rng.shuffle(tasks[project])
    out = []
    depth = max((len(v) for v in tasks.values()), default=0)
    for k in range(depth):
        out += [tasks[p][k] for p in order if len(tasks[p]) > k]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--seed', type=int, default=20261119)
    ap.add_argument('--out', type=Path, default=BENCH / 'bench-fresh.txt')
    args = ap.parse_args(argv)
    repo = {}
    for line in POOL.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            repo[row['instance_id']] = row['repo']
    used = used_tasks(BENCH, SHOWN, args.out)
    ids = fresh(read_lines(SOUND), repo, used, args.seed)
    args.out.write_text(''.join(f'{t}\n' for t in ids))
    projects = {family(repo[t]) for t in ids}
    print(f'{args.out}: {len(ids)} tasks of {len(projects)} projects; {len(used)} task ids in earlier lists')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
