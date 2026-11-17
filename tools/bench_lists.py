"""Draw the two task lists of the test bench from the sound pool tasks.

  bench_lists.py [--seed 20261117] [--dev 24] [--val 24] [--out results/bench]

The candidates are the ids of data/train/sound_plain.txt, with their repository from data/train/pool.jsonl.
Repositories that are one project under two names count as one. The repositories are shuffled with the seed, and
each list takes one task per repository, drawn with the same generator: bench-val.txt first, skipping every
repository of a task that a served run has already shown (results/teacher/serve-*.tasks.txt), then bench-dev.txt
from the repositories left, where those repositories may appear. So the lists share no task and no repository, and
the same seed gives the same files. Task order in each file is the drawn order, which is the order a kernel runs.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOUND = ROOT / 'data' / 'train' / 'sound_plain.txt'
POOL = ROOT / 'data' / 'train' / 'pool.jsonl'
SHOWN = ROOT / 'results' / 'teacher'
# Renamed projects: the old and the new name hold the same code.
SAME_PROJECT = {'jmcgeheeiv/pyfakefs': 'pytest-dev/pyfakefs',
                'kubernetes-incubator/client-python': 'kubernetes-client/python'}


def family(repo: str) -> str:
    return SAME_PROJECT.get(repo.lower(), repo.lower())


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def draw(seed: int, dev_size: int, val_size: int) -> tuple[list[str], list[str], set[str]]:
    repo = {}
    for line in POOL.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            repo[row['instance_id']] = row['repo']
    sound = read_lines(SOUND)
    missing = [i for i in sound if i not in repo]
    if missing:
        raise SystemExit(f'{len(missing)} sound ids are not in {POOL}: {missing[:3]}')
    shown = {i for path in sorted(SHOWN.glob('serve-*.tasks.txt')) for i in read_lines(path)}
    shown_families = {family(repo[i]) for i in shown if i in repo}
    tasks: dict[str, list[str]] = {}
    for i in sorted(sound):
        tasks.setdefault(family(repo[i]), []).append(i)
    rng = random.Random(seed)
    order = sorted(tasks)
    rng.shuffle(order)
    val = [rng.choice(tasks[f]) for f in order if f not in shown_families][:val_size]
    used = {family(repo[i]) for i in val}
    dev = [rng.choice(tasks[f]) for f in order if f not in used][:dev_size]
    if len(val) < val_size or len(dev) < dev_size:
        raise SystemExit(f'too few repositories: val {len(val)} of {val_size}, dev {len(dev)} of {dev_size}')
    assert not set(val) & shown and not used & {family(repo[i]) for i in dev}
    return dev, val, shown


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=20261117)
    ap.add_argument('--dev', type=int, default=24)
    ap.add_argument('--val', type=int, default=24)
    ap.add_argument('--out', default=str(ROOT / 'results' / 'bench'))
    args = ap.parse_args()
    dev, val, shown = draw(args.seed, args.dev, args.val)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'bench-dev.txt').write_text('\n'.join(dev) + '\n')
    (out / 'bench-val.txt').write_text('\n'.join(val) + '\n')
    print(f'seed {args.seed}: bench-dev {len(dev)} tasks, bench-val {len(val)} tasks, one per repository, '
          f'no repository in both; {len(set(dev) & shown)} dev tasks were run on 2026-11-17, none in val')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
