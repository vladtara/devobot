"""Draw the task lists of the test bench from the sound pool tasks.

  bench_lists.py [--seed 20261117] [--dev 24] [--val 24] [--big 100] [--cap 4] [--cap-for PROJECT=N ...]
                 [--out results/bench]

The candidates are the ids of data/train/sound_plain.txt, with their repository from data/train/pool.jsonl.
Repositories that are one project under two names count as one. The repositories are shuffled with the seed, and
each list takes one task per repository, drawn with the same generator: bench-val.txt first, skipping every
repository of a task that a served run has already shown (results/teacher/serve-*.tasks.txt), then bench-dev.txt
from the repositories left, where those repositories may appear. So the lists share no task and no repository, and
the same seed gives the same files. Task order in each file is the drawn order, which is the order a kernel runs.

bench-big.txt, for a ranking run, is bench-dev.txt in its order and then more tasks from the projects that are not
in bench-val.txt, drawn with the same generator after bench-dev in rounds: round k walks the shuffled projects and
takes one more task of each project that holds fewer than k tasks of the list and fewer than its cap (--cap, or
--cap-for for one project; amaranth-lang/amaranth 6 by default), until the list has --big tasks or no project can
give one. So every head of the list is spread over as many projects as the caps allow. bench-big-first48.txt and
bench-big-first72.txt are its heads.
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
# amaranth holds 24 of the sound tasks; at the common cap it would be under-used, above 6 it would dominate.
BIG_CAPS = {'amaranth-lang/amaranth': 6}
BIG_HEADS = (48, 72)


def family(repo: str) -> str:
    return SAME_PROJECT.get(repo.lower(), repo.lower())


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def draw(seed: int, dev_size: int, val_size: int) -> tuple[list[str], list[str], set[str]]:
    dev, val, shown, _ = draw_state(seed, dev_size, val_size)
    return dev, val, shown


def draw_state(seed: int, dev_size: int, val_size: int) -> tuple[list[str], list[str], set[str], dict]:
    """draw() plus what bench-big continues from: the generator after bench-dev, the shuffled projects and the
    tasks of each project."""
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
    return dev, val, shown, {'rng': rng, 'order': order, 'tasks': tasks, 'banned': used}


def extend(start: list[str], order: list[str], tasks: dict[str, list[str]], rng: random.Random, size: int,
           cap: int, caps: dict[str, int], banned: set[str]) -> list[str]:
    """start, then tasks drawn in rounds over the projects of order (see the module text); banned projects give none."""
    family_of = {i: f for f, ids in tasks.items() for i in ids}
    out = list(start)
    count: dict[str, int] = {}
    for i in out:
        count[family_of[i]] = count.get(family_of[i], 0) + 1
    limit = {f: caps.get(f, cap) for f in order}
    bad = [f for f, n in count.items() if f in banned or n > limit[f]]
    if bad:
        raise SystemExit(f'the start of the list is in a banned project or above a cap: {bad}')
    taken = set(out)
    left = {f: [i for i in tasks[f] if i not in taken] for f in order if f not in banned}
    level = 1
    while len(out) < size and level <= max(limit.values(), default=0):
        for f in order:
            if len(out) >= size:
                break
            if f in left and left[f] and count.get(f, 0) < min(level, limit[f]):
                pick = rng.choice(left[f])
                left[f].remove(pick)
                out.append(pick)
                count[f] = count.get(f, 0) + 1
        level += 1
    return out


def parse_caps(items: list[str]) -> dict[str, int]:
    caps = dict(BIG_CAPS)
    for item in items:
        project, sep, n = item.rpartition('=')
        if not sep or not n.isdigit():
            raise SystemExit(f'--cap-for takes PROJECT=N, got {item!r}')
        caps[family(project)] = int(n)
    return caps


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=20261117)
    ap.add_argument('--dev', type=int, default=24)
    ap.add_argument('--val', type=int, default=24)
    ap.add_argument('--big', type=int, default=100, help='size asked of bench-big.txt')
    ap.add_argument('--cap', type=int, default=4, help='tasks of one project in bench-big.txt at most')
    ap.add_argument('--cap-for', action='append', default=[], metavar='PROJECT=N')
    ap.add_argument('--out', default=str(ROOT / 'results' / 'bench'))
    args = ap.parse_args(argv)
    dev, val, shown, state = draw_state(args.seed, args.dev, args.val)
    big = extend(dev, state['order'], state['tasks'], state['rng'], args.big, args.cap, parse_caps(args.cap_for),
                 state['banned'])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'bench-dev.txt').write_text('\n'.join(dev) + '\n')
    (out / 'bench-val.txt').write_text('\n'.join(val) + '\n')
    (out / 'bench-big.txt').write_text('\n'.join(big) + '\n')
    for n in BIG_HEADS:
        (out / f'bench-big-first{n}.txt').write_text('\n'.join(big[:n]) + '\n')
    family_of = {i: f for f, ids in state['tasks'].items() for i in ids}
    print(f'seed {args.seed}: bench-dev {len(dev)} tasks, bench-val {len(val)} tasks, one per repository, '
          f'no repository in both; {len(set(dev) & shown)} dev tasks were run on 2026-11-17, none in val')
    print(f'bench-big {len(big)} tasks of {args.big} asked from {len({family_of[i] for i in big})} projects, '
          f'bench-dev first; heads of {", ".join(str(n) for n in BIG_HEADS)} written'
          + ('' if len(big) >= args.big else '; the caps allow no more'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
