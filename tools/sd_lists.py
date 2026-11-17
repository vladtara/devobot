"""The collection list of the retrain on the base model's own sessions (.docs/sdd/2026-11-17-selfdistill/plan.md).

  sd_lists.py [--seed 20261118] [--cap 3] [--lanes 3] [--name sd-deps128] [--out results/bench]

The candidates are the deps-only tasks: the ids of data/train/sound_deps.txt that are not in sound_plain.txt, with
their repository from data/train/pool.jsonl, outside every project of results/bench/bench-val.txt (renamed projects
count as one, tools/bench_lists.py). The projects are shuffled with the seed and the tasks drawn in rounds, as
bench_lists.extend draws bench-big, at most --cap per project, so every head of the list is spread over as many
projects as it can be. NAME.txt is the list in drawn order. Lane k (1 to --lanes) takes every --lanes-th task from
position k, and its two halves, the first the larger, are NAME-lane<k>-a.txt and NAME-lane<k>-b.txt. The same seed
gives the same files. bench-val.txt is read, never written; a list file that exists with other content is refused.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import bench_lists as bl

ROOT = bl.ROOT
SOUND_DEPS = ROOT / 'data' / 'train' / 'sound_deps.txt'
BENCH_VAL = ROOT / 'results' / 'bench' / 'bench-val.txt'


def read_repos() -> dict[str, str]:
    return {row['instance_id']: row['repo'] for line in bl.POOL.read_text().splitlines() if line.strip()
            for row in [json.loads(line)]}


def deps_list(deps: list[str], plain: list[str], repo: dict[str, str], val: list[str], seed: int,
              cap: int) -> list[str]:
    """The deps-only tasks outside the projects of VAL, drawn in rounds over the seeded projects, at most CAP each."""
    missing = [i for i in [*deps, *val] if i not in repo]
    if missing:
        raise SystemExit(f'{len(missing)} ids are not in the pool: {missing[:3]}')
    banned = {bl.family(repo[i]) for i in val}
    plain_ids = set(plain)
    tasks: dict[str, list[str]] = {}
    for i in sorted(set(deps) - plain_ids):
        tasks.setdefault(bl.family(repo[i]), []).append(i)
    rng = random.Random(seed)
    order = sorted(tasks)
    rng.shuffle(order)
    size = sum(min(len(ids), cap) for f, ids in tasks.items() if f not in banned)
    out = bl.extend([], order, tasks, rng, size, cap, {}, banned)
    assert not {bl.family(repo[i]) for i in out} & banned and not set(out) & plain_ids
    return out


def lanes(tasks: list[str], count: int) -> list[tuple[list[str], list[str]]]:
    """Per lane its two halves: lane k takes every COUNT-th task from position k, so each lane has the spread of the
    whole list."""
    out = []
    for k in range(count):
        lane = tasks[k::count]
        half = (len(lane) + 1) // 2
        out.append((lane[:half], lane[half:]))
    return out


def write_list(path: Path, ids: list[str]) -> str:
    text = '\n'.join(ids) + '\n'
    if path.exists() and path.read_text() != text:
        raise SystemExit(f'{path} exists with other content; move it away or choose another --name')
    state = 'unchanged' if path.exists() else 'written'
    path.write_text(text)
    return state


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=20261118)
    ap.add_argument('--cap', type=int, default=3, help='tasks of one project at most')
    ap.add_argument('--lanes', type=int, default=3)
    ap.add_argument('--name', default='sd-deps128')
    ap.add_argument('--out', default=str(ROOT / 'results' / 'bench'))
    args = ap.parse_args(argv)
    if args.cap < 1 or args.lanes < 1:
        raise SystemExit('--cap and --lanes must be at least 1')
    repo = read_repos()
    tasks = deps_list(bl.read_lines(SOUND_DEPS), bl.read_lines(bl.SOUND), repo, bl.read_lines(BENCH_VAL), args.seed,
                      args.cap)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f'{args.name}.txt {write_list(out / f"{args.name}.txt", tasks)}: {len(tasks)} deps-only tasks of '
          f'{len({bl.family(repo[i]) for i in tasks})} projects, at most {args.cap} each, none in a project of '
          f'{BENCH_VAL.name}, seed {args.seed}')
    for k, halves in enumerate(lanes(tasks, args.lanes), start=1):
        for half, ids in zip('ab', halves):
            name = f'{args.name}-lane{k}-{half}.txt'
            print(f'{name} {write_list(out / name, ids)}: {len(ids)} tasks')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
