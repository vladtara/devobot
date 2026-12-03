"""Order the sound fresh tasks and cut the task list of a GPU run.

Reads the sound list of one arm (data/fresh/sound_<arm>.txt), the sweep rows (soundness.jsonl) and the
manifest, and writes under <data>/lists/ the whole seeded sequence (<arm>_order.txt) and its first --size
lines (<arm><size>.txt), each with a JSON of the same name. The order is round robin over repositories,
each repository and each task placed by sha256 of the seed and its name, at most --cap tasks per
repository. A task qualifies when its slowest gold verification is within the limit, its gold patch touches
no async def and its pull request text has at least 40 characters. No rule looks at an agent's outcome.

Without --max-gold-seconds and --cap a fixed ladder runs: gold limit 30 s with cap 6, then 60 s with cap 6,
then 60 s with cap 8; the first step that fills --size lines is taken, else the one with the most lines.

  python tools/fresh_select.py --arm plain
  python tools/fresh_select.py --arm paths

--no-baseline leaves out the third-party prior, for a set such as data/train that has none.

The sweep rows must carry two labels (two sweeps), unless --allow-one-label is given, and every row behind a
gold time must be sound and collected. Once both arms are built from the same rows, bundle, seed and size, the
command prints the arm of the first run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / 'data' / 'fresh'
BASELINE = Path.home() / 'data' / 'gemma4-public' / 'datasets' / 'gluzdov-soundness' / 'validation_baseline_outcomes.csv'
SEED = '20261114'
SIZE = 40
MIN_PR_CHARS = 40
LADDER = ((30.0, 6), (60.0, 6), (60.0, 8))
DEFAULT_GOLD_SECONDS, DEFAULT_CAP = LADDER[0]
# (arm, least lines) in the order the first run tries them; both need this many repositories.
FIRST_RUN = (('plain', 40), ('paths', 30))
FIRST_RUN_REPOS = 8
BUILD_KEYS = ('soundness_sha256', 'bundle_sha256', 'seed', 'size')
# The 'validation' cohort holds the two runs over the 165 fresh tasks; the 'fresh' cohort is another task set.
BASELINE_COHORT = 'validation'
TIME_COLUMN = 'agent_seconds'
AGENT_LIMIT = 240.0
PRIOR_NOTE = ('Two third-party runs of the public Budget-Fit config with issue statements, an 8-minute cap and '
              'full pinned environments: a prior for reading the first GPU run, not our measurements.')


def key(seed: str, name: str) -> str:
    return hashlib.sha256(f'{seed}:{name}'.encode()).hexdigest()


def eligible(sound_ids: list[str], gold_seconds: dict[str, float], manifest: dict,
             max_gold_seconds: float = 30.0, min_pr_chars: int = MIN_PR_CHARS) -> list[str]:
    tasks = manifest['tasks']
    return [i for i in sound_ids if gold_seconds[i] <= max_gold_seconds and not tasks[i]['gold_async']
            and tasks[i]['pr_chars'] >= min_pr_chars]


def order(ids: list[str], manifest: dict, seed: str, cap: int) -> list[str]:
    by_repo: dict[str, list[str]] = {}
    for i in ids:
        by_repo.setdefault(manifest['tasks'][i]['repo'], []).append(i)
    queues = [sorted(by_repo[r], key=lambda i: key(seed, i)) for r in sorted(by_repo, key=lambda r: key(seed, r))]
    return [q[k] for k in range(cap) for q in queues if k < len(q)]


def gold_time(rows: list[dict], sound_ids: list[str], manifest: dict, arm: str) -> dict[str, float]:
    """Slowest gold verification of each id over every label, from the rows of the arm the list took it from."""
    labels = sorted({r.get('label') for r in rows}, key=str)
    seconds: dict[tuple, float] = {}
    unsound: set[tuple] = set()
    for r in rows:
        k = (r.get('label'), r.get('arm'), r.get('instance_id'))
        if r.get('sound') is not True or r.get('collected') is False:
            unsound.add(k)
        if isinstance(r.get('gold_seconds'), (int, float)):
            seconds[k] = max(seconds.get(k, 0.0), float(r['gold_seconds']))
    result = {}
    for i in sound_ids:
        # A task without src got its paths verdict from plain (kaggle_sweep.sound_lists), so its time comes from there.
        source = arm if arm == 'plain' or manifest['tasks'][i].get('has_src_dir') else 'plain'
        for label in labels:
            # The sound list and the rows can come from different summarize runs; the rows decide.
            if (label, source, i) in unsound:
                raise SystemExit(f'{i}: an arm {source} row in label {label} is not sound or not collected, '
                                 f'yet the sound list names it; nothing written')
            if (label, source, i) not in seconds:
                raise SystemExit(f'{i}: no arm {source} row with gold_seconds in label {label}; nothing written')
        result[i] = max(seconds[(label, source, i)] for label in labels)
    return result


def sweep_labels(rows: list[dict], allow_one_label: bool) -> list[str]:
    """The labels of the sweep rows; a task is sound only when two sweeps agree, so one label needs the option."""
    labels = sorted({r.get('label') for r in rows}, key=str)
    least = 1 if allow_one_label else 2
    if len(labels) < least:
        words = f'{len(labels)} label{"" if len(labels) == 1 else "s"} ({", ".join(map(str, labels)) or "none"})'
        hint = '' if allow_one_label else ' or --allow-one-label'
        raise SystemExit(f'soundness.jsonl holds {words}; the lists need two sweeps{hint}; nothing written')
    return labels


def run_ladder(sound_ids: list[str], seconds: dict[str, float], manifest: dict, seed: str, size: int) -> dict:
    steps = []
    for limit, cap in LADDER:
        seq = order(eligible(sound_ids, seconds, manifest, limit), manifest, seed, cap)
        steps.append({'max_gold_seconds': limit, 'cap': cap, 'lines': len(seq), 'order': seq})
    full = [n for n, s in enumerate(steps) if s['lines'] >= size]
    if full:
        pick = full[0]
        reason = f'step {pick + 1} is the first with at least {size} lines'
    else:
        pick = max(range(len(steps)), key=lambda n: (steps[n]['lines'], -n))
        reason = f'no step reaches {size} lines; step {pick + 1} has the most ({steps[pick]["lines"]})'
    chosen = steps[pick]
    return {'step': pick + 1, 'max_gold_seconds': chosen['max_gold_seconds'], 'cap': chosen['cap'],
            'order': chosen['order'], 'reason': reason,
            'steps': [{k: s[k] for k in ('max_gold_seconds', 'cap', 'lines')} for s in steps]}


def per_repo(ids: list[str], manifest: dict) -> dict[str, int]:
    counts: dict[str, int] = {}
    for i in ids:
        repo = manifest['tasks'][i]['repo']
        counts[repo] = counts.get(repo, 0) + 1
    return dict(sorted(counts.items()))


def first_run_arm(lists: dict[str, list[str]], manifest: dict) -> tuple[str | None, str]:
    """The arm of the first GPU run and why; None means stop rule 1 of the plan."""
    seen = []
    for arm, least in FIRST_RUN:
        ids = lists[arm]
        repos = len(per_repo(ids, manifest))
        seen.append(f'{arm} {len(ids)} lines from {repos} repositories')
        if len(ids) >= least and repos >= FIRST_RUN_REPOS:
            return arm, f'{arm} has {len(ids)} lines from {repos} repositories (needs {least} from {FIRST_RUN_REPOS})'
    return None, f'no arm qualifies ({", ".join(seen)})'


def counts(ids: list[str], outcomes: dict[str, dict[str, dict]], runs: list[str], timed: bool) -> dict:
    resolved = {run: [i for i in ids if outcomes[run].get(i, {}).get('resolved') == '1'] for run in runs}
    result = {'tasks': len(ids), 'resolved': {run: len(v) for run, v in resolved.items()},
              'resolved_in_both': sum(all(i in resolved[run] for run in runs) for i in ids)}
    if timed:
        result['resolved_within_240s'] = {
            run: sum(float(outcomes[run][i][TIME_COLUMN] or 'inf') <= AGENT_LIMIT for i in v)
            for run, v in resolved.items()}
    return result


def third_party_prior(path: Path, ids: list[str], manifest: dict) -> dict:
    """Resolved counts of the third-party runs on the chosen ids, read as data with the csv module."""
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        timed = TIME_COLUMN in (reader.fieldnames or [])
        rows = [r for r in reader if r.get('cohort') == BASELINE_COHORT]
    outcomes: dict[str, dict[str, dict]] = {}
    for r in rows:
        outcomes.setdefault(r['seed'], {})[r['instance_id']] = r
    runs = sorted(outcomes)
    by_repo: dict[str, list[str]] = {}
    for i in ids:
        by_repo.setdefault(manifest['tasks'][i]['repo'], []).append(i)
    missing = {run: [i for i in ids if i not in outcomes[run]] for run in runs}
    return {'note': PRIOR_NOTE, 'file': path.name, 'cohort': BASELINE_COHORT, 'runs': runs,
            'time_column': TIME_COLUMN if timed else None, 'agent_limit_seconds': AGENT_LIMIT,
            'without_rows': {run: v for run, v in missing.items() if v},
            'total': counts(ids, outcomes, runs, timed),
            'per_repo': {repo: counts(v, outcomes, runs, timed) for repo, v in sorted(by_repo.items())}}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def write_list(path: Path, ids: list[str], meta: dict) -> None:
    path.write_text(''.join(i + '\n' for i in ids))
    path.with_suffix('.json').write_text(json.dumps(meta, indent=1) + '\n')


def select(args: argparse.Namespace) -> tuple[dict, list[str], dict]:
    manifest = json.loads((args.data / 'manifest.json').read_text())
    sound = read_lines(args.data / f'sound_{args.arm}.txt')
    unknown = [i for i in sound if i not in manifest['tasks']]
    if unknown:
        raise SystemExit(f'sound_{args.arm}.txt names ids the manifest lacks: {", ".join(unknown)}; nothing written')
    soundness = args.data / 'soundness.jsonl'
    rows = [json.loads(line) for line in soundness.read_text().splitlines() if line.strip()]
    labels = sweep_labels(rows, args.allow_one_label)
    seconds = gold_time(rows, sound, manifest, args.arm)
    explicit = [f'--{name.replace("_", "-")} {value}' for name, value in
                (('max_gold_seconds', args.max_gold_seconds), ('cap', args.cap)) if value is not None]
    if explicit:
        limit = DEFAULT_GOLD_SECONDS if args.max_gold_seconds is None else args.max_gold_seconds
        cap = DEFAULT_CAP if args.cap is None else args.cap
        seq = order(eligible(sound, seconds, manifest, limit), manifest, args.seed, cap)
        ladder = {'used': False, 'reason': f'explicit options: {" ".join(explicit)}'}
    else:
        chosen = run_ladder(sound, seconds, manifest, args.seed, args.size)
        limit, cap, seq = chosen['max_gold_seconds'], chosen['cap'], chosen['order']
        ladder = {'used': True, 'step': chosen['step'], 'steps': chosen['steps'], 'reason': chosen['reason']}
    meta = {'arm': args.arm, 'seed': args.seed, 'cap': cap, 'max_gold_seconds': limit, 'min_pr_chars': MIN_PR_CHARS,
            'size': args.size, 'ladder': ladder, 'sound': len(sound),
            'eligible': len(eligible(sound, seconds, manifest, limit)),
            'labels': labels, 'label_count': len(labels), 'allow_one_label': args.allow_one_label,
            'bundle_sha256': manifest['bundle']['sha256'], 'soundness_sha256': file_sha256(soundness)}
    return meta, seq, manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm', required=True, choices=('plain', 'paths'))
    ap.add_argument('--seed', default=SEED)
    ap.add_argument('--cap', type=int, help=f'tasks per repository; switches the ladder off (default {DEFAULT_CAP})')
    ap.add_argument('--size', type=int, default=SIZE)
    ap.add_argument('--max-gold-seconds', type=float,
                    help=f'gold verification limit; switches the ladder off (default {DEFAULT_GOLD_SECONDS})')
    ap.add_argument('--data', type=Path, default=DATA_DIR, help='folder of the manifest, sweep rows and sound lists')
    prior = ap.add_mutually_exclusive_group()
    prior.add_argument('--baseline', type=Path, default=BASELINE, help='third-party outcomes CSV, read as data')
    prior.add_argument('--no-baseline', action='store_true',
                       help='a set without third-party runs: the size list records third_party null')
    ap.add_argument('--allow-one-label', action='store_true',
                    help='build from the rows of a single sweep (refused by default; recorded in the JSON)')
    args = ap.parse_args(argv)

    meta, seq, manifest = select(args)
    head = seq[:args.size]
    prior = None if args.no_baseline else third_party_prior(args.baseline, head, manifest)
    lists = args.data / 'lists'
    lists.mkdir(exist_ok=True)
    order_path = lists / f'{args.arm}_order.txt'
    size_path = lists / f'{args.arm}{args.size}.txt'
    write_list(order_path, seq, {**meta, 'lines': len(seq), 'per_repo': per_repo(seq, manifest)})
    write_list(size_path, head, {**meta, 'lines': len(head), 'order_file': order_path.name,
                                 'per_repo': per_repo(head, manifest), 'third_party': prior})
    ladder = meta['ladder']
    print(f'{args.arm}: {ladder["reason"]}' + (f'; lines per step {[s["lines"] for s in ladder["steps"]]}'
                                               if ladder['used'] else ''))
    print(f'{order_path}: {len(seq)} lines; {size_path}: {len(head)} lines from '
          f'{len(per_repo(head, manifest))} repositories (gold limit {meta["max_gold_seconds"]} s, cap {meta["cap"]})')

    print(first_run_line({arm: lists / f'{arm}{args.size}.txt' for arm, _ in FIRST_RUN}, manifest, args.size))


def first_run_line(built: dict[str, Path], manifest: dict, size: int) -> str:
    if not all(p.is_file() and p.with_suffix('.json').is_file() for p in built.values()):
        return 'first run decided once both arms are built'
    # A list left on disk by an earlier build must not decide the run of this one.
    metas = [json.loads(p.with_suffix('.json').read_text()) for p in built.values()]
    differ = [k for k in BUILD_KEYS if len({json.dumps(m.get(k)) for m in metas}) > 1]
    if differ:
        names = ' and '.join(p.with_suffix('.json').name for p in built.values())
        return f'first run not decided: {names} differ in {", ".join(differ)}; build both arms again'
    arm, reason = first_run_arm({a: read_lines(p) for a, p in built.items()}, manifest)
    line = f'first run: {arm or "stop rule 1 of the plan"}: {reason}'
    if size != SIZE:
        line += f'; the thresholds of C3 are written for --size {SIZE}, these lists have --size {size}'
    return line


if __name__ == '__main__':
    sys.exit(main())
