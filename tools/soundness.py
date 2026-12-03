"""Gold-patch soundness check for the public dev tasks.

A task is sound when the baseline fails its verification tests and the gold
patch passes them under the same Phase 2 verifier the scorer uses
(swegemma.harness.verification.verify_task). Unsound tasks are excluded from
local evaluation because no agent can resolve them.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import logging
import time
from pathlib import Path

from adk_submission import ModelRegistry
from swegemma.config import EvalConfig
from swegemma.harness.verification import verify_task
from swegemma.models import load_tasks
from swegemma.sandbox import ContainerConfig, ContainerManager, SubprocessManager

TAIL_CHARS = 1500


def build_config(data: Path, sandbox: str, results_dir: Path, timeout: int) -> EvalConfig:
    return EvalConfig(
        tasks_path=data / 'tasks.jsonl',
        snapshots_dir=data / 'snapshots',
        results_dir=results_dir,
        submission_dir=data / 'sample_submission',
        models=ModelRegistry(),
        sandbox=sandbox,
        wheels_dir=data / 'wheels',
        graph_dir=str(data / 'graphs'),
        embeddings_dir=str(data / 'embeddings'),
        timeout_seconds=timeout,
        verification_timeout_seconds=timeout,
        display_mode='quiet',
    )


def build_manager(sandbox: str, image: str, timeout: int):
    if sandbox == 'docker':
        return ContainerManager(ContainerConfig(image=image, timeout_seconds=timeout))
    return SubprocessManager(timeout_seconds=timeout)


def load_done(out: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[row['instance_id']] = row
    return done


async def check_task(manager, config, task, snapshot: Path, skip_baseline: bool) -> dict:
    t0 = time.perf_counter()
    gold = await verify_task(manager, config, task, snapshot, agent_patch=task.patch)
    (config.results_dir / f'{task.instance_id}.gold.log').write_text(gold.test_output or '')
    row = {
        'instance_id': task.instance_id,
        'repo': task.repo,
        'gold_resolved': gold.resolved,
        'gold_error': gold.error,
        'gold_exit': gold.test_exit_code,
        'gold_seconds': round(gold.duration_seconds, 1),
    }
    if not gold.resolved:
        row['gold_output_tail'] = (gold.test_output or '')[-TAIL_CHARS:]
    if skip_baseline or not gold.resolved:
        row['base_resolved'] = None
    else:
        base = await verify_task(manager, config, task, snapshot, agent_patch='')
        (config.results_dir / f'{task.instance_id}.base.log').write_text(base.test_output or '')
        row['base_resolved'] = base.resolved
        row['base_exit'] = base.test_exit_code
        if base.resolved:
            row['base_output_tail'] = (base.test_output or '')[-TAIL_CHARS:]
    row['sound'] = bool(gold.resolved and not row['base_resolved'])
    row['seconds'] = round(time.perf_counter() - t0, 1)
    return row


async def run(args) -> None:
    data = Path(args.data).expanduser()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    tasks = load_tasks(data / 'tasks.jsonl')
    if args.repo:
        tasks = [t for t in tasks if t.repo in set(args.repo)]
    if args.task_id:
        tasks = [t for t in tasks if t.instance_id in set(args.task_id)]
    done = load_done(out)
    todo = []
    missing = []
    for t in tasks:
        if t.instance_id in done and not args.redo:
            continue
        snap = data / 'snapshots' / f'{t.instance_id}.tgz'
        if not snap.exists():
            missing.append(t.instance_id)
            continue
        todo.append((t, snap))
    if args.limit:
        todo = todo[: args.limit]
    print(f'{len(tasks)} tasks selected, {len(done)} already done, {len(missing)} without snapshot, {len(todo)} to run')

    config = build_config(data, args.sandbox, results_dir, args.timeout)
    manager = build_manager(args.sandbox, args.image, args.timeout)
    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()

    async def worker(task, snap):
        async with sem:
            try:
                row = await check_task(manager, config, task, snap, args.skip_baseline)
            except Exception as e:  # keep the sweep alive; the row records the failure
                row = {'instance_id': task.instance_id, 'repo': task.repo, 'sound': False,
                       'gold_resolved': False, 'base_resolved': None, 'gold_error': f'exception: {e}'}
            async with lock:
                done[task.instance_id] = row
                with out.open('a') as f:
                    f.write(json.dumps(row) + '\n')
            status = 'SOUND' if row['sound'] else 'UNSOUND'
            print(f"[{status}] {task.instance_id} gold={row['gold_resolved']} base={row['base_resolved']} "
                  f"{row.get('seconds', '?')}s {('' if row['sound'] else (row.get('gold_error') or ''))[:120]}")

    await asyncio.gather(*(worker(t, s) for t, s in todo))
    summarize(done, out.parent / 'sound_tasks.txt')


def summarize(done: dict[str, dict], sound_path: Path) -> None:
    per_repo = collections.defaultdict(lambda: [0, 0])
    sound_ids = []
    for row in done.values():
        per_repo[row['repo']][1] += 1
        if row['sound']:
            per_repo[row['repo']][0] += 1
            sound_ids.append(row['instance_id'])
    print('\nsound / checked per repo:')
    for repo, (s, n) in sorted(per_repo.items()):
        print(f'  {repo:20s} {s:3d} / {n:3d}')
    print(f'  total                {len(sound_ids):3d} / {len(done):3d}')
    sound_path.write_text('\n'.join(sorted(sound_ids)) + '\n')
    print(f'sound task ids written to {sound_path}')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', default='~/data/gemma4', help='competition data directory')
    ap.add_argument('--out', default='data/soundness.jsonl', help='append-only results file')
    ap.add_argument('--results-dir', default='results/soundness')
    ap.add_argument('--sandbox', choices=['subprocess', 'docker'], default='subprocess')
    ap.add_argument('--image', default='swebench-sandbox:latest')
    ap.add_argument('--timeout', type=int, default=600, help='per pytest run, seconds')
    ap.add_argument('--concurrency', type=int, default=2)
    ap.add_argument('--repo', action='append', help='restrict to repo, repeatable')
    ap.add_argument('--task-id', action='append', help='restrict to instance_id, repeatable')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--redo', action='store_true', help='re-check tasks already in the results file')
    ap.add_argument('--skip-baseline', action='store_true', help='only check that the gold patch passes')
    ap.add_argument('--summary', action='store_true', help='print the summary of the results file and exit')
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if args.summary:
        out = Path(args.out)
        summarize(load_done(out), out.parent / 'sound_tasks.txt')
        return
    asyncio.run(run(args))


if __name__ == '__main__':
    main()
