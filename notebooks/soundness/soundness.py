"""Kaggle CPU kernel: gold-patch soundness sweep in the environment the dev runs use.

The dev runs verify patches with the harness's subprocess sandbox inside the Kaggle
image. That is a different environment from the local subprocess sweep and from the
local Docker sweep, and the three disagree on many fastapi tasks, so the only reliable
list of usable dev tasks comes from running the same check here. The logic mirrors
tools/soundness.py. No model and no GPU are involved.
"""

import asyncio
import glob
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

T_START = time.time()

assert sys.version_info[:2] == (3, 12), (
    f'kernel runs Python {sys.version.split()[0]}; the docker_image pin in kernel-metadata.json was not applied')

WHEELHOUSE_DIR = Path('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse')
DATA_DIR = Path('/kaggle/input/competitions/gemma-4-developer-agent')
WORKING = Path('/kaggle/working')
# Same verification timeout as the dev runs, so a task too slow to verify there is unsound here.
VERIFY_TIMEOUT = 300
CONCURRENCY = 3


def log(msg: str) -> None:
    print(f'[{time.time() - T_START:7.0f}s] {msg}', flush=True)


for pth_pattern in ('/usr/local/lib/python*/dist-packages/*cutlass*.pth',
                    '/usr/local/lib/python*/site-packages/*cutlass*.pth'):
    for pth in glob.glob(pth_pattern):
        try:
            os.unlink(pth)
        except OSError:
            pass
tmp_whl = Path('/tmp/wheelhouse')
tmp_whl.mkdir(parents=True, exist_ok=True)
for w in WHEELHOUSE_DIR.glob('*.whl'):
    if 'cutlass' in w.name.lower():
        continue
    # Kaggle dataset uploads strip the '+cu128' local version tag from wheel names.
    target_name = w.name.replace('cu128', '+cu128') if ('cu128' in w.name and '+' not in w.name) else w.name
    target = tmp_whl / target_name
    if not target.exists():
        try:
            os.symlink(w, target)
        except OSError:
            shutil.copyfile(w, target)
wheels = sorted(str(w) for w in tmp_whl.glob('*.whl'))
log(f'installing {len(wheels)} wheels')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall', *wheels], check=True)
importlib.invalidate_caches()
log('wheelhouse installed')

from adk_submission import ModelRegistry  # noqa: E402
from swegemma.config import EvalConfig  # noqa: E402
from swegemma.harness.verification import verify_task  # noqa: E402
from swegemma.models import load_tasks  # noqa: E402
from swegemma.sandbox import SubprocessManager  # noqa: E402

LOGS = WORKING / 'logs'
LOGS.mkdir(parents=True, exist_ok=True)
OUT = WORKING / 'soundness.jsonl'

config = EvalConfig(
    tasks_path=DATA_DIR / 'tasks.jsonl',
    snapshots_dir=DATA_DIR / 'snapshots',
    results_dir=LOGS,
    submission_dir=DATA_DIR / 'sample_submission',
    models=ModelRegistry(),
    sandbox='subprocess',
    wheels_dir=DATA_DIR / 'wheels',
    graph_dir=str(DATA_DIR / 'graphs'),
    embeddings_dir=str(DATA_DIR / 'embeddings'),
    timeout_seconds=VERIFY_TIMEOUT,
    verification_timeout_seconds=VERIFY_TIMEOUT,
    display_mode='quiet',
)
manager = SubprocessManager(timeout_seconds=VERIFY_TIMEOUT)


async def check_task(task, snapshot: Path) -> dict:
    t0 = time.perf_counter()
    gold = await verify_task(manager, config, task, snapshot, agent_patch=task.patch)
    (LOGS / f'{task.instance_id}.gold.log').write_text((gold.test_output or '')[-20000:])
    row = {
        'instance_id': task.instance_id,
        'repo': task.repo,
        'gold_resolved': gold.resolved,
        'gold_error': gold.error,
        'gold_exit': gold.test_exit_code,
        'gold_seconds': round(gold.duration_seconds, 1),
    }
    if not gold.resolved:
        row['base_resolved'] = None
    else:
        base = await verify_task(manager, config, task, snapshot, agent_patch='')
        row['base_resolved'] = base.resolved
        row['base_exit'] = base.test_exit_code
        if base.resolved:
            (LOGS / f'{task.instance_id}.base.log').write_text((base.test_output or '')[-20000:])
    row['sound'] = bool(gold.resolved and not row['base_resolved'])
    row['seconds'] = round(time.perf_counter() - t0, 1)
    return row


async def main() -> None:
    tasks = load_tasks(DATA_DIR / 'tasks.jsonl')
    log(f'{len(tasks)} tasks')
    sem = asyncio.Semaphore(CONCURRENCY)
    lock = asyncio.Lock()
    rows: list[dict] = []

    async def worker(task) -> None:
        snapshot = DATA_DIR / 'snapshots' / f'{task.instance_id}.tgz'
        async with sem:
            try:
                row = await check_task(task, snapshot)
            except Exception as exc:  # keep the sweep alive; the row records the failure
                row = {'instance_id': task.instance_id, 'repo': task.repo, 'sound': False,
                       'gold_resolved': False, 'base_resolved': None, 'gold_error': f'exception: {exc}'}
        async with lock:
            rows.append(row)
            with OUT.open('a') as f:
                f.write(json.dumps(row) + '\n')
        log(f"{'SOUND  ' if row['sound'] else 'UNSOUND'} {task.instance_id} gold={row['gold_resolved']} "
            f"base={row['base_resolved']} {row.get('seconds', '?')}s")

    await asyncio.gather(*(worker(t) for t in tasks))
    per_repo: dict[str, list[int]] = {}
    for row in rows:
        counts = per_repo.setdefault(row['repo'], [0, 0])
        counts[1] += 1
        counts[0] += bool(row['sound'])
    for repo, (sound, total) in sorted(per_repo.items()):
        log(f'{repo}: {sound} / {total} sound')
    log(f"total: {sum(bool(r['sound']) for r in rows)} / {len(rows)} sound")


asyncio.run(main())
log('done')
