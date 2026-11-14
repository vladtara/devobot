"""Kaggle CPU kernel: gold-patch soundness sweep in the environment the dev runs use.

The dev runs verify patches with the harness's subprocess sandbox inside the Kaggle
image. That is a different environment from the local subprocess sweep and from the
local Docker sweep, and the three disagree on many fastapi tasks, so the only reliable
list of usable dev tasks comes from running the same check here. The logic mirrors
tools/soundness.py. No model and no GPU are involved.

The source is the fresh dev set when a devobot-fresh dataset is mounted, under
datasets/<owner>/ or right under the input root (gold patches from devobot-fresh-gold,
every task in the plain arm and the src-layout tasks also in the paths arm), the training
pool the same way when devobot-train is mounted (gold from devobot-train-gold), else the
competition tasks with their own patches in the plain arm. Both sets mounted is refused. Each gold patch first goes
through the steps an agent run takes to submit a patch, and the diff collected there is
what the verifier gets; a pair whose diff cannot be collected is not verified. The roots come from DEVOBOT_KAGGLE_INPUT,
DEVOBOT_KAGGLE_WORKING and DEVOBOT_TMP, so the tests can run it on synthetic tasks.
"""

import asyncio
import glob
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

T_START = time.time()

assert sys.version_info[:2] == (3, 12), (
    f'kernel runs Python {sys.version.split()[0]}; the docker_image pin in kernel-metadata.json was not applied')

INPUT = Path(os.environ.get('DEVOBOT_KAGGLE_INPUT', '/kaggle/input'))
WORKING = Path(os.environ.get('DEVOBOT_KAGGLE_WORKING', '/kaggle/working'))
TMP = Path(os.environ.get('DEVOBOT_TMP', '/tmp'))
FRESH_WORK = TMP / 'fresh'
WHEELHOUSE_DIR = INPUT / 'datasets' / 'metric' / 'gemma-4-developer-agent-wheelhouse'
DATA_DIR = INPUT / 'competitions' / 'gemma-4-developer-agent'
# Same verification timeout as the dev runs, so a task too slow to verify there is unsound here.
VERIFY_TIMEOUT = 300
CONCURRENCY = 3
# The command the agent runner and submit_patch use to take a patch (swegemma tools/execution.py).
DIFF_COMMAND = 'cd /workspace && (git diff --binary _swegemma_baseline 2>/dev/null || git diff --binary HEAD)'
PROBE_COMMANDS = {
    'sys_path': 'python3 -c "import sys; print(sys.path)"',
    'pytest': 'command -v pytest',
    'pytest_first_line': 'head -1 "$(command -v pytest)"',
    'sitecustomize': 'python3 -c "import sys; print(getattr(sys.modules.get(\'sitecustomize\'), \'__file__\', None))"',
}


def log(msg: str) -> None:
    print(f'[{time.time() - T_START:7.0f}s] {msg}', flush=True)


# >>> devset:shared
import hashlib
import json
import re
import shutil
import tarfile
from collections.abc import Container
from pathlib import Path

FRESH_TASK_FILES = {'fresh-pr': 'tasks_pr.jsonl', 'fresh-issue': 'tasks_issue.jsonl'}
SNAPSHOT_MEMBER = re.compile(r'[A-Za-z0-9._-]+\.tgz')
UNPACKED_MARKER = '.bundle.sha256'
# The name sorts before the harness's _host_env.pth: site reads .pth files in name order, and a host
# package of the same name would otherwise shadow the workspace's src directory.
WORKSPACE_PTH = '00_workspace_paths.pth'
VENV_PYTEST = '#!/bin/sh\nexec python3 -m pytest "$@"\n'


def resolve_source(name: str | None, data_dir: Path, fresh_dir: Path | None, work_dir: Path) -> dict:
    """Task file and snapshot directory of a task source; None is the competition mount."""
    if name in (None, 'competition'):
        return {'name': 'competition', 'tasks_path': data_dir / 'tasks.jsonl',
                'snapshots_dir': data_dir / 'snapshots', 'fresh': False}
    if name not in FRESH_TASK_FILES:
        raise ValueError(f'unknown task source {name!r}, expected competition or one of {sorted(FRESH_TASK_FILES)}')
    if fresh_dir is None:
        raise ValueError(f'task source {name} needs the devobot-fresh dataset, which is not mounted')
    return {'name': name, 'tasks_path': fresh_dir / FRESH_TASK_FILES[name],
            'snapshots_dir': work_dir / 'snapshots', 'fresh': True}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def check_member(name: str, is_file: bool, ids: Container[str] | None, bundle: Path) -> None:
    if not is_file or not SNAPSHOT_MEMBER.fullmatch(name) or (ids is not None and name[:-len('.tgz')] not in ids):
        raise ValueError(f'{bundle.name}: unexpected member {name!r}, expected <id>.tgz files of manifest ids only')


def extract_bundle(bundle: Path, dest: Path, ids: Container[str] | None = None) -> None:
    """Write every member of the bundle into dest, after checking that each is a plain snapshot file."""
    with tarfile.open(bundle) as tar:
        members = tar.getmembers()
        for member in members:
            check_member(member.name, member.isreg(), ids, bundle)
        dest.mkdir(parents=True, exist_ok=True)
        for member in members:
            with tar.extractfile(member) as src, (dest / member.name).open('wb') as out:
                for chunk in iter(lambda: src.read(1 << 20), b''):
                    out.write(chunk)


def copy_bundle_dir(bundle: Path, dest: Path, ids: Container[str]) -> None:
    """The same for a bundle that Kaggle unpacked into a directory of snapshot files."""
    entries = sorted(bundle.iterdir())
    for entry in entries:
        check_member(entry.name, entry.is_file() and not entry.is_symlink(), ids, bundle)
    dest.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        shutil.copyfile(entry, dest / entry.name)


def unpack_snapshots(fresh_dir: Path, work_dir: Path, wanted: list[str] | None = None) -> int:
    """Check and unpack the snapshot bundle into work_dir/snapshots; return the number of snapshot files."""
    manifest = json.loads((fresh_dir / 'manifest.json').read_text())
    tasks = manifest['tasks']
    ids = list(tasks) if wanted is None else wanted
    missing = [i for i in ids if i not in tasks]
    if missing:
        raise ValueError(f'task ids not in the fresh manifest: {", ".join(missing)}')
    bundle = fresh_dir / manifest['bundle']['file']
    dest = work_dir / 'snapshots'
    marker = dest / UNPACKED_MARKER
    if bundle.is_dir():
        # No bundle hash to compare here, so every file is copied and the per-snapshot hashes below decide.
        marker.unlink(missing_ok=True)
        copy_bundle_dir(bundle, dest, tasks)
    else:
        bundle_sha = file_sha256(bundle)
        if bundle_sha != manifest['bundle']['sha256']:
            raise ValueError(
                f'{bundle.name}: sha256 {bundle_sha} differs from the manifest {manifest["bundle"]["sha256"]}')
        if not marker.is_file() or marker.read_text().strip() != bundle_sha:
            marker.unlink(missing_ok=True)
            extract_bundle(bundle, dest, tasks)
            marker.write_text(bundle_sha + '\n')
    for task_id in ids:
        snapshot = dest / f'{task_id}.tgz'
        if not snapshot.is_file():
            raise ValueError(f'{task_id}: snapshot {snapshot.name} missing after unpacking')
        if file_sha256(snapshot) != tasks[task_id]['snapshot_sha256']:
            raise ValueError(f'{task_id}: snapshot {snapshot.name} differs from the manifest sha256')
    return sum(1 for _ in dest.glob('*.tgz'))


def add_workspace_paths(manager, extra_dirs: tuple[str, ...] = ()) -> None:
    """Make each new sandbox import from <workspace>/src and run the venv's interpreter for a bare pytest."""
    # The harness skips its install steps by this class name, so a subclass or another manager is refused.
    if type(manager).__name__ != 'SubprocessManager':
        raise RuntimeError(f'add_workspace_paths needs a SubprocessManager, got {type(manager).__name__}')
    plain_start = manager.start

    def start() -> str:
        sandbox_id = plain_start()
        paths = manager.sandboxes[sandbox_id]
        site_dirs = list(paths['venv'].glob('lib/python*/site-packages'))
        if not site_dirs:
            # Without the file the sandbox would run as the plain arm while its rows say paths.
            manager.stop(sandbox_id)
            raise RuntimeError(
                f'sandbox {sandbox_id}: no lib/python*/site-packages in {paths["venv"]} for {WORKSPACE_PTH}')
        lines = [str(paths['workspace'] / 'src'), *extra_dirs]
        for site_dir in site_dirs:
            (site_dir / WORKSPACE_PTH).write_text('\n'.join(lines) + '\n')
        for name in ('pytest', 'py.test'):
            script = paths['venv'] / 'bin' / name
            script.unlink(missing_ok=True)
            script.write_text(VENV_PYTEST)
            script.chmod(0o755)
        return sandbox_id

    manager.start = start
# <<< devset:shared

# >>> devset:sweep
import importlib.metadata
import re
import subprocess
import sys
from collections.abc import Container

# (task dataset, gold dataset) of each task set a sweep can take.
SOURCE_SETS = (('devobot-fresh', 'devobot-fresh-gold'), ('devobot-train', 'devobot-train-gold'))
FAILURE_PATTERNS = (
    (re.compile(r"No module named '([^']+)'"), 'module:{0}'),
    (re.compile(r"fixture '([^']+)' not found"), 'fixture:{0}'),
    (re.compile(r"cannot import name '([^']+)' from '([^']+)'"), 'import:{1}.{0}'),
)


def mounted_set(mounted: Container[str]) -> tuple[str, str] | None:
    """The one set whose task dataset is mounted; None means the competition tasks."""
    found = [pair for pair in SOURCE_SETS if pair[0] in mounted]
    if len(found) > 1:
        # One sweep reads one manifest, and its rows would not say which set a task came from.
        raise ValueError(f'task datasets of more than one set are mounted: {", ".join(p[0] for p in found)}; '
                         'mount one set per sweep')
    return found[0] if found else None


def missing_gold(ids: list[str], gold: Container[str], gold_name: str) -> str | None:
    """The exit message for tasks without a gold patch, naming the gold dataset of the mounted set."""
    missing = [i for i in ids if i not in gold]
    return f'no gold patch in {gold_name} for: {", ".join(missing)}' if missing else None


def sweep_plan(ids: list[str], manifest: dict | None) -> list[tuple[str, str]]:
    """Every task in the plain arm, then the tasks with a top-level src directory in the paths arm."""
    plan = [('plain', i) for i in ids]
    if manifest is not None:
        plan += [('paths', i) for i in ids if manifest['tasks'].get(i, {}).get('has_src_dir')]
    return plan


def classify_failure(output: str) -> list[str]:
    """Labels for the missing modules, fixtures and names that a failed test run reports."""
    labels = set()
    for pattern, label in FAILURE_PATTERNS:
        labels.update(label.format(*m.groups()) for m in pattern.finditer(output))
    return sorted(labels)


def tool_version(command: str) -> str | None:
    try:
        out = subprocess.run([command, '--version'], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return out.splitlines()[0] if out else None


def environment_report() -> dict:
    """What the image offers a task: interpreter, pytest and its plugins, packages, paths, tools."""
    distributions = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata['Name']
        if name:
            distributions.setdefault(name, dist.version)
    try:
        pytest_version = importlib.metadata.version('pytest')
    except importlib.metadata.PackageNotFoundError:
        pytest_version = None
    sitecustomize = sys.modules.get('sitecustomize')
    return {
        'python': sys.version.split()[0],
        'pytest': pytest_version,
        'pytest_plugins': sorted({ep.name for ep in importlib.metadata.entry_points(group='pytest11')}),
        'distributions': dict(sorted(distributions.items(), key=lambda kv: kv[0].lower())),
        'sys_path': list(sys.path),
        'sitecustomize': getattr(sitecustomize, '__file__', None),
        'tools': {'git': tool_version('git'), 'tar': tool_version('tar')},
    }
# <<< devset:sweep

if 'DEVOBOT_TMP' in os.environ:
    # Sandboxes and patch files then stay under the given directory; on Kaggle the default stays.
    TMP.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(TMP)

if any(WHEELHOUSE_DIR.glob('*.whl')):
    for pth_pattern in ('/usr/local/lib/python*/dist-packages/*cutlass*.pth',
                        '/usr/local/lib/python*/site-packages/*cutlass*.pth'):
        for pth in glob.glob(pth_pattern):
            try:
                os.unlink(pth)
            except OSError:
                pass
    tmp_whl = TMP / 'wheelhouse'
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
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall', *wheels],
                   check=True)
    importlib.invalidate_caches()
    log('wheelhouse installed')

from adk_submission import ModelRegistry  # noqa: E402
from swegemma.config import EvalConfig  # noqa: E402
from swegemma.harness.container_setup import (  # noqa: E402
    apply_patch_in_container,
    extract_snapshot,
    install_editable_package,
    install_test_dependencies,
    setup_baseline_commit,
    setup_container_wheels,
    setup_git_exclude,
    setup_workspace_test_config,
)
from swegemma.harness.verification import strip_protected_files_from_patch, verify_task  # noqa: E402
from swegemma.models import load_tasks  # noqa: E402
from swegemma.sandbox import SubprocessManager, sandbox_exec, sandbox_start, sandbox_stop  # noqa: E402

LOGS = WORKING / 'logs'
LOGS.mkdir(parents=True, exist_ok=True)
OUT = WORKING / 'soundness.jsonl'


def dataset_mounts(name: str) -> list[Path]:
    """Every directory of a mounted dataset: Kaggle mounts one under datasets/<owner>/ or under the input root."""
    mounts = sorted(INPUT.glob(f'datasets/*/{name}'))
    if (INPUT / name).is_dir():
        mounts.append(INPUT / name)
    return mounts


def mounted_source() -> tuple[dict, dict | None, dict[str, str] | None]:
    """The task source, the set's manifest and its gold patches; no manifest and no gold for the competition."""
    mounts = {data: dataset_mounts(data) for data, _ in SOURCE_SETS}
    try:
        pair = mounted_set({data for data, dirs in mounts.items() if dirs})
    except ValueError as exc:
        sys.exit(str(exc))
    if pair is None:
        return resolve_source(None, DATA_DIR, None, FRESH_WORK), None, None
    data, gold_name = pair
    fresh_dirs = mounts[data]
    if len(fresh_dirs) > 1:
        sys.exit(f'more than one {data} dataset mounted: {", ".join(map(str, fresh_dirs))}')
    gold_files = [d / 'gold.jsonl' for d in dataset_mounts(gold_name) if (d / 'gold.jsonl').is_file()]
    if len(gold_files) != 1:
        sys.exit(f'{data} is mounted, so exactly one {gold_name} dataset with gold.jsonl must be, '
                 f'found {len(gold_files)}')
    # Both sets share the file layout of the fresh source; the name says which set the rows came from.
    source = resolve_source('fresh-pr', DATA_DIR, fresh_dirs[0], FRESH_WORK)
    name = data.removeprefix('devobot-') + '-pr'
    manifest = json.loads((fresh_dirs[0] / 'manifest.json').read_text())
    gold = {row['instance_id']: row['patch'] for row in map(json.loads, gold_files[0].read_text().splitlines())}
    return ({**source, 'name': name, 'fresh_dir': fresh_dirs[0], 'gold_file': gold_files[0], 'gold_dataset': gold_name},
            manifest, gold)


SOURCE, MANIFEST, GOLD = mounted_source()
config = EvalConfig(
    tasks_path=SOURCE['tasks_path'],
    snapshots_dir=SOURCE['snapshots_dir'],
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


def arm_manager(arm: str) -> SubprocessManager:
    manager = SubprocessManager(timeout_seconds=VERIFY_TIMEOUT)
    if arm == 'paths':
        add_workspace_paths(manager)
    return manager


def sandbox_probe(manager: SubprocessManager) -> dict:
    """What a bare command in one sandbox of this manager sees."""
    sandbox_id = manager.start()
    try:
        return {key: manager.exec(sandbox_id, command).stdout.strip() for key, command in PROBE_COMMANDS.items()}
    finally:
        manager.stop(sandbox_id)


def sandbox_git_version(manager: SubprocessManager) -> str:
    sandbox_id = manager.start()
    try:
        return (manager.exec(sandbox_id, 'git --version').stdout.splitlines() or [''])[0]
    finally:
        manager.stop(sandbox_id)


async def collect_patch(manager: SubprocessManager, task, gold_patch: str, snapshot: Path) -> tuple[str, str]:
    """The gold patch as an agent run would submit it, and an error text that is empty when that worked.

    The setup calls are those of swegemma's run_agent_sandbox before the first model call, in its order.
    """
    sandbox_id = await sandbox_start(manager)
    try:
        await asyncio.to_thread(setup_container_wheels, manager, sandbox_id, config)
        await asyncio.to_thread(extract_snapshot, manager, sandbox_id, snapshot)
        await asyncio.to_thread(setup_git_exclude, manager, sandbox_id)
        await asyncio.to_thread(install_editable_package, manager, sandbox_id)
        await asyncio.to_thread(install_test_dependencies, manager, sandbox_id, task.repo, config=config)
        await asyncio.to_thread(setup_workspace_test_config, manager, sandbox_id, repo=task.repo)
        await asyncio.to_thread(setup_baseline_commit, manager, sandbox_id, 'baseline')
        parent = await sandbox_exec(manager, sandbox_id, 'cd /workspace && git rev-parse _swegemma_baseline^')
        found = parent.stdout.strip() or (parent.stderr or '').strip()[-300:]
        if parent.exit_code != 0:
            return '', f'_swegemma_baseline has no parent: {found!r}'
        # Only our builder keeps the upstream commit ids; the organizers rebuild their snapshots by fast-export.
        if MANIFEST is not None and found != task.base_commit:
            return '', f'parent of _swegemma_baseline is {found!r}, expected base commit {task.base_commit}'
        with tempfile.NamedTemporaryFile('w', suffix='.patch', delete=False) as f:
            f.write(gold_patch if gold_patch.endswith('\n') else gold_patch + '\n')
            patch_host_path = Path(f.name)
        try:
            await asyncio.to_thread(manager.copy_to, sandbox_id, patch_host_path, '/tmp/')
            exit_code, stdout, stderr = await asyncio.to_thread(
                apply_patch_in_container, manager, sandbox_id, f'/tmp/{patch_host_path.name}')
        finally:
            patch_host_path.unlink(missing_ok=True)
        if exit_code != 0:
            return '', f'gold patch does not apply (exit {exit_code}): {(stderr or stdout)[-300:]}'
        await sandbox_exec(manager, sandbox_id, 'cd /workspace && git add -N .')
        diff_res = await sandbox_exec(manager, sandbox_id, DIFF_COMMAND)
        if diff_res.exit_code != 0:
            return '', f'git diff exit {diff_res.exit_code}: {(diff_res.stderr or "")[-300:]}'
        diff = strip_protected_files_from_patch(diff_res.stdout or '',
                                                extra_protected_paths=list(task.test_files or ()))
        return (diff, '') if diff.strip() else ('', 'collected diff is empty')
    finally:
        await sandbox_stop(manager, sandbox_id)


async def check_task(manager: SubprocessManager, arm: str, task, gold_patch: str, snapshot: Path) -> dict:
    t0 = time.perf_counter()
    collected, collect_error = await collect_patch(manager, task, gold_patch, snapshot)
    row = {
        'instance_id': task.instance_id,
        'repo': task.repo,
        'arm': arm,
        'collected': not collect_error,
        'collect_error': collect_error,
    }
    if collect_error:
        # An agent run could submit nothing here, and a test run of the base state would only fill the gold
        # fields with failures that read like missing packages.
        row.update({'gold_resolved': False, 'gold_error': None, 'gold_exit': None, 'gold_seconds': 0,
                    'missing': [], 'gold_tail': '', 'base_resolved': None, 'base_exit': None, 'sound': False,
                    'seconds': round(time.perf_counter() - t0, 1)})
        return row
    gold_t0 = time.perf_counter()
    gold = await verify_task(manager, config, task, snapshot, agent_patch=collected)
    gold_seconds = time.perf_counter() - gold_t0
    gold_output = gold.test_output or ''
    (LOGS / f'{task.instance_id}.{arm}.gold.log').write_text(gold_output[-20000:])
    row.update({
        'gold_resolved': gold.resolved,
        'gold_error': gold.error,
        'gold_exit': gold.test_exit_code,
        'gold_seconds': round(gold_seconds, 1),
        'missing': classify_failure(gold_output),
    })
    if not gold.resolved:
        row['gold_tail'] = gold_output[-1500:]
        row['base_resolved'] = None
    else:
        base = await verify_task(manager, config, task, snapshot, agent_patch='')
        row['base_resolved'] = base.resolved
        row['base_exit'] = base.test_exit_code
        if base.resolved:
            (LOGS / f'{task.instance_id}.{arm}.base.log').write_text((base.test_output or '')[-20000:])
    row['sound'] = bool(row['collected'] and gold.resolved and not row['base_resolved'])
    row['seconds'] = round(time.perf_counter() - t0, 1)
    return row


def load_source() -> tuple[dict, dict[str, str], list[tuple[str, str]]]:
    """Tasks by id, gold patch by id and the sweep plan; for the fresh source the snapshots are unpacked first."""
    tasks = {t.instance_id: t for t in load_tasks(SOURCE['tasks_path'])}
    if MANIFEST is None:
        return tasks, {i: t.patch for i, t in tasks.items()}, sweep_plan(list(tasks), None)
    problem = missing_gold(list(tasks), GOLD, SOURCE['gold_dataset'])
    if problem:
        sys.exit(problem)
    count = unpack_snapshots(SOURCE['fresh_dir'], FRESH_WORK, wanted=list(tasks))
    log(f'{count} snapshots unpacked into {SOURCE["snapshots_dir"]}')
    return tasks, GOLD, sweep_plan(list(tasks), MANIFEST)


def write_environment(managers: dict[str, SubprocessManager]) -> None:
    report = environment_report()
    report['source'] = SOURCE['name']
    report['fresh_dir'] = str(SOURCE['fresh_dir']) if MANIFEST is not None else None
    report['gold_file'] = str(SOURCE['gold_file']) if MANIFEST is not None else None
    report['sandbox_probe'] = {arm: sandbox_probe(manager) for arm, manager in managers.items()}
    report['git_version'] = sandbox_git_version(managers['plain'])
    report['bundle_sha256'] = None if MANIFEST is None else MANIFEST['bundle']['sha256']
    report['tasks_sha256'] = file_sha256(SOURCE['tasks_path'])
    (WORKING / 'environment.json').write_text(json.dumps(report, indent=1) + '\n')


async def main() -> None:
    tasks, gold_patches, plan = load_source()
    arms = list(dict.fromkeys(['plain', *(arm for arm, _ in plan)]))
    managers = {arm: arm_manager(arm) for arm in arms}
    write_environment(managers)
    log(f'source {SOURCE["name"]} from {SOURCE.get("fresh_dir", DATA_DIR)}: {len(tasks)} tasks, '
        + ', '.join(f'{sum(a == arm for a, _ in plan)} pairs in arm {arm}' for arm in arms))
    sem = asyncio.Semaphore(CONCURRENCY)
    lock = asyncio.Lock()
    rows: list[dict] = []

    async def worker(arm: str, task) -> None:
        snapshot = SOURCE['snapshots_dir'] / f'{task.instance_id}.tgz'
        async with sem:
            try:
                row = await check_task(managers[arm], arm, task, gold_patches[task.instance_id], snapshot)
            except Exception as exc:  # keep the sweep alive; the row records the failure
                row = {'instance_id': task.instance_id, 'repo': task.repo, 'arm': arm, 'sound': False,
                       'gold_resolved': False, 'base_resolved': None, 'gold_error': f'exception: {exc}'}
        async with lock:
            rows.append(row)
            with OUT.open('a') as f:
                f.write(json.dumps(row) + '\n')
        log(f"{'SOUND  ' if row['sound'] else 'UNSOUND'} {arm:5} {task.instance_id} "
            f"collected={row.get('collected')} gold={row['gold_resolved']} base={row['base_resolved']} "
            f"{row.get('seconds', '?')}s")

    await asyncio.gather(*(worker(arm, tasks[task_id]) for arm, task_id in plan))
    per_repo: dict[tuple[str, str], list[int]] = {}
    for row in rows:
        counts = per_repo.setdefault((row['arm'], row['repo']), [0, 0])
        counts[1] += 1
        counts[0] += bool(row['sound'])
    for (arm, repo), (sound, total) in sorted(per_repo.items()):
        log(f'{arm} {repo}: {sound} / {total} sound')
    for arm in arms:
        arm_rows = [r for r in rows if r['arm'] == arm]
        log(f"total {arm}: {sum(bool(r['sound']) for r in arm_rows)} / {len(arm_rows)} sound")


asyncio.run(main())
log('done')
