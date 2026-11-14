"""Canonical text of the code blocks that the Kaggle kernels share for the fresh dev set.

The kernel scripts run on Kaggle as single files, so they cannot import this module. Each one carries a
copy of the blocks it needs, between the marker lines '# >>> devset:<name>' and '# <<< devset:<name>'.
The blocks are tested here; 'sync' rewrites the copies from this file and 'check' exits 1 when a copy
differs. Both exit 1 without writing when a kernel misses a block it must carry or carries a block twice.
Blocks use the standard library only and do nothing at import.

  shared: task source paths, checked unpacking of the snapshot bundle, the workspace path wrapper
  sweep:  the soundness sweep plan, failure labels, the environment report
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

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

FAILURE_PATTERNS = (
    (re.compile(r"No module named '([^']+)'"), 'module:{0}'),
    (re.compile(r"fixture '([^']+)' not found"), 'fixture:{0}'),
    (re.compile(r"cannot import name '([^']+)' from '([^']+)'"), 'import:{1}.{0}'),
)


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

REPO_ROOT = Path(__file__).resolve().parent.parent
# Each kernel with the blocks it must carry; any block a kernel carries, it carries exactly once.
KERNELS = {'notebooks/eval/eval.py': ('shared',), 'notebooks/soundness/soundness.py': ('shared', 'sweep')}
BLOCKS = ('shared', 'sweep')


def block_span(lines: list[str], name: str) -> tuple[int, int] | None:
    """Indexes of the start and end marker lines of a block, or None when the text has no such block."""
    start_marker, end_marker = f'# >>> devset:{name}', f'# <<< devset:{name}'
    stripped = [line.rstrip() for line in lines]
    if start_marker not in stripped:
        return None
    start = stripped.index(start_marker)
    if end_marker not in stripped[start + 1:]:
        raise ValueError(f'block {name} has no end marker {end_marker!r}')
    return start, stripped.index(end_marker, start + 1)


def block_of(text: str, name: str) -> str | None:
    """The lines between the markers of a block, or None when the text does not carry it."""
    lines = text.splitlines(keepends=True)
    span = block_span(lines, name)
    return None if span is None else ''.join(lines[span[0] + 1:span[1]])


def with_block(text: str, name: str, body: str) -> str:
    lines = text.splitlines(keepends=True)
    start, end = block_span(lines, name)
    return ''.join(lines[:start + 1]) + body + ''.join(lines[end:])


def marker_problems(root: Path) -> list[str]:
    """Kernels that miss a block they must carry or carry a block more than once, as '<kernel>: block ...'."""
    problems = []
    for kernel, required in KERNELS.items():
        lines = [line.rstrip() for line in (root / kernel).read_text().splitlines()]
        for name in BLOCKS:
            starts, ends = (lines.count(f'# {mark} devset:{name}') for mark in ('>>>', '<<<'))
            expected = (1,) if name in required else (0, 1)
            if starts != ends or starts not in expected:
                problems.append(f'{kernel}: block {name} has {starts} start and {ends} end markers, '
                                f'expected {" or ".join(map(str, expected))} of each')
    return problems


def stale_blocks(root: Path, write: bool) -> list[str]:
    """Carried blocks that differ from this file, as '<kernel>: <block>'; with write, rewrite them."""
    canonical = Path(__file__).read_text()
    stale = []
    for kernel in KERNELS:
        path = root / kernel
        text = path.read_text()
        updated = text
        for name in BLOCKS:
            copy = block_of(updated, name)
            if copy is not None and copy != block_of(canonical, name):
                stale.append(f'{kernel}: {name}')
                updated = with_block(updated, name, block_of(canonical, name))
        if write and updated != text:
            path.write_text(updated)
    return stale


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('sync', 'check'),
                        help='sync rewrites the carried blocks; check exits 1 when one differs or is missing')
    parser.add_argument('--root', type=Path, default=REPO_ROOT, help='repository root that holds the kernels')
    args = parser.parse_args(argv)
    problems = marker_problems(args.root)
    if problems:
        print('\n'.join(problems))
        return 1
    stale = stale_blocks(args.root, write=args.command == 'sync')
    for entry in stale:
        print(f'{"rewrote" if args.command == "sync" else "differs"} {entry}')
    if args.command == 'check' and stale:
        print('run: python tools/devset_kernel.py sync', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
