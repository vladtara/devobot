"""Build the fresh dev set: snapshots, task files, gold file, bundle, manifest and notice.

The 165 tasks of the public soundness dataset come from repositories other than the ones the agent
was tuned on. Their snapshots in that dataset are `git archive` tarballs without `.git`, so the
harness cannot tag a baseline or collect an agent patch from them. This tool fetches each base commit
from GitHub, checks commit and tree against the dataset manifest, and packs a work tree with `.git`
and the agent identity in the organizers' form. It writes two task files with the eight competition
fields and an empty patch (pull request text or issue text as the statement), keeps the gold patches
apart, and checks first that the task rows equal the pinned upstream parquet files.

`pool` does the same for the training pool of tools/train_exclude.py, which has no third-party manifest: it
fetches each base commit from the repository the pool names, refuses any other commit, records the tree it got
and takes every row from the upstream parquet files that the exclusion report pins. A task whose fetch fails
is listed under `skipped` in the manifest and left out of every other file.

The dataset folder is read as data only. No repository code is run and no submodule is fetched.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

GIT_ENV = {
    'HOME': '/nonexistent',
    'GIT_CONFIG_NOSYSTEM': '1',
    'GIT_CONFIG_GLOBAL': '/dev/null',
    'GIT_TERMINAL_PROMPT': '0',
    'LC_ALL': 'C',
    # Without an identity git writes the login and host name of this machine into the reflog.
    'GIT_AUTHOR_NAME': 'Agent',
    'GIT_COMMITTER_NAME': 'Agent',
    'GIT_AUTHOR_EMAIL': 'agent@eval',
    'GIT_COMMITTER_EMAIL': 'agent@eval',
}
FETCH_PAUSES = (2, 5, 8)
TAR_MTIME = '2026-01-01 00:00:00'
TASK_FIELDS = ('instance_id', 'repo', 'base_commit', 'patch', 'test_patch', 'problem_statement', 'hints_text',
               'created_at')
COMPARED_FIELDS = ('base_commit', 'patch', 'test_patch', 'problem_statement', 'created_at', 'FAIL_TO_PASS',
                   'PASS_TO_PASS')
UPSTREAM_COLUMNS = ['instance_id', 'repo', *COMPARED_FIELDS, 'pr_description']
UPSTREAM_SPLITS = ('train', 'test')
KAGGLE_DATASET = 'dmitriigluzdov/gemma-4-task-soundness-and-local-results'
GITHUB_URL = 'https://github.com/{}.git'
HEX40 = re.compile(r'[0-9a-f]{40}')
SAFE_NAME = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.-]*')


class BuildError(Exception):
    pass


def git(*args: str, cwd: Path | None = None, data: bytes | None = None) -> bytes:
    """Run git without any user or system config, so the host's settings cannot change a snapshot."""
    proc = subprocess.run(['git', *args], cwd=cwd, input=data, capture_output=True, env={**os.environ, **GIT_ENV})
    if proc.returncode != 0:
        raise BuildError(f'git {" ".join(args)} exited {proc.returncode}: {proc.stderr.decode(errors="replace").strip()}')
    return proc.stdout


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def fetch(work: Path, url: str, commit: str) -> None:
    for pause in (*FETCH_PAUSES, None):
        try:
            git('-C', str(work), 'fetch', '--quiet', '--depth=1', '--end-of-options', url, commit)
            return
        except BuildError:
            if pause is None:
                raise
            time.sleep(pause)


def pack(work: Path, dest: Path) -> None:
    tar = subprocess.Popen(['tar', '--sort=name', f'--mtime={TAR_MTIME}', '--owner=0', '--group=0', '--numeric-owner',
                            '-cf', '-', '-C', str(work), '.'], stdout=subprocess.PIPE, env={**os.environ, 'LC_ALL': 'C'})
    with open(dest, 'wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, compresslevel=6, mtime=0) as gz:
        shutil.copyfileobj(tar.stdout, gz, 1 << 20)
    if tar.wait() != 0:
        raise BuildError(f'tar exited {tar.returncode} for {work}')


def build_snapshot(url: str, base_commit: str, tree: str | None, dest: Path, work_root: Path) -> dict:
    """Shallow-fetch the base commit, check commit, tree and a clean status, and pack the work tree with .git.

    With tree None there is no tree to compare with, and the result records the one that came.
    """
    work_root.mkdir(parents=True, exist_ok=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=dest.name + '.', dir=work_root))
    partial = dest.with_name(dest.name + '.part')
    try:
        git('init', '--quiet', '--initial-branch=main', str(work))
        fetch(work, url, base_commit)
        git('-C', str(work), 'update-ref', 'refs/heads/main', 'FETCH_HEAD')
        git('-C', str(work), 'reset', '--quiet', '--hard', 'main')
        head = git('-C', str(work), 'rev-parse', 'HEAD').decode().strip()
        if head != base_commit:
            raise BuildError(f'{url}: HEAD is {head}, expected base commit {base_commit}')
        got_tree = git('-C', str(work), 'rev-parse', 'HEAD^{tree}').decode().strip()
        if tree is not None and got_tree != tree:
            raise BuildError(f'{url}: tree of {base_commit} is {got_tree}, expected tree {tree}')
        status = git('-C', str(work), 'status', '--porcelain')
        if status:
            raise BuildError(f'{url}: status not clean after checkout: {status.decode(errors="replace")[:200]}')
        git('-C', str(work), 'config', 'user.email', 'agent@eval')
        git('-C', str(work), 'config', 'user.name', 'Agent')
        files = len(git('-C', str(work), 'ls-files', '-z').split(b'\0')) - 1
        has_src_dir = (work / 'src').is_dir()
        (work / '.git' / 'FETCH_HEAD').unlink(missing_ok=True)
        shutil.rmtree(work / '.git' / 'hooks', ignore_errors=True)
        shutil.rmtree(work / '.git' / 'logs', ignore_errors=True)
        pack(work, partial)
        partial.replace(dest)
    except BaseException:
        partial.unlink(missing_ok=True)
        dest.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {'snapshot_sha256': sha256_file(dest), 'snapshot_bytes': dest.stat().st_size, 'files': files,
            'has_src_dir': has_src_dir, 'tree': got_tree}


def pr_statement(pr_description: str) -> str:
    """The competition statement is the pull request title, a blank line and the body; upstream has one newline."""
    title, sep, body = pr_description.partition('\n')
    return f'{title}\n\n{body}' if sep else pr_description


def task_record(row: dict, statement: str) -> dict:
    """The eight fields of a competition task, with no gold patch: the harness only fills an empty patch from its own secret."""
    rec = {k: row[k] for k in TASK_FIELDS}
    rec['patch'] = ''
    rec['problem_statement'] = statement
    return rec


def touches_async(patch: str) -> bool:
    return any(line.startswith(('+', '-', '@@')) and 'async def' in line for line in patch.splitlines())


def differing_rows(tasks: list[dict], upstream: dict[str, dict]) -> list[str]:
    """Ids whose content differs from the upstream row, or that upstream lacks. Repo names differ there in case only."""
    out = []
    for row in tasks:
        up = upstream.get(row['instance_id'])
        if (up is None or up['repo'].lower() != row['repo'].lower()
                or any(list(up[k]) != list(row[k]) if k.endswith('_PASS') else up[k] != row[k]
                       for k in COMPARED_FIELDS)):
            out.append(row['instance_id'])
    return out


def make_bundle(snapshots: Path, dest: Path, ids: list[str] | None = None) -> str:
    """One plain tar of the .tgz files under their bare names; the members are compressed already.

    With `ids` it holds exactly those snapshots, so a folder left over from a larger build adds nothing.
    """
    paths = sorted(snapshots.glob('*.tgz')) if ids is None else [snapshots / f'{i}.tgz' for i in sorted(ids)]
    partial = dest.with_name(dest.name + '.part')
    with tarfile.open(partial, 'w', format=tarfile.GNU_FORMAT) as tar:
        for path in paths:
            info = tarfile.TarInfo(path.name)
            info.size = path.stat().st_size
            info.mode = 0o644
            info.mtime = 0
            with open(path, 'rb') as f:
                tar.addfile(info, f)
    partial.replace(dest)
    return sha256_file(dest)


def load_upstream(upstream_dir: Path) -> dict[str, dict]:
    rows = {}
    for split in UPSTREAM_SPLITS:
        for row in pq.read_table(upstream_dir / f'{split}.parquet', columns=UPSTREAM_COLUMNS).to_pylist():
            rows[row['instance_id']] = row
    return rows


def provenance_problems(sources: dict, upstream_dir: Path, tasks: list[dict], upstream: dict[str, dict]) -> list[str]:
    problems = []
    for src in sources['dataset_sources']:
        got = sha256_file(upstream_dir / f'{src["split"]}.parquet')
        if got != src['sha256']:
            problems.append(f'{src["split"]}.parquet has sha256 {got}, the dataset records {src["sha256"]}')
    problems += [f'{i}: differs from the upstream row' for i in differing_rows(tasks, upstream)]
    return problems


def format_problems(tasks: list[dict], meta: dict[str, dict]) -> list[str]:
    """Values of the third-party manifest become git arguments and file names, so each must have its plain form."""
    problems = []
    for task in tasks:
        task_id = task['instance_id']
        m = meta.get(task_id)
        if not SAFE_NAME.fullmatch(task_id):
            problems.append(f'{task_id!r}: instance_id is not a plain file name')
        if m is None:
            problems.append(f'{task_id}: missing from the task manifest')
            continue
        for key in ('base_commit', 'original_tree'):
            if not HEX40.fullmatch(str(m.get(key))):
                problems.append(f'{task_id}: {key} {m.get(key)!r} is not 40 hex digits')
        parts = str(m.get('canonical_repo')).split('/')
        if len(parts) != 2 or not all(SAFE_NAME.fullmatch(p) for p in parts):
            problems.append(f'{task_id}: canonical_repo {m.get("canonical_repo")!r} is not owner/name')
    return problems


def commit_problems(tasks: list[dict], meta: dict[str, dict], upstream: dict[str, dict]) -> list[str]:
    """The snapshot is built at the manifest's commit, and the rows were checked at the upstream commit."""
    problems = []
    for task in tasks:
        task_id = task['instance_id']
        built_at, checked_at = meta[task_id]['base_commit'], upstream.get(task_id, {}).get('base_commit')
        if built_at != checked_at:
            problems.append(f'{task_id}: manifest base_commit {built_at} differs from the upstream {checked_at}')
    return problems


def tasks_word(count: int) -> str:
    return f'{count} task' + ('' if count == 1 else 's')


def id_set_problems(ids: set[str], folders: list[Path]) -> list[str]:
    """A build into a folder that holds another id set would leave files that describe different tasks."""
    problems = []
    for folder in folders:
        path = folder / 'manifest.json'
        if path.is_file():
            described = json.loads(path.read_text())
            present = set(described['tasks']) | set(described.get('skipped', {}))
            if present != ids:
                problems.append(f'{path} describes {tasks_word(len(present))}, this run builds a different set of '
                                f'{tasks_word(len(ids))}; pass --replace to overwrite it')
    return problems


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')


def repository_lines(manifest: dict) -> list[str]:
    repos: dict[str, dict] = {}
    for task in manifest['tasks'].values():
        entry = repos.setdefault(task['repo'], {'canonical': task['canonical_repo'], 'licenses': set(), 'tasks': 0})
        entry['licenses'].add(task['license'])
        entry['tasks'] += 1
    lines = []
    for repo in sorted(repos):
        entry = repos[repo]
        name = repo if entry['canonical'] == repo else f'{repo} (now {entry["canonical"]})'
        lines.append(f'- {name}: {", ".join(sorted(entry["licenses"]))}, {tasks_word(entry["tasks"])}')
    return lines


def notice_text(manifest: dict, revision: str) -> str:
    lines = [
        '# Notice',
        '',
        'This data set is derived from two sources.',
        '',
        f'- The Kaggle dataset `{KAGGLE_DATASET}` (CC BY 4.0): the choice of the sound tasks, their issue '
        'statements, base commits, trees, repository licences and canonical repository names.',
        '- The collection `whitecircle/swe-rebench-v2-clean-python-tasks` on Hugging Face at revision '
        f'`{revision}` (CC-BY-4.0, derived from SWE-rebench V2): the task rows, including the pull request '
        'descriptions.',
        '',
        'The snapshots hold source code of these repositories at the base commits, under their own licences:',
        '',
        *repository_lines(manifest),
        '',
        'Changes we made:',
        '',
        '- Snapshots rebuilt from GitHub at the base commits as a work tree with `.git` (one shallow commit, '
        'the agent identity in `.git/config`), instead of `git archive` tarballs. Commit and tree are checked '
        'against the dataset manifest.',
        '- `tasks_pr.jsonl` takes its statements from the upstream `pr_description` (title, a blank line, the '
        'body); `tasks_issue.jsonl` keeps the issue texts.',
        '- Gold patches are kept apart in `gold.jsonl`; both task files carry an empty `patch`. `FAIL_TO_PASS` '
        'and `PASS_TO_PASS` are left out of the task files.',
        '',
    ]
    return '\n'.join(lines)


def build_all(args: argparse.Namespace) -> int:
    sources = json.loads((args.bundle / 'validation_sources.json').read_text())
    tasks = [json.loads(line) for line in (args.bundle / 'validation_tasks.jsonl').read_text().splitlines() if line]
    if args.task_id:
        unknown = set(args.task_id) - {t['instance_id'] for t in tasks}
        if unknown:
            print(f'PROBLEM: unknown task ids: {", ".join(sorted(unknown))}')
            return 1
        wanted = set(args.task_id)
        tasks = [t for t in tasks if t['instance_id'] in wanted]
    meta = sources['task_manifest']
    problems = format_problems(tasks, meta)
    if not problems and not args.replace:
        problems = id_set_problems({t['instance_id'] for t in tasks},
                                   [f for f in (args.out, args.versioned) if f is not None])
    if not problems:
        upstream = load_upstream(args.upstream)
        problems = provenance_problems(sources, args.upstream, tasks, upstream) + commit_problems(tasks, meta, upstream)
    for p in problems:
        print(f'PROBLEM: {p}')
    if problems:
        return 1
    snapshots = args.out / 'snapshots'
    work_root = args.out / 'work'

    def one(task: dict) -> dict:
        m = meta[task['instance_id']]
        return build_snapshot(f'https://github.com/{m["canonical_repo"]}.git', m['base_commit'], m['original_tree'],
                              snapshots / f'{task["instance_id"]}.tgz', work_root)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {t['instance_id']: pool.submit(one, t) for t in tasks}
    built, failed = {}, []
    for task_id, future in futures.items():
        try:
            built[task_id] = future.result()
        except BuildError as exc:
            failed.append(f'{task_id}: {exc}')
    shutil.rmtree(work_root, ignore_errors=True)
    for f in failed:
        print(f'PROBLEM: {f}')
    if failed:
        return 1

    statements = {t['instance_id']: pr_statement(upstream[t['instance_id']]['pr_description']) for t in tasks}
    pr_records = [task_record(t, statements[t['instance_id']]) for t in tasks]
    write_jsonl(args.out / 'tasks_pr.jsonl', pr_records)
    write_jsonl(args.out / 'tasks_issue.jsonl', [task_record(t, t['problem_statement']) for t in tasks])
    write_jsonl(args.out / 'gold.jsonl', [{'instance_id': t['instance_id'], 'patch': t['patch']} for t in tasks])
    write_jsonl(args.out / 'tasks_local.jsonl', [{**r, 'patch': t['patch']} for r, t in zip(pr_records, tasks)])
    bundle = args.out / 'snapshots.bundle'
    bundle_sha = make_bundle(snapshots, bundle, [t['instance_id'] for t in tasks])

    by_split = {s['split']: s for s in sources['dataset_sources']}
    revision = by_split['train']['revision']
    manifest = {
        'bundle': {'file': bundle.name, 'sha256': bundle_sha, 'bytes': bundle.stat().st_size},
        'files': {name: {'sha256': sha256_file(args.out / name)} for name in ('tasks_pr.jsonl', 'tasks_issue.jsonl')},
        'upstream': {'revision': revision, 'train_sha256': by_split['train']['sha256'],
                     'test_sha256': by_split['test']['sha256']},
        'tasks': {},
    }
    for t in tasks:
        task_id = t['instance_id']
        m, info = meta[task_id], built[task_id]
        manifest['tasks'][task_id] = {
            'repo': t['repo'], 'canonical_repo': m['canonical_repo'], 'base_commit': m['base_commit'],
            'tree': m['original_tree'], 'license': m['license'], 'snapshot_sha256': info['snapshot_sha256'],
            'snapshot_bytes': info['snapshot_bytes'], 'has_src_dir': info['has_src_dir'],
            'gold_async': touches_async(t['patch']), 'pr_chars': len(statements[task_id]),
        }
    manifest_text = json.dumps(manifest, indent=2) + '\n'
    notice = notice_text(manifest, revision)
    for folder in (args.out, args.versioned):
        if folder is None:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'manifest.json').write_text(manifest_text, encoding='utf-8')
        (folder / 'NOTICE.md').write_text(notice, encoding='utf-8')
    src_count = sum(info['has_src_dir'] for info in built.values())
    print(f'{src_count} of {len(built)} snapshots have a top-level src directory; '
          f'bundle {bundle.stat().st_size} bytes, sha256 {bundle_sha}')
    print(f'{len(built)} snapshots, {len(built)} commits and trees equal to the manifest, '
          f'{len(differing_rows(tasks, upstream))} differing rows')
    return 0


def pool_problems(pool: list[dict], upstream: dict[str, dict]) -> list[str]:
    """Pool values become git arguments, URLs and file names; the rows must be the upstream rows they name."""
    problems = []
    seen = set()
    for row in pool:
        task_id = str(row.get('instance_id'))
        if not SAFE_NAME.fullmatch(task_id):
            problems.append(f'{task_id!r}: instance_id is not a plain file name')
        if task_id in seen:
            problems.append(f'{task_id}: listed twice')
        seen.add(task_id)
        if not HEX40.fullmatch(str(row.get('base_commit'))):
            problems.append(f'{task_id}: base_commit {row.get("base_commit")!r} is not 40 hex digits')
        parts = str(row.get('repo')).split('/')
        if len(parts) != 2 or not all(SAFE_NAME.fullmatch(p) for p in parts):
            problems.append(f'{task_id}: repo {row.get("repo")!r} is not owner/name')
        up = upstream.get(task_id)
        if up is None:
            problems.append(f'{task_id}: not in the upstream files')
        elif (up['repo'], up['base_commit']) != (row.get('repo'), row.get('base_commit')):
            problems.append(f'{task_id}: repo or base_commit differs from the upstream row')
    return problems


def pinned_problems(report: dict, upstream_dir: Path) -> list[str]:
    """The upstream files must be the ones tools/train_exclude.py drew the pool from."""
    problems = []
    for split in UPSTREAM_SPLITS:
        name = f'{split}.parquet'
        got, pinned = sha256_file(upstream_dir / name), report.get('upstream_sha256', {}).get(name)
        if got != pinned:
            problems.append(f'{name} has sha256 {got}, the exclusion report pins {pinned}')
    return problems


def skip_reason(exc: BuildError, out: Path) -> str:
    # The git command line names the work folder, and the manifest goes to Kaggle without local paths.
    return str(exc).replace(str(out), '<out>').replace(str(Path.home()), '~')[:500]


def pool_notice_text(manifest: dict, revision: str) -> str:
    return '\n'.join([
        '# Notice',
        '',
        'This data set is derived from the collection `whitecircle/swe-rebench-v2-clean-python-tasks` on Hugging '
        f'Face at revision `{revision}` (CC-BY-4.0, derived from SWE-rebench V2): the task rows, including the '
        'pull request descriptions, of the tasks in the training pool.',
        '',
        'The snapshots hold source code of these repositories at the base commits, under their own licences:',
        '',
        *repository_lines(manifest),
        '',
        'Changes we made:',
        '',
        '- Snapshots built from GitHub at the base commits as a work tree with `.git` (one shallow commit, the '
        'agent identity in `.git/config`). The commit is checked against the base commit of the task row; the '
        'tree is recorded as fetched.',
        '- `tasks_pr.jsonl` takes its statements from the upstream `pr_description` (title, a blank line, the '
        'body); `tasks_issue.jsonl` keeps the upstream `problem_statement`.',
        '- Gold patches are kept apart in `gold.jsonl`; both task files carry an empty `patch`. `FAIL_TO_PASS` '
        'and `PASS_TO_PASS` are left out of the task files.',
        '- Tasks whose base commit could not be fetched are left out and listed under `skipped` in `manifest.json`.',
        '',
    ])


def build_pool(args: argparse.Namespace) -> int:
    pool = [json.loads(line) for line in args.ids.read_text().splitlines() if line.strip()]
    report_path = args.ids.with_name('exclusion_report.json')
    if not report_path.is_file():
        print(f'PROBLEM: {report_path} is missing; it pins the upstream files the pool was drawn from')
        return 1
    report = json.loads(report_path.read_text())
    upstream = load_upstream(args.upstream)
    problems = pinned_problems(report, args.upstream) + pool_problems(pool, upstream)
    if not problems and not args.replace:
        problems = id_set_problems({r['instance_id'] for r in pool},
                                   [f for f in (args.out, args.versioned) if f is not None])
    for p in problems:
        print(f'PROBLEM: {p}')
    if problems:
        return 1
    snapshots = args.out / 'snapshots'
    work_root = args.out / 'work'

    def one(row: dict) -> dict:
        return build_snapshot(GITHUB_URL.format(row['repo']), row['base_commit'], None,
                              snapshots / f'{row["instance_id"]}.tgz', work_root)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {r['instance_id']: executor.submit(one, r) for r in pool}
    built, skipped = {}, {}
    for task_id, future in futures.items():
        try:
            built[task_id] = future.result()
        except BuildError as exc:
            skipped[task_id] = skip_reason(exc, args.out)
    shutil.rmtree(work_root, ignore_errors=True)
    for task_id, reason in skipped.items():
        print(f'SKIPPED: {task_id}: {reason}')
    if not built:
        print('PROBLEM: no snapshot was built; nothing written')
        return 1

    rows = [{**upstream[r['instance_id']], 'hints_text': ''} for r in pool if r['instance_id'] in built]
    licences = {r['instance_id']: r['license'] for r in pool}
    statements = {r['instance_id']: pr_statement(r['pr_description']) for r in rows}
    pr_records = [task_record(r, statements[r['instance_id']]) for r in rows]
    write_jsonl(args.out / 'tasks_pr.jsonl', pr_records)
    write_jsonl(args.out / 'tasks_issue.jsonl', [task_record(r, r['problem_statement']) for r in rows])
    write_jsonl(args.out / 'gold.jsonl', [{'instance_id': r['instance_id'], 'patch': r['patch']} for r in rows])
    write_jsonl(args.out / 'tasks_local.jsonl', [{**rec, 'patch': r['patch']} for rec, r in zip(pr_records, rows)])
    bundle = args.out / 'snapshots.bundle'
    bundle_sha = make_bundle(snapshots, bundle, list(built))

    manifest = {
        'bundle': {'file': bundle.name, 'sha256': bundle_sha, 'bytes': bundle.stat().st_size},
        'files': {name: {'sha256': sha256_file(args.out / name)} for name in ('tasks_pr.jsonl', 'tasks_issue.jsonl')},
        'upstream': {'revision': report.get('upstream_revision'),
                     **{f'{s}_sha256': sha256_file(args.upstream / f'{s}.parquet') for s in UPSTREAM_SPLITS}},
        'tasks': {},
        'skipped': skipped,
    }
    for r in rows:
        task_id, info = r['instance_id'], built[r['instance_id']]
        manifest['tasks'][task_id] = {
            'repo': r['repo'], 'canonical_repo': r['repo'], 'base_commit': r['base_commit'], 'tree': info['tree'],
            'license': licences[task_id], 'snapshot_sha256': info['snapshot_sha256'],
            'snapshot_bytes': info['snapshot_bytes'], 'has_src_dir': info['has_src_dir'],
            'gold_async': touches_async(r['patch']), 'pr_chars': len(statements[task_id]),
        }
    manifest_text = json.dumps(manifest, indent=2) + '\n'
    notice = pool_notice_text(manifest, str(report.get('upstream_revision')))
    for folder in (args.out, args.versioned):
        if folder is None:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'manifest.json').write_text(manifest_text, encoding='utf-8')
        (folder / 'NOTICE.md').write_text(notice, encoding='utf-8')
    src_count = sum(info['has_src_dir'] for info in built.values())
    print(f'{len(built)} snapshots at their base commits, {len(skipped)} skipped, '
          f'{len({r["repo"] for r in rows})} repositories; {src_count} have a top-level src directory')
    print(f'bundle {bundle.stat().st_size} bytes, sha256 {bundle_sha}')
    return 0


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    run = sub.add_parser('all', help='check provenance, then build snapshots, task files, bundle, manifest, notice')
    run.add_argument('--bundle', type=Path, required=True,
                     help='folder of the soundness dataset (validation_tasks.jsonl, validation_sources.json)')
    run.add_argument('--upstream', type=Path, required=True, help='folder holding train.parquet and test.parquet')
    run.add_argument('--out', type=Path, required=True, help='output folder for the large files')
    run.add_argument('--versioned', type=Path, default=None, help='folder that gets copies of manifest.json and NOTICE.md')
    run.add_argument('--workers', type=int, default=4)
    run.add_argument('--task-id', action='append', default=[], help='build only this task (repeatable)')
    run.add_argument('--replace', action='store_true',
                     help='overwrite a build in --out or --versioned whose manifest holds another id set')
    run.set_defaults(fn=build_all)
    pool = sub.add_parser('pool', help='build snapshots, task files, bundle, manifest and notice of the training pool')
    pool.add_argument('--ids', type=Path, required=True,
                      help='pool list of tools/train_exclude.py; exclusion_report.json beside it pins the upstream')
    pool.add_argument('--upstream', type=Path, required=True, help='folder holding train.parquet and test.parquet')
    pool.add_argument('--out', type=Path, required=True, help='output folder for the large files')
    pool.add_argument('--versioned', type=Path, default=None,
                      help='folder that gets copies of manifest.json and NOTICE.md')
    pool.add_argument('--workers', type=int, default=4)
    pool.add_argument('--replace', action='store_true',
                      help='overwrite a build in --out or --versioned whose manifest holds another id set')
    pool.set_defaults(fn=build_pool)
    args = ap.parse_args(argv)
    sys.exit(args.fn(args))


if __name__ == '__main__':
    main()
