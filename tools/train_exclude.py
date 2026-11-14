"""Exclusion rule for training data and the list of the training pool.

  train_exclude.py packages
  train_exclude.py pool --upstream DIR --out data/train/pool.jsonl
  train_exclude.py check ROWS.jsonl

The rule keeps our validation tasks out of training: the 165 fresh tasks of data/fresh/manifest.json and their
repositories in both spellings, the 129 public competition tasks and their four repositories, and the former
names of renamed validation repositories. It blocks a row by repository, by project name (forks and renames), by
base commit, by (project, pull request number), by the added lines of a validation gold patch, and by a gold or
test patch that touches a blocked package directory (renames nobody listed); a row without a repository is never
accepted. The pool keeps only permissive licences and gold patches of at most 4 files and 8,000 characters.
The held-out lists are subsets of the 129 tasks, so they are covered without being opened.

packages writes data/train/blocked_packages.json from the member names (never the contents) of the snapshot
archives: every top-level directory and every src/<name> that holds an __init__.py, minus generic names. A
session whose tool argument paths lie in one of them is dropped (paths_reason).
pool needs that file. It applies the rule to the upstream parquet files, prints the count per clause and writes
the pool list and exclusion_report.json next to it. check applies it to any row file and exits 1 on a blocked row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tarfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / 'data' / 'fresh' / 'manifest.json'
COMPETITION = Path('/home/kreng/data/gemma4/tasks.jsonl')
GOLD = Path('/home/kreng/data/fresh/gold.jsonl')
SNAPSHOT_DIRS = (Path('/home/kreng/data/fresh/snapshots'), Path('/home/kreng/data/gemma4/snapshots'))
PACKAGES_FILE = REPO_ROOT / 'data' / 'train' / 'blocked_packages.json'
FORMER_NAMES = frozenset({'tiangolo/fastapi', 'willmcgugan/rich', 'kennethreitz/requests', 'requests/requests',
                          'slackapi/python-slackclient'})
PERMISSIVE = frozenset({'MIT', 'Apache-2.0', 'BSD-3-Clause', 'BSD-2-Clause', 'MIT-0', 'ISC', 'Unlicense'})
# Directory names that many unrelated repositories share; blocking them would drop sessions for no reason.
GENERIC_DIRS = frozenset({'tests', 'test', 'docs', 'benchmarks', 'utils', 'example', 'examples', 'scripts', 'tools',
                          'google'})
POOL_FIELDS = ('instance_id', 'repo', 'base_commit', 'license')
PATCH_PATH = re.compile(r'^(?:diff --git a/(\S+) b/(\S+)|--- a/(\S+)|\+\+\+ b/(\S+))')


@dataclass(frozen=True)
class Blocks:
    repos: frozenset[str]
    projects: frozenset[str]
    commits: frozenset[str]
    pulls: frozenset[tuple[str, int]]
    gold: frozenset[frozenset[str]]
    packages: frozenset[str]


def project(repo: str) -> str:
    return repo.lower().rsplit('/', 1)[-1]


def pull_number(instance_id: str) -> int | None:
    match = re.search(r'[-_](\d+)$', instance_id or '')
    return int(match.group(1)) if match else None


def added_lines(patch: str) -> frozenset[str]:
    return frozenset(line[1:].strip() for line in patch.splitlines()
                     if line.startswith('+') and not line.startswith('+++') and line[1:].strip())


def patch_paths(patch: str) -> list[str]:
    return [path for line in patch.splitlines() if (match := PATCH_PATH.match(line))
            for path in match.groups() if path]


def build_blocks(manifest: dict, competition: list[dict], gold: dict[str, str],
                 packages: frozenset[str] = frozenset()) -> Blocks:
    fresh = [(instance_id, task[key].lower()) for instance_id, task in manifest['tasks'].items()
             for key in ('repo', 'canonical_repo') if task.get(key)]
    public = [(r['instance_id'], r['repo'].lower()) for r in competition]
    repos = frozenset(repo for _, repo in fresh + public) | FORMER_NAMES
    pulls = {(project(repo), pull_number(instance_id)) for instance_id, repo in fresh + public}
    commits = {task['base_commit'] for task in manifest['tasks'].values()} | {r['base_commit'] for r in competition}
    patches = [*gold.values(), *(r.get('patch') or '' for r in competition)]
    return Blocks(
        repos=repos,
        projects=frozenset(project(repo) for repo in repos),
        commits=frozenset(commits),
        pulls=frozenset(pair for pair in pulls if pair[1] is not None),
        # An empty set would match every patch that adds no line.
        gold=frozenset(lines for lines in map(added_lines, patches) if lines),
        packages=frozenset(packages),
    )


def row_reason(row: dict, blocks: Blocks) -> str | None:
    """Why a task row may not be trained on, or None. A row without a repository is never accepted."""
    repo = (row.get('repo') or '').lower()
    if '/' not in repo:
        return 'no-repo'
    if repo in blocks.repos:
        return 'repo'
    if project(repo) in blocks.projects:
        return 'project'
    if row.get('base_commit') in blocks.commits:
        return 'commit'
    if (project(repo), pull_number(row.get('instance_id', ''))) in blocks.pulls:
        return 'pull'
    if row.get('patch') and added_lines(row['patch']) in blocks.gold:
        return 'gold-equal'
    if paths_reason([path for key in ('patch', 'test_patch') for path in patch_paths(row.get(key) or '')], blocks):
        return 'patch-package'
    return None


def paths_reason(paths: list[str], blocks: Blocks) -> str | None:
    """A session that reads or writes inside a validation repository's package holds that code."""
    for raw in paths:
        path = raw.removeprefix('/workspace/').removeprefix('./')
        if any(path == package or path.startswith(package + '/') for package in blocks.packages):
            return 'package-path'
    return None


def pool_reason(row: dict, max_files: int = 4, max_chars: int = 8000) -> str | None:
    if row.get('license') not in PERMISSIVE:
        return 'licence'
    patch = row.get('patch') or ''
    files = sum(line.startswith('diff --git ') for line in patch.splitlines())
    if len(patch) > max_chars or files > max_files:
        return 'patch-size'
    return None


def split_rows(rows: list[dict], blocks: Blocks) -> tuple[list[dict], Counter]:
    """The block clauses run first, so each count is what that clause alone removes from the pool."""
    kept, reasons = [], Counter()
    for row in rows:
        reason = row_reason(row, blocks) or pool_reason(row)
        if reason is None:
            kept.append(row)
        else:
            reasons[reason] += 1
    return kept, reasons


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def load_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding='utf-8'))


def load_blocks(packages: frozenset[str] = frozenset()) -> Blocks:
    gold = {r['instance_id']: r['patch'] for r in read_jsonl(GOLD)}
    return build_blocks(load_manifest(), read_jsonl(COMPETITION), gold, packages)


def read_packages() -> frozenset[str]:
    if not PACKAGES_FILE.exists():
        return frozenset()
    return frozenset(json.loads(PACKAGES_FILE.read_text(encoding='utf-8'))['packages'])


def package_list(archives: list[list[str]]) -> tuple[list[str], list[str]]:
    """The package directories of the archives' member names, as (kept, dropped as generic)."""
    found = set().union(*map(package_dirs, archives))
    dropped = sorted(d for d in found if d.rsplit('/', 1)[-1] in GENERIC_DIRS)
    return sorted(found - set(dropped)), dropped


def package_dirs(names: list[str]) -> set[str]:
    found = set()
    for name in names:
        parts = name.removeprefix('./').split('/')
        if parts[-1] != '__init__.py':
            continue
        if len(parts) == 2:
            found.add(parts[0])
        elif len(parts) == 3 and parts[0] == 'src':
            found.add(f'src/{parts[1]}')
    return found


def load_upstream(directory: Path) -> tuple[list[dict], dict[str, str]]:
    """The rows of every parquet file in directory, and the sha256 of each file."""
    import pyarrow.parquet as pq

    rows, hashes = [], {}
    for path in sorted(directory.glob('*.parquet')):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows += pq.read_table(path, columns=[*POOL_FIELDS, 'patch', 'test_patch']).to_pylist()
    if not rows:
        raise SystemExit(f'no parquet rows in {directory}')
    return rows, hashes


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def cmd_packages(args: argparse.Namespace) -> None:
    names = []
    for directory in SNAPSHOT_DIRS:
        for path in sorted(directory.glob('*.tgz')):
            with tarfile.open(path) as archive:
                names.append([name for name in archive.getnames() if name.endswith('__init__.py')])
    if not names:
        raise SystemExit(f'no snapshot archives in {", ".join(map(str, SNAPSHOT_DIRS))}')
    archives = len(names)
    kept, dropped = package_list(names)
    write_json(PACKAGES_FILE, {'archives': archives, 'packages': kept, 'dropped_generic': dropped})
    print(f'{archives} archives, {len(kept)} package directories kept: {", ".join(kept)}')
    print(f'dropped as generic: {", ".join(dropped) or "none"}')
    print(f'wrote {PACKAGES_FILE}')


def cmd_pool(args: argparse.Namespace) -> None:
    manifest = load_manifest()
    rows, hashes = load_upstream(args.upstream)
    for name, sha in hashes.items():
        pinned = manifest.get('upstream', {}).get(f'{Path(name).stem}_sha256')
        if pinned is not None and pinned != sha:
            raise SystemExit(f'{name} is not the file the manifest pins (sha256 {sha[:12]}, pinned {pinned[:12]})')
    if not PACKAGES_FILE.exists():
        raise SystemExit(f'{PACKAGES_FILE} is missing; run the packages command first')
    blocks = load_blocks(read_packages())
    kept, reasons = split_rows(rows, blocks)
    repos = {r['repo'].lower() for r in kept}
    dropped = dict(sorted(reasons.items()))
    sizes = {name: len(getattr(blocks, name))
             for name in ('repos', 'projects', 'commits', 'pulls', 'gold', 'packages')}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(''.join(json.dumps({k: r[k] for k in POOL_FIELDS}) + '\n' for r in kept), encoding='utf-8')
    write_json(args.out.parent / 'exclusion_report.json', {
        'upstream_revision': manifest.get('upstream', {}).get('revision'),
        'upstream_sha256': hashes,
        'rows': len(rows),
        'kept': len(kept),
        'repositories': len(repos),
        'dropped': dropped,
        'block_sizes': sizes,
        'licences': sorted(PERMISSIVE),
        'max_files': 4,
        'max_chars': 8000,
    })
    print(f'block lists: {sizes}')
    print(f'{len(rows)} rows, kept {len(kept)} in {len(repos)} repositories; dropped: {dropped}')
    print(f'wrote {args.out} and {args.out.parent / "exclusion_report.json"}')


def cmd_check(args: argparse.Namespace) -> None:
    rows = read_jsonl(args.rows)
    blocks = load_blocks(read_packages())
    reasons = Counter()
    for row in rows:
        reason = row_reason(row, blocks) or pool_reason(row)
        if reason is None and 'paths' in row:
            reason = paths_reason(row['paths'], blocks)
        if reason is not None:
            reasons[reason] += 1
            print(f'blocked {row.get("instance_id")}: {reason}')
    print(f'{len(rows)} rows, {sum(reasons.values())} blocked: {dict(sorted(reasons.items()))}')
    if reasons:
        sys.exit(1)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    sub.add_parser('packages', help='write the blocked package list from the snapshot archives')
    pool = sub.add_parser('pool', help='apply the rule to the upstream parquet files and write the pool list')
    pool.add_argument('--upstream', type=Path, required=True)
    pool.add_argument('--out', type=Path, default=REPO_ROOT / 'data' / 'train' / 'pool.jsonl')
    check = sub.add_parser('check', help='exit 1 if any row of a JSON lines file is blocked')
    check.add_argument('rows', type=Path)
    args = ap.parse_args(argv)
    {'packages': cmd_packages, 'pool': cmd_pool, 'check': cmd_check}[args.command](args)


if __name__ == '__main__':
    main()
