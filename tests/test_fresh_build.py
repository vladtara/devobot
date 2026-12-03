import getpass
import json
import socket
import subprocess
import tarfile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import fresh_build as fb

ROW = {'instance_id': 'a__b-1', 'repo': 'a/b', 'base_commit': 'c' * 40, 'patch': 'diff --git a/x b/x\n',
       'test_patch': 'diff --git a/t b/t\n', 'problem_statement': 'issue text', 'hints_text': '',
       'created_at': '2024-01-02 03:04:05', 'FAIL_TO_PASS': ['t::a'], 'PASS_TO_PASS': []}


def make_origin(path):
    """A one-commit repository with a src layout; returns (commit, tree)."""
    (path / 'src' / 'pkg').mkdir(parents=True)
    (path / 'src' / 'pkg' / '__init__.py').write_text('X = 1\n')
    fb.git('init', '--quiet', '--initial-branch=main', '.', cwd=path)
    fb.git('-c', 'user.email=t@t', '-c', 'user.name=t', 'add', '-A', cwd=path)
    fb.git('-c', 'user.email=t@t', '-c', 'user.name=t', 'commit', '-q', '-m', 'base', cwd=path)
    return (fb.git('rev-parse', 'HEAD', cwd=path).decode().strip(),
            fb.git('rev-parse', 'HEAD^{tree}', cwd=path).decode().strip())


def test_task_record_has_the_eight_competition_fields_and_no_gold():
    rec = fb.task_record(ROW, 'pr text')
    assert sorted(rec) == ['base_commit', 'created_at', 'hints_text', 'instance_id', 'patch',
                           'problem_statement', 'repo', 'test_patch']
    assert rec['patch'] == '' and rec['problem_statement'] == 'pr text'
    assert rec['test_patch'] == ROW['test_patch']


def test_pr_statement_is_title_blank_line_body():
    assert fb.pr_statement('Title\nBody line\r\nmore') == 'Title\n\nBody line\r\nmore'
    assert fb.pr_statement('Only title') == 'Only title'


@pytest.mark.parametrize('patch, expected', [
    ('@@ -1,2 +1,2 @@ async def f():\n-    a\n+    b\n', True),
    ('@@ -1 +1 @@\n-def f():\n+async def f():\n', True),
    ('@@ -1 +1 @@ def f():\n-    a\n+    b\n', False),
])
def test_touches_async(patch, expected):
    assert fb.touches_async(patch) is expected


def test_differing_rows_names_a_changed_patch():
    upstream = {'a__b-1': {**ROW, 'patch': 'other'}}
    assert fb.differing_rows([ROW], upstream) == ['a__b-1']
    assert fb.differing_rows([ROW], {'a__b-1': dict(ROW)}) == []


def test_snapshot_is_a_work_tree_with_git_and_the_identity(tmp_path):
    (tmp_path / 'origin').mkdir()
    commit, tree = make_origin(tmp_path / 'origin')
    dest = tmp_path / 'out' / 'a__b-1.tgz'
    info = fb.build_snapshot(str(tmp_path / 'origin'), commit, tree, dest, tmp_path / 'work')
    with tarfile.open(dest) as tar:
        names = tar.getnames()
        config = tar.extractfile('./.git/config').read().decode()
    assert './src/pkg/__init__.py' in names and './.git/HEAD' in names
    assert 'email = agent@eval' in config and 'name = Agent' in config
    assert info['has_src_dir'] is True and info['snapshot_bytes'] == dest.stat().st_size
    (tmp_path / 'x').mkdir()
    subprocess.run(['tar', '-xzf', str(dest), '-C', str(tmp_path / 'x')], check=True)
    assert fb.git('status', '--porcelain', cwd=tmp_path / 'x') == b''
    assert fb.git('rev-parse', 'HEAD', cwd=tmp_path / 'x').decode().strip() == commit


def test_snapshot_with_a_wrong_tree_is_refused_and_leaves_no_file(tmp_path):
    (tmp_path / 'origin').mkdir()
    commit, _ = make_origin(tmp_path / 'origin')
    dest = tmp_path / 'out' / 'a__b-1.tgz'
    with pytest.raises(fb.BuildError, match='tree'):
        fb.build_snapshot(str(tmp_path / 'origin'), commit, '0' * 40, dest, tmp_path / 'work')
    assert not dest.exists()


def test_bundle_holds_each_snapshot_under_its_file_name(tmp_path):
    snaps = tmp_path / 'snapshots'
    snaps.mkdir()
    (snaps / 'a__b-1.tgz').write_bytes(b'one')
    digest = fb.make_bundle(snaps, tmp_path / 'snapshots.bundle')
    with tarfile.open(tmp_path / 'snapshots.bundle') as tar:
        assert tar.getnames() == ['a__b-1.tgz']
    assert len(digest) == 64


def test_a_missing_commit_is_retried_then_refused_and_leaves_no_file(tmp_path, monkeypatch):
    pauses = []
    monkeypatch.setattr(fb.time, 'sleep', pauses.append)
    (tmp_path / 'origin').mkdir()
    _, tree = make_origin(tmp_path / 'origin')
    dest = tmp_path / 'out' / 'a__b-1.tgz'
    with pytest.raises(fb.BuildError, match='fetch'):
        fb.build_snapshot(str(tmp_path / 'origin'), 'd' * 40, tree, dest, tmp_path / 'work')
    assert pauses == [2, 5, 8]
    assert not dest.exists() and list((tmp_path / 'work').iterdir()) == []


def test_provenance_refuses_a_parquet_file_with_another_hash(tmp_path):
    (tmp_path / 'train.parquet').write_bytes(b'changed')
    sources = {'dataset_sources': [{'split': 'train', 'sha256': '0' * 64}]}
    problems = fb.provenance_problems(sources, tmp_path, [ROW], {'a__b-1': dict(ROW)})
    assert len(problems) == 1 and 'train.parquet' in problems[0]


def test_notice_names_the_sources_and_each_repository_licence():
    manifest = {'tasks': {'a__b-1': {'repo': 'a/b', 'canonical_repo': 'c/b', 'license': 'MIT'}}}
    text = fb.notice_text(manifest, 'r' * 40)
    assert fb.KAGGLE_DATASET in text and 'r' * 40 in text
    assert '- a/b (now c/b): MIT, 1 task\n' in text


def test_snapshot_holds_no_reflog_and_no_local_login_or_host_name(tmp_path):
    (tmp_path / 'origin').mkdir()
    commit, tree = make_origin(tmp_path / 'origin')
    dest = tmp_path / 'out' / 'a__b-1.tgz'
    fb.build_snapshot(str(tmp_path / 'origin'), commit, tree, dest, tmp_path / 'work')
    local = [n.encode() for n in (getpass.getuser(), socket.gethostname()) if len(n) >= 3]
    with tarfile.open(dest) as tar:
        members = tar.getmembers()
        assert not [m.name for m in members if m.name.startswith('./.git/logs')]
        for m in members:
            assert m.uname.encode() not in local and m.gname.encode() not in local
            data = tar.extractfile(m).read() if m.isfile() else b''
            assert not [n for n in local if n in data], m.name


def make_dataset(root, rows, meta=None):
    """A soundness dataset folder and pinned upstream parquet files for `rows`; returns the CLI arguments."""
    dataset, upstream = root / 'dataset', root / 'upstream'
    dataset.mkdir()
    upstream.mkdir()
    up = [{**{k: r[k] for k in fb.UPSTREAM_COLUMNS if k != 'pr_description'}, 'pr_description': 'T\nbody'}
          for r in rows]
    half = len(up) // 2
    for split, part in (('train', up[:half] or up), ('test', up[half:])):
        pq.write_table(pa.Table.from_pylist(part), upstream / f'{split}.parquet')
    if meta is None:
        meta = {r['instance_id']: {'canonical_repo': r['repo'], 'base_commit': r['base_commit'],
                                   'original_tree': 'e' * 40, 'license': 'MIT'} for r in rows}
    sources = {'dataset_sources': [{'split': s, 'revision': 'r' * 40, 'sha256': fb.sha256_file(upstream / f'{s}.parquet')}
                                   for s in ('train', 'test')],
               'task_manifest': meta}
    (dataset / 'validation_sources.json').write_text(json.dumps(sources))
    (dataset / 'validation_tasks.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return ['all', '--bundle', str(dataset), '--upstream', str(upstream), '--out', str(root / 'out'),
            '--versioned', str(root / 'versioned')]


def fake_snapshots(monkeypatch):
    calls = []

    def fake(url, base_commit, tree, dest, work_root):
        calls.append(dest.name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(dest.name.encode())
        return {'snapshot_sha256': fb.sha256_file(dest), 'snapshot_bytes': dest.stat().st_size, 'files': 1,
                'has_src_dir': False}

    monkeypatch.setattr(fb, 'build_snapshot', fake)
    return calls


def run_all(argv):
    with pytest.raises(SystemExit) as exc:
        fb.main(argv)
    return exc.value.code


ROWS = [{**ROW, 'instance_id': 'a__b-1'}, {**ROW, 'instance_id': 'a__b-2'}]


def test_a_run_with_another_id_set_is_refused_before_anything_is_written(tmp_path, monkeypatch, capsys):
    calls = fake_snapshots(monkeypatch)
    argv = make_dataset(tmp_path, ROWS)
    assert run_all([*argv, '--task-id', 'a__b-1', '--task-id', 'a__b-2']) == 0

    def written():
        return {p: p.read_bytes() for d in ('out', 'versioned') for p in (tmp_path / d).rglob('*') if p.is_file()}

    before = written()
    calls.clear()
    capsys.readouterr()
    assert run_all([*argv, '--task-id', 'a__b-1']) == 1
    out = capsys.readouterr().out
    assert '2 tasks' in out and '1 task' in out and '--replace' in out
    assert calls == [] and written() == before

    (tmp_path / 'out' / 'manifest.json').unlink()
    assert run_all([*argv, '--task-id', 'a__b-1']) == 1
    assert 'versioned' in capsys.readouterr().out and calls == []


def test_replace_writes_a_bundle_of_exactly_the_manifest_ids(tmp_path, monkeypatch):
    fake_snapshots(monkeypatch)
    argv = make_dataset(tmp_path, ROWS)
    assert run_all([*argv, '--task-id', 'a__b-1', '--task-id', 'a__b-2']) == 0
    assert run_all([*argv, '--task-id', 'a__b-1', '--replace']) == 0
    manifest = json.loads((tmp_path / 'out' / 'manifest.json').read_text())
    with tarfile.open(tmp_path / 'out' / 'snapshots.bundle') as tar:
        assert tar.getnames() == [f'{i}.tgz' for i in sorted(manifest['tasks'])] == ['a__b-1.tgz']
    assert json.loads((tmp_path / 'versioned' / 'manifest.json').read_text()) == manifest


def test_values_that_reach_git_or_a_file_name_are_checked_before_any_fetch(tmp_path, monkeypatch, capsys):
    calls = fake_snapshots(monkeypatch)
    rows = [{**ROW, 'instance_id': '-x__b-1'}, {**ROW, 'instance_id': 'a__b-2'}, {**ROW, 'instance_id': 'a__b-3'},
            {**ROW, 'instance_id': 'a__b-4'}]
    meta = {r['instance_id']: {'canonical_repo': 'a/b', 'base_commit': r['base_commit'], 'original_tree': 'e' * 40,
                               'license': 'MIT'} for r in rows}
    meta['a__b-2']['base_commit'] = '--upload-pack=touch x'
    meta['a__b-3']['canonical_repo'] = '../b'
    argv = make_dataset(tmp_path, rows, meta)
    assert run_all(argv) == 1
    out = capsys.readouterr().out
    assert '-x__b-1' in out and 'a__b-2' in out and 'a__b-3' in out and 'a__b-4' not in out
    assert calls == [] and not (tmp_path / 'out').exists()


def test_a_manifest_commit_other_than_the_upstream_commit_is_refused(tmp_path, monkeypatch, capsys):
    calls = fake_snapshots(monkeypatch)
    meta = {r['instance_id']: {'canonical_repo': 'a/b', 'base_commit': r['base_commit'], 'original_tree': 'e' * 40,
                               'license': 'MIT'} for r in ROWS}
    meta['a__b-2']['base_commit'] = 'd' * 40
    argv = make_dataset(tmp_path, ROWS, meta)
    assert run_all(argv) == 1
    out = capsys.readouterr().out
    assert 'a__b-2' in out and 'a__b-1' not in out
    assert calls == []


def test_snapshot_without_a_tree_records_the_tree_it_got(tmp_path):
    (tmp_path / 'origin').mkdir()
    commit, tree = make_origin(tmp_path / 'origin')
    dest = tmp_path / 'out' / 'a__b-1.tgz'
    info = fb.build_snapshot(str(tmp_path / 'origin'), commit, None, dest, tmp_path / 'work')
    assert info['tree'] == tree and dest.is_file()


def add_commit(path):
    """A second commit on the origin of make_origin; returns its id."""
    (path / 'src' / 'pkg' / '__init__.py').write_text('X = 2\n')
    fb.git('-c', 'user.email=t@t', '-c', 'user.name=t', 'commit', '-q', '-a', '-m', 'next', cwd=path)
    return fb.git('rev-parse', 'HEAD', cwd=path).decode().strip()


def install_config(task_id):
    return {'base_image_name': 'python_base_310', 'install': ['pip install -q -e .', f'pip install -q {task_id[:1]}lib'],
            'test_cmd': 'pytest'}


def make_pool(root, repos):
    """Origins under root/origins, a pool list with its exclusion report and pinned upstream parquet files.

    `repos` maps a repository name to the base commit of its one task; returns the CLI arguments."""
    rows = [{**ROW, 'instance_id': f'{repo.replace("/", "__")}-1', 'repo': repo, 'base_commit': commit}
            for repo, commit in repos.items()]
    upstream, versioned = root / 'upstream', root / 'versioned'
    upstream.mkdir()
    versioned.mkdir()
    up = [{**{k: r[k] for k in fb.UPSTREAM_COLUMNS if k != 'pr_description'}, 'pr_description': 'T\nbody',
           'install_config': install_config(r['instance_id'])} for r in rows]
    pq.write_table(pa.Table.from_pylist(up), upstream / 'train.parquet')
    pq.write_table(pa.Table.from_pylist(up).slice(0, 0), upstream / 'test.parquet')
    (versioned / 'pool.jsonl').write_text(''.join(
        json.dumps({k: r[k] for k in ('instance_id', 'repo', 'base_commit')} | {'license': 'MIT'}) + '\n'
        for r in rows))
    (versioned / 'exclusion_report.json').write_text(json.dumps({
        'upstream_revision': 'r' * 40,
        'upstream_sha256': {f'{s}.parquet': fb.sha256_file(upstream / f'{s}.parquet') for s in ('train', 'test')}}))
    return ['pool', '--ids', str(versioned / 'pool.jsonl'), '--upstream', str(upstream), '--out', str(root / 'out'),
            '--versioned', str(versioned)]


def pool_origins(tmp_path, monkeypatch, names):
    """One origin per repository name, served in place of GitHub; returns {name: (commit, tree)}."""
    monkeypatch.setattr(fb, 'GITHUB_URL', str(tmp_path / 'origins') + '/{}')
    made = {}
    for name in names:
        (tmp_path / 'origins' / name).mkdir(parents=True)
        made[name] = make_origin(tmp_path / 'origins' / name)
    return made


def test_pool_build_lists_a_failed_fetch_as_skipped(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fb.time, 'sleep', lambda s: None)
    made = pool_origins(tmp_path, monkeypatch, ['a/good', 'a/gone'])
    argv = make_pool(tmp_path, {'a/good': made['a/good'][0], 'a/gone': 'd' * 40})
    assert run_all(argv) == 0
    manifest = json.loads((tmp_path / 'out' / 'manifest.json').read_text())
    assert list(manifest['tasks']) == ['a__good-1'] and list(manifest['skipped']) == ['a__gone-1']
    assert 'fetch' in manifest['skipped']['a__gone-1'] and str(tmp_path / 'out') not in manifest['skipped']['a__gone-1']
    task = manifest['tasks']['a__good-1']
    assert task['canonical_repo'] == task['repo'] == 'a/good' and task['tree'] == made['a/good'][1]
    assert task['license'] == 'MIT' and task['pr_chars'] == len('T\n\nbody') and task['gold_async'] is False
    for name in ('tasks_pr.jsonl', 'tasks_issue.jsonl', 'gold.jsonl', 'tasks_local.jsonl'):
        assert [json.loads(l)['instance_id'] for l in (tmp_path / 'out' / name).read_text().splitlines()] == [
            'a__good-1']
    with tarfile.open(tmp_path / 'out' / 'snapshots.bundle') as tar:
        assert tar.getnames() == ['a__good-1.tgz']
    assert json.loads((tmp_path / 'versioned' / 'manifest.json').read_text()) == manifest
    assert 'a__gone-1' in capsys.readouterr().out


def test_pool_build_refuses_a_commit_that_is_not_the_base_commit(tmp_path, monkeypatch, capsys):
    made = pool_origins(tmp_path, monkeypatch, ['a/good', 'a/moved'])
    other = add_commit(tmp_path / 'origins' / 'a' / 'moved')
    real_fetch = fb.fetch

    def served_other(work, url, commit):
        # A server that answers the base commit with another commit.
        real_fetch(work, url, other if url.endswith('a/moved') else commit)

    monkeypatch.setattr(fb, 'fetch', served_other)
    argv = make_pool(tmp_path, {'a/good': made['a/good'][0], 'a/moved': made['a/moved'][0]})
    assert run_all(argv) == 0
    manifest = json.loads((tmp_path / 'out' / 'manifest.json').read_text())
    assert list(manifest['tasks']) == ['a__good-1']
    assert 'expected base commit' in manifest['skipped']['a__moved-1']
    assert not (tmp_path / 'out' / 'snapshots' / 'a__moved-1.tgz').exists()


SIZES = {'a__small-1': 100, 'a__big-1': 500, 'a__mid-1': 200}


def built_pool(tmp_path, monkeypatch):
    """A full pool build of three tasks whose snapshots have the bytes of SIZES; returns the subset arguments."""
    def sized(url, base_commit, tree, dest, work_root):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b'x' * SIZES[dest.name.removesuffix('.tgz')])
        return {'snapshot_sha256': fb.sha256_file(dest), 'snapshot_bytes': dest.stat().st_size, 'files': 1,
                'has_src_dir': False, 'tree': 'e' * 40}

    monkeypatch.setattr(fb, 'build_snapshot', sized)
    argv = make_pool(tmp_path, {'a/small': 'c' * 40, 'a/big': 'c' * 40, 'a/mid': 'c' * 40})
    assert run_all(argv) == 0
    return ['subset', *argv[1:], '--full', str(tmp_path / 'versioned' / 'manifest_full.json'), '--max-bytes', '200']


def written(tmp_path):
    return {p: p.read_bytes() for d in ('out', 'versioned') for p in (tmp_path / d).rglob('*')
            if p.is_file() and 'snapshots' != p.parent.name}


def test_subset_keeps_the_rows_at_or_under_the_limit_in_pool_order(tmp_path, monkeypatch):
    argv = built_pool(tmp_path, monkeypatch)
    full = (tmp_path / 'out' / 'manifest.json').read_bytes()
    assert run_all(argv) == 0
    kept = ['a__small-1', 'a__mid-1']
    pool_lines = (tmp_path / 'versioned' / 'pool.jsonl').read_text().splitlines(keepends=True)
    assert (tmp_path / 'versioned' / 'pool_sweep.jsonl').read_text() == pool_lines[0] + pool_lines[2]
    manifest = json.loads((tmp_path / 'out' / 'manifest.json').read_text())
    assert list(manifest['tasks']) == kept
    for name in ('tasks_pr.jsonl', 'tasks_issue.jsonl', 'gold.jsonl', 'tasks_local.jsonl'):
        assert [json.loads(l)['instance_id'] for l in (tmp_path / 'out' / name).read_text().splitlines()] == kept
    with tarfile.open(tmp_path / 'out' / 'snapshots.bundle') as tar:
        assert tar.getnames() == ['a__mid-1.tgz', 'a__small-1.tgz']
    assert manifest['bundle']['sha256'] == fb.sha256_file(tmp_path / 'out' / 'snapshots.bundle')
    assert (tmp_path / 'versioned' / 'manifest.json').read_bytes() == (tmp_path / 'out' / 'manifest.json').read_bytes()
    notice = (tmp_path / 'out' / 'NOTICE.md').read_text()
    assert '- a/small:' in notice and '- a/mid:' in notice and 'a/big' not in notice
    assert (tmp_path / 'versioned' / 'NOTICE.md').read_text() == notice
    assert (tmp_path / 'versioned' / 'manifest_full.json').read_bytes() == full
    assert sorted(p.name for p in (tmp_path / 'out' / 'snapshots').iterdir()) == sorted(f'{i}.tgz' for i in SIZES)


def test_subset_records_the_limit_and_the_left_out_ids_with_their_size(tmp_path, monkeypatch):
    argv = built_pool(tmp_path, monkeypatch)
    assert run_all(argv) == 0
    manifest = json.loads((tmp_path / 'out' / 'manifest.json').read_text())
    assert manifest['snapshot_limit_bytes'] == 200
    assert manifest['over_limit'] == {'a__big-1': 500}


def test_a_failed_bundle_check_leaves_the_old_bundle_in_place(tmp_path, monkeypatch, capsys):
    argv = built_pool(tmp_path, monkeypatch)
    before = written(tmp_path)
    (tmp_path / 'out' / 'snapshots' / 'a__mid-1.tgz').write_bytes(b'y' * 200)
    capsys.readouterr()
    assert run_all(argv) == 1
    assert 'a__mid-1' in capsys.readouterr().out
    assert written(tmp_path) == before
    assert sorted(p.name for p in (tmp_path / 'out').iterdir() if p.is_file()) == sorted(
        p.name for p in before if p.parent == tmp_path / 'out')


def test_a_second_subset_run_writes_identical_files(tmp_path, monkeypatch):
    argv = built_pool(tmp_path, monkeypatch)
    assert run_all(argv) == 0
    first = written(tmp_path)
    assert run_all(argv) == 0
    assert written(tmp_path) == first


def test_subset_writes_the_install_lines_of_the_kept_tasks_and_hashes_them(tmp_path, monkeypatch):
    argv = built_pool(tmp_path, monkeypatch)
    pool_files = {n: (tmp_path / 'out' / n).read_bytes() for n in ('tasks_pr.jsonl', 'gold.jsonl')}
    assert run_all(argv) == 0
    rows = [json.loads(line) for line in (tmp_path / 'out' / 'install.jsonl').read_text().splitlines()]
    assert rows == [{'instance_id': i, 'install': install_config(i)['install'], 'base_image_name': 'python_base_310'}
                    for i in ('a__small-1', 'a__mid-1')]
    manifest = json.loads((tmp_path / 'out' / 'manifest.json').read_text())
    assert manifest['files']['install.jsonl'] == {'sha256': fb.sha256_file(tmp_path / 'out' / 'install.jsonl')}
    assert list(manifest['files']) == ['tasks_pr.jsonl', 'tasks_issue.jsonl', 'install.jsonl']
    assert 'install.jsonl' in (tmp_path / 'out' / 'NOTICE.md').read_text()
    for name, data in pool_files.items():
        kept = [l for l in data.decode().splitlines(keepends=True) if 'a__big-1' not in l]
        assert (tmp_path / 'out' / name).read_text() == ''.join(kept)


def test_pool_build_writes_the_install_lines_too(tmp_path, monkeypatch):
    built_pool(tmp_path, monkeypatch)
    rows = [json.loads(line) for line in (tmp_path / 'out' / 'install.jsonl').read_text().splitlines()]
    assert [r['instance_id'] for r in rows] == ['a__small-1', 'a__big-1', 'a__mid-1']
