import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

import devset_kernel as dk

ROOT = Path(__file__).resolve().parent.parent
DATA = Path('/kaggle/input/competitions/gemma-4-developer-agent')


def test_no_source_is_exactly_the_competition_paths(tmp_path):
    for name in (None, 'competition'):
        assert dk.resolve_source(name, DATA, None, tmp_path) == {
            'name': 'competition', 'tasks_path': DATA / 'tasks.jsonl', 'snapshots_dir': DATA / 'snapshots',
            'fresh': False}


def test_fresh_source_reads_the_dataset_and_the_work_directory(tmp_path):
    assert dk.resolve_source('fresh-pr', DATA, tmp_path / 'ds', tmp_path / 'w') == {
        'name': 'fresh-pr', 'tasks_path': tmp_path / 'ds' / 'tasks_pr.jsonl',
        'snapshots_dir': tmp_path / 'w' / 'snapshots', 'fresh': True}


def test_unknown_source_and_unmounted_dataset_are_errors(tmp_path):
    with pytest.raises(ValueError, match='unknown task source'):
        dk.resolve_source('fresh', DATA, tmp_path, tmp_path)
    with pytest.raises(ValueError, match='devobot-fresh'):
        dk.resolve_source('fresh-pr', DATA, None, tmp_path)


def make_fresh(root, members):
    """A dataset directory with a bundle of the given {member name: bytes} and its manifest."""
    root.mkdir(parents=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w') as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    (root / 'snapshots.bundle').write_bytes(buf.getvalue())
    (root / 'manifest.json').write_text(json.dumps({
        'bundle': {'file': 'snapshots.bundle', 'sha256': hashlib.sha256(buf.getvalue()).hexdigest()},
        'tasks': {Path(n).stem: {'snapshot_sha256': hashlib.sha256(d).hexdigest()} for n, d in members.items()}}))
    return root


def test_unpack_checks_and_returns_the_count(tmp_path):
    ds = make_fresh(tmp_path / 'ds', {'a__b-1.tgz': b'one', 'c__d-2.tgz': b'two'})
    assert dk.unpack_snapshots(ds, tmp_path / 'w', wanted=['a__b-1']) == 2
    assert (tmp_path / 'w' / 'snapshots' / 'c__d-2.tgz').read_bytes() == b'two'


def test_unpack_refuses_a_changed_bundle(tmp_path):
    ds = make_fresh(tmp_path / 'ds', {'a__b-1.tgz': b'one'})
    (ds / 'snapshots.bundle').write_bytes((ds / 'snapshots.bundle').read_bytes() + b'x')
    with pytest.raises(ValueError, match='snapshots.bundle'):
        dk.unpack_snapshots(ds, tmp_path / 'w')


def test_unpack_refuses_a_missing_id(tmp_path):
    ds = make_fresh(tmp_path / 'ds', {'a__b-1.tgz': b'one'})
    with pytest.raises(ValueError, match='zz__y-9'):
        dk.unpack_snapshots(ds, tmp_path / 'w', wanted=['zz__y-9'])


def test_unpack_refuses_an_unexpected_member(tmp_path):
    ds = make_fresh(tmp_path / 'ds', {'sub/a__b-1.tgz': b'one'})
    with pytest.raises(ValueError, match='sub/a__b-1.tgz'):
        dk.unpack_snapshots(ds, tmp_path / 'w')


def test_unpack_does_not_extract_the_same_bundle_twice(tmp_path):
    ds = make_fresh(tmp_path / 'ds', {'a__b-1.tgz': b'one', 'c__d-2.tgz': b'two'})
    assert dk.unpack_snapshots(ds, tmp_path / 'w') == 2
    (tmp_path / 'w' / 'snapshots' / 'c__d-2.tgz').unlink()
    assert dk.unpack_snapshots(ds, tmp_path / 'w', wanted=['a__b-1']) == 1


def test_unpack_refuses_a_member_outside_the_manifest(tmp_path):
    ds = make_fresh(tmp_path / 'ds', {'a__b-1.tgz': b'one', 'zz__y-9.tgz': b'nine'})
    manifest = json.loads((ds / 'manifest.json').read_text())
    del manifest['tasks']['zz__y-9']
    (ds / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='zz__y-9.tgz'):
        dk.unpack_snapshots(ds, tmp_path / 'w')


def unpack_bundle_in_place(ds):
    """The dataset as Kaggle leaves it when it unpacks the upload: snapshots.bundle is a directory."""
    bundle = ds / 'snapshots.bundle'
    data = bundle.read_bytes()
    bundle.unlink()
    bundle.mkdir()
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(bundle, filter='data')
    return bundle


def test_unpack_accepts_a_bundle_unpacked_into_a_directory(tmp_path):
    ds = make_fresh(tmp_path / 'ds', {'a__b-1.tgz': b'one', 'c__d-2.tgz': b'two'})
    unpack_bundle_in_place(ds)
    assert dk.unpack_snapshots(ds, tmp_path / 'w', wanted=['a__b-1']) == 2
    assert (tmp_path / 'w' / 'snapshots' / 'c__d-2.tgz').read_bytes() == b'two'


def test_unpack_checks_every_file_of_a_bundle_directory(tmp_path):
    ds = make_fresh(tmp_path / 'ds', {'a__b-1.tgz': b'one'})
    bundle = unpack_bundle_in_place(ds)
    (bundle / 'a__b-1.tgz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='a__b-1'):
        dk.unpack_snapshots(ds, tmp_path / 'w')
    (bundle / 'a__b-1.tgz').write_bytes(b'one')
    (bundle / 'README.txt').write_text('stray')
    with pytest.raises(ValueError, match='README.txt'):
        dk.unpack_snapshots(ds, tmp_path / 'w2')


def test_unpack_refuses_a_changed_snapshot(tmp_path):
    ds = make_fresh(tmp_path / 'ds', {'a__b-1.tgz': b'one'})
    dk.unpack_snapshots(ds, tmp_path / 'w')
    (tmp_path / 'w' / 'snapshots' / 'a__b-1.tgz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='a__b-1'):
        dk.unpack_snapshots(ds, tmp_path / 'w')


def test_wrapper_refuses_another_class_name():
    class Renamed:
        def start(self):
            return 'x'
    with pytest.raises(RuntimeError, match='SubprocessManager'):
        dk.add_workspace_paths(Renamed())


def test_wrapper_refuses_a_subclass_under_another_name():
    from swegemma.sandbox import SubprocessManager

    class WorkspaceManager(SubprocessManager):
        pass
    with pytest.raises(RuntimeError, match='WorkspaceManager'):
        dk.add_workspace_paths(WorkspaceManager())


def test_wrapper_raises_when_the_venv_has_no_site_packages(tmp_path):
    class SubprocessManager:
        def __init__(self):
            self.sandboxes = {'s1': {'workspace': tmp_path / 'ws', 'venv': tmp_path / 'venv'}}
            self.stopped = []

        def start(self):
            return 's1'

        def stop(self, sandbox_id):
            self.stopped.append(sandbox_id)
    (tmp_path / 'venv' / 'lib' / 'python3.12').mkdir(parents=True)
    manager = SubprocessManager()
    dk.add_workspace_paths(manager)
    with pytest.raises(RuntimeError, match='site-packages'):
        manager.start()
    assert manager.stopped == ['s1']


def test_workspace_pth_sorts_before_the_host_paths():
    from swegemma.sandbox import SubprocessManager

    manager = SubprocessManager(timeout_seconds=120)
    dk.add_workspace_paths(manager)
    sid = manager.start()
    try:
        paths = manager.sandboxes[sid]
        pkg = paths['workspace'] / 'src' / 'idna'      # idna is installed on the host as well
        pkg.mkdir(parents=True)
        (pkg / '__init__.py').write_text('')
        where = 'python3 -c "import idna; print(idna.__file__)"'
        assert manager.exec(sid, where).stdout.strip() == str(pkg / '__init__.py')
        site_dir = next(paths['venv'].glob('lib/python*/site-packages'))
        (site_dir / dk.WORKSPACE_PTH).rename(site_dir / 'workspace_paths.pth')
        host_copy = manager.exec(sid, where).stdout.strip()
        assert host_copy.endswith('idna/__init__.py') and str(paths['workspace']) not in host_copy
    finally:
        manager.cleanup_all()


def test_sweep_plan_runs_paths_only_where_src_exists():
    manifest = {'tasks': {'a': {'has_src_dir': False}, 'b': {'has_src_dir': True}}}
    assert dk.sweep_plan(['a', 'b'], manifest) == [('plain', 'a'), ('plain', 'b'), ('paths', 'b')]
    assert dk.sweep_plan(['a', 'b'], None) == [('plain', 'a'), ('plain', 'b')]


def test_classify_failure_names_what_is_missing():
    out = ("E   ModuleNotFoundError: No module named 'freezegun'\n"
           "E       fixture 'mocker' not found\n"
           "ImportError: cannot import name 'TempdirFactory' from '_pytest.tmpdir'\n")
    assert dk.classify_failure(out) == ['fixture:mocker', 'import:_pytest.tmpdir.TempdirFactory', 'module:freezegun']


def test_environment_report_lists_this_interpreter():
    report = dk.environment_report()
    assert set(report) == {'python', 'pytest', 'pytest_plugins', 'distributions', 'sys_path', 'sitecustomize',
                           'tools'}
    assert report['pytest'] == report['distributions']['pytest']
    assert set(report['tools']) == {'git', 'tar'}
    json.dumps(report)


def test_kernel_copies_equal_the_tested_text():
    canonical = (ROOT / 'tools' / 'devset_kernel.py').read_text()
    for kernel in ('notebooks/eval/eval.py', 'notebooks/soundness/soundness.py'):
        text = (ROOT / kernel).read_text()
        for name in ('shared', 'sweep', 'deps'):
            if dk.block_of(text, name) is not None:
                assert dk.block_of(text, name) == dk.block_of(canonical, name), f'{kernel}: run devset_kernel.py sync'


def test_sync_rewrites_only_the_carried_blocks_and_check_sees_the_difference(tmp_path):
    eval_py = tmp_path / 'notebooks' / 'eval' / 'eval.py'
    soundness_py = tmp_path / 'notebooks' / 'soundness' / 'soundness.py'
    eval_py.parent.mkdir(parents=True)
    soundness_py.parent.mkdir(parents=True)
    eval_py.write_text('before\n# >>> devset:shared\nold\n# <<< devset:shared\nafter\n')
    soundness_py.write_text(
        '# >>> devset:shared\nold\n# <<< devset:shared\n# >>> devset:sweep\nold\n# <<< devset:sweep\n'
        '# >>> devset:deps\n# <<< devset:deps\n')
    write_teacher_kernel(tmp_path)
    assert dk.main(['check', '--root', str(tmp_path)]) == 1
    assert dk.main(['sync', '--root', str(tmp_path)]) == 0
    assert dk.main(['check', '--root', str(tmp_path)]) == 0
    text = eval_py.read_text()
    canonical = (ROOT / 'tools' / 'devset_kernel.py').read_text()
    assert text.startswith('before\n') and text.endswith('after\n')
    assert dk.block_of(text, 'shared') == dk.block_of(canonical, 'shared')
    assert dk.block_of(text, 'sweep') is None
    for name in ('shared', 'sweep', 'deps'):
        assert dk.block_of(soundness_py.read_text(), name) == dk.block_of(canonical, name)


def write_teacher_kernel(root):
    """The teacher kernel with its three blocks, so a minimal root has every kernel that KERNELS names."""
    (root / 'notebooks' / 'teacher').mkdir(parents=True)
    (root / 'notebooks' / 'teacher' / 'teacher.py').write_text(
        '# >>> devset:shared\n# <<< devset:shared\n# >>> devset:teacher\n# <<< devset:teacher\n'
        '# >>> devset:deps\n# <<< devset:deps\n')


def kernel_root(tmp_path, soundness_text):
    (tmp_path / 'notebooks' / 'eval').mkdir(parents=True)
    (tmp_path / 'notebooks' / 'soundness').mkdir(parents=True)
    (tmp_path / 'notebooks' / 'eval' / 'eval.py').write_text('no blocks here\n')
    (tmp_path / 'notebooks' / 'soundness' / 'soundness.py').write_text(soundness_text)
    write_teacher_kernel(tmp_path)
    return tmp_path


@pytest.mark.parametrize('soundness_text', [
    '# >>> devset:shared\n# <<< devset:shared\n# >>> devset:deps\n# <<< devset:deps\n',
    '# >>> devset:shared\n# <<< devset:shared\n# >>> devset:sweep\n# <<< devset:sweep\n'
    '# >>> devset:sweep\n# <<< devset:sweep\n# >>> devset:deps\n# <<< devset:deps\n',
], ids=['sweep-missing', 'sweep-twice'])
def test_check_and_sync_refuse_a_block_carried_zero_or_two_times(tmp_path, capsys, soundness_text):
    root = kernel_root(tmp_path, soundness_text)
    assert dk.main(['check', '--root', str(root)]) == 1
    assert dk.main(['sync', '--root', str(root)]) == 1
    assert 'notebooks/soundness/soundness.py: block sweep' in capsys.readouterr().out
    assert (root / 'notebooks' / 'soundness' / 'soundness.py').read_text() == soundness_text


def git(cwd, *args):
    return subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def make_synthetic_task(repo, snapshot, instance_id, package, src_layout):
    """Write the snapshot of a task whose gold patch makes answer() return 42 and whose test patch asserts it;
    return its task record with the gold patch."""
    pkg = (repo / 'src' if src_layout else repo) / package
    pkg.mkdir(parents=True)
    (repo / 'tests').mkdir()
    (pkg / '__init__.py').write_text('def answer():\n    return 41\n')
    (repo / 'tests' / '__init__.py').write_text('')
    git(repo, 'init', '-q', '-b', 'main')
    git(repo, 'config', 'user.email', 'agent@eval')
    git(repo, 'config', 'user.name', 'Agent')
    git(repo, 'add', '-A')
    git(repo, 'commit', '-q', '-m', 'base')
    base = git(repo, 'rev-parse', 'HEAD').strip()

    snapshot.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['tar', '-czf', str(snapshot), '-C', str(repo), '.'], check=True)

    (pkg / '__init__.py').write_text('def answer():\n    return 42\n')
    gold = git(repo, 'diff')
    git(repo, 'checkout', '-q', '--', '.')
    (repo / 'tests' / 'test_answer.py').write_text(
        f'from {package} import answer\n\n\ndef test_answer():\n    assert answer() == 42\n')
    git(repo, 'add', '-N', 'tests/test_answer.py')
    test_patch = git(repo, 'diff')
    return {'instance_id': instance_id, 'repo': 'synth/' + instance_id.split('__')[1].split('-')[0],
            'base_commit': base, 'problem_statement': 'answer() should return 42', 'patch': gold,
            'test_patch': test_patch}


def make_synthetic_src_task(tmp_path):
    """A src-layout task whose gold patch makes answer() return 42 and whose test patch asserts it."""
    data = tmp_path / 'data'
    record = make_synthetic_task(tmp_path / 'repo', data / 'snapshots' / 'synth__src-1.tgz', 'synth__src-1',
                                 'devset_synth_pkg', src_layout=True)
    (data / 'tasks.jsonl').write_text(json.dumps(record) + '\n')
    return data


def test_src_layout_task_is_sound_only_with_workspace_paths(tmp_path):
    import asyncio

    from adk_submission import ModelRegistry
    from swegemma.config import EvalConfig
    from swegemma.harness.verification import verify_task
    from swegemma.models import load_tasks
    from swegemma.sandbox import SubprocessManager

    data = make_synthetic_src_task(tmp_path)          # writes tasks.jsonl and snapshots/synth__src-1.tgz
    config = EvalConfig(tasks_path=data / 'tasks.jsonl', snapshots_dir=data / 'snapshots', results_dir=tmp_path / 'r',
                        submission_dir=data, models=ModelRegistry(), sandbox='subprocess', timeout_seconds=120,
                        verification_timeout_seconds=120, display_mode='quiet')
    task = load_tasks(config.tasks_path)[0]
    snap = config.snapshots_dir / 'synth__src-1.tgz'

    def resolved(manager, patch):
        return asyncio.run(verify_task(manager, config, task, snap, agent_patch=patch)).resolved

    plain = SubprocessManager(timeout_seconds=120)
    wrapped = SubprocessManager(timeout_seconds=120)
    dk.add_workspace_paths(wrapped)
    assert type(wrapped).__name__ == 'SubprocessManager'
    assert resolved(plain, task.patch) is False
    assert resolved(wrapped, task.patch) is True and resolved(wrapped, '') is False
    sid = wrapped.start()
    try:
        assert wrapped.exec(sid, 'head -1 "$(command -v pytest)"').stdout.strip() == '#!/bin/sh'
    finally:
        wrapped.cleanup_all()
        plain.cleanup_all()


def make_synthetic_input(tmp_path):
    """A Kaggle input root with the fresh dataset (a flat and a src-layout task) and its gold dataset."""
    root = tmp_path / 'input'
    snaps = tmp_path / 'snaps'
    tasks = [make_synthetic_task(tmp_path / 'repos' / 'flat', snaps / 'synth__flat-1.tgz', 'synth__flat-1',
                                 'devset_synth_flat', src_layout=False),
             make_synthetic_task(tmp_path / 'repos' / 'src', snaps / 'synth__src-1.tgz', 'synth__src-1',
                                 'devset_synth_pkg', src_layout=True)]
    fresh = make_fresh(root / 'datasets' / 'own' / 'devobot-fresh',
                       {p.name: p.read_bytes() for p in sorted(snaps.glob('*.tgz'))})
    manifest = json.loads((fresh / 'manifest.json').read_text())
    for task in tasks:
        manifest['tasks'][task['instance_id']]['has_src_dir'] = task['instance_id'] == 'synth__src-1'
    (fresh / 'manifest.json').write_text(json.dumps(manifest))
    (fresh / 'tasks_pr.jsonl').write_text(''.join(json.dumps({**t, 'patch': ''}) + '\n' for t in tasks))
    gold = root / 'datasets' / 'own' / 'devobot-fresh-gold'
    gold.mkdir(parents=True)
    (gold / 'gold.jsonl').write_text(
        ''.join(json.dumps({'instance_id': t['instance_id'], 'patch': t['patch']}) + '\n' for t in tasks))
    return root


def test_sweep_kernel_on_a_synthetic_fresh_dataset(tmp_path):
    root = make_synthetic_input(tmp_path)
    env = {**os.environ, 'DEVOBOT_KAGGLE_INPUT': str(root), 'DEVOBOT_KAGGLE_WORKING': str(tmp_path / 'working'),
           'DEVOBOT_TMP': str(tmp_path / 'tmp')}
    subprocess.run([sys.executable, str(ROOT / 'notebooks' / 'soundness' / 'soundness.py')], env=env, check=True,
                   timeout=600)
    rows = {(r['arm'], r['instance_id']): r
            for r in map(json.loads, (tmp_path / 'working' / 'soundness.jsonl').read_text().splitlines())}
    assert rows[('plain', 'synth__flat-1')]['sound'] is True
    assert rows[('plain', 'synth__src-1')]['sound'] is False
    assert rows[('plain', 'synth__src-1')]['missing'] == ['module:devset_synth_pkg']
    assert rows[('paths', 'synth__src-1')]['sound'] is True
    assert 0 < rows[('paths', 'synth__src-1')]['gold_seconds'] < 120
    assert ('paths', 'synth__flat-1') not in rows
    report = json.loads((tmp_path / 'working' / 'environment.json').read_text())
    assert report['pytest'] and 'sandbox_probe' in report
    # A default sweep runs with the kernel metadata's internet off, and its environment says so.
    assert report['internet'] is False
    # Amendments A1 to A3: the gold diff was collected as an agent run collects it, every arm has its probe,
    # the run records what it read, and the logs of the two arms of a task are kept apart.
    assert all(r['collected'] is True and r['collect_error'] == '' for r in rows.values())
    assert set(report['sandbox_probe']) == {'plain', 'paths'}
    assert report['sandbox_probe']['paths']['pytest_first_line'] == '#!/bin/sh'
    assert report['git_version'].startswith('git version')
    manifest = json.loads((root / 'datasets' / 'own' / 'devobot-fresh' / 'manifest.json').read_text())
    assert report['bundle_sha256'] == manifest['bundle']['sha256']
    assert report['tasks_sha256'] == hashlib.sha256(
        (root / 'datasets' / 'own' / 'devobot-fresh' / 'tasks_pr.jsonl').read_bytes()).hexdigest()
    logs = tmp_path / 'working' / 'logs'
    assert (logs / 'synth__src-1.plain.gold.log').is_file() and (logs / 'synth__src-1.paths.gold.log').is_file()
    assert sorted(p.name for p in (tmp_path / 'tmp').iterdir()) == ['fresh']


def test_sweep_kernel_refuses_a_fresh_dataset_without_its_gold_dataset(tmp_path):
    root = make_synthetic_input(tmp_path)
    (root / 'datasets' / 'own' / 'devobot-fresh-gold' / 'gold.jsonl').unlink()
    (root / 'datasets' / 'own' / 'devobot-fresh-gold').rmdir()
    env = {**os.environ, 'DEVOBOT_KAGGLE_INPUT': str(root), 'DEVOBOT_KAGGLE_WORKING': str(tmp_path / 'working'),
           'DEVOBOT_TMP': str(tmp_path / 'tmp')}
    run = subprocess.run([sys.executable, str(ROOT / 'notebooks' / 'soundness' / 'soundness.py')], env=env,
                         capture_output=True, text=True, timeout=600)
    assert run.returncode == 1 and 'devobot-fresh-gold' in run.stderr
    assert not (tmp_path / 'working' / 'soundness.jsonl').exists()


def test_sweep_kernel_keeps_the_competition_source_without_a_fresh_dataset(tmp_path):
    root = tmp_path / 'input'
    data = root / 'competitions' / 'gemma-4-developer-agent'
    record = make_synthetic_task(tmp_path / 'repos' / 'flat', data / 'snapshots' / 'synth__flat-1.tgz',
                                 'synth__flat-1', 'devset_synth_flat', src_layout=False)
    (data / 'tasks.jsonl').write_text(json.dumps(record) + '\n')
    env = {**os.environ, 'DEVOBOT_KAGGLE_INPUT': str(root), 'DEVOBOT_KAGGLE_WORKING': str(tmp_path / 'working'),
           'DEVOBOT_TMP': str(tmp_path / 'tmp')}
    subprocess.run([sys.executable, str(ROOT / 'notebooks' / 'soundness' / 'soundness.py')], env=env, check=True,
                   timeout=600)
    rows = [json.loads(line) for line in (tmp_path / 'working' / 'soundness.jsonl').read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]['arm'] == 'plain' and rows[0]['instance_id'] == 'synth__flat-1' and rows[0]['sound'] is True


def test_sweep_kernel_marks_a_snapshot_without_git_as_not_collected(tmp_path):
    root = tmp_path / 'input'
    data = root / 'competitions' / 'gemma-4-developer-agent'
    snapshot = data / 'snapshots' / 'synth__flat-1.tgz'
    record = make_synthetic_task(tmp_path / 'repos' / 'flat', snapshot, 'synth__flat-1', 'devset_synth_flat',
                                 src_layout=False)
    # The dataset's own form, a git archive without .git: gold verification passes there, agent patches are empty.
    subprocess.run(['tar', '-czf', str(snapshot), '-C', str(tmp_path / 'repos' / 'flat'), '--exclude=./.git', '.'],
                   check=True)
    (data / 'tasks.jsonl').write_text(json.dumps(record) + '\n')
    env = {**os.environ, 'DEVOBOT_KAGGLE_INPUT': str(root), 'DEVOBOT_KAGGLE_WORKING': str(tmp_path / 'working'),
           'DEVOBOT_TMP': str(tmp_path / 'tmp')}
    subprocess.run([sys.executable, str(ROOT / 'notebooks' / 'soundness' / 'soundness.py')], env=env, check=True,
                   timeout=600)
    [row] = [json.loads(line) for line in (tmp_path / 'working' / 'soundness.jsonl').read_text().splitlines()]
    assert row['collected'] is False and '_swegemma_baseline' in row['collect_error']
    assert row['sound'] is False


def kernel_env(tmp_path, root):
    return {**os.environ, 'DEVOBOT_KAGGLE_INPUT': str(root), 'DEVOBOT_KAGGLE_WORKING': str(tmp_path / 'working'),
            'DEVOBOT_TMP': str(tmp_path / 'tmp')}


def run_kernel(tmp_path, root):
    """Run the sweep kernel on an input root; return its stdout and its rows by (arm, id)."""
    run = subprocess.run([sys.executable, str(ROOT / 'notebooks' / 'soundness' / 'soundness.py')],
                         env=kernel_env(tmp_path, root), check=True, capture_output=True, text=True, timeout=600)
    rows = {(r['arm'], r['instance_id']): r
            for r in map(json.loads, (tmp_path / 'working' / 'soundness.jsonl').read_text().splitlines())}
    return run.stdout, rows


def test_sweep_kernel_takes_a_competition_snapshot_rebuilt_under_other_commit_ids(tmp_path):
    # The organizers rebuild their snapshots by fast-export, so HEAD never equals the upstream base_commit.
    root = tmp_path / 'input'
    data = root / 'competitions' / 'gemma-4-developer-agent'
    record = make_synthetic_task(tmp_path / 'repos' / 'flat', data / 'snapshots' / 'synth__flat-1.tgz',
                                 'synth__flat-1', 'devset_synth_flat', src_layout=False)
    (data / 'tasks.jsonl').write_text(json.dumps({**record, 'base_commit': 'a' * 40}) + '\n')
    _, rows = run_kernel(tmp_path, root)
    row = rows[('plain', 'synth__flat-1')]
    assert row['collected'] is True and row['collect_error'] == '' and row['sound'] is True


def make_task_from_files(repo, snapshot, instance_id, base_files, gold_files, test_text):
    """Write the snapshot of a repository holding base_files; return the task record whose gold patch writes
    gold_files (new files included) and whose test patch adds tests/test_answer.py."""
    repo.mkdir(parents=True)
    for files in (base_files, {'tests/__init__.py': ''}):
        for name, text in files.items():
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_text(text)
    git(repo, 'init', '-q', '-b', 'main')
    git(repo, 'config', 'user.email', 'agent@eval')
    git(repo, 'config', 'user.name', 'Agent')
    git(repo, 'add', '-A')
    git(repo, 'commit', '-q', '-m', 'base')
    base = git(repo, 'rev-parse', 'HEAD').strip()
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['tar', '-czf', str(snapshot), '-C', str(repo), '.'], check=True)

    def patch_of(files):
        for name, text in files.items():
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_text(text)
        git(repo, 'add', '-N', '.')
        patch = git(repo, 'diff')
        git(repo, 'reset', '-q', '--hard')
        git(repo, 'clean', '-fdq')
        return patch

    return {'instance_id': instance_id, 'repo': 'synth/' + instance_id.split('__')[1].split('-')[0],
            'base_commit': base, 'problem_statement': 'answer() should return 42', 'patch': patch_of(gold_files),
            'test_patch': patch_of({'tests/test_answer.py': test_text})}


@pytest.fixture(scope='module')
def collect_sweep(tmp_path_factory):
    """One kernel run over three fresh tasks that only the agent's way of collecting a patch tells apart:
    the gold adds a new file, the gold needs a file in a directory the harness git-excludes, and the snapshot
    HEAD is not the record's base commit. Returns the rows and the real HEAD of the third."""
    tmp_path = tmp_path_factory.mktemp('collect')
    snaps = tmp_path / 'snaps'
    test_text = 'from {0} import answer\n\n\ndef test_answer():\n    assert answer() == 42\n'
    new_file = make_task_from_files(
        tmp_path / 'repos' / 'new', snaps / 'synth__new-1.tgz', 'synth__new-1',
        {'devset_synth_new/__init__.py': ''},
        {'devset_synth_new/extra.py': 'def answer():\n    return 42\n'},
        test_text.format('devset_synth_new.extra'))
    excluded = make_task_from_files(
        tmp_path / 'repos' / 'excl', snaps / 'synth__excl-1.tgz', 'synth__excl-1',
        {'devset_synth_excl/__init__.py': 'def answer():\n    return 41\n'},
        {'devset_synth_excl/__init__.py': 'from .build.value import VALUE\n\n\ndef answer():\n    return VALUE\n',
         'devset_synth_excl/build/__init__.py': '', 'devset_synth_excl/build/value.py': 'VALUE = 42\n'},
        test_text.format('devset_synth_excl'))
    moved = make_synthetic_task(tmp_path / 'repos' / 'moved', snaps / 'synth__moved-1.tgz', 'synth__moved-1',
                                'devset_synth_moved', src_layout=False)
    head = moved['base_commit']
    tasks = [new_file, excluded, {**moved, 'base_commit': 'a' * 40}]
    root = tmp_path / 'input'
    fresh = make_fresh(root / 'datasets' / 'own' / 'devobot-fresh',
                       {p.name: p.read_bytes() for p in sorted(snaps.glob('*.tgz'))})
    manifest = json.loads((fresh / 'manifest.json').read_text())
    for task in tasks:
        manifest['tasks'][task['instance_id']]['has_src_dir'] = False
    (fresh / 'manifest.json').write_text(json.dumps(manifest))
    (fresh / 'tasks_pr.jsonl').write_text(''.join(json.dumps({**t, 'patch': ''}) + '\n' for t in tasks))
    gold = root / 'datasets' / 'own' / 'devobot-fresh-gold'
    gold.mkdir(parents=True)
    (gold / 'gold.jsonl').write_text(
        ''.join(json.dumps({'instance_id': t['instance_id'], 'patch': t['patch']}) + '\n' for t in tasks))
    _, rows = run_kernel(tmp_path, root)
    return rows, head


def test_sweep_kernel_collects_a_new_file_of_the_gold(collect_sweep):
    rows, _ = collect_sweep
    row = rows[('plain', 'synth__new-1')]
    assert row['collected'] is True and row['sound'] is True


def test_sweep_kernel_verifies_the_collected_diff_not_the_gold_text(collect_sweep):
    rows, _ = collect_sweep
    row = rows[('plain', 'synth__excl-1')]
    assert row['collected'] is True and row['gold_resolved'] is False and row['sound'] is False


def test_sweep_kernel_requires_the_base_commit_for_the_fresh_source(collect_sweep):
    rows, head = collect_sweep
    row = rows[('plain', 'synth__moved-1')]
    assert row['collected'] is False and head in row['collect_error'] and row['sound'] is False


def test_sweep_kernel_runs_no_verification_for_an_uncollected_pair(collect_sweep):
    rows, _ = collect_sweep
    row = rows[('plain', 'synth__moved-1')]
    assert row['collect_error'] and row['gold_resolved'] is False and row['sound'] is False
    assert row['gold_exit'] is None and row['base_exit'] is None
    assert row['gold_seconds'] == 0 and row['missing'] == [] and row['gold_tail'] == ''


def test_sweep_kernel_is_never_sound_without_a_collected_diff(collect_sweep):
    rows, _ = collect_sweep
    assert any(r['collected'] is False for r in rows.values())
    assert all(r['sound'] is False for r in rows.values() if r['collected'] is False)


def test_sweep_kernel_finds_the_fresh_datasets_mounted_at_the_input_root(tmp_path):
    root = make_synthetic_input(tmp_path)
    for name in ('devobot-fresh', 'devobot-fresh-gold'):
        (root / 'datasets' / 'own' / name).rename(root / name)
    stdout, rows = run_kernel(tmp_path, root)
    assert rows[('paths', 'synth__src-1')]['sound'] is True
    report = json.loads((tmp_path / 'working' / 'environment.json').read_text())
    assert report['fresh_dir'] == str(root / 'devobot-fresh')
    assert report['gold_file'] == str(root / 'devobot-fresh-gold' / 'gold.jsonl')
    assert f'source fresh-pr from {root / "devobot-fresh"}' in stdout


def test_soundness_kernel_carries_its_three_blocks():
    text = (ROOT / 'notebooks' / 'soundness' / 'soundness.py').read_text()
    assert dk.block_of(text, 'shared') and dk.block_of(text, 'sweep') and dk.block_of(text, 'deps')
    assert dk.block_of(EVAL.read_text(), 'deps') is None
    lines = [line.rstrip() for line in text.splitlines()]
    for name in ('shared', 'sweep', 'deps'):
        assert lines.count(f'# >>> devset:{name}') == 1 and lines.count(f'# <<< devset:{name}') == 1


import ast

EVAL = ROOT / 'notebooks' / 'eval' / 'eval.py'
UNCHANGED = {
    'results_dir': 'RESULTS', 'submission_dir': 'AGENT_DIR', 'models': 'models', 'sandbox': "'subprocess'",
    'timeout_seconds': 'timeout_seconds', 'verification_timeout_seconds': '300',
    'max_time_minutes': 'max_time_minutes', 'max_tool_calls': 'max_tool_calls', 'max_turns': 'max_turns',
    'task_ids': 'task_ids', 'limits': 'limits', 'generation_constraints': 'gen_constraints',
    'adapter_manifest': 'adapters',
    'context_cache_config': 'ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10)',
    'events_compaction_config': ('EventsCompactionConfig(compaction_interval=15, overlap_size=2, '
                                 'token_threshold=14336, event_retention_size=5)'),
    'graph_dir': "str(DATA_DIR / 'graphs')", 'embeddings_dir': "str(DATA_DIR / 'embeddings')",
    'wheels_dir': "DATA_DIR / 'wheels'", 'concurrency': "int(run_cfg.get('concurrency', 1))",
    'display_mode': "'quiet'", 'verbose': 'False',
}


def test_eval_config_call_changes_only_the_two_source_paths():
    tree = ast.parse(EVAL.read_text())
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, 'id', '') == 'EvalConfig')
    keywords = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
    assert keywords.pop('tasks_path') == "source['tasks_path']"
    assert keywords.pop('snapshots_dir') == "source['snapshots_dir']"
    assert keywords == UNCHANGED


def test_eval_kernel_carries_the_shared_block_and_reads_tasks_from_the_source():
    text = EVAL.read_text()
    assert dk.block_of(text, 'shared') and dk.block_of(text, 'sweep') is None
    assert "load_tasks(DATA_DIR / 'tasks.jsonl')" not in text
    assert "load_tasks(source['tasks_path'])" in text


def eval_selection(tmp_path, fresh_ids=None):
    """select_tasks of eval.py, taken from the syntax tree and run with stubs for the harness and the log."""
    from types import SimpleNamespace
    tree = ast.parse(EVAL.read_text())
    wanted = {'refuse_session', 'entry_source', 'select_tasks'}
    module = ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted], [])
    data, fresh = tmp_path / 'data', tmp_path / 'fresh'
    data.mkdir()
    (data / 'tasks.jsonl').write_text('a__b-1\nc__d-2\n')
    if fresh_ids is not None:
        fresh.mkdir()
        (fresh / dk.FRESH_TASK_FILES['fresh-pr']).write_text(''.join(f'{i}\n' for i in fresh_ids))
    logs = []
    space = {'sys': sys, 'log': logs.append, 'resolve_source': dk.resolve_source, 'DATA_DIR': data,
             'FRESH_DIR': fresh if fresh_ids is not None else None, 'FRESH_WORK': tmp_path / 'work', 'SESSION': None,
             'load_tasks': lambda path: [SimpleNamespace(instance_id=i, repo=i.split('__')[0])
                                         for i in Path(path).read_text().split()]}
    exec(compile(module, str(EVAL), 'exec'), space)
    return space['select_tasks'], logs


def test_eval_refuses_a_task_list_that_selects_no_task_of_its_source(tmp_path):
    select, logs = eval_selection(tmp_path)
    with pytest.raises(SystemExit):
        select({'label': 'lab', 'task_ids': ['x__y-9']})
    assert logs[-1].startswith('session refused, nothing run: lab')


def test_eval_selection_that_matches_a_task_or_asks_for_all_is_unchanged(tmp_path):
    select, logs = eval_selection(tmp_path, fresh_ids=['e__f-3'])
    assert select({'label': 'lab', 'task_ids': ['c__d-2', 'x__y-9']}) == ['c__d-2']
    assert select({'label': 'lab', 'task_ids': 'all'}) == ['a__b-1', 'c__d-2']
    assert select({'label': 'lab'}) == ['a__b-1', 'c__d-2']
    assert select({'label': 'lab', 'repos': ['c']}) == ['c__d-2']
    assert select({'label': 'lab', 'source': 'fresh-pr', 'task_ids': ['e__f-3']}) == ['e__f-3']
    assert logs == ['1 tasks selected', '2 tasks selected', '2 tasks selected', '1 tasks selected', '1 tasks selected']
    for sel in (['e__f-3', 'x__y-9'], ['x__y-9']):
        with pytest.raises(SystemExit):
            select({'label': 'lab', 'source': 'fresh-pr', 'task_ids': sel})
        assert logs[-1].endswith('a fresh run needs a list of task ids that are all in the task file')


def test_eval_kernel_carries_the_probe_block():
    text = EVAL.read_text()
    assert dk.block_of(text, 'probe') and dk.block_of(text, 'shared')
    assert dk.block_of((ROOT / 'notebooks' / 'soundness' / 'soundness.py').read_text(), 'probe') is None


def test_server_start_is_guarded():
    tree = ast.parse(EVAL.read_text())
    guarded = [n for n in ast.walk(tree) if isinstance(n, ast.Try)
               and 'server.start()' in ast.unparse(n.body) and 'write_server_log' in ast.unparse(n.handlers)]
    assert len(guarded) == 1 and 'raise' in ast.unparse(guarded[0].handlers)


def test_probe_call_is_guarded():
    tree = ast.parse(EVAL.read_text())
    guarded = [n for n in ast.walk(tree) if isinstance(n, ast.Try) and 'adapter_probe(' in ast.unparse(n.body)]
    assert len(guarded) == 1 and 'raise' not in ast.unparse(guarded[0].handlers)


def test_the_log_is_saved_before_the_server_stops_and_reaches_the_tarball():
    text = EVAL.read_text()
    stop = text[text.index('def stop_server'):]
    assert stop.index('save_server_log()') < stop.index('server.stop()')
    assert "arcname='results/probe'" in text and "'model': kwargs.get('model')" in text


def test_copy_model_files_hashes_what_it_copies(tmp_path):
    (tmp_path / 'model').mkdir()
    (tmp_path / 'model' / 'chat_template.jinja').write_text('{{ bos }}')
    (tmp_path / 'model' / 'model.safetensors').write_bytes(b'0' * 10)
    copied = dk.copy_model_files(tmp_path / 'model', tmp_path / 'out')
    assert list(copied) == ['chat_template.jinja'] and len(copied['chat_template.jinja']) == 64
    assert (tmp_path / 'out' / 'chat_template.jinja').read_text() == '{{ bos }}'


def test_every_call_record_carries_the_model_name():
    # The request dump of _tap already has the same text, so the record itself is looked up.
    tap = next(n for n in ast.walk(ast.parse(EVAL.read_text())) if isinstance(n, ast.FunctionDef) and n.name == '_tap')
    record = next(n.args[0] for n in ast.walk(tap) if isinstance(n, ast.Call)
                  and ast.unparse(n.func) == 'LLM_CALLS.append')
    keys = {k.value: ast.unparse(v) for k, v in zip(record.keys, record.values)}
    assert keys['model'] == "kwargs.get('model')"


def test_mounted_set_is_chosen_by_its_task_dataset():
    assert dk.mounted_set(set()) is None
    assert dk.mounted_set({'devobot-fresh-gold'}) is None
    assert dk.mounted_set({'devobot-train', 'devobot-train-gold'}) == ('devobot-train', 'devobot-train-gold')
    with pytest.raises(ValueError, match='devobot-fresh, devobot-train'):
        dk.mounted_set({'devobot-fresh', 'devobot-train'})


def test_sweep_kernel_takes_the_train_set_when_only_it_is_mounted(tmp_path):
    root = make_synthetic_input(tmp_path)
    for name, new in (('devobot-fresh', 'devobot-train'), ('devobot-fresh-gold', 'devobot-train-gold')):
        (root / 'datasets' / 'own' / name).rename(root / 'datasets' / 'own' / new)
    stdout, rows = run_kernel(tmp_path, root)
    assert rows[('plain', 'synth__flat-1')]['sound'] is True and rows[('paths', 'synth__src-1')]['sound'] is True
    report = json.loads((tmp_path / 'working' / 'environment.json').read_text())
    assert report['source'] == 'train-pr'
    assert report['fresh_dir'] == str(root / 'datasets' / 'own' / 'devobot-train')
    assert report['gold_file'] == str(root / 'datasets' / 'own' / 'devobot-train-gold' / 'gold.jsonl')
    assert f'source train-pr from {root / "datasets" / "own" / "devobot-train"}' in stdout


def test_sweep_kernel_refuses_two_mounted_sets(tmp_path):
    root = make_synthetic_input(tmp_path)
    for name, new in (('devobot-fresh', 'devobot-train'), ('devobot-fresh-gold', 'devobot-train-gold')):
        shutil.copytree(root / 'datasets' / 'own' / name, root / new)
    run = subprocess.run([sys.executable, str(ROOT / 'notebooks' / 'soundness' / 'soundness.py')],
                         env=kernel_env(tmp_path, root), capture_output=True, text=True, timeout=600)
    assert run.returncode == 1 and 'devobot-fresh, devobot-train' in run.stderr
    assert not (tmp_path / 'working' / 'soundness.jsonl').exists()


def test_sweep_kernel_names_the_gold_dataset_of_the_mounted_set_when_a_gold_patch_is_missing(tmp_path):
    root = make_synthetic_input(tmp_path)
    for name in ('devobot-fresh', 'devobot-fresh-gold'):
        (root / 'datasets' / 'own' / name).rename(root / 'datasets' / 'own' / name.replace('fresh', 'train'))
    gold = root / 'datasets' / 'own' / 'devobot-train-gold' / 'gold.jsonl'
    gold.write_text(gold.read_text().splitlines(keepends=True)[0])
    run = subprocess.run([sys.executable, str(ROOT / 'notebooks' / 'soundness' / 'soundness.py')],
                         env=kernel_env(tmp_path, root), capture_output=True, text=True, timeout=600)
    assert run.returncode == 1
    assert 'no gold patch in devobot-train-gold for: synth__src-1' in run.stderr
    assert 'devobot-fresh-gold' not in run.stderr


def test_sweep_plan_puts_the_installable_tasks_in_arm_deps_and_keeps_the_arms_asked():
    manifest = {'tasks': {'a': {'has_src_dir': False}, 'b': {'has_src_dir': True}, 'c': {}}}
    plan = dk.sweep_plan(['a', 'b', 'c'], manifest, installable={'b', 'c'})
    assert plan == [('plain', 'a'), ('plain', 'b'), ('plain', 'c'), ('paths', 'b'), ('deps', 'b'), ('deps', 'c')]
    assert dk.sweep_plan(['a', 'b', 'c'], manifest, ('deps',), {'b', 'c'}) == [('deps', 'b'), ('deps', 'c')]
    assert dk.sweep_plan(['a', 'b'], manifest) == [('plain', 'a'), ('plain', 'b'), ('paths', 'b')]


def guard_outcome(path: Path, expected: str) -> tuple[str, list[str]]:
    logs = []

    def refuse(reason: str) -> None:
        logs.append(f'refused: {reason}')
        raise SystemExit(1)
    try:
        dk.guard_run_file(path, expected, logs.append, refuse)
    except SystemExit:
        return 'refused', logs
    return 'ran on', logs


def test_run_file_guard_compares_the_bytes_of_the_mounted_file(tmp_path):
    run_json = tmp_path / 'run.json'
    run_json.write_bytes(b'{"label": "lab"}')
    same = hashlib.sha256(b'{"label": "lab"}').hexdigest()
    assert guard_outcome(run_json, same)[0] == 'ran on'
    # One more newline is another file: the push tool hashes the exact text it uploads.
    assert guard_outcome(run_json, hashlib.sha256(b'{"label": "lab"}\n').hexdigest())[0] == 'refused'
    assert guard_outcome(run_json, '')[0] == 'ran on'


def test_run_file_guard_refuses_a_missing_or_unparsable_run_file(tmp_path):
    outcome, logs = guard_outcome(tmp_path / 'run.json', 'a' * 64)
    assert outcome == 'refused' and 'run.json' in logs[-1]
    (tmp_path / 'run.json').write_bytes(b'\xff not json')
    outcome, logs = guard_outcome(tmp_path / 'run.json', 'a' * 64)
    assert outcome == 'refused' and 'label None' in logs[-1] and 'aaaaaaaaaaaa' in logs[-1]


def test_teacher_and_sweep_kernels_carry_the_deps_block_and_eval_does_not():
    assert dk.KERNELS['notebooks/soundness/soundness.py'] == ('shared', 'sweep', 'deps')
    assert dk.KERNELS['notebooks/teacher/teacher.py'] == ('shared', 'teacher', 'deps')
    assert dk.KERNELS['notebooks/eval/eval.py'] == ('shared',)
    assert dk.main(['check']) == 0


@pytest.fixture(scope='module')
def deps_sweep(tmp_path_factory):
    """One kernel run in arm deps only, on four train tasks limited to three by the run options: one whose tests
    need a package from its requirements file, one whose install fails, one whose lines are not installable."""
    from deps_helpers import pip_options, pip_python, wheel

    tmp_path = tmp_path_factory.mktemp('deps')
    wheels = tmp_path / 'wheels'
    wheel(wheels, 'devobot_helper_a', '1.0')
    snaps = tmp_path / 'snaps'
    test_text = ('import devobot_helper_a\nfrom {0} import answer\n\n\ndef test_answer():\n'
                 "    assert answer() == 42 and devobot_helper_a.VERSION == '1.0'\n")
    tasks, lines = [], {}
    for name, requirement, install in (('need', 'devobot_helper_a', ['pip install -q -r requirements/dev.txt',
                                                                     'pip install -q -r requirements.txt']),
                                       ('fail', 'devobot_not_there', ['pip install -q -r requirements.txt']),
                                       ('make', 'devobot_helper_a', ['make init']),
                                       ('other', 'devobot_helper_a', ['pip install -q -r requirements.txt'])):
        package = f'devset_synth_{name}'
        tasks.append(make_task_from_files(
            tmp_path / 'repos' / name, snaps / f'synth__{name}-1.tgz', f'synth__{name}-1',
            {f'{package}/__init__.py': 'def answer():\n    return 41\n', 'requirements.txt': requirement + '\n'},
            {f'{package}/__init__.py': 'def answer():\n    return 42\n'}, test_text.format(package)))
        lines[f'synth__{name}-1'] = install
    root = tmp_path / 'input'
    train = make_fresh(root / 'datasets' / 'own' / 'devobot-train',
                       {p.name: p.read_bytes() for p in sorted(snaps.glob('*.tgz'))})
    (train / 'install.jsonl').write_text(''.join(
        json.dumps({'instance_id': i, 'install': lines[i], 'base_image_name': 'python_base_310'}) + '\n'
        for i in sorted(lines)))
    manifest = json.loads((train / 'manifest.json').read_text())
    for task in tasks:
        manifest['tasks'][task['instance_id']]['has_src_dir'] = False
    manifest['files'] = {'install.jsonl': {'sha256': hashlib.sha256((train / 'install.jsonl').read_bytes()).hexdigest()}}
    (train / 'manifest.json').write_text(json.dumps(manifest))
    (train / 'tasks_pr.jsonl').write_text(''.join(json.dumps({**t, 'patch': ''}) + '\n' for t in tasks))
    gold = root / 'datasets' / 'own' / 'devobot-train-gold'
    gold.mkdir(parents=True)
    (gold / 'gold.jsonl').write_text(
        ''.join(json.dumps({'instance_id': t['instance_id'], 'patch': t['patch']}) + '\n' for t in tasks))
    env = {**kernel_env(tmp_path, root), 'DEVOBOT_PIP_PYTHON': str(pip_python()),
           'DEVOBOT_PIP_OPTIONS': json.dumps(pip_options(wheels)), 'DEVOBOT_SWEEP_OPTIONS': json.dumps(
               {'arms': ['deps'], 'task_ids': ['synth__need-1', 'synth__fail-1', 'synth__make-1'],
                'install_concurrency': 2, 'internet': True})}
    run = subprocess.run([sys.executable, str(ROOT / 'notebooks' / 'soundness' / 'soundness.py')], env=env,
                         capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    rows = {(r['arm'], r['instance_id']): r
            for r in map(json.loads, (tmp_path / 'working' / 'soundness.jsonl').read_text().splitlines())}
    return {'rows': rows, 'stdout': run.stdout, 'tmp': tmp_path}


def test_arm_deps_makes_a_task_sound_whose_tests_need_its_requirements(deps_sweep):
    rows = deps_sweep['rows']
    assert set(rows) == {('deps', 'synth__need-1'), ('deps', 'synth__fail-1')}
    row = rows[('deps', 'synth__need-1')]
    assert row['sound'] is True and row['collected'] is True and row['install_error'] is None
    assert row['install_commands'] == 2 and row['install_seconds'] > 0
    # Its first command names a requirements file the repository does not have; the second still ran.
    assert row['dropped_commands'] == [{'command': 1, 'file': 'requirements/dev.txt'}]


def test_a_failed_install_gives_an_unverified_row_with_its_error(deps_sweep):
    row = deps_sweep['rows'][('deps', 'synth__fail-1')]
    assert row['sound'] is False and row['collected'] is False and row['gold_exit'] is None
    assert row['install_error'].startswith('command 1 exited 1') and 'devobot_not_there' in row['install_error']
    assert row['collect_error'] == 'not run: the install failed' and row['dropped_commands'] == []


def test_the_deps_sweep_reports_the_plan_and_leaves_no_install_folder(deps_sweep):
    tmp_path = deps_sweep['tmp']
    assert 'arm deps: 2 of 3 tasks have an install plan; none for 1 (program make)' in deps_sweep['stdout']
    report = json.loads((tmp_path / 'working' / 'environment.json').read_text())
    assert report['options']['arms'] == ['deps'] and set(report['sandbox_probe']) == {'deps'}
    assert report['internet'] is True
    assert report['install']['planned'] == 2 and report['install']['no_plan'] == {'program make': 1}
    assert report['install']['pip'].startswith('pip ')
    assert list((tmp_path / 'tmp' / 'deps').iterdir()) == []


def test_the_sweep_kernel_refuses_arm_deps_without_install_lines(tmp_path):
    root = make_synthetic_input(tmp_path)
    for name in ('devobot-fresh', 'devobot-fresh-gold'):
        (root / 'datasets' / 'own' / name).rename(root / 'datasets' / 'own' / name.replace('fresh', 'train'))
    env = {**kernel_env(tmp_path, root), 'DEVOBOT_SWEEP_OPTIONS': json.dumps({'arms': ['deps']})}
    run = subprocess.run([sys.executable, str(ROOT / 'notebooks' / 'soundness' / 'soundness.py')], env=env,
                         capture_output=True, text=True, timeout=600)
    assert run.returncode == 1 and 'install.jsonl' in run.stderr
    assert not (tmp_path / 'working' / 'soundness.jsonl').exists()


def test_the_sweep_kernel_refuses_a_task_id_outside_the_task_file(tmp_path):
    root = make_synthetic_input(tmp_path)
    env = {**kernel_env(tmp_path, root), 'DEVOBOT_SWEEP_OPTIONS': json.dumps({'task_ids': ['synth__flat-1', 'x__y-1']})}
    run = subprocess.run([sys.executable, str(ROOT / 'notebooks' / 'soundness' / 'soundness.py')], env=env,
                         capture_output=True, text=True, timeout=600)
    assert run.returncode == 1 and 'x__y-1' in run.stderr


def token_id_response(ids_logprobs: dict, prompt_tokens: int = 7) -> dict:
    """A chat response of max_tokens 1 whose tokens are written token_id:N, as return_tokens_as_token_ids asks."""
    top = [{'token': f'token_id:{i}', 'logprob': lp} for i, lp in ids_logprobs.items()]
    return {'choices': [{'logprobs': {'content': [{'token': top[0]['token'], 'top_logprobs': top}]}}],
            'usage': {'prompt_tokens': prompt_tokens, 'completion_tokens': 1}}


def test_first_table_reads_token_ids():
    assert dk.first_table(token_id_response({17: -0.1, 4: -2.5})) == {17: -0.1, 4: -2.5}
    top = [{'token': 'a', 'logprob': -0.1}]
    words = {'choices': [{'logprobs': {'content': [{'token': 'a', 'top_logprobs': top}]}}]}
    with pytest.raises(ValueError, match='token_id'):
        dk.first_table(words)


def test_canary_tables_send_every_body_to_every_model():
    sent = []

    def call(path, body):
        sent.append((path, body))
        if body['model'] == 'broken':
            raise OSError('connection reset')
        return token_id_response({5: -0.2 if body['model'] == 'base' else -0.9, 6: -1.7}), 0.05

    bodies = [{'messages': [{'role': 'user', 'content': 'one'}], 'chat_template_kwargs': {'enable_thinking': False}},
              {'messages': [{'role': 'user', 'content': 'two'}], 'tools': [dk.RAW_TURN_TOOL]}]
    rows = dk.canary_tables(call, ['base', 'trained', 'broken'], bodies)
    assert [(r['body'], r['model']) for r in rows] == [(b, m) for b in (0, 1) for m in ('base', 'trained', 'broken')]
    assert rows[0]['tables'] == [{5: -0.2, 6: -1.7}] * 2 and rows[1]['tables'][0] == {5: -0.9, 6: -1.7}
    assert rows[0]['prompt_tokens'] == 7
    assert 'tables' not in rows[2] and 'connection reset' in rows[2]['error']
    assert len(sent) == 2 * 2 * 2 + 2
    path, body = sent[0]
    assert path == '/chat/completions' and body['messages'] == bodies[0]['messages']
    assert body['chat_template_kwargs'] == {'enable_thinking': False}
    assert {k: body[k] for k in ('max_tokens', 'temperature', 'seed', 'logprobs', 'top_logprobs',
                                 'return_tokens_as_token_ids')} == {
        'max_tokens': 1, 'temperature': 0, 'seed': 0, 'logprobs': True, 'top_logprobs': 20,
        'return_tokens_as_token_ids': True}
    # The failing model is asked once per body, so the second body starts at the sixth request.
    assert sent[5][1]['tools'] == [dk.RAW_TURN_TOOL] and 'model' not in bodies[0]


def test_raw_turn_sends_the_thinking_switch():
    asked = []

    def root_call(path, body):
        asked.append((path, body))
        return ({'tokens': [2, 3], 'count': 2} if path == '/tokenize' else {'prompt': '<bos>p'}), 0.01

    def call(path, body):
        asked.append((path, body))
        return {'choices': [{'text': 'out', 'finish_reason': 'stop'}]}, 1.0

    turns = [dk.raw_turn(call, root_call, 'm', thinking) for thinking in (False, True)]
    tokenize = [body for path, body in asked if path == '/tokenize']
    assert [b['chat_template_kwargs'] for b in tokenize] == [{'enable_thinking': False}, {'enable_thinking': True}]
    assert [t['thinking'] for t in turns] == [False, True] and turns[1]['text'] == 'out'


def test_render_requests_write_token_ids(tmp_path, monkeypatch):
    import urllib.request
    from types import SimpleNamespace

    tree = ast.parse(EVAL.read_text())
    render = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'render_requests')
    req_dir = tmp_path / 'requests'
    req_dir.mkdir()
    saved = {'messages': [{'role': 'user', 'content': 'hi'}], 'tools': None,
             'params': {'extra_body': {'chat_template_kwargs': {'enable_thinking': True}}}}
    (req_dir / 'request_0003.json').write_text(json.dumps(saved))
    # A token-id file of an earlier render must not be read as a saved request.
    (req_dir / 'request_0001.tokens.json').write_text('[1]')
    posted = []

    class Reply:
        def __init__(self, data):
            self.data = json.dumps(data).encode()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return self.data

    def urlopen(req, timeout):
        body = json.loads(req.data)
        posted.append((req.full_url, body))
        return Reply({'tokens': [2, 105, 9], 'count': 3} if req.full_url.endswith('/tokenize') else {'prompt': 'P'})

    monkeypatch.setattr(urllib.request, 'urlopen', urlopen)
    logs = []
    space = {'json': json, 're': __import__('re'), 'log': logs.append, 'REQ_DIR': req_dir,
             'server': SimpleNamespace(base_url='http://127.0.0.1:8000/v1')}
    exec(compile(ast.Module([render], []), str(EVAL), 'exec'), space)
    space['render_requests']()
    assert logs == [] and [url for url, _ in posted] == ['http://127.0.0.1:8000/tokenize',
                                                          'http://127.0.0.1:8000/detokenize']
    assert posted[0][1]['chat_template_kwargs'] == {'enable_thinking': True}
    assert json.loads((req_dir / 'request_0003.tokens.json').read_text()) == [2, 105, 9]
    assert (req_dir / 'request_0003.rendered.txt').read_text() == '# 3 tokens\nP'
    assert sorted(p.name for p in req_dir.iterdir()) == ['request_0001.tokens.json', 'request_0003.json',
                                                          'request_0003.rendered.txt', 'request_0003.tokens.json']


def test_the_canary_runs_inside_the_guarded_probe_and_records_the_tokenizer():
    tree = ast.parse(EVAL.read_text())
    guarded = next(n for n in ast.walk(tree) if isinstance(n, ast.Try) and 'adapter_probe(' in ast.unparse(n.body))
    body = ast.unparse(guarded.body)
    assert "RUN_DIR / 'canary.json'" in body and 'canary_tables(' in body and "report['canary_requests']" in body
    assert "'tokenizer.json'" in body and "report['tokenizer_sha256']" in body
    assert "report['adapter_settings'] = adapter_settings(" in body
    turns = next(n for n in ast.walk(tree) if isinstance(n, ast.Try) and 'raw_turns(' in ast.unparse(n.body))
    assert "PROBE_DIR / 'raw_turn.json'" in ast.unparse(turns.body)


def test_raw_turns_keep_the_other_turn_when_one_fails():
    def root_call(path, body):
        if path == '/tokenize' and body['chat_template_kwargs']['enable_thinking']:
            raise OSError('400 unknown field')
        return ({'tokens': [2, 3], 'count': 2} if path == '/tokenize' else {'prompt': '<bos>p'}), 0.01

    def call(path, body):
        return {'choices': [{'text': f'out {body["model"]}', 'finish_reason': 'stop'}]}, 1.0

    turns = dk.raw_turns(call, root_call, ['base', 'trained'])
    assert [(t['model'], t['thinking']) for t in turns] == [(m, k) for m in ('base', 'trained') for k in (False, True)]
    assert [t['text'] for t in turns[::2]] == ['out base', 'out trained']
    assert all(set(t) == {'model', 'thinking', 'error'} and '400 unknown field' in t['error'] for t in turns[1::2])


def test_adapter_settings_read_the_config_of_each_served_adapter(tmp_path):
    peft_dir = tmp_path / 'adapters' / 'trained'
    peft_dir.mkdir(parents=True)
    (peft_dir / 'adapter_config.json').write_text(json.dumps({'r': 16, 'lora_alpha': 8, 'peft_type': 'LORA'}))
    (peft_dir / 'adapter_model.safetensors').write_bytes(b'x')
    bare = tmp_path / 'adapters' / 'bare.safetensors'
    bare.write_bytes(b'x')
    settings = dk.adapter_settings({'trained': peft_dir / 'adapter_model.safetensors', 'bare': bare})
    assert settings['trained'] == {'r': 16, 'lora_alpha': 8}
    assert set(settings['bare']) == {'error'} and 'adapter_config.json' in settings['bare']['error']


def _fake_server(seconds_by_flight):
    """A call that counts requests in flight and answers with the seconds its level is given."""
    import threading
    state = {'now': 0, 'peak': 0, 'bodies': []}
    lock = threading.Lock()
    gate = threading.Event()

    def call(path, body):
        with lock:
            state['now'] += 1
            state['peak'] = max(state['peak'], state['now'])
            state['bodies'].append(body)
        gate.wait(0.05)
        with lock:
            level = state['peak']
            state['now'] -= 1
            if state['now'] == 0:
                state['peak'] = 0
        return {'usage': {'completion_tokens': body['max_tokens'], 'prompt_tokens': 10}}, seconds_by_flight[level]
    return call, state


def test_concurrency_speed_reads_the_per_stream_share_of_single_speed():
    call, state = _fake_server({1: 10.0, 2: 12.5, 3: 20.0})
    out = dk.concurrency_speed(call, 'g31', levels=(1, 2, 3), repeats=2, tokens=100)
    assert [r['in_flight'] for r in out['summary']] == [1, 2, 3] * 2
    decode = {r['in_flight']: r for r in out['summary'] if r['shape'] == 'decode'}
    assert decode[1]['tps_per_stream'] == 10.0 and decode[1]['share_of_single'] == 1.0
    assert decode[2]['tps_per_stream'] == 8.0 and decode[2]['share_of_single'] == 0.8
    assert decode[3]['share_of_single'] == 0.5 and decode[3]['tps_total'] == 15.0
    assert len(out['rows']) == 2 * 2 * (1 + 2 + 3)


def test_concurrency_speed_gives_every_request_its_own_first_line_and_a_fixed_length():
    call, state = _fake_server({1: 1.0, 2: 1.0})
    dk.concurrency_speed(call, 'g31', levels=(1, 2), repeats=1, tokens=50)
    firsts = [b['messages'][0]['content'].split('\n')[0] for b in state['bodies']]
    assert len(set(firsts)) == len(firsts)
    assert all(b['max_tokens'] == b['min_tokens'] == 50 and b['ignore_eos'] for b in state['bodies'])


def test_concurrency_speed_keeps_a_failed_request_as_a_row_with_its_error():
    def call(path, body):
        raise OSError('refused')
    out = dk.concurrency_speed(call, 'g31', levels=(1,), repeats=1, tokens=50)
    assert all('OSError' in r['error'] for r in out['rows'])
    assert out['summary'][0]['tps_per_stream'] is None
