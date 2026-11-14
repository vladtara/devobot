import hashlib
import io
import json
import subprocess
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
        for name in ('shared', 'sweep'):
            if dk.block_of(text, name) is not None:
                assert dk.block_of(text, name) == dk.block_of(canonical, name), f'{kernel}: run devset_kernel.py sync'


def test_sync_rewrites_only_the_carried_blocks_and_check_sees_the_difference(tmp_path):
    eval_py = tmp_path / 'notebooks' / 'eval' / 'eval.py'
    soundness_py = tmp_path / 'notebooks' / 'soundness' / 'soundness.py'
    eval_py.parent.mkdir(parents=True)
    soundness_py.parent.mkdir(parents=True)
    eval_py.write_text('before\n# >>> devset:shared\nold\n# <<< devset:shared\nafter\n')
    soundness_py.write_text('no blocks here\n')
    assert dk.main(['check', '--root', str(tmp_path)]) == 1
    assert dk.main(['sync', '--root', str(tmp_path)]) == 0
    assert dk.main(['check', '--root', str(tmp_path)]) == 0
    text = eval_py.read_text()
    canonical = (ROOT / 'tools' / 'devset_kernel.py').read_text()
    assert text.startswith('before\n') and text.endswith('after\n')
    assert dk.block_of(text, 'shared') == dk.block_of(canonical, 'shared')
    assert dk.block_of(text, 'sweep') is None
    assert soundness_py.read_text() == 'no blocks here\n'


def git(cwd, *args):
    return subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def make_synthetic_src_task(tmp_path):
    """A src-layout task whose gold patch makes answer() return 42 and whose test patch asserts it."""
    repo = tmp_path / 'repo'
    pkg = repo / 'src' / 'devset_synth_pkg'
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

    data = tmp_path / 'data'
    (data / 'snapshots').mkdir(parents=True)
    subprocess.run(['tar', '-czf', str(data / 'snapshots' / 'synth__src-1.tgz'), '-C', str(repo), '.'], check=True)

    (pkg / '__init__.py').write_text('def answer():\n    return 42\n')
    gold = git(repo, 'diff')
    git(repo, 'checkout', '-q', '--', '.')
    (repo / 'tests' / 'test_answer.py').write_text(
        'from devset_synth_pkg import answer\n\n\ndef test_answer():\n    assert answer() == 42\n')
    git(repo, 'add', '-N', 'tests/test_answer.py')
    test_patch = git(repo, 'diff')

    (data / 'tasks.jsonl').write_text(json.dumps({
        'instance_id': 'synth__src-1', 'repo': 'synth/src', 'base_commit': base,
        'problem_statement': 'answer() should return 42', 'patch': gold, 'test_patch': test_patch}) + '\n')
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
