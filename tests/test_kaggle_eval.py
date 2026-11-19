import argparse
import ast
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

import devset_kernel as dk
import kaggle_eval as ke

BASE = {'id': 'own/devobot-eval', 'title': 'devobot-eval', 'code_file': 'eval.py', 'enable_gpu': 'true'}


@pytest.mark.parametrize('name', ['devobot-eval', 'smoke', 'a', '0x-1'])
def test_validate_name_accepts(name):
    assert ke.validate_kernel_name(name) == name


@pytest.mark.parametrize('name', ['', '-lead', 'Upper', 'under_score', 'sp ace', 'a/b', 'trail\n'])
def test_validate_name_rejects(name):
    with pytest.raises(SystemExit):
        ke.validate_kernel_name(name)


def test_named_metadata_changes_only_id_and_title():
    meta = ke.named_kernel_metadata(BASE, 'own', 'smoke')
    assert meta == {**BASE, 'id': 'own/smoke', 'title': 'smoke'}
    assert BASE['id'] == 'own/devobot-eval'


def test_kernel_status_parses_cli_line():
    line = 'own/devobot-eval has status "KernelWorkerStatus.RUNNING"'
    assert ke.kernel_status(line) == 'RUNNING'
    assert ke.kernel_status('x has status "KernelWorkerStatus.QUEUED"\n') == 'QUEUED'


def test_kernel_status_missing_kernel_is_none():
    text = "Cannot access kernel 'own/nope' (Permission 'kernels.get' was denied)."
    assert ke.kernel_status(text) is None


@pytest.mark.parametrize('status,allowed', [
    ('RUNNING', False), ('QUEUED', False), ('NEW_SCRIPT', False), ('CANCEL_REQUESTED', False),
    ('SOMETHING_NEW', False),
    ('COMPLETE', True), ('ERROR', True), ('CANCEL_ACKNOWLEDGED', True), (None, True),
])
def test_push_allowed(status, allowed):
    assert ke.push_allowed(status) is allowed


def test_resolve_kernel_from_label(tmp_path):
    (tmp_path / 'lab').mkdir()
    (tmp_path / 'lab' / 'kernel.txt').write_text('smoke\n')
    assert ke.resolve_kernel('lab', None, tmp_path) == 'smoke'


def test_resolve_kernel_label_without_file_uses_default(tmp_path):
    assert ke.resolve_kernel('lab', None, tmp_path) == ke.DEFAULT_KERNEL


def test_resolve_kernel_explicit_wins_and_no_args_is_default(tmp_path):
    (tmp_path / 'lab').mkdir()
    (tmp_path / 'lab' / 'kernel.txt').write_text('smoke')
    assert ke.resolve_kernel('lab', 'other', tmp_path) == 'other'
    assert ke.resolve_kernel(None, None, tmp_path) == ke.DEFAULT_KERNEL


def test_prepare_named_kernel_dir(tmp_path):
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'eval.py').write_text('print(1)')
    (src / 'kernel-metadata.json').write_text(
        '{"id": "own/devobot-eval", "title": "devobot-eval", "code_file": "eval.py"}')
    out = ke.prepare_named_kernel(src, tmp_path / 'run' / 'kernel', 'own', 'smoke')
    assert (out / 'eval.py').read_text() == 'print(1)'
    meta = json.loads((out / 'kernel-metadata.json').read_text())
    assert meta == {'id': 'own/smoke', 'title': 'smoke', 'code_file': 'eval.py'}


def fake_kaggle(calls, status_out='', status_err='', output=None, push_fails=False, served=None):
    """Stands in for the kaggle CLI; `output` writes what `kernels output` would download into its -p directory.

    `datasets download` serves the run.json of the last upload, after the texts of `served` (None: no file).
    """
    stale = list(served or [])
    uploads = []

    def fake(*args, check=True, capture=False):
        calls.append(args)
        if args[:2] in (('datasets', 'version'), ('datasets', 'create')):
            uploads.append(Path(args[args.index('-p') + 1]))
        if args[:2] == ('datasets', 'download'):
            text = stale.pop(0) if stale else (uploads[-1] / 'run.json').read_text()
            if text is not None:
                (Path(args[args.index('-p') + 1]) / 'run.json').write_text(text)
        if args[:2] == ('kernels', 'status'):
            return subprocess.CompletedProcess(args, 0, status_out, status_err)
        if args[:2] == ('kernels', 'output') and output is not None:
            output(Path(args[args.index('-p') + 1]))
        if args[:2] == ('kernels', 'push') and push_fails:
            raise subprocess.CalledProcessError(1, ['kaggle', *args])
        return subprocess.CompletedProcess(args, 0, 'ready', '')
    return fake


RUNNING = 'own/devobot-eval has status "KernelWorkerStatus.RUNNING"\n'
MISSING = "Cannot access kernel 'own/x' (Permission 'kernels.get' was denied)."


def test_guard_exits_on_running(monkeypatch):
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], RUNNING))
    with pytest.raises(SystemExit, match='RUNNING'):
        ke.check_kernel_free('own/devobot-eval')


def test_guard_exits_on_non_terminal_status(monkeypatch):
    out = 'own/k has status "KernelWorkerStatus.NEW_SCRIPT"\n'
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], out))
    with pytest.raises(SystemExit, match='NEW_SCRIPT'):
        ke.check_kernel_free('own/k')


def test_guard_passes_for_complete(monkeypatch):
    out = 'own/k has status "KernelWorkerStatus.COMPLETE"\n'
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], out))
    ke.check_kernel_free('own/k')


def test_guard_passes_for_missing_kernel(monkeypatch):
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], '', MISSING))
    ke.check_kernel_free('own/x')


def test_guard_exits_on_unknown_error(monkeypatch):
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], '', 'connection reset'))
    with pytest.raises(SystemExit, match='could not read'):
        ke.check_kernel_free('own/x')


def run_args(tmp_path, force):
    sub = tmp_path / 'submission.zip'
    sub.write_text('zip')
    return argparse.Namespace(
        label='lab', submission=str(sub), tasks=None, repo=None, limit=None, concurrency=1,
        max_time_minutes=None, max_tool_calls=None, max_turns=None, timeout_seconds=None,
        timeout_hours=None, kernel='devobot-eval', force=force, and_runs=None)


def test_run_refused_makes_no_upload_or_push(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, RUNNING))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    with pytest.raises(SystemExit):
        ke.cmd_run(run_args(tmp_path, force=False))
    assert [c[:2] for c in calls] == [('kernels', 'status')]
    assert not (tmp_path / 'runs').exists()


def test_run_force_skips_guard_and_pushes(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, RUNNING))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    ke.cmd_run(run_args(tmp_path, force=True))
    heads = [c[:2] for c in calls]
    assert ('kernels', 'status') not in heads
    assert ('datasets', 'version') in heads
    assert ('kernels', 'push') in heads
    assert (tmp_path / 'runs' / 'lab' / 'kernel.txt').read_text() == 'devobot-eval'


def test_run_refuses_a_label_that_has_output(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    (tmp_path / 'runs' / 'lab' / 'output').mkdir(parents=True)
    with pytest.raises(SystemExit, match='already has output'):
        ke.cmd_run(run_args(tmp_path, force=False))
    assert calls == []
    calls.clear()
    ke.cmd_run(run_args(tmp_path, force=True))
    assert ('kernels', 'push') in [c[:2] for c in calls]


def test_failed_push_leaves_no_stale_kernel(monkeypatch, tmp_path):
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], COMPLETE, push_fails=True))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    (tmp_path / 'runs' / 'lab').mkdir(parents=True)
    (tmp_path / 'runs' / 'lab' / 'kernel.txt').write_text('devobot-eval-b')
    with pytest.raises(subprocess.CalledProcessError):
        ke.cmd_run(run_args(tmp_path, force=False))
    assert not (tmp_path / 'runs' / 'lab' / 'kernel.txt').exists()


COMPLETE = 'own/devobot-eval has status "KernelWorkerStatus.COMPLETE"\n'


def kernel_output(label, log='devobot-eval.log'):
    """What `kaggle kernels output` downloads for a run of `label`: results.tar.gz and the kernel log.

    With label None the tarball holds no run_meta.json, as when a run failed before writing it.
    """
    def write(dest: Path) -> None:
        name, meta = 'results/notes.txt', {}
        if label is not None:
            name, meta = 'results/run_meta.json', {
                'label': label, 'resolved': 1, 'tasks': 1, 'vllm_startup_s': 400.0, 'eval_wall_s': 100.0,
                'per_task': [{'id': 't1', 'resolved': True, 'duration_s': 100.0, 'tool_calls': 5, 'patch_chars': 10,
                              'error': ''}]}
        data = json.dumps(meta).encode()
        with tarfile.open(dest / 'results.tar.gz', 'w:gz') as tar:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        (dest / log).write_text('kernel log\n')
    return write


def pull_args(kernel=None, force=False):
    return argparse.Namespace(label='lab', kernel=kernel, force=force)


@pytest.fixture
def runs(monkeypatch, tmp_path):
    """A label directory with an earlier pull of the same label and a report written over it."""
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    out = tmp_path / 'runs' / 'lab' / 'output'
    (out / 'results').mkdir(parents=True)
    (out / 'results' / 'old.txt').write_text('old')
    (out / 'report.json').write_text('{}')
    return tmp_path / 'runs'


def label_dir_entries(runs: Path) -> list[str]:
    return sorted(p.name for p in (runs / 'lab').iterdir())


def test_pull_moves_a_matching_run_into_output(monkeypatch, runs, capsys):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE, output=kernel_output('lab')))
    ke.cmd_pull(pull_args())
    out = runs / 'lab' / 'output'
    assert json.loads((out / 'results' / 'run_meta.json').read_text())['label'] == 'lab'
    assert not (out / 'results' / 'old.txt').exists() and (out / 'report.json').read_text() == '{}'
    assert (out / 'devobot-eval.log').is_file() and (out / 'results.tar.gz').is_file()
    assert label_dir_entries(runs) == ['output']
    assert [c[:2] for c in calls] == [('kernels', 'status'), ('kernels', 'output')]
    assert 'lab: resolved 1/1' in capsys.readouterr().out


def test_pull_refuses_a_kernel_that_is_not_complete(monkeypatch, runs):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, RUNNING, output=kernel_output('lab')))
    with pytest.raises(SystemExit, match='RUNNING, not COMPLETE'):
        ke.cmd_pull(pull_args())
    assert [c[:2] for c in calls] == [('kernels', 'status')]
    assert (runs / 'lab' / 'output' / 'results' / 'old.txt').exists()
    calls.clear()
    ke.cmd_pull(pull_args(force=True))
    assert [c[:2] for c in calls] == [('kernels', 'output')]
    assert (runs / 'lab' / 'output' / 'results' / 'run_meta.json').exists()


def test_pull_refuses_a_kernel_of_unknown_status(monkeypatch, runs):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, '', MISSING, output=kernel_output('lab')))
    with pytest.raises(SystemExit, match='of unknown status, not COMPLETE'):
        ke.cmd_pull(pull_args())
    assert [c[:2] for c in calls] == [('kernels', 'status')]


@pytest.mark.parametrize('found, message', [('other-label', 'other-label'), (None, 'no run_meta.json')])
def test_pull_refuses_output_of_another_label(monkeypatch, runs, found, message):
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], COMPLETE, output=kernel_output(found)))
    with pytest.raises(SystemExit, match=message):
        ke.cmd_pull(pull_args())
    out = runs / 'lab' / 'output'
    assert sorted(p.name for p in out.iterdir()) == ['report.json', 'results']
    assert [p.name for p in (out / 'results').iterdir()] == ['old.txt']
    assert label_dir_entries(runs) == ['output']
    ke.cmd_pull(pull_args(force=True))
    assert (out / 'devobot-eval.log').is_file() and not (out / 'results' / 'old.txt').exists()


def test_pull_warns_when_the_kernel_is_not_the_recorded_one(monkeypatch, runs, capsys):
    (runs / 'lab' / 'kernel.txt').write_text('devobot-eval-b\n')
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE, output=kernel_output('lab')))
    ke.cmd_pull(pull_args(kernel='devobot-eval'))
    assert 'warning: lab was pushed to kernel devobot-eval-b, not devobot-eval' in capsys.readouterr().out
    assert calls[0][:3] == ('kernels', 'status', f'{ke.OWNER}/devobot-eval')
    ke.cmd_pull(pull_args(kernel='devobot-eval-b'))
    assert 'warning' not in capsys.readouterr().out


MODEL = 'gemma-4-31b-it-qat-w4a16-ct'
OTHER_MODEL = 'gemma-4-e4b-it-qat-w4a16-ct'


def make_zip(tmp_path, name='b.zip', model=MODEL):
    path = tmp_path / name
    with zipfile.ZipFile(path, 'w') as zf:
        zf.writestr('agent.yaml', f'name: coder\nmodel: {model}\ninstruction: hi\n')
    return path


def session_args(tmp_path, *specs, force=False):
    args = run_args(tmp_path, force)
    make_zip(tmp_path, 'submission.zip')
    args.and_runs = list(specs)
    return args


def test_run_without_and_writes_the_single_run_json(monkeypatch, tmp_path):
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    ke.cmd_run(run_args(tmp_path, force=False))
    literal = '{\n "label": "lab",\n "concurrency": 1,\n "task_ids": "all"\n}'
    assert (tmp_path / 'runs' / 'lab' / 'upload' / 'run.json').read_text() == literal
    assert (tmp_path / 'runs' / 'lab' / 'run.json').read_text() == literal
    assert sorted(p.name for p in (tmp_path / 'runs' / 'lab' / 'upload').iterdir()) == [
        'dataset-metadata.json', 'run.json', 'submission.zip']
    assert not (tmp_path / 'runs' / 'lab' / 'session.json').exists()


def test_run_with_and_writes_both_entries_and_zips(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    tasks = tmp_path / 'b-tasks.txt'
    tasks.write_text('t1\nt2\n')
    zip_b = make_zip(tmp_path)
    ke.cmd_run(session_args(tmp_path, f'ref={zip_b},tasks={tasks},concurrency=2,max-time-minutes=30'))
    upload = tmp_path / 'runs' / 'lab' / 'upload'
    cfg = json.loads((upload / 'run.json').read_text())
    assert cfg == {'label': 'lab', 'concurrency': 1, 'task_ids': 'all', 'runs': [
        {'label': 'lab', 'submission': 'submission.zip'},
        {'label': 'ref', 'submission': 'submission-ref.zip', 'task_ids': ['t1', 't2'], 'concurrency': 2,
         'max_time_minutes': 30.0}]}
    assert (upload / 'submission.zip').read_bytes() == (tmp_path / 'submission.zip').read_bytes()
    assert (upload / 'submission-ref.zip').read_bytes() == zip_b.read_bytes()
    assert [c[:2] for c in calls].count(('datasets', 'version')) == 1
    assert [c[:2] for c in calls].count(('kernels', 'push')) == 1
    for index, name in enumerate(['lab', 'ref']):
        label_dir = tmp_path / 'runs' / name
        assert (label_dir / 'kernel.txt').read_text() == 'devobot-eval'
        assert (label_dir / 'pushed_at.txt').exists()
        assert json.loads((label_dir / 'run.json').read_text()) == cfg
        assert json.loads((label_dir / 'session.json').read_text()) == {
            'kernel': 'devobot-eval', 'labels': ['lab', 'ref'], 'index': index}


def test_and_entry_without_overrides_carries_only_label_and_zip(monkeypatch, tmp_path):
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    ke.cmd_run(session_args(tmp_path, f'submission={make_zip(tmp_path)}'))
    cfg = json.loads((tmp_path / 'runs' / 'lab' / 'upload' / 'run.json').read_text())
    assert cfg['runs'][1] == {'label': 'submission', 'submission': 'submission-submission.zip'}
    assert (tmp_path / 'runs' / 'lab' / 'upload' / 'submission-submission.zip').exists()


@pytest.mark.parametrize('spec', [
    'nolabelzip', '=b.zip', 'ref=', 'bad/label=b.zip', 'ref=b.zip,tasks', 'ref=b.zip,colour=red',
    'ref=b.zip,concurrency=two', 'ref=b.zip,tasks=missing.txt', 'ref=missing.zip', 'ref=b.zip,concurrency=1,concurrency=2',
])
def test_bad_and_syntax_is_refused_before_anything_happens(monkeypatch, tmp_path, spec):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    monkeypatch.chdir(tmp_path)
    make_zip(tmp_path)
    with pytest.raises(SystemExit):
        ke.cmd_run(session_args(tmp_path, spec))
    assert calls == []
    assert not (tmp_path / 'runs').exists()


@pytest.mark.parametrize('specs', [['lab=b.zip'], ['ref=b.zip', 'ref=b.zip']])
def test_duplicate_label_is_refused_before_anything_happens(monkeypatch, tmp_path, specs):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    monkeypatch.chdir(tmp_path)
    make_zip(tmp_path)
    with pytest.raises(SystemExit, match='more than once'):
        ke.cmd_run(session_args(tmp_path, *specs))
    assert calls == []
    assert not (tmp_path / 'runs').exists()


def test_not_a_zip_is_refused_before_anything_happens(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    (tmp_path / 'plain.zip').write_text('not a zip')
    with pytest.raises(SystemExit, match='not a zip'):
        ke.cmd_run(session_args(tmp_path, f'ref={tmp_path / "plain.zip"}'))
    assert calls == [] and not (tmp_path / 'runs').exists()


def test_first_zip_that_is_not_a_zip_is_refused_when_there_is_an_and(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    args = session_args(tmp_path, f'ref={make_zip(tmp_path)}')
    (tmp_path / 'submission.zip').write_text('not a zip')
    with pytest.raises(SystemExit, match='not a zip'):
        ke.cmd_run(args)
    assert calls == [] and not (tmp_path / 'runs').exists()


def test_zips_with_different_models_are_refused_before_anything_happens(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    with pytest.raises(SystemExit, match='different models'):
        ke.cmd_run(session_args(tmp_path, f'ref={make_zip(tmp_path, model=OTHER_MODEL)}'))
    assert calls == [] and not (tmp_path / 'runs').exists()


def test_zip_without_agent_yaml_is_refused_before_anything_happens(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    empty = tmp_path / 'empty.zip'
    with zipfile.ZipFile(empty, 'w') as zf:
        zf.writestr('notes.txt', 'x')
    with pytest.raises(SystemExit, match='empty.zip'):
        ke.cmd_run(session_args(tmp_path, f'ref={empty}'))
    assert calls == [] and not (tmp_path / 'runs').exists()


def test_unsafe_first_label_is_refused_when_there_is_an_and(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    args = session_args(tmp_path, f'ref={make_zip(tmp_path)}')
    args.label = 'bad label'
    with pytest.raises(SystemExit, match='bad label'):
        ke.cmd_run(args)
    assert calls == [] and not (tmp_path / 'runs').exists()


def test_empty_tasks_file_in_an_and_is_refused(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    (tmp_path / 'none.txt').write_text('\n \n')
    with pytest.raises(SystemExit, match='no task ids'):
        ke.cmd_run(session_args(tmp_path, f'ref={make_zip(tmp_path)},tasks={tmp_path / "none.txt"}'))
    assert calls == [] and not (tmp_path / 'runs').exists()


def test_and_label_with_output_is_refused_before_anything_happens(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    (tmp_path / 'runs' / 'ref' / 'output').mkdir(parents=True)
    with pytest.raises(SystemExit, match='ref already has output'):
        ke.cmd_run(session_args(tmp_path, f'ref={make_zip(tmp_path)}'))
    assert calls == []
    assert not (tmp_path / 'runs' / 'lab').exists()
    ke.cmd_run(session_args(tmp_path, f'ref={make_zip(tmp_path)}', force=True))
    assert ('kernels', 'push') in [c[:2] for c in calls]


def test_busy_kernel_refuses_a_session(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, RUNNING))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    with pytest.raises(SystemExit, match='RUNNING'):
        ke.cmd_run(session_args(tmp_path, f'ref={make_zip(tmp_path)}'))
    assert [c[:2] for c in calls] == [('kernels', 'status')]
    assert not (tmp_path / 'runs').exists()


def test_failed_session_push_leaves_no_stale_session(monkeypatch, tmp_path):
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], COMPLETE, push_fails=True))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    for name in ('lab', 'ref'):
        (tmp_path / 'runs' / name).mkdir(parents=True)
        (tmp_path / 'runs' / name / 'kernel.txt').write_text('old')
        (tmp_path / 'runs' / name / 'session.json').write_text('{}')
    with pytest.raises(subprocess.CalledProcessError):
        ke.cmd_run(session_args(tmp_path, f'ref={make_zip(tmp_path)}'))
    for name in ('lab', 'ref'):
        assert not (tmp_path / 'runs' / name / 'kernel.txt').exists()
        assert not (tmp_path / 'runs' / name / 'session.json').exists()


def session_output(labels, log='devobot-eval.log', skip=()):
    """What a two-run kernel downloads: a directory per label holding results.tar.gz, and the kernel log."""
    def write(dest: Path) -> None:
        for name in labels:
            if name in skip:
                continue
            (dest / name).mkdir()
            kernel_output(name)(dest / name)
            (dest / name / log).unlink()
        (dest / log).write_text('kernel log\n')
    return write


def start_session(runs: Path, labels=('lab', 'ref'), kernel='devobot-eval'):
    for index, name in enumerate(labels):
        (runs / name).mkdir(parents=True, exist_ok=True)
        (runs / name / 'kernel.txt').write_text(kernel)
        (runs / name / 'session.json').write_text(json.dumps({'kernel': kernel, 'labels': list(labels), 'index': index}))


def test_pull_of_a_session_places_every_label(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    start_session(tmp_path / 'runs')
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE, output=session_output(['lab', 'ref'])))
    ke.cmd_pull(pull_args())
    assert [c[:2] for c in calls] == [('kernels', 'status'), ('kernels', 'output')]
    for name in ('lab', 'ref'):
        out = tmp_path / 'runs' / name / 'output'
        assert json.loads((out / 'results' / 'run_meta.json').read_text())['label'] == name
        assert (out / 'devobot-eval.log').is_file() and (out / 'results.tar.gz').is_file()
        assert sorted(p.name for p in (tmp_path / 'runs' / name).iterdir()) == [
            'kernel.txt', 'output', 'session.json']
    text = capsys.readouterr().out
    assert 'lab: resolved 1/1' in text and 'ref: resolved 1/1' in text


def test_pull_of_a_session_from_the_second_label(monkeypatch, tmp_path):
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    start_session(tmp_path / 'runs')
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], COMPLETE, output=session_output(['lab', 'ref'])))
    ke.cmd_pull(argparse.Namespace(label='ref', kernel=None, force=False))
    assert (tmp_path / 'runs' / 'lab' / 'output' / 'results' / 'run_meta.json').is_file()
    assert (tmp_path / 'runs' / 'ref' / 'output' / 'results' / 'run_meta.json').is_file()


def test_pull_of_a_session_keeps_an_existing_output_of_another_label(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    start_session(tmp_path / 'runs')
    (tmp_path / 'runs' / 'ref' / 'output').mkdir()
    (tmp_path / 'runs' / 'ref' / 'output' / 'mine.txt').write_text('keep')
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], COMPLETE, output=session_output(['lab', 'ref'])))
    ke.cmd_pull(pull_args())
    assert [p.name for p in (tmp_path / 'runs' / 'ref' / 'output').iterdir()] == ['mine.txt']
    assert (tmp_path / 'runs' / 'lab' / 'output' / 'results' / 'run_meta.json').is_file()
    assert 'ref: skipped, output/ already exists' in capsys.readouterr().out


def test_pull_of_a_session_never_replaces_the_asked_label_without_force(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    start_session(tmp_path / 'runs')
    for name in ('lab', 'ref'):
        (tmp_path / 'runs' / name / 'output').mkdir()
        (tmp_path / 'runs' / name / 'output' / 'mine.txt').write_text('keep')
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE, output=session_output(['lab', 'ref'])))
    ke.cmd_pull(pull_args())
    text = capsys.readouterr().out
    assert 'lab: skipped, output/ already exists' in text and 'ref: skipped, output/ already exists' in text
    assert ('kernels', 'output') not in [c[:2] for c in calls]
    ke.cmd_pull(pull_args(force=True))
    for name in ('lab', 'ref'):
        assert (tmp_path / 'runs' / name / 'output' / 'results' / 'run_meta.json').is_file()


def test_pull_of_a_session_skips_a_missing_label_and_places_the_rest(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    start_session(tmp_path / 'runs')
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], COMPLETE, output=session_output(['lab', 'ref'], skip=['ref'])))
    ke.cmd_pull(pull_args())
    assert (tmp_path / 'runs' / 'lab' / 'output' / 'results' / 'run_meta.json').is_file()
    assert not (tmp_path / 'runs' / 'ref' / 'output').exists()
    assert 'ref: skipped, the download has no ref/' in capsys.readouterr().out


def test_pull_of_a_session_refuses_when_the_asked_label_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    start_session(tmp_path / 'runs')
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], COMPLETE, output=session_output(['lab', 'ref'], skip=['ref'])))
    with pytest.raises(SystemExit, match='ref'):
        ke.cmd_pull(argparse.Namespace(label='ref', kernel=None, force=False))
    assert not (tmp_path / 'runs' / 'lab' / 'output').exists()
    assert not (tmp_path / 'runs' / 'ref' / 'output').exists()
    assert sorted(p.name for p in (tmp_path / 'runs' / 'lab').iterdir()) == ['kernel.txt', 'session.json']


def wrong_label_output(dest: Path) -> None:
    session_output(['lab', 'ref'])(dest)
    (dest / 'ref' / 'results.tar.gz').unlink()
    kernel_output('elsewhere')(dest / 'ref')


def test_pull_of_a_session_skips_a_run_that_names_another_label(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    start_session(tmp_path / 'runs')
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], COMPLETE, output=wrong_label_output))
    ke.cmd_pull(pull_args())
    assert (tmp_path / 'runs' / 'lab' / 'output').is_dir() and not (tmp_path / 'runs' / 'ref' / 'output').exists()
    text = capsys.readouterr().out
    assert 'ref: skipped' in text and 'elsewhere' in text


def test_pull_of_a_session_refuses_the_asked_label_when_it_names_another(monkeypatch, tmp_path):
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    start_session(tmp_path / 'runs')
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], COMPLETE, output=wrong_label_output))
    with pytest.raises(SystemExit, match='elsewhere'):
        ke.cmd_pull(argparse.Namespace(label='ref', kernel=None, force=False))
    assert not (tmp_path / 'runs' / 'lab' / 'output').exists()


def failed_entry_output(dest: Path) -> None:
    """Entry ref raised: its directory holds failure.json and a partial results/, no run_meta.json."""
    session_output(['lab', 'ref'], skip=['ref'])(dest)
    (dest / 'ref' / 'results').mkdir(parents=True)
    (dest / 'ref' / 'results' / 'llm_calls.json').write_text('[]')
    (dest / 'ref' / 'failure.json').write_text(json.dumps({'label': 'ref', 'error': "RuntimeError('boom')"}))


@pytest.mark.parametrize('asked', ['lab', 'ref'])
def test_pull_of_a_session_with_a_failed_entry_needs_no_force(monkeypatch, tmp_path, capsys, asked):
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    start_session(tmp_path / 'runs')
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], COMPLETE, output=failed_entry_output))
    ke.cmd_pull(argparse.Namespace(label=asked, kernel=None, force=False))
    assert (tmp_path / 'runs' / 'lab' / 'output' / 'results' / 'run_meta.json').is_file()
    failed = tmp_path / 'runs' / 'ref' / 'output' / 'results'
    assert json.loads((failed / 'failure.json').read_text())['error'] == "RuntimeError('boom')"
    assert not (failed / 'run_meta.json').exists()
    assert "ref: the entry failed: RuntimeError('boom')" in capsys.readouterr().out


def fresh_args(tmp_path, **over):
    args = run_args(tmp_path, force=False)
    tasks = tmp_path / 'plain40.txt'
    tasks.write_text('a__b-1\nc__d-2\n')
    sound = tmp_path / 'sound_plain.txt'
    sound.write_text('a__b-1\nc__d-2\ne__f-3\n')
    args.tasks, args.source, args.arm, args.sound = str(tasks), 'fresh-pr', 'plain', str(sound)
    for key, value in over.items():
        setattr(args, key, value)
    return args


def fresh_hashes(source='fresh-pr'):
    manifest = json.loads((ke.FRESH_LISTS / 'manifest.json').read_text())
    task_file = {'fresh-pr': 'tasks_pr.jsonl', 'fresh-issue': 'tasks_issue.jsonl'}[source]
    return {'bundle_sha256': manifest['bundle']['sha256'], 'tasks_sha256': manifest['files'][task_file]['sha256']}


def test_fresh_run_writes_the_source_and_mounts_the_dataset(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    ke.cmd_run(fresh_args(tmp_path))
    cfg = json.loads((tmp_path / 'runs' / 'lab' / 'upload' / 'run.json').read_text())
    assert cfg == {'label': 'lab', 'concurrency': 1, 'task_ids': ['a__b-1', 'c__d-2'], 'source': 'fresh-pr',
                   'arm': 'plain', **fresh_hashes()}
    push = next(c for c in calls if c[:2] == ('kernels', 'push'))
    kernel_dir = Path(push[push.index('-p') + 1])
    meta = json.loads((kernel_dir / 'kernel-metadata.json').read_text())
    base = ke.named_kernel_metadata(json.loads((ke.KERNEL_DIR / 'kernel-metadata.json').read_text()), ke.OWNER,
                                    'devobot-eval')
    assert meta == {**base, 'dataset_sources': base['dataset_sources'] + [ke.FRESH_DATASET]}
    run_sha = hashlib.sha256((tmp_path / 'runs' / 'lab' / 'upload' / 'run.json').read_bytes()).hexdigest()
    assert (kernel_dir / 'eval.py').read_text() == stamped((ke.KERNEL_DIR / 'eval.py').read_text(), run_sha)


def test_paths_arm_sets_workspace_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    ke.cmd_run(fresh_args(tmp_path, arm='paths'))
    cfg = json.loads((tmp_path / 'runs' / 'lab' / 'upload' / 'run.json').read_text())
    assert cfg['arm'] == 'paths' and cfg['workspace_paths'] is True


def test_fresh_run_refuses_an_id_outside_the_sound_list(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    args = fresh_args(tmp_path)
    Path(args.sound).write_text('a__b-1\n')
    with pytest.raises(SystemExit, match='c__d-2'):
        ke.cmd_run(args)
    assert not any(c[:2] in (('datasets', 'version'), ('kernels', 'push')) for c in calls)


def test_fresh_run_refuses_when_the_dataset_is_missing(monkeypatch, tmp_path):
    calls = []
    plain = fake_kaggle(calls, COMPLETE)

    def fake(*args, check=True, capture=False):
        if args[:3] == ('datasets', 'status', ke.FRESH_DATASET):
            calls.append(args)
            return subprocess.CompletedProcess(args, 1, '404 not found', '')
        return plain(*args, check=check, capture=capture)
    monkeypatch.setattr(ke, 'kaggle', fake)
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    with pytest.raises(SystemExit, match='devobot-fresh'):
        ke.cmd_run(fresh_args(tmp_path))
    assert not any(c[:2] in (('datasets', 'version'), ('kernels', 'push')) for c in calls)


def test_fresh_source_needs_an_arm_and_a_task_file(monkeypatch, tmp_path):
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    for over in ({'arm': None}, {'tasks': None}):
        with pytest.raises(SystemExit):
            ke.cmd_run(fresh_args(tmp_path, **over))


GUARD_LINE = "EXPECTED_RUN_SHA256 = ''"


def stamped(text: str, run_sha: str) -> str:
    assert text.splitlines().count(GUARD_LINE) == 1
    return text.replace(GUARD_LINE, f"EXPECTED_RUN_SHA256 = '{run_sha}'")


@pytest.mark.parametrize('kernel', ['devobot-eval', 'smoke'])
def test_every_push_goes_out_from_a_copy_that_names_the_hash_of_the_uploaded_run_json(monkeypatch, tmp_path, kernel):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    source = (ke.KERNEL_DIR / 'eval.py').read_bytes()
    args = run_args(tmp_path, force=False)
    args.kernel = kernel
    ke.cmd_run(args)
    push = next(c for c in calls if c[:2] == ('kernels', 'push'))
    kernel_dir = Path(push[push.index('-p') + 1])
    assert kernel_dir == tmp_path / 'runs' / 'lab' / 'kernel'
    run_sha = hashlib.sha256((tmp_path / 'runs' / 'lab' / 'upload' / 'run.json').read_bytes()).hexdigest()
    assert (kernel_dir / 'eval.py').read_text() == stamped(source.decode(), run_sha)
    assert (ke.KERNEL_DIR / 'eval.py').read_bytes() == source
    base = json.loads((ke.KERNEL_DIR / 'kernel-metadata.json').read_text())
    assert json.loads((kernel_dir / 'kernel-metadata.json').read_text()) == ke.named_kernel_metadata(
        base, ke.OWNER, kernel)


@pytest.mark.parametrize('text', ['print(1)\n', f'{GUARD_LINE}\nprint(1)\n{GUARD_LINE}\n',
                                  f"EXPECTED_RUN_SHA256 = '{'a' * 64}'\n", f'  {GUARD_LINE}\n'])
def test_a_kernel_text_without_the_guard_line_once_is_refused_before_any_kaggle_call(monkeypatch, tmp_path, text):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'eval.py').write_text(text)
    shutil.copy(ke.KERNEL_DIR / 'kernel-metadata.json', src / 'kernel-metadata.json')
    monkeypatch.setattr(ke, 'KERNEL_DIR', src)
    with pytest.raises(SystemExit, match='EXPECTED_RUN_SHA256'):
        ke.cmd_run(run_args(tmp_path, force=False))
    assert calls == [] and not (tmp_path / 'runs').exists()
    assert (src / 'eval.py').read_text() == text


def test_the_eval_kernel_holds_the_guard_line_once():
    assert (ke.KERNEL_DIR / 'eval.py').read_text().splitlines().count(GUARD_LINE) == 1


def eval_guard_space(tmp_path, run_text: str, expected: str) -> tuple[dict, ast.stmt, list]:
    """The guard call of eval.py with its shared block and refuse_session, run against a stand-in run dataset."""
    text = (ke.KERNEL_DIR / 'eval.py').read_text()
    tree = ast.parse(text)
    run_dir = tmp_path / 'datasets' / 'own' / 'devobot-runs'
    run_dir.mkdir(parents=True)
    (run_dir / 'run.json').write_text(run_text)
    logs = []
    space = {'sys': sys, 'log': logs.append, 'RUN_DIR': run_dir, 'EXPECTED_RUN_SHA256': expected}
    exec(dk.block_of(text, 'shared'), space)
    refuse = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'refuse_session']
    exec(compile(ast.Module(refuse, []), 'eval.py', 'exec'), space)
    call = next(n for n in tree.body if isinstance(n, ast.Expr) and 'guard_run_file(' in ast.unparse(n))
    return space, call, logs


def run_guard(space: dict, call: ast.stmt) -> None:
    exec(compile(ast.Module([call], []), 'eval.py', 'exec'), space)


def test_eval_guard_runs_on_when_the_mounted_run_json_is_the_pushed_one(tmp_path):
    run_text = '{\n "label": "lab"\n}'
    space, call, logs = eval_guard_space(tmp_path, run_text, hashlib.sha256(run_text.encode()).hexdigest())
    run_guard(space, call)
    assert len(logs) == 1 and 'session refused' not in logs[0]


def test_eval_guard_refuses_a_stale_mount_with_the_label_and_both_hashes(tmp_path):
    run_text = '{\n "label": "earlier"\n}'
    pushed = hashlib.sha256(b'{\n "label": "lab"\n}').hexdigest()
    space, call, logs = eval_guard_space(tmp_path, run_text, pushed)
    with pytest.raises(SystemExit):
        run_guard(space, call)
    mounted = hashlib.sha256(run_text.encode()).hexdigest()
    assert len(logs) == 1 and logs[0].startswith('session refused, nothing run:')
    assert "'earlier'" in logs[0] and mounted[:12] in logs[0] and pushed[:12] in logs[0]
    assert mounted[:13] not in logs[0] and pushed[:13] not in logs[0]


def test_eval_guard_with_an_empty_constant_logs_that_it_is_off_and_runs_on(tmp_path):
    space, call, logs = eval_guard_space(tmp_path, '{"label": "lab"}', '')
    run_guard(space, call)
    assert len(logs) == 1 and 'guard off' in logs[0]


def top_level_index(tree: ast.Module, needle: str) -> int:
    return next(i for i, n in enumerate(tree.body) if needle in ast.unparse(n))


def test_eval_guard_runs_on_the_mounted_run_json_before_anything_slow():
    tree = ast.parse((ke.KERNEL_DIR / 'eval.py').read_text())
    guard = top_level_index(tree, 'guard_run_file(RUN_DIR')
    call = "guard_run_file(RUN_DIR / 'run.json', EXPECTED_RUN_SHA256, log, refuse_session)"
    assert ast.unparse(tree.body[guard]) == call
    assert top_level_index(tree, 'RUN_DIR = ') < guard
    assert top_level_index(tree, 'def refuse_session') < guard
    for slow in ("'pip', 'install'", 'import torch', 'import litellm', 'VllmServer(', 'run_cfg = json.loads('):
        assert guard < top_level_index(tree, slow), slow


def test_fresh_run_refuses_a_manifest_without_the_task_file_hash(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    lists = tmp_path / 'fresh'
    lists.mkdir()
    (lists / 'manifest.json').write_text(json.dumps({
        'bundle': {'file': 'snapshots.bundle', 'sha256': 'ab'}, 'files': {'tasks_issue.jsonl': {'sha256': 'cd'}}}))
    monkeypatch.setattr(ke, 'FRESH_LISTS', lists)
    with pytest.raises(SystemExit, match='tasks_pr.jsonl'):
        ke.cmd_run(fresh_args(tmp_path))
    assert calls == []
    assert not (tmp_path / 'runs').exists()


def test_fresh_run_reads_the_sound_list_of_its_arm_by_default(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    lists = tmp_path / 'fresh'
    lists.mkdir()
    (lists / 'manifest.json').write_text((ke.FRESH_LISTS / 'manifest.json').read_text())
    monkeypatch.setattr(ke, 'FRESH_LISTS', lists)
    with pytest.raises(SystemExit, match='sound_paths.txt'):
        ke.cmd_run(fresh_args(tmp_path, arm='paths', sound=None))
    assert calls == [] and not (tmp_path / 'runs').exists()
    (lists / 'sound_paths.txt').write_text('c__d-2\na__b-1\n')
    ke.cmd_run(fresh_args(tmp_path, arm='paths', sound=None))
    assert ('kernels', 'push') in [c[:2] for c in calls]


def test_fresh_session_checks_the_ids_of_every_entry(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    args = fresh_args(tmp_path)
    make_zip(tmp_path, 'submission.zip')
    outside = tmp_path / 'outside.txt'
    outside.write_text('e__f-3\ng__h-4\n')
    args.and_runs = [f'ref={make_zip(tmp_path)},tasks={outside}']
    with pytest.raises(SystemExit, match='g__h-4'):
        ke.cmd_run(args)
    assert not (tmp_path / 'runs').exists()
    # An entry cannot name its own source or arm, so every entry runs on the session's.
    for option in ('source=fresh-issue', 'arm=paths'):
        args.and_runs = [f'ref={make_zip(tmp_path)},{option}']
        with pytest.raises(SystemExit, match='unknown'):
            ke.cmd_run(args)
    assert not (tmp_path / 'runs').exists()
    assert not any(c[:2] in (('datasets', 'version'), ('kernels', 'push')) for c in calls)
    inside = tmp_path / 'inside.txt'
    inside.write_text('e__f-3\n')
    args.and_runs = [f'ref={make_zip(tmp_path)},tasks={inside}']
    ke.cmd_run(args)
    cfg = json.loads((tmp_path / 'runs' / 'lab' / 'upload' / 'run.json').read_text())
    assert cfg['source'] == 'fresh-pr' and cfg['arm'] == 'plain'
    assert cfg['runs'] == [{'label': 'lab', 'submission': 'submission.zip'},
                           {'label': 'ref', 'submission': 'submission-ref.zip', 'task_ids': ['e__f-3']}]


@pytest.mark.parametrize('options', [['--arm', 'paths'], ['--sound', 'sound.txt'], ['--arm', 'plain', '--sound', 's']])
def test_arm_or_sound_without_source_is_refused_before_anything_happens(monkeypatch, tmp_path, options):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    args = run_args(tmp_path, force=False)
    tasks = tmp_path / 'plain40.txt'
    tasks.write_text('a__b-1\n')
    monkeypatch.setattr('sys.argv', ['kaggle_eval.py', 'run', '--label', 'lab', '--submission', args.submission,
                                     '--tasks', str(tasks), *options])
    with pytest.raises(SystemExit, match='--source'):
        ke.main()
    assert calls == [] and not (tmp_path / 'runs').exists()


def test_probe_only_is_written_to_run_json(monkeypatch, tmp_path):
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    args = run_args(tmp_path, force=False)
    args.probe_only = True
    ke.cmd_run(args)
    assert json.loads((tmp_path / 'runs' / 'lab' / 'upload' / 'run.json').read_text())['probe_only'] is True


def test_concurrency_speed_is_written_to_run_json_only_when_asked(monkeypatch, tmp_path):
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    args = run_args(tmp_path, force=False)
    args.concurrency_speed = True
    ke.cmd_run(args)
    assert json.loads((tmp_path / 'runs' / 'lab' / 'upload' / 'run.json').read_text())['concurrency_speed'] is True
    plain = run_args(tmp_path, force=False)
    plain.label = 'lab2'
    ke.cmd_run(plain)
    assert 'concurrency_speed' not in json.loads((tmp_path / 'runs' / 'lab2' / 'upload' / 'run.json').read_text())


def test_a_run_without_the_flag_has_no_probe_key(monkeypatch, tmp_path):
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle([], COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    ke.cmd_run(run_args(tmp_path, force=False))
    assert 'probe_only' not in json.loads((tmp_path / 'runs' / 'lab' / 'upload' / 'run.json').read_text())


def test_run_waits_until_the_dataset_serves_its_run_json(monkeypatch, tmp_path):
    calls, naps = [], []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE, served=['{"label": "earlier"}', None]))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    monkeypatch.setattr(ke.time, 'sleep', naps.append)
    ke.cmd_run(run_args(tmp_path, force=False))
    heads = [c[:2] for c in calls]
    assert heads.count(('datasets', 'download')) == 3
    assert heads.index(('kernels', 'push')) > max(i for i, h in enumerate(heads) if h == ('datasets', 'download'))
    assert len(naps) == 2


def test_run_does_not_push_when_the_dataset_keeps_an_earlier_run_json(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE, served=['{"label": "earlier"}'] * 3))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    monkeypatch.setattr(ke.time, 'sleep', lambda s: None)
    clock = iter([0, 100, 1000, 2000])
    monkeypatch.setattr(ke.time, 'time', lambda: next(clock))
    with pytest.raises(SystemExit, match='does not serve'):
        ke.cmd_run(run_args(tmp_path, force=False))
    assert ('kernels', 'push') not in [c[:2] for c in calls]
    assert not (tmp_path / 'runs' / 'lab' / 'kernel.txt').exists()


CANARY_NAMES = ['probe0', 'probe1', 'probe2', 'probe3', 'first_request']


def canary_row(name: str) -> dict:
    return {'name': name, 'body': {'messages': [{'role': 'user', 'content': name}],
                                   'chat_template_kwargs': {'enable_thinking': False}}, 'input_ids': [2, 3, 4]}


def canary_prompts_file(tmp_path, rows=None) -> Path:
    """The output of train_render.py prompts: one JSON line per prompt with its body and token ids."""
    rows = rows if rows is not None else [canary_row(name) for name in CANARY_NAMES]
    path = tmp_path / 'canary.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return path


def test_run_with_canary_uploads_the_bodies_without_token_ids_and_pins_them_in_run_json(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    args = run_args(tmp_path, force=False)
    args.canary = str(canary_prompts_file(tmp_path))
    ke.cmd_run(args)
    upload = tmp_path / 'runs' / 'lab' / 'upload'
    canary = json.loads((upload / 'canary.json').read_text())
    assert canary == [{'name': name, 'body': canary_row(name)['body']} for name in CANARY_NAMES]
    run_cfg = json.loads((upload / 'run.json').read_text())
    assert run_cfg['canary_sha256'] == hashlib.sha256((upload / 'canary.json').read_bytes()).hexdigest()
    pushed = (tmp_path / 'runs' / 'lab' / 'kernel' / 'eval.py').read_text()
    assert f"EXPECTED_RUN_SHA256 = '{hashlib.sha256((upload / 'run.json').read_bytes()).hexdigest()}'" in pushed


@pytest.mark.parametrize('rows', [[], [{'name': 'x', 'input_ids': [1]}], [{'name': 'x', 'body': {'tools': []}}]],
                         ids=['empty', 'no body', 'no messages'])
def test_a_canary_without_request_bodies_is_refused_before_anything_happens(monkeypatch, tmp_path, rows):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    args = run_args(tmp_path, force=False)
    args.canary = str(canary_prompts_file(tmp_path, rows))
    with pytest.raises(SystemExit, match='canary'):
        ke.cmd_run(args)
    assert calls == [] and not (tmp_path / 'runs').exists()


NOT_A_CANARY = {
    '4 prompts': CANARY_NAMES[:4],
    '5 without the first request': ['probe0', 'probe1', 'probe2', 'probe3', 'probe4'],
    '6 prompts': [*CANARY_NAMES, 'probe4'],
}


@pytest.mark.parametrize('names', list(NOT_A_CANARY.values()), ids=list(NOT_A_CANARY))
def test_a_canary_that_is_not_five_prompts_with_a_first_request_is_refused_before_anything_happens(
        monkeypatch, tmp_path, names):
    calls = []
    monkeypatch.setattr(ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    monkeypatch.setattr(ke, 'RUNS_DIR', tmp_path / 'runs')
    args = run_args(tmp_path, force=False)
    args.canary = str(canary_prompts_file(tmp_path, [canary_row(name) for name in names]))
    with pytest.raises(SystemExit, match='5 prompts.*first_request'):
        ke.cmd_run(args)
    assert calls == [] and not (tmp_path / 'runs').exists()
