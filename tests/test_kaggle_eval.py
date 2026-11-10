import argparse
import io
import json
import subprocess
import tarfile
from pathlib import Path

import pytest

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


def fake_kaggle(calls, status_out='', status_err='', output=None, push_fails=False):
    """Stands in for the kaggle CLI; `output` writes what `kernels output` would download into its -p directory."""
    def fake(*args, check=True, capture=False):
        calls.append(args)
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
        timeout_hours=None, kernel='devobot-eval', force=force)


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
