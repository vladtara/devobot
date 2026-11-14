import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def kernel(monkeypatch):
    spec = importlib.util.spec_from_file_location('train_kernel', ROOT / 'notebooks' / 'train' / 'train.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, 'train_kernel', module)
    return module


def test_setup_needs_more_windows_than_the_held_out_ones(kernel):
    with pytest.raises(AssertionError, match='windows'):
        kernel.split_windows([{}] * kernel.HELDOUT)
    train, held = kernel.split_windows([{'i': i} for i in range(kernel.HELDOUT + 1)])
    assert len(train) == 1 and len(held) == kernel.HELDOUT


def fake_steps(kernel, monkeypatch, tmp_path) -> list[str]:
    order = []
    monkeypatch.setattr(kernel, 'ADAPTER', tmp_path)
    (tmp_path / 'adapter_model.safetensors').write_bytes(b'')
    monkeypatch.setattr(kernel.importlib, 'import_module', lambda name: object())
    monkeypatch.setattr(kernel, 'versions', lambda: None)
    monkeypatch.setattr(kernel, 'model_files', lambda *a: None)
    monkeypatch.setattr(kernel, 'load', lambda *a: object())
    monkeypatch.setattr(kernel, 'targets', lambda *a: (object(), {}))
    for name in ('run_training', 'export', 'canary', 'heldout'):
        monkeypatch.setattr(kernel, name, lambda *a, name=name: order.append(name))

    def window_step(name):
        def step(tl, peft_model, *rest):
            windows = next(r for r in rest if isinstance(r, list))
            order.append(name)
            return windows[0]
        return step

    monkeypatch.setattr(kernel, 'loss_check', window_step('loss_check'))
    monkeypatch.setattr(kernel, 'reload', window_step('reload'))
    return order


def ctx(windows: list) -> dict:
    return {'model_dir': Path('m'), 'expected': {}, 'model_name': 'm', 'sample': {}, 'prompts': [], 'crop': 64,
            'windows': windows, 'train': windows[:1], 'held': windows[1:]}


def test_canary_and_held_out_loss_run_before_the_reload(kernel, monkeypatch, tmp_path):
    order = fake_steps(kernel, monkeypatch, tmp_path)
    kernel.rehearse(ctx([{'i': 0}, {'i': 1}, {'i': 2}]))
    assert order == ['loss_check', 'run_training', 'export', 'canary', 'heldout', 'reload']


def test_no_window_read_escapes_a_guard(kernel, monkeypatch, tmp_path):
    order = fake_steps(kernel, monkeypatch, tmp_path)
    kernel.rehearse(ctx([]))
    assert kernel.CHECKS['loss_check'] is False and kernel.CHECKS['reload'] is False and 'canary' in order


def test_targets_seeds_torch_before_the_attach(kernel):
    draws = []

    class Tl:
        target_modules = staticmethod(lambda model, cfg: [])
        module_shapes_of = staticmethod(lambda model, names: {})

        @staticmethod
        def attach(model, names, rank, alpha):
            draws.append(torch.rand(4))
            return torch.nn.Linear(2, 2)

    model = type('M', (), {'config': type('C', (), {'get_text_config': lambda self: None})()})()
    kernel.targets(Tl, model, {'modules': 0, 'trainable': 6})
    torch.rand(10)
    kernel.targets(Tl, model, {'modules': 0, 'trainable': 6})
    assert torch.equal(draws[0], draws[1])


def fake_install(kernel, monkeypatch, tmp_path, versions: list) -> list:
    """install() on a fake dataset; VERSIONS are the torchao versions pip reports, one per lookup."""
    calls = []
    data = tmp_path / 'data'
    data.mkdir()
    for name in kernel.CODE_FILES:
        (data / name).write_text('')
    monkeypatch.setattr(kernel, 'CODE', tmp_path / 'code')
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setattr(kernel.subprocess, 'run', lambda args, **k: calls.append(args[3:]))
    monkeypatch.setattr(kernel, 'installed_version', lambda name: versions.pop(0) if name == 'torchao' else '1')
    kernel.install(data)
    return calls


def test_install_uninstalls_an_old_torchao_after_the_pins(kernel, monkeypatch, tmp_path, capsys):
    calls = fake_install(kernel, monkeypatch, tmp_path, ['0.10.0', None])
    assert [c[:1] for c in calls] == [['install'], ['uninstall']] and calls[1][-1] == 'torchao' and '-y' in calls[1]
    assert 'rehearsal: torchao 0.10.0 was present' in capsys.readouterr().out


def test_install_says_when_torchao_is_absent(kernel, monkeypatch, tmp_path, capsys):
    calls = fake_install(kernel, monkeypatch, tmp_path, [None])
    assert [c[:1] for c in calls] == [['install']]
    assert 'rehearsal: torchao absent' in capsys.readouterr().out


def test_install_fails_when_torchao_survives_the_uninstall(kernel, monkeypatch, tmp_path):
    with pytest.raises(AssertionError, match='torchao'):
        fake_install(kernel, monkeypatch, tmp_path, ['0.10.0', '0.10.0'])
