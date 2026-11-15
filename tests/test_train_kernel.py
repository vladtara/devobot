import importlib.util
import json
import math
import sys
import weakref
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def kernel(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location('train_kernel', ROOT / 'notebooks' / 'train' / 'train.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, 'train_kernel', module)
    (tmp_path / 'working').mkdir()
    monkeypatch.setattr(module, 'WORKING', tmp_path / 'working')
    monkeypatch.setattr(module, 'RUN', tmp_path / 'run')
    return module


def test_setup_needs_more_windows_than_the_held_out_ones(kernel):
    with pytest.raises(AssertionError, match='windows'):
        kernel.split_windows([{}] * kernel.HELDOUT)
    train, held = kernel.split_windows([{'i': i} for i in range(kernel.HELDOUT + 1)])
    assert len(train) == 1 and len(held) == kernel.HELDOUT


class Model:
    """A stand-in model that a weak reference can watch."""


def fake_steps(kernel, monkeypatch, tmp_path) -> list[str]:
    order = []
    monkeypatch.setattr(kernel, 'ADAPTER', tmp_path)
    (tmp_path / 'adapter_model.safetensors').write_bytes(b'')
    monkeypatch.setattr(kernel.importlib, 'import_module', lambda name: object())
    monkeypatch.setattr(kernel, 'versions', lambda: None)
    monkeypatch.setattr(kernel, 'model_files', lambda *a: None)
    refs = []

    def load(*args):
        model = Model()
        refs.append(weakref.ref(model))
        return model

    monkeypatch.setattr(kernel, 'load', load)
    monkeypatch.setattr(kernel, 'targets', lambda tl, model, expected: (model, {}))
    for name in ('run_training', 'export', 'canary', 'heldout'):
        monkeypatch.setattr(kernel, name, lambda *a, name=name: order.append(name))

    def window_step(name):
        def step(tl, peft_model, *rest):
            windows = next(r for r in rest if isinstance(r, list))
            order.append(name)
            return windows[0]
        return step

    def reload(tl, model_dir, reference):
        order.append('reload')
        order.append('model alive at the reload' if refs[0]() is not None else 'model freed')

    monkeypatch.setattr(kernel, 'loss_check', window_step('loss_check'))
    monkeypatch.setattr(kernel, 'reload_reference', window_step('reload_reference'))
    monkeypatch.setattr(kernel, 'reload', reload)
    return order


def ctx(windows: list) -> dict:
    return {'model_dir': Path('m'), 'expected': {}, 'model_name': 'm', 'sample': {}, 'prompts': [], 'crop': 64,
            'windows': windows, 'train': windows[:1], 'held': windows[1:]}


def test_the_trained_model_is_freed_before_the_reload_loads_a_second_base(kernel, monkeypatch, tmp_path):
    order = fake_steps(kernel, monkeypatch, tmp_path)
    kernel.rehearse(ctx([{'i': 0}, {'i': 1}, {'i': 2}]))
    assert order == ['loss_check', 'run_training', 'export', 'canary', 'heldout', 'reload_reference', 'reload',
                         'model freed']


def test_no_window_read_escapes_a_guard(kernel, monkeypatch, tmp_path):
    order = fake_steps(kernel, monkeypatch, tmp_path)
    kernel.rehearse(ctx([]))
    assert kernel.CHECKS['loss_check'] is False and kernel.CHECKS['reload'] is False and 'canary' in order
    assert 'reload' not in order


def test_the_record_is_kept_in_the_working_folder_after_each_stage(kernel, monkeypatch, tmp_path):
    fake_steps(kernel, monkeypatch, tmp_path)
    kept = []
    real = kernel.keep_outputs
    monkeypatch.setattr(kernel, 'keep_outputs', lambda finished=False: kept.append(finished) or real(finished))
    kernel.rehearse(ctx([]))
    record = json.loads((kernel.WORKING / 'rehearsal.json').read_text())
    assert len(kept) >= 8 and record['finished'] is False and record['checks']['loss_check'] is False


def test_outputs_are_kept_without_raising_when_the_working_folder_is_gone(kernel, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(kernel, 'WORKING', tmp_path / 'missing')
    kernel.keep_outputs()
    assert 'outputs not kept' in capsys.readouterr().out


def test_the_loss_rule_needs_every_step_and_a_falling_loss(kernel):
    falling = [3.0 - 0.25 * i for i in range(kernel.STEPS)]
    assert kernel.STEPS >= 9 and kernel.loss_trend(falling)[3] is True
    first, last, ratio, ok = kernel.loss_trend(falling)
    assert first == pytest.approx(sum(falling[:4]) / 4) and last == pytest.approx(sum(falling[-5:]) / 5)
    assert kernel.loss_trend([2.0] * kernel.STEPS)[3] is False
    assert kernel.loss_trend(falling[:-1])[3] is False
    assert kernel.loss_trend([math.nan] + falling[1:])[3] is False


class FakeTl:
    """The parts of train_lora that run_training, canary and reload call."""

    def __init__(self, kernel, losses: list[float], clock: list[float]):
        self.kernel, self.losses, self.clock = kernel, losses, clock

    @staticmethod
    def crop_window(window, n):
        return window if window['labelled'] else None

    def train(self, model, windows, settings, out_dir, on_step=None):
        out_dir.mkdir(parents=True)
        self.windows, self.settings = windows, settings
        for step, loss in enumerate(self.losses, 1):
            self.clock[0] += 100
            row = {'step': step, 'loss': loss, 'tokens': 128, 'labelled': 100, 'seconds': 100.0, 'peak_gb': 1.0}
            with (out_dir / 'steps.jsonl').open('a') as f:
                f.write(json.dumps(row) + '\n')
            if on_step(row):
                return {'stop': 'hook', 'steps': step, 'planned': settings['steps']}
        return {'stop': 'plan', 'steps': len(self.losses), 'planned': settings['steps']}

    @staticmethod
    def canary(model, prompts):
        return [{'name': p['name'], 'base': {'ids': [1]}, 'adapter': {'ids': [2]}, 'shift_max': 0.1} for p in prompts]

    @staticmethod
    def reloaded_logprobs(adapter_dir, base_factory, ids):
        return torch.tensor([-1.0, -2.0])


def training(kernel, monkeypatch, losses):
    clock = [0.0]
    monkeypatch.setattr(kernel.time, 'time', lambda: clock[0])
    tl = FakeTl(kernel, losses, clock)
    windows = [{'i': i, 'labelled': n, 'tokens': 128} for i, n in enumerate((40, 90, 0))]
    kernel.run_training(tl, object(), windows, 128)
    return tl


def test_training_repeats_the_window_with_the_most_labels_for_every_step(kernel, monkeypatch):
    tl = training(kernel, monkeypatch, [3.0 - 0.25 * i for i in range(kernel.STEPS)])
    assert tl.windows == [{'i': 1, 'labelled': 90, 'tokens': 128}] and tl.settings['steps'] == kernel.STEPS
    assert tl.settings['epochs'] == kernel.STEPS and tl.settings['accum'] == 1
    assert kernel.CHECKS['train'] is True and (kernel.WORKING / 'steps.jsonl').exists()


def test_the_time_guard_stops_the_training_and_the_verdict_names_it(kernel, monkeypatch, capsys):
    monkeypatch.setattr(kernel, 'TRAIN_SHARE_MINUTES', 4)
    training(kernel, monkeypatch, [3.0 - 0.25 * i for i in range(kernel.STEPS)])
    rows = (kernel.WORKING / 'steps.jsonl').read_text().splitlines()
    assert len(rows) == 2 and kernel.CHECKS['train'] is False
    assert 'time guard' in kernel.verdict_line(kernel.CHECKS) and 'step 2/' in capsys.readouterr().out
    assert json.loads((kernel.WORKING / 'rehearsal.json').read_text())['train']['stop'] == 'hook'


def test_the_time_guard_lets_the_last_step_finish(kernel, monkeypatch):
    monkeypatch.setattr(kernel, 'TRAIN_SHARE_MINUTES', kernel.STEPS * 100 / 60)
    training(kernel, monkeypatch, [3.0 - 0.25 * i for i in range(kernel.STEPS)])
    assert kernel.CHECKS['train'] is True and 'train' not in kernel.REASONS


def test_a_loss_that_does_not_fall_reads_fail(kernel, monkeypatch):
    training(kernel, monkeypatch, [2.0] * kernel.STEPS)
    assert kernel.CHECKS['train'] is False and 'train' in kernel.verdict_line(kernel.CHECKS)


def test_the_canary_skips_prompts_longer_than_its_limit(kernel):
    prompts = [{'name': 'short', 'input_ids': [1] * 10},
               {'name': 'long', 'input_ids': [1] * (kernel.CANARY_TOKENS + 1)}]
    kernel.canary(FakeTl(kernel, [], [0.0]), object(), prompts)
    rows = json.loads((kernel.WORKING / 'canary_peft.json').read_text())
    assert [r['name'] for r in rows] == ['short'] and kernel.CHECKS['canary'] is True
    assert kernel.RECORD['canary_skipped'] == ['long']


def test_the_reload_compares_with_the_rounded_adapter(kernel, monkeypatch):
    monkeypatch.setattr(kernel, 'rss_gb', lambda: 2.0)
    kernel.RECORD['load'] = {'rss_gb': 14.0}
    reference = {'ids': [1, 2, 3], 'rounded': torch.tensor([-1.0, -2.0 + 1e-5]), 'rounding': 0.02}
    kernel.reload(FakeTl(kernel, [], [0.0]), Path('m'), reference)
    assert kernel.CHECKS['reload'] is True and kernel.RECORD['reload']['rounding_diff'] == 0.02


def test_the_reload_refuses_a_second_base_that_would_pass_the_memory_ceiling(kernel, monkeypatch):
    monkeypatch.setattr(kernel, 'rss_gb', lambda: 12.0)
    kernel.RECORD['load'] = {'rss_gb': 14.0}
    tl = FakeTl(kernel, [], [0.0])
    tl.reloaded_logprobs = lambda *a: pytest.fail('loaded a second base')
    with pytest.raises(AssertionError, match='GiB'):
        kernel.reload(tl, Path('m'), {'ids': [1], 'rounded': torch.zeros(2), 'rounding': 0.0})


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
