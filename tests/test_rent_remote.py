import contextlib
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / 'tools' / 'rent' / 'remote_run.py'


@pytest.fixture
def rr(monkeypatch):
    spec = importlib.util.spec_from_file_location('remote_run', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, 'remote_run', module)
    return module


class FakeTl:
    """The parts of train_lora the stages after the load call."""
    DEFAULTS = {'lr': 1e-4, 'epochs': 2, 'accum': 8, 'warmup': 0.04, 'max_token_passes': 15e6, 'steps': None,
                'chunk': 1024, 'crop': None, 'save_every': 200, 'time_limit_hours': None, 'seed': 0,
                'base_name': 'google/gemma-4-31b-it-qat-w4a16-ct'}

    def __init__(self, clock: list, fail_lengths=(), step_seconds: float = 60.0, losses=None, fail_train=False,
                 eval_losses=None, eval_seconds=None, fail_evals=()):
        self.clock, self.fail_lengths, self.step_seconds = clock, fail_lengths, step_seconds
        self.losses, self.fail_train, self.measured, self.trained = losses, fail_train, [], None
        # Held-out evaluation, keyed by the step the model has trained to (0 before the first step).
        self.eval_losses, self.eval_seconds, self.fail_evals = eval_losses or {}, eval_seconds or {}, fail_evals
        self.step, self.evaluated, self.exports = 0, [], []

    @staticmethod
    def crop_window(window, n):
        return window

    @staticmethod
    def label_positions(spans, n):
        return None, [1]

    @staticmethod
    def plan_steps(windows, s):
        return [[0]] * s['steps']

    def measure(self, model, windows, lengths, chunk):
        self.measured.append(lengths[0])
        if lengths[0] in self.fail_lengths:
            raise torch.OutOfMemoryError('CUDA out of memory. Tried to allocate 2.00 GiB')
        rate = {8000: 600.0, 16000: 500.0, 30000: 400.0}.get(lengths[0], 1000.0)
        return [{'length': lengths[0], 'labelled': 9, 'seconds': round(lengths[0] / rate, 2), 'tokens_per_s': rate,
                 'peak_gb': 90.0}]

    def train(self, model, windows, settings, out_dir, shapes=None, on_step=None):
        self.trained = {'windows': windows, 'settings': settings}
        self.train_modes = []
        out_dir.mkdir(parents=True, exist_ok=True)
        if isinstance(model, torch.nn.Module):
            model.train()
        for step in range(1, settings['steps'] + 1):
            self.train_modes.append(model.training)
            if self.fail_train and step == 2:
                raise torch.OutOfMemoryError('CUDA out of memory')
            self.clock[0] += self.step_seconds
            self.step = step
            if isinstance(model, torch.nn.Module):
                with torch.no_grad():
                    for p in model.parameters():
                        p.fill_(float(step))
            loss = self.losses[step - 1] if self.losses else 3.0 - 0.01 * step
            row = {'step': step, 'loss': loss, 'tokens': 64, 'labelled': 25, 'seconds': self.step_seconds,
                   'peak_gb': 90.0}
            with (out_dir / 'steps.jsonl').open('a') as f:
                f.write(json.dumps(row) + '\n')
            if on_step(row):
                return {'stop': 'hook', 'steps': step, 'planned': settings['steps']}
        return {'stop': 'plan', 'steps': settings['steps'], 'planned': settings['steps']}

    def checked_export(self, model, out_dir, base_name, rank, alpha, shapes):
        out_dir.mkdir(parents=True, exist_ok=True)
        # The digest follows the weights, so a test can tell which step a folder holds.
        weights = [p.detach().numpy().tobytes() for p in model.parameters()] \
            if isinstance(model, torch.nn.Module) else []
        sha = hashlib.sha256(b''.join(weights)).hexdigest() if weights else 'a' * 64
        for name in ('adapter_keys.json', 'module_shapes.json'):
            (out_dir / name).write_text('{}')
        (out_dir / 'adapter_model.safetensors').write_text(sha)
        (out_dir / 'adapter_config.json').write_text(json.dumps({'r': rank, 'lora_alpha': alpha}))
        checkpoint = out_dir.parent.name == 'checkpoints'
        self.exports.append(f'checkpoints/{out_dir.name}' if checkpoint else out_dir.name)
        if not checkpoint:
            self.exported_steps = (out_dir.parent / 'steps.jsonl').read_text().count('\n') \
                if (out_dir.parent / 'steps.jsonl').exists() else 0
        return {'tensors': 2, 'parameters': 6, 'bytes': 2, 'sha256': sha}

    def window_loss(self, model, input_ids, spans, chunk):
        step = self.step
        self.evaluated.append({'step': step, 'training': model.training, 'grad': torch.is_grad_enabled(),
                               'adapter': not getattr(model, 'adapter_off', False)})
        seconds = self.eval_seconds.get(step, 1.0) if isinstance(self.eval_seconds, dict) else self.eval_seconds
        self.clock[0] += seconds
        if step in self.fail_evals:
            raise torch.OutOfMemoryError('CUDA out of memory. Tried to allocate 4.00 GiB')
        loss = self.eval_losses.get(step, 2.0 if step == 0 else 1.5)
        return torch.tensor(loss * 10), 10

    @staticmethod
    def adapter_problems(adapter_dir, shapes, sample):
        return []

    def round_adapter(self, model):
        self.rounded = True

    @staticmethod
    def canary(model, prompts):
        return [{'name': p['name'], 'tokens': len(p['input_ids']), 'base': {'ids': [1], 'logprobs': [-0.1]},
                 'adapter': {'ids': [2], 'logprobs': [-0.2]}, 'shift_max': 0.3} for p in prompts]

    @staticmethod
    def heldout_loss(model, windows, chunk):
        return {'base': 2.0, 'adapter': 1.5}


class Model(torch.nn.Module):
    """Six trainable weights standing in for the LoRA factors, and PEFT's switch for the adapter."""

    def __init__(self):
        super().__init__()
        self.lora = torch.nn.Linear(2, 2)
        self.adapter_off = False

    def zero_grad(self, set_to_none=True):
        self.zeroed = True

    @contextlib.contextmanager
    def disable_adapter(self):
        self.adapter_off = True
        try:
            yield
        finally:
            self.adapter_off = False


def clocked(rr, monkeypatch) -> list:
    clock = [1000.0]
    monkeypatch.setattr(rr.time, 'time', lambda: clock[0])
    rr.T_START = clock[0]
    return clock


def inputs(tmp_path: Path, heldout: bool = True, sessions: int = 3) -> dict:
    """The data files of an upload folder; returns the paths as remote_run's options name them."""
    windows = [{'source': f's{i // 2}', 'window': i % 2, 'input_ids': list(range(5, 40)), 'spans': [[10, 35]]}
               for i in range(2 * sessions)]
    files = {'train': tmp_path / 'train.jsonl', 'canary': tmp_path / 'canary.jsonl',
             'sample': tmp_path / 'sample_adapter_config.json', 'expected': tmp_path / 'expected.json'}
    files['train'].write_text(''.join(json.dumps(w) + '\n' for w in windows))
    names = ['probe0', 'probe1', 'probe2', 'probe3', 'first_request']
    files['canary'].write_text(''.join(json.dumps({'name': n, 'input_ids': [2, 3]}) + '\n' for n in names))
    files['sample'].write_text('{"r": 4, "lora_alpha": 8}\n')
    files['expected'].write_text('{}\n')
    if heldout:
        files['heldout'] = tmp_path / 'heldout.jsonl'
        files['heldout'].write_text(json.dumps(windows[0]) + '\n')
    return files


def argv(mode: str, files: dict, out: Path, *extra: str) -> list[str]:
    args = [mode, '--out', str(out), '--model', str(out.parent / 'model')]
    for key in ('train', 'canary', 'sample', 'expected', 'heldout'):
        if key in files:
            args += [f'--{key}', str(files[key])]
    if 'heldout' not in files:
        args.append('--no-heldout')
    return args + list(extra)


def fake_model_stages(rr, monkeypatch, tl) -> None:
    """The stages that need a card and the weights, replaced; everything after the attach runs as written."""
    monkeypatch.setattr(rr, 'check_cards', lambda: rr.CHECKS.update(cards=True) or True)
    monkeypatch.setattr(rr.importlib, 'import_module', lambda name: tl)
    monkeypatch.setattr(rr, 'load', lambda *a: rr.CHECKS.update(load=True) or (Model(), Path('model')))

    def targets(tl_, model, model_dir, args):
        rr.RECORD['targets'] = {'modules': 3, 'trainable': 6}
        rr.CHECKS['targets'] = True
        return model, {}

    monkeypatch.setattr(rr, 'targets', targets)


def test_the_verdict_prints_when_a_stage_raises(rr, monkeypatch, tmp_path, capsys):
    files = inputs(tmp_path)
    out = tmp_path / 'out'
    monkeypatch.setattr(rr, 'check_cards', lambda: rr.CHECKS.update(cards=True) or True)

    def broken(name):
        raise ImportError('no module named peft')

    monkeypatch.setattr(rr.importlib, 'import_module', broken)
    assert rr.main(argv('probe', files, out)) == 1
    text = capsys.readouterr().out
    assert 'rent: verdict FAIL load (ImportError: no module named peft) targets (did not run)' in text
    record = json.loads((out / 'rent.json').read_text())
    assert record['finished'] is True and record['verdict'].startswith('verdict FAIL load')
    assert record['checks']['overfit'] is False and record['checks']['canary'] is False


def test_no_visible_card_stops_before_the_load(rr, monkeypatch, tmp_path, capsys):
    files = inputs(tmp_path)
    monkeypatch.setattr(rr, 'nvidia_smi', lambda: [])
    monkeypatch.setattr(rr, 'load', lambda *a: pytest.fail('loaded without a card'))
    rr.main(argv('probe', files, tmp_path / 'out'))
    assert 'verdict FAIL cards (no card visible)' in capsys.readouterr().out


def test_a_used_output_folder_is_refused_and_its_record_kept(rr, tmp_path, capsys):
    files = inputs(tmp_path)
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'rent.json').write_text('{"verdict": "verdict PASS"}\n')
    assert rr.main(argv('probe', files, out)) == 1
    assert 'rent: verdict FAIL out (' in capsys.readouterr().out
    assert json.loads((out / 'rent.json').read_text()) == {'verdict': 'verdict PASS'}


def test_a_failing_measure_length_does_not_stop_the_run(rr, monkeypatch, tmp_path, capsys):
    clock = clocked(rr, monkeypatch)
    freed = []
    monkeypatch.setattr(rr, 'free_cuda', lambda: freed.append(True))
    tl = FakeTl(clock, fail_lengths=(16000,), step_seconds=1.0, losses=[3.0] * 50 + [1.0] * 50)
    fake_model_stages(rr, monkeypatch, tl)
    files = inputs(tmp_path)
    rr.main(argv('probe', files, tmp_path / 'out'))
    text = capsys.readouterr().out
    rows = rr.RECORD['measure']
    assert tl.measured == [1024, 8000, 16000, 30000] and 'OutOfMemoryError' in rows[1]['error'] and freed
    assert rr.CHECKS['measure'] is False and rr.REASONS['measure'] == 'length 16000: OutOfMemoryError'
    assert '\nrate: 8000=600.0 16000=OutOfMemoryError 30000=400.0\n' in text
    assert '\nprojected hours for 10000000 token passes: 6.94 (' in text
    assert rr.CHECKS['overfit'] is True and rr.CHECKS['export'] is True and rr.CHECKS['canary'] is True


@pytest.mark.parametrize('passes, rates, hours', [
    (10e6, [600.0, 500.0, 400.0], 10e6 / 400 / 3600),
    (15e6, [440.0], 15e6 / 440 / 3600),
    (10e6, [], None),
])
def test_projected_hours_use_the_slowest_measured_rate(rr, passes, rates, hours):
    rows = [{'length': 1000 * (i + 1), 'tokens_per_s': r} for i, r in enumerate(rates)]
    rows.append({'length': 99000, 'error': 'OutOfMemoryError: CUDA out of memory'})
    got = rr.projected_hours(passes, rows)
    assert got == hours if hours is None else math.isclose(got, hours)


def test_ten_million_passes_at_440_tokens_per_second_are_6_31_hours(rr):
    assert round(rr.projected_hours(10e6, [{'length': 30000, 'tokens_per_s': 440.0}]), 2) == 6.31


@pytest.mark.parametrize('losses, ok', [
    ([4.0] * 10 + [3.0] * 80 + [1.9] * 10, True),
    ([4.0] * 10 + [3.0] * 80 + [2.0] * 10, False),
    ([4.0] * 10 + [3.0] * 80 + [2.5] * 10, False),
    ([4.0] * 19, False),
])
def test_the_overfit_rule_is_the_last_ten_below_half_the_first_ten(rr, losses, ok):
    assert rr.overfit_rule(losses)[0] is ok


def test_too_few_steps_fail_the_overfit_rule_with_the_count(rr):
    ok, reason = rr.overfit_rule([3.0] * 12)
    assert ok is False and '12 steps' in reason


def test_the_overfit_stage_trains_100_steps_on_the_first_20_sessions(rr, monkeypatch, tmp_path, capsys):
    clock = clocked(rr, monkeypatch)
    losses = [3.0] * 10 + [2.0] * 80 + [1.0] * 10
    tl = FakeTl(clock, step_seconds=1.0, losses=losses)
    fake_model_stages(rr, monkeypatch, tl)
    files = inputs(tmp_path, sessions=25)
    rr.main(argv('probe', files, tmp_path / 'out'))
    settings = tl.trained['settings']
    assert {w['source'] for w in tl.trained['windows']} == {f's{i}' for i in range(20)}
    assert len(tl.trained['windows']) == 40
    assert (settings['steps'], settings['lr'], settings['accum'], settings['save_every']) == (100, 1e-4, 1, 0)
    assert rr.CHECKS['overfit'] is True and rr.RECORD['overfit']['first10'] == 3.0
    assert 'overfit steps=100 first10=3.0000 last10=1.0000 PASS' in capsys.readouterr().out


def test_the_overfit_learning_rate_is_taken_when_given(rr, monkeypatch, tmp_path):
    tl = FakeTl(clocked(rr, monkeypatch), step_seconds=1.0)
    fake_model_stages(rr, monkeypatch, tl)
    rr.main(argv('probe', inputs(tmp_path), tmp_path / 'out', '--lr', '3e-4', '--steps', '30'))
    assert tl.trained['settings']['lr'] == 3e-4 and tl.trained['settings']['steps'] == 30


def test_first_sessions_keep_every_window_of_the_first_n_sources_in_file_order(rr):
    windows = [{'source': s, 'window': i} for i, s in enumerate(['a', 'b', 'a', 'c', 'b', 'd'])]
    assert [w['window'] for w in rr.first_sessions(windows, 2)] == [0, 1, 2, 4]
    assert len(rr.first_sessions([{'input_ids': [1]}] * 5, 3)) == 3


def test_first_sessions_go_by_the_session_of_train_select_windows(rr):
    windows = [{'session': s, 'source': f'r{i}', 'window': i} for i, s in enumerate(['a', 'a', 'b', 'a', 'c'])]
    assert [w['window'] for w in rr.first_sessions(windows, 2)] == [0, 1, 2, 3]


def test_the_warm_up_pass_is_neither_a_row_nor_in_the_projection(rr, monkeypatch, tmp_path, capsys):
    tl = FakeTl(clocked(rr, monkeypatch), step_seconds=1.0)
    real = tl.measure

    def cold_first(model, windows, lengths, chunk):
        row = real(model, windows, lengths, chunk)
        if len(tl.measured) == 1:
            row[0]['tokens_per_s'] = 50.0
        return row

    tl.measure = cold_first
    fake_model_stages(rr, monkeypatch, tl)
    rr.main(argv('probe', inputs(tmp_path), tmp_path / 'out'))
    text = capsys.readouterr().out
    assert tl.measured == [1024, 8000, 16000, 30000] and rr.RECORD['measure_warmup']['tokens_per_s'] == 50.0
    assert [r['length'] for r in rr.RECORD['measure']] == [8000, 16000, 30000]
    assert math.isclose(rr.RECORD['projected_hours'], 10e6 / 400 / 3600)
    assert 'rent: measure warm-up length=1024 seconds=1.02 (not counted)' in text
    assert '\nrate: 8000=600.0 16000=500.0 30000=400.0\n' in text


def test_no_warm_up_pass_when_it_is_set_to_zero(rr, monkeypatch, tmp_path):
    tl = FakeTl(clocked(rr, monkeypatch), step_seconds=1.0)
    fake_model_stages(rr, monkeypatch, tl)
    rr.main(argv('probe', inputs(tmp_path), tmp_path / 'out', '--warmup-tokens', '0'))
    assert tl.measured == [8000, 16000, 30000] and 'measure_warmup' not in rr.RECORD


def test_the_time_guard_exports_what_exists(rr, monkeypatch, tmp_path, capsys):
    clock = clocked(rr, monkeypatch)
    tl = FakeTl(clock, step_seconds=150.0)
    fake_model_stages(rr, monkeypatch, tl)
    out = tmp_path / 'out'
    rr.main(argv('train', inputs(tmp_path), out, '--steps', '10', '--train-minutes', '6'))
    text = capsys.readouterr().out
    assert rr.RECORD['train']['stop'] == 'hook' and rr.RECORD['train_steps'] == 2
    assert 'time guard stopped it after 2 of 10 steps' in rr.REASONS['train']
    assert tl.exported_steps == 2 and rr.CHECKS['export'] is True
    assert (out / 'adapter' / 'adapter_model.safetensors').exists() and (out / 'canary_peft.json').exists()
    assert rr.CHECKS['heldout'] is True and 'verdict FAIL train (time guard' in text


def test_the_train_settings_reach_train_lora(rr, monkeypatch, tmp_path):
    tl = FakeTl(clocked(rr, monkeypatch), step_seconds=1.0)
    fake_model_stages(rr, monkeypatch, tl)
    rr.main(argv('train', inputs(tmp_path), tmp_path / 'out', '--steps', '4', '--crop', '30000',
                 '--save-every', '2'))
    s = tl.trained['settings']
    assert (s['lr'], s['epochs'], s['accum'], s['warmup'], s['max_token_passes']) == (1e-4, 2, 8, 0.04, 15e6)
    assert (s['crop'], s['save_every'], s['steps'], s['time_limit_hours']) == (30000, 2, 4, None)
    assert rr.CHECKS['train'] is True and 'measure' not in rr.CHECKS


def test_a_failed_training_still_exports_and_runs_the_canary(rr, monkeypatch, tmp_path, capsys):
    tl = FakeTl(clocked(rr, monkeypatch), step_seconds=1.0, fail_train=True)
    fake_model_stages(rr, monkeypatch, tl)
    rr.main(argv('train', inputs(tmp_path), tmp_path / 'out', '--steps', '4'))
    assert rr.CHECKS['train'] is False and 'OutOfMemoryError' in rr.REASONS['train']
    assert rr.CHECKS['export'] is True and rr.CHECKS['canary'] is True and tl.rounded
    assert 'verdict FAIL train (OutOfMemoryError' in capsys.readouterr().out


def test_no_stage_starts_after_the_time_limit(rr, monkeypatch, tmp_path, capsys):
    clock = clocked(rr, monkeypatch)
    tl = FakeTl(clock, step_seconds=1.0)
    real = tl.measure

    def slow_measure(*args):
        clock[0] += 50
        return real(*args)

    tl.measure = slow_measure
    fake_model_stages(rr, monkeypatch, tl)
    rr.main(argv('probe', inputs(tmp_path), tmp_path / 'out', '--time-limit-minutes', '2'))
    text = capsys.readouterr().out
    assert rr.CHECKS['measure'] is True and tl.trained is None
    assert 'past the time limit of 2 minutes' in rr.REASONS['overfit']
    assert 'past the time limit of 2 minutes' in rr.REASONS['canary']
    assert 'rent: verdict FAIL overfit (skipped at minute' in text


def test_a_probe_that_passes_says_so_and_records_each_stage(rr, monkeypatch, tmp_path, capsys):
    tl = FakeTl(clocked(rr, monkeypatch), step_seconds=1.0, losses=[3.0] * 10 + [2.0] * 80 + [1.0] * 10)
    fake_model_stages(rr, monkeypatch, tl)
    out = tmp_path / 'out'
    assert rr.main(argv('probe', inputs(tmp_path, heldout=False), out)) == 0
    assert 'rent: verdict PASS' in capsys.readouterr().out
    record = json.loads((out / 'rent.json').read_text())
    assert list(record['checks']) == ['inputs', 'cards', 'load', 'targets', 'measure', 'overfit', 'export',
                                      'compare', 'canary']
    assert record['rate'] == {'8000': 600.0, '16000': 500.0, '30000': 400.0}
    assert math.isclose(record['projected_hours'], 10e6 / 400 / 3600)


def test_the_canary_rows_carry_the_rank_and_alpha_of_the_export(rr, monkeypatch, tmp_path):
    tl = FakeTl(clocked(rr, monkeypatch), step_seconds=1.0)
    fake_model_stages(rr, monkeypatch, tl)
    out = tmp_path / 'out'
    rr.main(argv('train', inputs(tmp_path), out, '--steps', '2', '--rank', '8', '--alpha', '4'))
    rows = json.loads((out / 'canary_peft.json').read_text())
    assert [r['name'] for r in rows][-1] == 'first_request' and len(rows) == 5
    assert all((r['r'], r['lora_alpha']) == (8, 4) for r in rows)


def test_measure_and_overfit_run_through_the_real_trainer_on_a_tiny_cpu_model(rr, tmp_path, capsys):
    import train_lora as tl
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration
    text = {'hidden_size': 32, 'intermediate_size': 64, 'num_hidden_layers': 2, 'num_attention_heads': 2,
            'head_dim': 16, 'global_head_dim': 16, 'num_key_value_heads': 1, 'num_global_key_value_heads': 1,
            'vocab_size': 128, 'vocab_size_per_layer_input': 128, 'hidden_size_per_layer_input': 0,
            'sliding_window': 8, 'layer_types': ['sliding_attention', 'full_attention'],
            'final_logit_softcapping': 30.0}
    torch.manual_seed(0)
    model = Gemma4ForConditionalGeneration(Gemma4Config(text_config=text, vision_config=None, audio_config=None))
    model.config.use_cache = False
    rr.OUT = tmp_path / 'out'
    args = rr.parse_args(['probe', '--out', str(rr.OUT), '--device', 'cpu', '--lengths', '32,64', '--lr', '1e-2',
                          '--sessions', '2', '--steps', '40', '--crop', '24', '--warmup-tokens', '16'])
    args.base_name = tl.DEFAULTS['base_name']
    windows = [{'source': f's{i % 3}', 'input_ids': [(7 * i + j) % 120 + 4 for j in range(30)], 'spans': [[5, 30]]}
               for i in range(6)]
    rr.measure(tl, model, windows, args)
    rr.overfit(tl, model, windows, {}, args)
    text = capsys.readouterr().out
    assert [r['length'] for r in rr.RECORD['measure']] == [32, 64] and rr.CHECKS['measure'] is True
    assert rr.RECORD['measure_warmup']['length'] == 16 and 'measure warm-up length=16 seconds=' in text
    assert 'rate: 32=' in text and 'projected hours for 10000000 token passes: ' in text
    assert rr.RECORD['overfit_steps'] == 40 and rr.RECORD['overfit']['windows'] == 4
    assert rr.CHECKS['overfit'] is True, rr.RECORD['overfit']['rule']


def test_an_error_frees_the_cache_after_the_stage(rr, monkeypatch, tmp_path):
    rr.OUT = tmp_path
    freed = []
    monkeypatch.setattr(rr, 'free_cuda', lambda: freed.append(True))

    def oom():
        raise torch.OutOfMemoryError('CUDA out of memory')

    assert rr.guarded('measure', oom) is None and freed == [True] and rr.CHECKS['measure'] is False
    assert rr.guarded('cards', lambda: 3) == 3 and freed == [True]


def test_a_train_run_without_eval_every_prints_and_records_what_it_did_before(rr, monkeypatch, tmp_path, capsys):
    tl = FakeTl(clocked(rr, monkeypatch), step_seconds=30.0)
    fake_model_stages(rr, monkeypatch, tl)
    out = tmp_path / 'out'
    assert rr.main(argv('train', inputs(tmp_path), out, '--steps', '4', '--save-every', '2',
                        '--train-minutes', '60')) == 0
    lines = capsys.readouterr().out.replace(str(tmp_path), '<tmp>').splitlines()
    settings = ("{'lr': 0.0001, 'epochs': 2, 'accum': 8, 'warmup': 0.04, 'max_token_passes': 15000000.0, 'steps': 4, "
                "'chunk': 1024, 'crop': None, 'save_every': 2, 'seed': 0, "
                "'base_name': 'google/gemma-4-31b-it-qat-w4a16-ct', 'time_limit_hours': None}")
    canary = [f'rent: canary {n} tokens=2 base_top1=1 adapter_top1=2 shift_max=0.3000'
              for n in ('probe0', 'probe1', 'probe2', 'probe3', 'first_request')]
    assert lines == [
        'rent: mode=train windows train=6 heldout=1 canary=5 out=<tmp>/out time_limit_minutes=None',
        f'rent: train windows=6 planned_steps=4 settings={settings}',
        'rent: train stop=plan steps=4/4 loss first=2.99 last=2.96 cards=none',
        'rent: export tensors=2 parameters=6 bytes=2 '
        'sha256=bfc0ba7b53942e0e9227ebd5d484fd621f15380529415915dc097877194607ba ok',
        'rent: compare problems=0 ok', *canary,
        'rent: heldout base=2.0000 adapter=1.5000 windows=1 cards=none',
        'rent: verdict PASS minutes=2.0 cards=none']
    record = json.loads((out / 'rent.json').read_text())
    assert list(record) == ['inputs', 'checks', 'reasons', 'finished', 'minutes', 'targets', 'train', 'train_steps',
                            'export', 'problems', 'heldout', 'verdict']
    assert list(record['checks']) == ['inputs', 'cards', 'load', 'targets', 'train', 'export', 'compare', 'canary',
                                      'heldout']
    assert tl.trained['settings']['save_every'] == 2 and tl.exports == ['adapter'] and tl.evaluated == []
    assert not (out / 'adapter_best').exists() and not (out / 'canary_peft_best.json').exists()


def run_eval(rr, monkeypatch, tmp_path, tl, *extra, heldout_windows: int = 1):
    """A fake train run with the given options and HELDOUT_WINDOWS held-out windows; returns the output folder, the
    exit code and the record."""
    fake_model_stages(rr, monkeypatch, tl)
    files = inputs(tmp_path)
    window = json.loads(files['heldout'].read_text())
    files['heldout'].write_text(''.join(json.dumps({**window, 'window': i}) + '\n' for i in range(heldout_windows)))
    out = tmp_path / 'out'
    code = rr.main(argv('train', files, out, *extra))
    return out, code, json.loads((out / 'rent.json').read_text()) if (out / 'rent.json').exists() else None


def printed(capsys) -> list[str]:
    return capsys.readouterr().out.splitlines()


def test_the_curve_is_printed_recorded_and_its_lowest_point_exported(rr, monkeypatch, tmp_path, capsys):
    tl = FakeTl(clocked(rr, monkeypatch), step_seconds=30.0, eval_losses={0: 2.0, 2: 1.6, 4: 1.2, 6: 1.4})
    out, code, record = run_eval(rr, monkeypatch, tmp_path, tl, '--steps', '6', '--eval-every', '2')
    lines = printed(capsys)
    assert code == 0
    assert 'rent: heldout step=0 loss=2.0000 seconds=1.0' in lines
    for step, loss, ratio in ((2, '1.6000', '0.8000'), (4, '1.2000', '0.6000'), (6, '1.4000', '0.7000')):
        assert f'rent: heldout step={step} loss={loss} base=2.0000 ratio={ratio} seconds=1.0' in lines
    assert 'rent: best step=4 loss=1.2000 ratio=0.6000' in lines
    assert record['eval_every'] == 2 and record['eval_windows'] == 1 and record['heldout_base']['loss'] == 2.0
    curve = record['heldout_curve']
    assert [(r['step'], r['loss'], r['checkpoint']) for r in curve] == [
        (2, pytest.approx(1.6), 'checkpoints/step-2'), (4, pytest.approx(1.2), 'checkpoints/step-4'),
        (6, pytest.approx(1.4), 'checkpoints/step-6')]
    assert record['heldout_best'] == {'step': 4, 'loss': pytest.approx(1.2), 'ratio': pytest.approx(0.6)}
    assert sorted(p.name for p in (out / 'checkpoints').iterdir()) == ['step-2', 'step-4', 'step-6']
    weights = {name: (out / name / 'adapter_model.safetensors').read_text()
               for name in ('adapter', 'adapter_best', 'checkpoints/step-4')}
    assert weights['adapter_best'] == weights['checkpoints/step-4'] != weights['adapter']
    assert record['folders'] == {'adapter': 6, 'adapter_best': 4, 'checkpoints/step-2': 2,
                                 'checkpoints/step-4': 4, 'checkpoints/step-6': 6}
    assert 'rent: compare_best problems=0 ok' in lines and record['checks']['compare_best'] is True
    best_canary = json.loads((out / 'canary_peft_best.json').read_text())
    assert [r['name'] for r in best_canary] == [r['name'] for r in json.loads((out / 'canary_peft.json').read_text())]
    assert set(best_canary[0]) == {'name', 'tokens', 'base', 'adapter', 'shift_max', 'r', 'lora_alpha'}
    assert record['checks']['canary_best'] is True and record['checks']['best'] is True
    assert [(e['step'], e['adapter']) for e in tl.evaluated] == [(0, False), (2, True), (4, True), (6, True)]
    assert not any(e['training'] or e['grad'] for e in tl.evaluated) and tl.train_modes == [True] * 6
    assert [line for line in lines if 'verdict' in line][0].startswith('rent: verdict PASS best=4 minutes=')


def test_the_best_step_ties_go_to_the_earlier_one(rr, monkeypatch, tmp_path, capsys):
    tl = FakeTl(clocked(rr, monkeypatch), step_seconds=30.0, eval_losses={2: 1.2, 4: 1.2, 6: 1.3})
    out, code, record = run_eval(rr, monkeypatch, tmp_path, tl, '--steps', '6', '--eval-every', '2')
    assert record['heldout_best']['step'] == 2 and record['folders']['adapter_best'] == 2
    assert (out / 'adapter_best' / 'adapter_model.safetensors').read_text() == \
        (out / 'checkpoints' / 'step-2' / 'adapter_model.safetensors').read_text()
    assert 'rent: best adapter_best/ holds step 2: sha256 equal to checkpoints/step-2' in printed(capsys)


def test_best_row_skips_errors_and_the_base(rr):
    rows = [{'step': 0, 'loss': 0.1}, {'step': 3, 'error': 'OutOfMemoryError: x'}, {'step': 6, 'loss': 1.2},
            {'step': 9, 'loss': 1.1}, {'step': 12, 'loss': 1.1}, {'step': 15, 'loss': 0.5, 'error': 'weights not kept'}]
    assert rr.best_row(rows)['step'] == 9
    assert rr.best_row([{'step': 3, 'error': 'x'}]) is None and rr.best_row([]) is None


def test_no_second_folder_when_the_best_step_is_the_last(rr, monkeypatch, tmp_path, capsys):
    tl = FakeTl(clocked(rr, monkeypatch), step_seconds=30.0, eval_losses={2: 1.6, 4: 1.4, 6: 1.2})
    out, code, record = run_eval(rr, monkeypatch, tmp_path, tl, '--steps', '6', '--eval-every', '2')
    lines = printed(capsys)
    assert code == 0 and 'rent: best step=6 is the last step: adapter/ holds it, no adapter_best/' in lines
    assert not (out / 'adapter_best').exists() and not (out / 'canary_peft_best.json').exists()
    assert 'adapter_best' not in record['folders'] and 'export_best' not in record['checks']
    assert tl.exports.count('adapter') == 1 and 'adapter_best' not in tl.exports
    assert [line for line in lines if 'verdict' in line][0].startswith('rent: verdict PASS best=6 ')


def test_the_last_step_is_evaluated_when_the_time_guard_stops_the_run(rr, monkeypatch, tmp_path, capsys):
    tl = FakeTl(clocked(rr, monkeypatch), step_seconds=60.0)
    out, code, record = run_eval(rr, monkeypatch, tmp_path, tl, '--steps', '10', '--eval-every', '3',
                                 '--train-minutes', '5.5')
    assert record['train']['stop'] == 'hook' and record['train_steps'] == 5
    assert [r['step'] for r in record['heldout_curve']] == [3, 5]
    assert (out / 'checkpoints' / 'step-5').is_dir() and 'rent: heldout step=5 loss=1.5000 base=2.0000 ' \
        'ratio=0.7500 seconds=1.0' in printed(capsys)


def test_one_slow_evaluation_does_not_stop_the_run_early(rr, monkeypatch, tmp_path):
    # Steps of 60 s and evaluations of 10 s fit 12 minutes with a margin; the 300 s evaluation at step 2 uses that
    # margin up but leaves room for every step. A guard that took it for the step time, or kept it as the
    # estimate of the evaluation still to come, would stop after step 2.
    clock = clocked(rr, monkeypatch)
    tl = FakeTl(clock, step_seconds=60.0, eval_seconds={0: 10.0, 2: 300.0, 4: 10.0, 6: 10.0})
    out, code, record = run_eval(rr, monkeypatch, tmp_path, tl, '--steps', '6', '--eval-every', '2',
                                 '--train-minutes', '12')
    assert record['train']['stop'] == 'plan' and record['train_steps'] == 6
    assert clock[0] - 1000.0 == 10 + 6 * 60 + 300 + 10 + 10


def test_evaluation_time_counts_and_the_last_evaluation_ends_before_the_deadline(rr, monkeypatch, tmp_path):
    # Steps of 60 s and evaluations of 50 s after each: a guard blind to the evaluations would run 9 steps in
    # 9.5 minutes; one blind to the evaluation after the next step would run step 5 and end at 600 s.
    clock = clocked(rr, monkeypatch)
    tl = FakeTl(clock, step_seconds=60.0, eval_seconds=50.0)
    out, code, record = run_eval(rr, monkeypatch, tmp_path, tl, '--steps', '10', '--eval-every', '1',
                                 '--train-minutes', '9.5')
    assert record['train']['stop'] == 'hook' and record['train_steps'] == 4
    assert [r['step'] for r in record['heldout_curve']] == [1, 2, 3, 4]
    assert clock[0] - 1000.0 == 490.0 <= 9.5 * 60


def test_a_failing_evaluation_is_an_error_row_and_the_run_goes_on(rr, monkeypatch, tmp_path, capsys):
    freed = []
    monkeypatch.setattr(rr, 'free_cuda', lambda: freed.append(True))
    tl = FakeTl(clocked(rr, monkeypatch), step_seconds=30.0, fail_evals=(4,), eval_losses={2: 1.3, 6: 1.4})
    out, code, record = run_eval(rr, monkeypatch, tmp_path, tl, '--steps', '6', '--eval-every', '2')
    lines = printed(capsys)
    rows = record['heldout_curve']
    assert [r['step'] for r in rows] == [2, 4, 6] and rows[1]['error'].startswith('OutOfMemoryError: CUDA out')
    assert 'loss' not in rows[1] and rows[1]['checkpoint'] == 'checkpoints/step-4' and freed
    assert any(line.startswith('rent: heldout step=4 ERROR OutOfMemoryError: CUDA out of memory') for line in lines)
    assert record['train_steps'] == 6 and record['checks']['train'] is True and tl.train_modes == [True] * 6
    assert record['checks']['export'] is True and record['checks']['heldout_curve'] is False
    assert record['heldout_best']['step'] == 2 and (out / 'adapter_best').is_dir()
    verdict = [line for line in lines if 'verdict' in line][0]
    assert verdict.startswith('rent: verdict FAIL heldout_curve (step 4: OutOfMemoryError: CUDA out of memory')
    assert ' best=2 minutes=' in verdict and code == 1


def test_a_failing_base_evaluation_leaves_the_ratio_unknown(rr, monkeypatch, tmp_path, capsys):
    tl = FakeTl(clocked(rr, monkeypatch), step_seconds=30.0, fail_evals=(0,))
    out, code, record = run_eval(rr, monkeypatch, tmp_path, tl, '--steps', '2', '--eval-every', '1')
    lines = printed(capsys)
    assert 'rent: heldout step=1 loss=1.5000 base=none ratio=none seconds=1.0' in lines
    assert record['heldout_base']['error'].startswith('OutOfMemoryError') and record['train_steps'] == 2
    assert 'step 0: OutOfMemoryError' in record['reasons']['heldout_curve']


def test_a_fault_in_the_evaluation_code_never_stops_the_training(rr, monkeypatch, tmp_path, capsys):
    def broken(self, step):
        raise RuntimeError('a bug in the curve')

    monkeypatch.setattr(rr.HeldoutCurve, 'evaluate', broken)
    tl = FakeTl(clocked(rr, monkeypatch), step_seconds=30.0)
    out, code, record = run_eval(rr, monkeypatch, tmp_path, tl, '--steps', '6', '--eval-every', '2')
    lines = printed(capsys)
    assert record['train']['stop'] == 'plan' and record['train_steps'] == 6 and record['checks']['train'] is True
    assert (out / 'adapter' / 'adapter_model.safetensors').exists() and record['checks']['canary'] is True
    assert record['checks']['best'] is False and record['heldout_best'] is None
    assert [line for line in lines if 'verdict' in line][0].startswith('rent: verdict FAIL heldout_curve (')
    assert ' best=none minutes=' in [line for line in lines if 'verdict' in line][0]


def test_a_failing_checkpoint_keeps_the_training_and_the_best_adapter(rr, monkeypatch, tmp_path, capsys):
    tl = FakeTl(clocked(rr, monkeypatch), step_seconds=30.0, eval_losses={2: 1.2})
    real = tl.checked_export

    def no_space(model, out_dir, *rest):
        if out_dir.parent.name == 'checkpoints':
            raise OSError(28, 'No space left on device')
        return real(model, out_dir, *rest)

    tl.checked_export = no_space
    out, code, record = run_eval(rr, monkeypatch, tmp_path, tl, '--steps', '6', '--eval-every', '2')
    assert record['train_steps'] == 6 and record['checks']['train'] is True
    assert [r['step'] for r in record['heldout_curve'] if 'loss' in r] == [2, 4, 6]
    assert record['checks']['checkpoints'] is False and 'No space left' in record['reasons']['checkpoints']
    assert record['folders']['adapter_best'] == 2 and record['checks']['export_best'] is True
    with torch.no_grad():
        best = Model()
        for p in best.parameters():
            p.fill_(2.0)
    assert (out / 'adapter_best' / 'adapter_model.safetensors').read_text() == hashlib.sha256(
        b''.join(p.detach().numpy().tobytes() for p in best.parameters())).hexdigest()


def test_save_every_checkpoints_rotate_beside_the_kept_evaluation_ones(rr, monkeypatch, tmp_path, capsys):
    tl = FakeTl(clocked(rr, monkeypatch), step_seconds=30.0)
    out, code, record = run_eval(rr, monkeypatch, tmp_path, tl, '--steps', '8', '--eval-every', '4',
                                 '--save-every', '1')
    assert sorted(p.name for p in (out / 'checkpoints').iterdir()) == ['step-4', 'step-6', 'step-7', 'step-8']
    assert tl.trained['settings']['save_every'] == 0
    assert "'save_every': 1" in [line for line in printed(capsys) if line.startswith('rent: train windows=')][0]


def test_eval_windows_takes_the_first_ones_in_file_order(rr, monkeypatch, tmp_path):
    tl = FakeTl(clocked(rr, monkeypatch), step_seconds=30.0)
    crops = []
    tl.crop_window = lambda w, n: crops.append(w['window']) or w
    out, code, record = run_eval(rr, monkeypatch, tmp_path, tl, '--steps', '2', '--eval-every', '2',
                                 '--eval-windows', '2', '--crop', '30', heldout_windows=3)
    assert record['eval_windows'] == 2 and [e['step'] for e in tl.evaluated].count(0) == 2
    assert crops[:2] == [0, 1]


def test_eval_every_without_heldout_windows_is_refused(rr, monkeypatch, tmp_path, capsys):
    tl = FakeTl(clocked(rr, monkeypatch))
    fake_model_stages(rr, monkeypatch, tl)
    files = inputs(tmp_path, heldout=False)
    assert rr.main(argv('train', files, tmp_path / 'a', '--eval-every', '5')) == 1
    missing = tmp_path / 'missing.jsonl'
    plain = [a for a in argv('train', files, tmp_path / 'b') if a != '--no-heldout']
    assert rr.main(plain + ['--heldout', str(missing), '--eval-every', '5']) == 1
    lines = printed(capsys)
    assert lines == [
        'rent: verdict FAIL eval_every (--eval-every 5 measures the held-out loss, and --no-heldout is given)',
        f'rent: verdict FAIL eval_every (--eval-every 5 measures the held-out loss, and {missing} does not exist)']
    assert tl.trained is None and not (tmp_path / 'a').exists() and not (tmp_path / 'b').exists()


@pytest.mark.parametrize('extra', [['--eval-every', '-1'], ['--eval-windows', '3'],
                                   ['--eval-every', '2', '--eval-windows', '0']])
def test_eval_options_out_of_range_are_refused(rr, tmp_path, extra):
    with pytest.raises(SystemExit):
        rr.parse_args(['train', '--out', str(tmp_path), *extra])


def test_an_evaluation_restores_modes_gradient_settings_and_the_random_state(rr):
    class Tl:
        fail = False

        @staticmethod
        def window_loss(model, ids, spans, chunk):
            assert not model.training and not torch.is_grad_enabled()
            torch.rand(4)
            # PEFT's adapter switch sets requires_grad on the layers it turns back on.
            for p in model.parameters():
                p.requires_grad_(True)
            if Tl.fail:
                raise torch.OutOfMemoryError('CUDA out of memory')
            return model(torch.ones(1, 4)).sum(), 1

    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(0.5), torch.nn.Linear(4, 1))
    model.train()
    model[2].eval()
    model[0].weight.requires_grad_(False)
    model[2].weight.grad = torch.full_like(model[2].weight, 7.0)
    window = {'input_ids': [1], 'spans': [[0, 1]]}
    for fail in (False, True):
        Tl.fail = fail
        torch.manual_seed(5)
        expected = torch.rand(3)
        torch.manual_seed(5)
        if fail:
            with pytest.raises(torch.OutOfMemoryError):
                rr.heldout_mean(Tl, model, [window], 1024)
        else:
            assert math.isfinite(rr.heldout_mean(Tl, model, [window], 1024))
        assert [m.training for m in model.modules()] == [True, True, True, False]
        assert [p.requires_grad for p in model.parameters()] == [False, True, True, True]
        assert torch.equal(model[2].weight.grad, torch.full_like(model[2].weight, 7.0))
        assert model[0].bias.grad is None and torch.equal(torch.rand(3), expected)


def tiny_gemma():
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration
    text = {'hidden_size': 32, 'intermediate_size': 64, 'num_hidden_layers': 2, 'num_attention_heads': 2,
            'head_dim': 16, 'global_head_dim': 16, 'num_key_value_heads': 1, 'num_global_key_value_heads': 1,
            'vocab_size': 128, 'vocab_size_per_layer_input': 128, 'hidden_size_per_layer_input': 0,
            'sliding_window': 8, 'layer_types': ['sliding_attention', 'full_attention'],
            'final_logit_softcapping': 30.0}
    torch.manual_seed(0)
    model = Gemma4ForConditionalGeneration(Gemma4Config(text_config=text, vision_config=None, audio_config=None))
    model.config.use_cache = False
    return model


def test_evaluations_leave_the_training_losses_of_the_real_trainer_unchanged(rr, monkeypatch, tmp_path, capsys):
    import train_lora as tl
    calls = []
    real = tl.window_loss

    def spy(model, *a, **k):
        calls.append((model.training, torch.is_grad_enabled()))
        return real(model, *a, **k)

    monkeypatch.setattr(tl, 'window_loss', spy)
    windows = [{'source': f's{i % 3}', 'input_ids': [(7 * i + j) % 120 + 4 for j in range(30)], 'spans': [[5, 30]]}
               for i in range(6)]
    heldout = windows[:1]
    losses = {}
    for label, extra in (('plain', []), ('eval', ['--eval-every', '1'])):
        rr.OUT = tmp_path / label
        args = rr.parse_args(['train', '--out', str(rr.OUT), '--device', 'cpu', '--steps', '6', '--accum', '2',
                              '--lr', '1e-2', '--crop', '24', *extra])
        args.base_name = tl.DEFAULTS['base_name']
        model = tiny_gemma()
        curve = rr.HeldoutCurve(tl, model, heldout, {}, args) if extra else None
        rr.run_training(tl, model, windows, {}, args, curve)
        losses[label] = [r['loss'] for r in rr.read_jsonl(rr.OUT / 'steps.jsonl')]
    assert len(losses['plain']) == 6 and losses['eval'] == losses['plain']
    curve = rr.RECORD['heldout_curve']
    assert [r['step'] for r in curve] == [1, 2, 3, 4, 5, 6] and all(math.isfinite(r['loss']) for r in curve)
    assert curve[-1]['loss'] < rr.RECORD['heldout_base']['loss']
    assert all(training for training, grad in calls if grad) and sum(1 for _, grad in calls if not grad) == 7


def test_the_best_weights_are_refused_for_another_step(rr, tmp_path):
    rr.OUT = tmp_path
    args = rr.parse_args(['train', '--out', str(tmp_path), '--eval-every', '2'])
    curve = rr.HeldoutCurve(FakeTl([0.0]), Model(), [], {}, args)
    curve.best_weights, curve.best_step = curve.trainable_copy(), 4
    with pytest.raises(RuntimeError, match='weights of step 2 were not kept'):
        curve.restore_best(2)
    curve.restore_best(4)
