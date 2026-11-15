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

    def __init__(self, clock: list, fail_lengths=(), step_seconds: float = 60.0, losses=None, fail_train=False):
        self.clock, self.fail_lengths, self.step_seconds = clock, fail_lengths, step_seconds
        self.losses, self.fail_train, self.measured, self.trained = losses, fail_train, [], None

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
        out_dir.mkdir(parents=True, exist_ok=True)
        for step in range(1, settings['steps'] + 1):
            if self.fail_train and step == 2:
                raise torch.OutOfMemoryError('CUDA out of memory')
            self.clock[0] += self.step_seconds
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
        for name in ('adapter_model.safetensors', 'adapter_keys.json', 'module_shapes.json'):
            (out_dir / name).write_text('{}')
        (out_dir / 'adapter_config.json').write_text(json.dumps({'r': rank, 'lora_alpha': alpha}))
        self.exported_steps = (out_dir.parent / 'steps.jsonl').read_text().count('\n') \
            if (out_dir.parent / 'steps.jsonl').exists() else 0
        return {'tensors': 2, 'parameters': 6, 'bytes': 2, 'sha256': 'a' * 64}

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


class Model:
    def zero_grad(self, set_to_none=True):
        self.zeroed = True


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
