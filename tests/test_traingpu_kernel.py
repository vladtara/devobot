import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
KERNEL_DIR = ROOT / 'notebooks' / 'traingpu'


@pytest.fixture
def kernel(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location('traingpu_kernel', KERNEL_DIR / 'traingpu.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, 'traingpu_kernel', module)
    (tmp_path / 'working').mkdir()
    monkeypatch.setattr(module, 'WORKING', tmp_path / 'working')
    monkeypatch.setattr(module, 'RUN', tmp_path / 'run')
    monkeypatch.setattr(module, 'ADAPTER', tmp_path / 'adapter')
    monkeypatch.setattr(module, 'INPUT', tmp_path / 'input')
    return module


def test_the_metadata_runs_on_four_l4_cards_with_both_models_and_the_rehearsal_image():
    meta = json.loads((KERNEL_DIR / 'kernel-metadata.json').read_text())
    rehearsal = json.loads((ROOT / 'notebooks' / 'train' / 'kernel-metadata.json').read_text())
    evaluation = json.loads((ROOT / 'notebooks' / 'eval' / 'kernel-metadata.json').read_text())
    assert meta['id'] == 'surtrootsurtroot/devobot-train-gpu' and meta['code_file'] == 'traingpu.py'
    # Kaggle refuses the competition, which the 4 L4 machine needs, on a kernel with internet on.
    assert (meta['enable_gpu'], meta['enable_internet'], meta['machine_shape']) == ('true', 'false', 'NvidiaL4')
    assert meta['competition_sources'] == evaluation['competition_sources']
    assert meta['kernel_sources'] == ['surtrootsurtroot/devobot-train-wheels']
    assert meta['docker_image'] == rehearsal['docker_image'] and meta['is_private'] == 'true'
    assert meta['dataset_sources'] == ['surtrootsurtroot/devobot-train-code', 'surtrootsurtroot/devobot-train-set']
    assert sorted(meta['model_sources']) == sorted(evaluation['model_sources'])


def test_the_kernel_text_holds_the_guard_line_once():
    assert (KERNEL_DIR / 'traingpu.py').read_text().split('\n').count("EXPECTED_RUN_SHA256 = ''") == 1


RUN = {'label': 'e4b-t1', 'model': 'gemma-4-e4b-it-qat-w4a16-ct', 'base_name': 'google/gemma-4-e4b-it-qat-w4a16-ct',
       'mode': 'train', 'device': 'cuda:0', 'rank': 16, 'alpha': 16, 'steps': 4, 'epochs': 4, 'accum': 1, 'crop': 64,
       'chunk': 8, 'save_every': 2, 'seed': 0, 'measure_lengths': [2048, 8192, 16384], 'train_minutes': 6,
       'session_minutes': 17}


def run_set(kernel, run: dict | None = None, heldout: bool = True) -> tuple[Path, str]:
    """A mounted run dataset; returns its folder and the sha256 of its run.json."""
    folder = kernel.INPUT / 'datasets' / 'own' / kernel.RUN_DATASET
    folder.mkdir(parents=True)
    window = {'input_ids': list(range(5, 40)), 'spans': [[10, 35]]}
    files = {'train.jsonl': json.dumps(window) + '\n', 'canary.jsonl': json.dumps({'name': 'p', 'input_ids': [2]}),
             'expected.json': '{}', 'sample_adapter_config.json': '{}'}
    if heldout:
        files['heldout.jsonl'] = json.dumps(window) + '\n'
    for name, text in files.items():
        (folder / name).write_text(text)
    run = {**(run or RUN), 'files': {n: hashlib.sha256(t.encode()).hexdigest() for n, t in files.items()}}
    text = json.dumps(run, indent=1)
    (folder / 'run.json').write_text(text)
    return folder, hashlib.sha256(text.encode()).hexdigest()


def no_install(kernel, monkeypatch) -> list:
    calls = []
    monkeypatch.setattr(kernel, 'install', lambda run: calls.append('install'))
    return calls


def test_a_stale_run_json_refuses_the_session_before_the_install(kernel, monkeypatch, capsys):
    run_set(kernel)
    monkeypatch.setattr(kernel, 'EXPECTED_RUN_SHA256', 'f' * 64)
    calls = no_install(kernel, monkeypatch)
    assert kernel.main() == 1
    out = capsys.readouterr().out
    assert calls == [] and 'session refused, nothing run' in out and "label 'e4b-t1'" in out
    assert 'traingpu: verdict FAIL run_file (the mounted run.json is not the pushed one' in out
    record = json.loads((kernel.WORKING / 'traingpu.json').read_text())
    assert record['finished'] is True and record['run_sha256_expected'] == 'f' * 64


def test_the_pushed_run_json_passes_the_guard_with_its_line(kernel, monkeypatch, capsys):
    _, sha = run_set(kernel)
    monkeypatch.setattr(kernel, 'EXPECTED_RUN_SHA256', sha)
    monkeypatch.setattr(kernel, 'install', lambda run: False)
    kernel.main()
    out = capsys.readouterr().out
    assert f'traingpu: the mounted run.json is the pushed one: sha256 {sha[:12]}' in out
    assert kernel.CHECKS['run_file'] is True and 'verdict FAIL' in out


def test_a_data_file_unlike_its_hash_refuses_the_session(kernel, monkeypatch, capsys):
    folder, sha = run_set(kernel)
    (folder / 'train.jsonl').write_text('{}\n')
    monkeypatch.setattr(kernel, 'EXPECTED_RUN_SHA256', sha)
    calls = no_install(kernel, monkeypatch)
    assert kernel.main() == 1
    assert calls == [] and 'train.jsonl has sha256' in capsys.readouterr().out


def test_no_visible_card_fails_the_session_before_the_load(kernel, monkeypatch, capsys):
    _, sha = run_set(kernel)
    monkeypatch.setattr(kernel, 'EXPECTED_RUN_SHA256', sha)
    monkeypatch.setattr(kernel, 'install', lambda run: True)
    monkeypatch.setattr(kernel, 'nvidia_smi', lambda: [])
    monkeypatch.setattr(kernel, 'load', lambda *a: pytest.fail('loaded without a card'))
    kernel.main()
    out = capsys.readouterr().out
    assert 'verdict FAIL cards (no card visible)' in out and kernel.CHECKS['load'] is False


def test_nvidia_smi_rows_become_cards(kernel, monkeypatch):
    done = type('Done', (), {'stdout': '0, NVIDIA L4, 23034, 0\n1, NVIDIA L4, 23034, 5\n'})()
    monkeypatch.setattr(kernel.subprocess, 'run', lambda *a, **k: done)
    cards = kernel.nvidia_smi()
    assert [c['name'] for c in cards] == ['NVIDIA L4'] * 2 and cards[1]['used_mib'] == 5.0

    def missing(*a, **k):
        raise FileNotFoundError('nvidia-smi')

    monkeypatch.setattr(kernel.subprocess, 'run', missing)
    assert kernel.nvidia_smi() == []


class FakeTl:
    """The parts of train_lora the stages after the load call."""
    DEFAULTS = {'lr': 1e-4, 'epochs': 2, 'accum': 8, 'warmup': 0.04, 'max_token_passes': 15e6, 'steps': None,
                'chunk': 1024, 'crop': None, 'save_every': 200, 'time_limit_hours': None, 'seed': 0,
                'base_name': 'x'}

    def __init__(self, kernel, clock: list, fail_lengths=(), step_seconds: float = 60.0, fail_train=False):
        self.kernel, self.clock, self.fail_lengths = kernel, clock, fail_lengths
        self.step_seconds, self.fail_train, self.measured = step_seconds, fail_train, []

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
        return [{'length': lengths[0], 'labelled': 9, 'seconds': 1.0, 'tokens_per_s': 2048.0, 'peak_gb': 14.0}]

    def train(self, model, windows, settings, out_dir, shapes=None, on_step=None):
        out_dir.mkdir(parents=True)
        self.settings = settings
        for step in range(1, settings['steps'] + 1):
            if self.fail_train and step == 2:
                raise torch.OutOfMemoryError('CUDA out of memory')
            self.clock[0] += self.step_seconds
            row = {'step': step, 'loss': 3.0 - 0.1 * step, 'tokens': 64, 'labelled': 25,
                   'seconds': self.step_seconds, 'peak_gb': 14.0}
            with (out_dir / 'steps.jsonl').open('a') as f:
                f.write(json.dumps(row) + '\n')
            if settings['save_every'] and step % settings['save_every'] == 0:
                ckpt = out_dir / 'checkpoints' / f'step-{step}'
                ckpt.mkdir(parents=True)
                (ckpt / 'adapter_model.safetensors').write_text(f'weights of step {step}')
            if on_step(row):
                return {'stop': 'hook', 'steps': step, 'planned': settings['steps']}
        return {'stop': 'plan', 'steps': settings['steps'], 'planned': settings['steps']}

    def checked_export(self, model, out_dir, base_name, rank, alpha, shapes):
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in ('adapter_model.safetensors', 'adapter_keys.json', 'module_shapes.json'):
            (out_dir / name).write_text('{}')
        (out_dir / 'adapter_config.json').write_text(json.dumps({'r': rank, 'lora_alpha': alpha}))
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


def clocked(kernel, monkeypatch) -> list:
    clock = [1000.0]
    monkeypatch.setattr(kernel.time, 'time', lambda: clock[0])
    kernel.T_START = clock[0]
    return clock


def test_a_length_that_runs_out_of_memory_is_recorded_and_the_next_one_runs(kernel, monkeypatch, capsys):
    freed = []
    monkeypatch.setattr(kernel, 'free_cuda', lambda: freed.append(True))
    tl = FakeTl(kernel, [0.0], fail_lengths=(8192,))
    kernel.measure(tl, Model(), [], RUN)
    rows = kernel.RECORD['measure']
    assert tl.measured == [2048, 8192, 16384] and 'OutOfMemoryError' in rows[1]['error'] and freed == [True]
    assert kernel.CHECKS['measure'] is False and kernel.REASONS['measure'] == 'length 8192: OutOfMemoryError'
    assert 'measure length=16384 seconds=1.0' in capsys.readouterr().out


def test_the_time_guard_stops_before_a_step_past_the_training_minutes(kernel, monkeypatch, capsys):
    clock = clocked(kernel, monkeypatch)
    tl = FakeTl(kernel, clock, step_seconds=150.0)
    kernel.run_training(tl, Model(), [{'input_ids': [1], 'spans': []}], {}, {**RUN, 'train_minutes': 6})
    assert kernel.RECORD['train']['stop'] == 'hook' and kernel.RECORD['train_steps'] == 2
    assert kernel.CHECKS['train'] is False
    assert 'time guard stopped it after 2 of 4' in kernel.verdict_line(kernel.CHECKS)
    assert (kernel.WORKING / 'steps.jsonl').read_text().count('\n') == 2
    assert 'step 2/4' in capsys.readouterr().out


def test_the_time_guard_also_keeps_the_session_minutes(kernel, monkeypatch):
    clock = clocked(kernel, monkeypatch)
    clock[0] += 14 * 60
    tl = FakeTl(kernel, clock, step_seconds=60.0)
    kernel.run_training(tl, Model(), [{'input_ids': [1], 'spans': []}], {}, {**RUN, 'train_minutes': 10})
    # Step 3 ends at minute 17, and a fourth of 60 seconds would end past the session's 17 minutes.
    assert kernel.RECORD['train_steps'] == 3 and kernel.RECORD['train']['stop'] == 'hook'


def test_a_full_plan_passes_and_the_newest_checkpoint_replaces_the_one_kept(kernel, monkeypatch):
    clock = clocked(kernel, monkeypatch)
    tl = FakeTl(kernel, clock, step_seconds=10.0)
    kernel.run_training(tl, Model(), [{'input_ids': [1], 'spans': []}], {}, RUN)
    assert kernel.CHECKS['train'] is True and kernel.RECORD['checkpoint'] == {'step': 4}
    kept = kernel.WORKING / 'checkpoint'
    assert (kept / 'adapter_model.safetensors').read_text() == 'weights of step 4'
    assert sorted(p.name for p in kernel.WORKING.iterdir() if 'checkpoint' in p.name) == ['checkpoint']
    assert tl.settings['base_name'] == RUN['base_name'] and tl.settings['time_limit_hours'] is None
    assert {k: tl.settings[k] for k in ('steps', 'crop', 'save_every', 'accum')} == {
        'steps': 4, 'crop': 64, 'save_every': 2, 'accum': 1}


def test_a_checkpoint_is_kept_as_soon_as_it_is_written(kernel, monkeypatch):
    clock = clocked(kernel, monkeypatch)
    seen = []
    real = kernel.keep_outputs
    monkeypatch.setattr(kernel, 'keep_outputs', lambda finished=False: seen.append(
        (kernel.RECORD.get('train_steps'), kernel.RECORD.get('checkpoint', {}).get('step'))) or real(finished))
    kernel.run_training(FakeTl(kernel, clock, step_seconds=10.0), Model(), [{'input_ids': [1], 'spans': []}], {}, RUN)
    assert [step for _, step in seen[:4]] == [None, 2, 2, 4]


def session_ctx(kernel, run: dict | None = None, heldout=True) -> dict:
    run = run or RUN
    return {'run': run, 'train': [{'input_ids': [1], 'spans': []}], 'prompts': [{'name': 'first_request',
                                                                                  'input_ids': [2, 3]}],
            'heldout': [{'input_ids': [1], 'spans': []}] if heldout else None, 'expected': {}, 'sample': {}}


def fake_session(kernel, monkeypatch, tl) -> None:
    monkeypatch.setattr(kernel, 'install', lambda run: True)
    monkeypatch.setattr(kernel, 'check_cards', lambda: True)
    monkeypatch.setattr(kernel.importlib, 'import_module', lambda name: tl)
    monkeypatch.setattr(kernel, 'load', lambda *a: kernel.CHECKS.update(load=True) or (Model(), Path('m')))

    def targets(tl_, model, model_dir, run):
        kernel.RECORD['targets'] = {'trainable': 6}
        kernel.CHECKS['targets'] = True
        return model, {}

    monkeypatch.setattr(kernel, 'targets', targets)


def test_a_failed_training_still_exports_runs_the_canary_and_the_held_out_loss(kernel, monkeypatch, capsys):
    clock = clocked(kernel, monkeypatch)
    tl = FakeTl(kernel, clock, fail_train=True)
    fake_session(kernel, monkeypatch, tl)
    ctx = session_ctx(kernel)
    kernel.session(ctx)
    kernel.finish(ctx)
    assert kernel.CHECKS['train'] is False and 'OutOfMemoryError' in kernel.REASONS['train']
    assert kernel.CHECKS['export'] is True and kernel.CHECKS['canary'] is True and kernel.CHECKS['heldout'] is True
    assert (kernel.WORKING / 'adapter' / 'adapter_model.safetensors').exists() and tl.rounded
    assert 'verdict FAIL train (OutOfMemoryError' in capsys.readouterr().out


def test_mode_measure_skips_the_training_and_passes_without_it(kernel, monkeypatch, capsys):
    clock = clocked(kernel, monkeypatch)
    tl = FakeTl(kernel, clock)
    tl.train = lambda *a, **k: pytest.fail('trained in mode measure')
    fake_session(kernel, monkeypatch, tl)
    kernel.CHECKS.update(run_file=True, install=True, cards=True)
    ctx = session_ctx(kernel, {**RUN, 'mode': 'measure'}, heldout=False)
    kernel.session(ctx)
    kernel.finish(ctx)
    assert 'train' not in kernel.CHECKS and 'heldout' not in kernel.CHECKS
    assert 'verdict PASS' in capsys.readouterr().out


def test_the_canary_rows_carry_the_rank_and_alpha_of_the_export(kernel, monkeypatch):
    clock = clocked(kernel, monkeypatch)
    tl = FakeTl(kernel, clock)
    kernel.export(tl, Model(), {}, {**RUN, 'rank': 8, 'alpha': 4}, {})
    prompts = [{'name': n, 'input_ids': [2] * (2310 if n == 'first_request' else 16)}
               for n in ('probe0', 'probe1', 'probe2', 'probe3', 'first_request')]
    kernel.canary(tl, Model(), prompts)
    rows = json.loads((kernel.WORKING / 'canary_peft.json').read_text())
    assert [r['name'] for r in rows] == [p['name'] for p in prompts] and rows[-1]['tokens'] == 2310
    assert all((r['r'], r['lora_alpha']) == (8, 4) for r in rows) and kernel.CHECKS['canary'] is True
    assert sorted(p.name for p in (kernel.WORKING / 'adapter').iterdir()) == ['adapter_config.json',
                                                                              'adapter_model.safetensors']


def test_the_held_out_loss_is_recorded_as_g3_reads_it(kernel):
    kernel.heldout(FakeTl(kernel, [0.0]), Model(), [{'input_ids': [1], 'spans': []}], RUN)
    assert kernel.RECORD['heldout'] == {'base': 2.0, 'adapter': 1.5, 'windows': 1}
    assert math.isfinite(kernel.RECORD['heldout']['adapter']) and kernel.CHECKS['heldout'] is True


def test_a_stage_past_the_session_minutes_is_skipped_and_the_verdict_names_it(kernel, monkeypatch, capsys):
    clock = clocked(kernel, monkeypatch)
    tl = FakeTl(kernel, clock, step_seconds=60.0)
    real = tl.measure

    def slow_measure(*args):
        clock[0] += 70
        return real(*args)

    tl.measure = slow_measure
    fake_session(kernel, monkeypatch, tl)
    run = {**RUN, 'session_minutes': 3, 'train_minutes': 2.5}
    ctx = session_ctx(kernel, run)
    kernel.CHECKS['run_file'] = True
    kernel.session(ctx)
    kernel.finish(ctx)
    out = capsys.readouterr().out
    assert kernel.CHECKS['measure'] is True and kernel.CHECKS['train'] is False
    assert 'past the session guard of 3 minutes' in kernel.REASONS['train']
    assert 'past the session guard of 3 minutes' in kernel.REASONS['export']
    assert 'verdict FAIL' in out and 'canary (skipped at minute' in out


def test_the_verdict_prints_when_a_stage_raises(kernel, monkeypatch, capsys):
    _, sha = run_set(kernel)
    monkeypatch.setattr(kernel, 'EXPECTED_RUN_SHA256', sha)

    def broken(run):
        raise RuntimeError('pip failed')

    monkeypatch.setattr(kernel, 'install', broken)
    assert kernel.main() == 0
    out = capsys.readouterr().out
    assert 'traingpu: verdict FAIL install (RuntimeError: pip failed) cards (did not run)' in out
    record = json.loads((kernel.WORKING / 'traingpu.json').read_text())
    assert record['finished'] is True and record['checks']['load'] is False


def test_an_error_frees_the_cache_after_the_stage(kernel, monkeypatch):
    freed = []
    monkeypatch.setattr(kernel, 'free_cuda', lambda: freed.append(True))

    def oom():
        raise torch.OutOfMemoryError('CUDA out of memory')

    assert kernel.guarded('measure', oom) is None and freed == [True] and kernel.CHECKS['measure'] is False
    assert kernel.guarded('cards', lambda: 3) == 3 and freed == [True]


def test_a_code_dataset_unlike_the_pushed_tree_stops_before_the_pins(kernel, monkeypatch):
    code = kernel.INPUT / 'datasets' / 'own' / kernel.CODE_DATASET
    code.mkdir(parents=True)
    for name in kernel.CODE_FILES:
        (code / name).write_text(name)
    monkeypatch.setattr(kernel.subprocess, 'run', lambda *a, **k: pytest.fail('installed from a stale code dataset'))
    want = hashlib.sha256(b'a newer train_lora.py').hexdigest()
    with pytest.raises(AssertionError, match='version devobot-train-code'):
        kernel.install({'code_sha256': {'train_lora.py': want}})


def code_dataset(kernel) -> dict:
    code = kernel.INPUT / 'datasets' / 'own' / kernel.CODE_DATASET
    code.mkdir(parents=True)
    for name in (*kernel.CODE_FILES, 'train_requirements.txt'):
        (code / name).write_text(name)
    return {name: hashlib.sha256(name.encode()).hexdigest() for name in ('train_lora.py', 'adapter_probe.py')}


def pip_calls(kernel, monkeypatch) -> list:
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        raise RuntimeError('stop after the pins')
    monkeypatch.setattr(kernel.subprocess, 'run', run)
    return calls


def test_the_pins_install_from_mounted_wheels_with_no_index(kernel, monkeypatch):
    hashes = code_dataset(kernel)
    wheels = kernel.INPUT / 'notebooks' / 'own' / 'devobot-train-wheels' / 'wheels'
    wheels.mkdir(parents=True)
    (wheels / 'peft-0.21.1-py3-none-any.whl').write_text('')
    calls = pip_calls(kernel, monkeypatch)
    with pytest.raises(RuntimeError, match='stop after the pins'):
        kernel.install({'code_sha256': hashes})
    [cmd] = calls
    at = cmd.index('--no-index')
    assert cmd[at:at + 3] == ['--no-index', '--find-links', str(wheels)]
    assert kernel.RECORD['wheels'] == str(wheels)


def test_without_mounted_wheels_the_pins_come_from_the_index(kernel, monkeypatch):
    hashes = code_dataset(kernel)
    calls = pip_calls(kernel, monkeypatch)
    with pytest.raises(RuntimeError, match='stop after the pins'):
        kernel.install({'code_sha256': hashes})
    [cmd] = calls
    assert '--no-index' not in cmd and kernel.RECORD['wheels'] is None


def test_the_measure_line_of_one_card_prints_its_peak_as_the_card_peak(kernel, capsys):
    kernel.measure(FakeTl(kernel, [0.0]), Model(), [], RUN)
    out = capsys.readouterr().out
    assert 'measure length=2048 seconds=1.0 tokens_per_s=2048.0 peak_gb=14.0 peak_gb_cards=[14.0]' in out


def test_a_cut_without_a_label_fails_the_measure_by_its_reason(kernel, monkeypatch):
    tl = FakeTl(kernel, [0.0])
    real = tl.measure
    tl.measure = lambda model, windows, lengths, chunk: (
        [{'length': 2048, 'error': 'no labelled token in the cut'}] if lengths[0] == 2048
        else real(model, windows, lengths, chunk))
    kernel.measure(tl, Model(), [], RUN)
    assert kernel.CHECKS['measure'] is False
    assert kernel.REASONS['measure'] == 'length 2048: no labelled token in the cut'


class LoadTl:
    MAX_MEMORY_GB = 17.0

    def __init__(self):
        self.calls = []

    def load_base(self, model_dir, device, max_memory_gb):
        self.calls.append('load_base')
        return torch.nn.Linear(2, 2)

    def offload_unused(self, model, device):
        self.calls.append(('offload', device))
        return {'device': device, 'moved_gib': {'model.language_model.embed_tokens_per_layer': 5.25},
                'total_gib': 5.25}


@pytest.mark.parametrize('offload', [True, False])
def test_the_load_moves_the_table_off_the_card_when_the_run_asks(kernel, monkeypatch, tmp_path, capsys, offload):
    (tmp_path / 'm').mkdir()
    monkeypatch.setattr(kernel, 'find_model', lambda name: tmp_path / 'm')
    tl = LoadTl()
    kernel.load(tl, {**RUN, 'offload_table': offload}, {})
    out = capsys.readouterr().out
    if offload:
        # No card is visible here, so the table goes to the CPU; on Kaggle's four cards it goes to cuda:1.
        assert tl.calls == ['load_base', ('offload', 'cpu')]
        assert kernel.RECORD['load']['moved'] == {'device': 'cpu', 'total_gib': 5.25,
                                                  'moved_gib': {'model.language_model.embed_tokens_per_layer': 5.25}}
        assert 'offload device=cpu total_gib=5.25' in out and 'embed_tokens_per_layer' in out
    else:
        assert tl.calls == ['load_base'] and 'moved' not in kernel.RECORD['load'] and 'offload' not in out


def test_the_table_goes_to_the_second_card_when_there_is_one(kernel, monkeypatch, tmp_path):
    (tmp_path / 'm').mkdir()
    monkeypatch.setattr(kernel, 'find_model', lambda name: tmp_path / 'm')
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 4)
    monkeypatch.setattr(kernel, 'card_memory', lambda: 'allocated_gib=9.0,5.3,0.0,0.0')
    tl = LoadTl()
    kernel.load(tl, {**RUN, 'offload_table': True}, {})
    assert tl.calls[-1] == ('offload', 'cuda:1')
