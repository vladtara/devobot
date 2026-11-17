import importlib.util
import sys
from pathlib import Path

import pytest

HOLD = Path(__file__).resolve().parent.parent / 'tools' / 'rent' / 'serve_hold.py'

# The scorer's flags up to the LoRA part, with the host serve_hold opens to the kernel.
COMMON = ['/venv/bin/python', '-m', 'vllm.entrypoints.openai.api_server', '--model', '/w/models/g31',
          '--host', '0.0.0.0', '--port', '8000', '--max-model-len', '32768', '--dtype', 'bfloat16',
          '--gpu-memory-utilization', '0.9', '--enable-auto-tool-choice', '--tool-call-parser', 'gemma4',
          '--reasoning-parser', 'gemma4', '--reasoning-config',
          '{"reasoning_start_str": "<|channel>", "reasoning_end_str": "<channel|>"}',
          '--no-scheduler-reserve-full-isl']
LORA = ['--enable-lora', '--max-loras', '1', '--max-lora-rank', '16', '--lora-modules', 'g31a=/w/adapter']


@pytest.fixture(scope='module')
def hold():
    # Loaded by path as on the machine, where it sits next to serve_canary.py and imports it from there.
    spec = importlib.util.spec_from_file_location('serve_hold', HOLD)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_adapter_command_is_the_scorers_on_every_interface(hold):
    command = hold.hold_command('/venv/bin/python', '/w/models/g31', 8000, 'g31a', '/w/adapter', None)
    assert command == COMMON + LORA


def test_adapter_command_with_a_base_name_lists_the_base_before_the_lora_flags(hold):
    command = hold.hold_command('/venv/bin/python', '/w/models/g31', 8000, 'g31a', '/w/adapter', 'g31base')
    assert command == COMMON + ['--served-model-name', 'g31base'] + LORA


def test_no_adapter_command_has_no_lora_flag_and_the_short_base_name(hold):
    command = hold.hold_command('/venv/bin/python', '/w/models/g31', 8000, None, None, 'g31base')
    assert command == COMMON + ['--served-model-name', 'g31base']
    assert not any('lora' in part for part in command)
    assert '--tensor-parallel-size' not in command


def test_command_refuses_half_an_adapter_or_no_base_name(hold):
    with pytest.raises(ValueError):
        hold.hold_command('/p', '/m', 8000, 'g31a', None, 'g31base')
    with pytest.raises(ValueError):
        hold.hold_command('/p', '/m', 8000, None, None, None)


@pytest.mark.parametrize('argv', [
    ['--no-adapter', '--token-file', 't'],
    ['--no-adapter', '--base-name', 'b', '--adapter-dir', '/a', '--token-file', 't'],
    ['--no-adapter', '--base-name', 'b', '--adapter-name', 'g31a', '--token-file', 't'],
    ['--adapter-dir', '/a', '--token-file', 't'],
    ['--token-file', 't'],
])
def test_options_refuse_mixed_or_missing_adapter_flags(hold, argv, capsys):
    with pytest.raises(SystemExit) as stop:
        hold.parse(['--work', '/w', '--model-dir', '/m', *argv])
    assert stop.value.code == 2


def test_options_accept_both_forms(hold):
    base = hold.parse(['--work', '/w', '--model-dir', '/m', '--no-adapter', '--base-name', 'g31base',
                       '--token-file', 't'])
    assert base.no_adapter and base.adapter_dir is None and base.base_name == 'g31base'
    lora = hold.parse(['--work', '/w', '--model-dir', '/m', '--adapter-dir', '/a', '--adapter-name', 'g31a',
                       '--token-file', 't'])
    assert not lora.no_adapter and lora.adapter_name == 'g31a'


def test_main_refuses_a_short_token_before_starting_anything(hold, tmp_path, capsys, monkeypatch):
    started = []
    monkeypatch.setattr(hold.os, 'execve', lambda *a: started.append(a))
    (tmp_path / 'tok').write_text('short\n')
    code = hold.main(['--work', str(tmp_path), '--model-dir', '/m', '--no-adapter', '--base-name', 'g31base',
                      '--token-file', str(tmp_path / 'tok')])
    assert code == 2 and not started


def test_main_passes_the_token_only_through_the_environment(hold, tmp_path, monkeypatch):
    started = []
    monkeypatch.setattr(hold.os, 'execve', lambda path, argv, env: started.append((path, argv, env)))
    monkeypatch.setattr(hold.os, 'chdir', lambda path: None)
    token = 'a' * 64
    (tmp_path / 'tok').write_text(token + '\n')
    hold.main(['--work', str(tmp_path), '--model-dir', '/m', '--no-adapter', '--base-name', 'g31base',
               '--token-file', str(tmp_path / 'tok')])
    (path, argv, env), = started
    assert path == sys.executable and argv[0] == sys.executable
    assert env['VLLM_API_KEY'] == token and not any(token in part for part in argv)
    assert argv[-2:] == ['--served-model-name', 'g31base']


def test_two_adapters_share_one_flag_and_the_count_is_two(hold):
    one = hold.hold_command('/venv/bin/python', '/w/models/g31', 8000, 'g31a', '/w/adapter', 'g31base')
    two = hold.hold_command('/venv/bin/python', '/w/models/g31', 8000, 'g31a', '/w/adapter', 'g31base',
                            [('g31ah', '/w/adapter-h')])
    assert two[-3:] == ['--lora-modules', 'g31a=/w/adapter', 'g31ah=/w/adapter-h']
    assert two[two.index('--max-loras') + 1] == '2' and one[one.index('--max-loras') + 1] == '1'
    assert [a for a in two if a not in ('g31ah=/w/adapter-h', '2')] == [a for a in one if a != '1']
    with pytest.raises(ValueError):
        hold.hold_command('/p', '/m', 8000, None, None, 'g31base', [('x', '/y')])


def test_extra_adapter_option_is_parsed_and_refused_without_a_first(hold, capsys):
    args = hold.parse(['--work', '/w', '--model-dir', '/m', '--adapter-dir', '/a', '--adapter-name', 'g31a',
                       '--token-file', '/t', '--extra-adapter', 'g31ah=/w/adapter-h'])
    assert args.extra == [('g31ah', '/w/adapter-h')]
    for bad in (['--no-adapter', '--base-name', 'b', '--extra-adapter', 'x=/y'],
                ['--adapter-dir', '/a', '--adapter-name', 'g31a', '--extra-adapter', 'no-equals']):
        with pytest.raises(SystemExit):
            hold.parse(['--work', '/w', '--model-dir', '/m', '--token-file', '/t', *bad])
    capsys.readouterr()
