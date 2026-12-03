import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import kaggle_train as ktr
import rent_gpu as rg

ROOT = Path(__file__).resolve().parent.parent
# The lab fixture replaces rg.run; a test that needs the real transport takes it from here.
REAL_RUN = rg.run
IDENTITY = '/keys/rented_ed25519'
CODE_NAMES = ['adapter_probe.py', 'remote_run.py', 'remote_setup.sh', 'test_train_lora.py', 'train_lora.py',
              'train_requirements.txt']


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """Data files, the two small files of the code dataset, and a host file, all under tmp_path."""
    side = tmp_path / 'upload-code'
    side.mkdir()
    (side / 'expected.json').write_text('{"modules": 205}\n')
    (side / 'sample_adapter_config.json').write_text('{"r": 4, "lora_alpha": 8}\n')
    monkeypatch.setattr(ktr, 'UPLOAD_CODE', side)
    window = {'source': 's0', 'input_ids': list(range(5, 40)), 'spans': [[10, 35]]}
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'train.jsonl').write_text(json.dumps(window) + '\n')
    (data / 'heldout.jsonl').write_text(json.dumps(window) + '\n')
    names = ['probe0', 'probe1', 'probe2', 'probe3', 'first_request']
    (data / 'canary.jsonl').write_text(''.join(json.dumps({'name': n, 'input_ids': [2, 3]}) + '\n' for n in names))
    host = tmp_path / 'gpu_host.json'
    host.write_text(json.dumps({'host': 'gpu.example.net', 'port': 2222, 'user': 'root', 'identity': IDENTITY}))
    monkeypatch.setattr(rg, 'CONFIG', host)
    monkeypatch.setattr(rg, 'REFUSED_DIRS', (tmp_path / 'wheel', tmp_path / 'gemma4'))
    monkeypatch.setattr(rg, 'TOKENIZER', tiny_tokenizer(tmp_path / 'tokenizer.json'))
    calls, limits = [], []
    monkeypatch.setattr(rg, 'run', fake_run(calls, limits=limits))
    clock = Clock()
    monkeypatch.setattr(rg, 'now', clock.now)
    monkeypatch.setattr(rg, 'sleep', clock.sleep)
    return {'tmp': tmp_path, 'data': data, 'calls': calls, 'limits': limits, 'clock': clock}


class Clock:
    """The UTC clock and the sleep of follow: a sleep moves the clock, and no test waits."""

    def __init__(self):
        self.t = datetime(2026, 11, 16, 12, 0, tzinfo=timezone.utc)
        self.slept = []

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.t += timedelta(seconds=seconds)


OPENROUTER_KEY = 'sk-or-v1-' + '0123456789abcdef' * 4
KEY_ID, NAME_ID = 100, 101


def tiny_tokenizer(path: Path) -> Path:
    """Ids 0 to 99 decode to t0 to t99; KEY_ID to a key of OpenRouter's shape, NAME_ID to the teacher key's name."""
    from tokenizers import Tokenizer, models
    vocab = {f't{i}': i for i in range(100)}
    vocab.update({OPENROUTER_KEY: KEY_ID, 'TEACHER_API_KEY=x': NAME_ID})
    Tokenizer(models.WordLevel(vocab, unk_token='t0')).save(str(path))
    return path


def fake_run(calls: list, answers: dict | None = None, limits: list | None = None):
    """Records every argv, and in LIMITS the program and its time limit; ANSWERS maps a piece of the remote command
    to (returncode, stdout) or to a function of the argv that writes what the remote side would send, or raises
    subprocess.TimeoutExpired as the real run does past its limit."""
    answers = answers or {}

    def run(argv, timeout, capture=False):
        calls.append(list(argv))
        if limits is not None:
            limits.append((argv[0], timeout))
        for piece, answer in answers.items():
            if piece in ' '.join(argv):
                if callable(answer):
                    answer = answer(argv)
                code, out = answer
                return subprocess.CompletedProcess(argv, code, out, '')
        return subprocess.CompletedProcess(argv, 0, '', '')
    return run


def bundle_args(lab, out='bundle', **files) -> list[str]:
    paths = {'train': lab['data'] / 'train.jsonl', 'heldout': lab['data'] / 'heldout.jsonl',
             'canary': lab['data'] / 'canary.jsonl', **files}
    argv = ['bundle', '--out', str(lab['tmp'] / out)]
    for key, path in paths.items():
        if path is not None:
            argv += [f'--{key}', str(path)]
    return argv


def build(lab) -> Path:
    rg.main(bundle_args(lab))
    return lab['tmp'] / 'bundle'


# No test name here may contain 'hold' in its first 30 characters: pytest names tmp_path after them, and the bundle
# refuses any path that names 'hold'.
def test_the_bundle_has_the_code_the_data_and_the_hash_of_each_file(lab, capsys):
    out = build(lab)
    manifest = json.loads((out / 'bundle.json').read_text())
    names = sorted(p.name for p in out.iterdir() if p.name != 'bundle.json')
    assert names == sorted(CODE_NAMES + ['canary.jsonl', 'expected.json', 'heldout.jsonl',
                                         'sample_adapter_config.json', 'train.jsonl'])
    assert sorted(manifest['files']) == names
    for name, entry in manifest['files'].items():
        data = (out / name).read_bytes()
        assert entry == {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
    assert (out / 'train_lora.py').read_bytes() == (ROOT / 'tools' / 'train_lora.py').read_bytes()
    assert (out / 'test_train_lora.py').read_bytes() == (ROOT / 'tests' / 'test_train_lora.py').read_bytes()
    assert (out / 'sample_adapter_config.json').read_text() == '{"r": 4, "lora_alpha": 8}\n'
    text = capsys.readouterr().out
    assert f'{(out / "train.jsonl").stat().st_size:>12,}  train.jsonl' in text and 'remote_setup.sh' in text


def test_the_bundle_leaves_out_a_heldout_file_not_given(lab):
    rg.main(bundle_args(lab, heldout=None))
    assert not (lab['tmp'] / 'bundle' / 'heldout.jsonl').exists()


def refused(lab, capsys, **files) -> str:
    with pytest.raises(SystemExit) as exc:
        rg.main(bundle_args(lab, **files))
    assert not (lab['tmp'] / 'bundle').exists()
    return str(exc.value) + capsys.readouterr().out


def test_the_bundle_refuses_a_path_that_names_hold(lab, capsys):
    folder = lab['tmp'] / 'holdout'
    folder.mkdir()
    (folder / 'w.jsonl').write_text((lab['data'] / 'train.jsonl').read_text())
    assert 'holdout' in refused(lab, capsys, heldout=folder / 'w.jsonl')


def test_the_bundle_refuses_a_wheel(lab, capsys):
    wheel = lab['tmp'] / 'harness-0.1-py3-none-any.whl'
    wheel.write_text((lab['data'] / 'train.jsonl').read_text())
    assert '.whl' in refused(lab, capsys, train=wheel)


@pytest.mark.parametrize('folder', ['wheel', 'gemma4'])
def test_the_bundle_refuses_a_file_under_the_wheel_or_the_weights_folder(lab, capsys, folder):
    inside = lab['tmp'] / folder / 'sub' / 'train.jsonl'
    inside.parent.mkdir(parents=True)
    inside.write_text((lab['data'] / 'train.jsonl').read_text())
    assert f'under {lab["tmp"] / folder}' in refused(lab, capsys, train=inside)


def test_the_bundle_refuses_a_file_that_names_the_teacher_key(lab, capsys):
    canary = lab['data'] / 'canary.jsonl'
    canary.write_text(canary.read_text() + json.dumps({'name': 'x', 'input_ids': [1], 'note': 'TEACHER_API_KEY'}))
    assert 'TEACHER_API_KEY' in refused(lab, capsys)


def test_the_bundle_refuses_a_line_that_looks_like_an_api_key(lab, capsys):
    train = lab['data'] / 'train.jsonl'
    train.write_text(train.read_text() + json.dumps({'input_ids': [1], 'spans': [], 'k': 'sk-' + 'a1B2' * 6}) + '\n')
    text = refused(lab, capsys)
    assert 'API key' in text and 'train.jsonl line 2' in text and 'a1B2' not in text


def test_a_short_sk_word_is_not_a_key(lab):
    train = lab['data'] / 'train.jsonl'
    row = {'source': 's1', 'input_ids': [1], 'spans': [], 'k': 'task-mask-12345', 'w': 'task-maintenance-window-x1'}
    train.write_text(train.read_text() + json.dumps(row) + '\n')
    assert build(lab).exists()


@pytest.mark.parametrize('key', [OPENROUTER_KEY, 'sk-proj-' + 'Ab3_' * 10, 'sk-ant-api03-' + 'x9Y-' * 10])
def test_the_bundle_refuses_keys_with_hyphens(lab, capsys, key):
    canary = lab['data'] / 'canary.jsonl'
    canary.write_text(canary.read_text() + f'export KEY={key}\n')
    text = refused(lab, capsys)
    assert 'canary.jsonl line 6: looks like an API key' in text and key[12:] not in text


@pytest.mark.parametrize('token, what', [(KEY_ID, 'looks like an API key'), (NAME_ID, 'TEACHER_API_KEY')])
def test_the_bundle_refuses_a_secret_in_the_decoded_windows(lab, capsys, token, what):
    train = lab['data'] / 'train.jsonl'
    train.write_text(train.read_text() + json.dumps({'source': 's1', 'input_ids': [5, token, 6], 'spans': []}) + '\n')
    text = refused(lab, capsys)
    assert f'train.jsonl {train} row 2 decoded' in text and what in text and OPENROUTER_KEY[12:] not in text


@pytest.mark.parametrize('origin', [
    {'source': 'results/kaggle/31b-v3-dev40/output/requests/request_0008.json'},
    {'session': 'teacher-fresh40/dsv/a__b-1/s1'},
    {},
])
def test_the_bundle_refuses_windows_of_a_competition_or_fresh_task_or_unknown_origin(lab, capsys, origin):
    heldout = lab['data'] / 'heldout.jsonl'
    heldout.write_text(json.dumps({**origin, 'input_ids': [5, 6], 'spans': [[0, 2]]}) + '\n')
    text = refused(lab, capsys)
    assert f'heldout.jsonl {heldout}: 1 windows from a competition or fresh task or of unknown origin' in text
    assert (list(origin.values()) or ['no source or session'])[0] in text


def test_the_bundle_takes_teacher_windows_by_their_session(lab):
    train = lab['data'] / 'train.jsonl'
    rows = [{'session': f'teacher-data-dsv-a/dsv/o__r-{i}/s1', 'window': 0, 'repo': 'o/r', 'input_ids': [5, 6],
             'spans': [[0, 2]]} for i in range(3)]
    train.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    assert build(lab).exists()


def test_the_bundle_needs_the_tokenizer_that_expected_json_names(lab, capsys, monkeypatch):
    monkeypatch.setattr(rg, 'TOKENIZER', lab['tmp'] / 'none.json')
    assert '--tokenizer' in refused(lab, capsys) and 'missing' in refused(lab, capsys)
    monkeypatch.setattr(rg, 'TOKENIZER', tiny_tokenizer(lab['tmp'] / 'tok.json'))
    (ktr.UPLOAD_CODE / 'expected.json').write_text(json.dumps({'tokenizer_sha256': 'c' * 64}) + '\n')
    assert 'is not the cccccccccccc of' in refused(lab, capsys)
    (ktr.UPLOAD_CODE / 'expected.json').write_text(json.dumps({'tokenizer_sha256': rg.sha256(rg.TOKENIZER)}) + '\n')
    assert build(lab).exists()


def test_the_bundle_refuses_an_existing_folder(lab, capsys):
    (lab['tmp'] / 'bundle').mkdir()
    with pytest.raises(SystemExit, match='exists'):
        rg.main(bundle_args(lab))


def test_the_bundle_refuses_a_canary_that_g3_cannot_read(lab, capsys):
    canary = lab['data'] / 'canary.jsonl'
    canary.write_text(json.dumps({'name': 'probe0', 'input_ids': [2]}) + '\n')
    assert 'canary' in refused(lab, capsys)


def ssh_command(call: list[str]) -> str:
    assert call[0] == 'ssh' and 'gpu.example.net' in call[-2]
    return call[-1]


def test_ssh_takes_the_host_file_and_never_prints_the_key_path(lab, capsys):
    rg.main(['status'])
    call = lab['calls'][0]
    assert call[:5] == ['ssh', '-p', '2222', '-i', IDENTITY] and call[-2] == 'root@gpu.example.net'
    assert 'BatchMode=yes' in call
    text = capsys.readouterr().out
    assert 'gpu.example.net' in text and IDENTITY not in text and 'root' not in text


def test_options_on_the_command_line_take_the_place_of_the_host_file(lab):
    rg.main(['status', '--host', 'other.example.net', '--port', '22', '--user', 'ubuntu', '--identity', '/k/id'])
    call = lab['calls'][0]
    assert call[:5] == ['ssh', '-p', '22', '-i', '/k/id'] and call[-2] == 'ubuntu@other.example.net'


def test_no_host_anywhere_is_refused(lab, monkeypatch):
    monkeypatch.setattr(rg, 'CONFIG', lab['tmp'] / 'missing.json')
    with pytest.raises(SystemExit, match='no host'):
        rg.main(['status'])
    assert lab['calls'] == []


def test_setup_runs_detached_with_its_log(lab, capsys):
    rg.main(['setup'])
    command = ssh_command(lab['calls'][0])
    assert 'cd /workspace/devobot' in command and 'nohup bash remote_setup.sh /workspace/devobot ' \
        'google/gemma-4-31B-it-qat-w4a16-ct > logs/setup.log 2>&1 < /dev/null &' in command
    assert 'echo $! > logs/setup.pid' in command
    assert command in capsys.readouterr().out


def test_probe_passes_its_options_and_refuses_a_used_label(lab):
    rg.main(['probe', '--label', 'probe1', '--time-limit-minutes', '40', '--lr', '2e-4'])
    command = ssh_command(lab['calls'][0])
    assert 'if [ -e runs/probe1 ] || [ -e logs/probe1.log ]; then' in command and 'exit 3' in command
    assert ('; nohup venv/bin/python remote_run.py probe --out runs/probe1 --time-limit-minutes 40 --lr 2e-4 '
            '> logs/probe1.log 2>&1 < /dev/null & echo $! > logs/probe1.pid;') in command


def test_train_quotes_what_the_shell_would_split(lab):
    rg.main(['train', '--label', 'run1', '--', '--crop', '30000', '--base-name', 'a b'])
    command = ssh_command(lab['calls'][0])
    assert "remote_run.py train --out runs/run1 --crop 30000 --base-name 'a b' > logs/run1.log" in command


def test_a_run_option_remote_run_does_not_know_is_refused_before_any_call(lab, capsys):
    with pytest.raises(SystemExit):
        rg.main(['probe', '--label', 'p', '--learning-rate', '1e-4'])
    assert lab['calls'] == []


def test_a_label_that_climbs_out_is_refused(lab):
    with pytest.raises(SystemExit, match='label'):
        rg.main(['train', '--label', '../x'])
    assert lab['calls'] == []


def test_tail_reads_the_newest_log_or_the_one_named(lab):
    rg.main(['tail', '--lines', '30'])
    assert 'ls -t /workspace/devobot/logs/*.log' in ssh_command(lab['calls'][0])
    assert 'tail -n 30' in ssh_command(lab['calls'][0])
    rg.main(['tail', '--log', 'probe1'])
    assert 'tail -n 60 /workspace/devobot/logs/probe1.log' in ssh_command(lab['calls'][1])


def test_status_shows_the_cards_and_whether_each_run_lives(lab):
    rg.main(['status'])
    command = ssh_command(lab['calls'][0])
    assert 'nvidia-smi' in command and 'kill -0' in command and '/workspace/devobot/logs/*.pid' in command


def test_wipe_stops_the_runs_and_removes_the_work_folder(lab):
    rg.main(['wipe'])
    command = ssh_command(lab['calls'][0])
    assert 'kill' in command and 'rm -rf -- /workspace/devobot' in command and 'echo removed' in command


@pytest.mark.parametrize('work', ['/', '/workspace', 'workspace/devobot', '/workspace/../devobot'])
def test_wipe_refuses_a_work_folder_that_is_not_a_folder_of_its_own(lab, work):
    with pytest.raises(SystemExit, match='--work'):
        rg.main(['wipe', '--work', work])
    assert lab['calls'] == []


def remote_sums(bundle: Path, wrong: str | None = None):
    def answer(argv):
        names = shlex.split(argv[-1].split('sha256sum --', 1)[1])
        lines = []
        for name in names:
            digest = hashlib.sha256((bundle / name).read_bytes()).hexdigest()
            if name == wrong:
                digest = '0' * 64
            lines.append(f'{digest}  {name}')
        return 0, '\n'.join(lines) + '\n'
    return answer


def test_push_copies_the_bundle_and_compares_the_remote_sums(lab, monkeypatch, capsys):
    bundle = build(lab)
    calls = []
    monkeypatch.setattr(rg, 'run', fake_run(calls, {'sha256sum': remote_sums(bundle)}))
    rg.main(['push', '--bundle', str(bundle)])
    rsync = next(c for c in calls if c[0] == 'rsync')
    assert rsync[-2:] == [f'{bundle}/', 'root@gpu.example.net:/workspace/devobot/']
    assert '-p 2222' in rsync[rsync.index('-e') + 1] and IDENTITY in rsync[rsync.index('-e') + 1]
    assert 'push: 11 files match bundle.json' in capsys.readouterr().out


def test_push_names_a_file_whose_remote_sum_differs(lab, monkeypatch, capsys):
    bundle = build(lab)
    monkeypatch.setattr(rg, 'run', fake_run([], {'sha256sum': remote_sums(bundle, wrong='train.jsonl')}))
    with pytest.raises(SystemExit, match='train.jsonl'):
        rg.main(['push', '--bundle', str(bundle)])


def test_push_names_a_file_missing_on_the_remote_side(lab, monkeypatch):
    bundle = build(lab)

    def partial(argv):
        code, out = remote_sums(bundle)(argv)
        return 1, ''.join(line + '\n' for line in out.splitlines() if 'canary' not in line)

    monkeypatch.setattr(rg, 'run', fake_run([], {'sha256sum': partial}))
    with pytest.raises(SystemExit, match='canary.jsonl missing'):
        rg.main(['push', '--bundle', str(bundle)])


def test_push_refuses_a_bundle_changed_since_it_was_built(lab):
    bundle = build(lab)
    lab['calls'].clear()
    (bundle / 'train.jsonl').write_text('{}\n')
    with pytest.raises(SystemExit, match='train.jsonl'):
        rg.main(['push', '--bundle', str(bundle)])
    assert lab['calls'] == []


def test_push_stops_when_the_remote_machine_has_no_rsync(lab, monkeypatch):
    bundle = build(lab)
    calls = []
    monkeypatch.setattr(rg, 'run', fake_run(calls, {'command -v rsync': (3, '')}))
    with pytest.raises(SystemExit, match='rsync'):
        rg.main(['push', '--bundle', str(bundle)])
    assert not any(c[0] == 'rsync' for c in calls)


def test_pull_refuses_a_folder_that_holds_files_before_any_call(lab):
    (lab['tmp'] / 'pulled').mkdir()
    (lab['tmp'] / 'pulled' / 'rent.json').write_text('{}')
    with pytest.raises(SystemExit, match='exists and is not empty.*--resume'):
        rg.main(['pull', '--label', 'probe1', '--out', str(lab['tmp'] / 'pulled')])
    assert lab['calls'] == []


def test_pull_copies_the_run_back_checks_the_adapter_and_prints_the_verdict(lab, monkeypatch, capsys):
    record = {'verdict': 'verdict PASS', 'measure': [{'length': 8000, 'seconds': 16.0, 'tokens_per_s': 500.0,
                                                      'peak_gb': 90.1},
                                                     {'length': 30000, 'error': 'OutOfMemoryError: CUDA'}],
              'rate': {'8000': 500.0, '30000': 'OutOfMemoryError'}, 'projected_hours': 5.56}

    def copy_back(argv):
        dest = Path(argv[-1])
        if argv[-2].endswith('runs/probe1/'):
            (dest / 'adapter').mkdir(parents=True)
            (dest / 'rent.json').write_text(json.dumps(record))
        return 0, ''

    checked = []
    monkeypatch.setattr(rg, 'run', fake_run(lab['calls'], {'rsync': copy_back}))
    monkeypatch.setattr(rg, 'check_adapter', lambda adapter, sample: checked.append((adapter, sample)) or 0)
    out = lab['tmp'] / 'pulled'
    rg.main(['pull', '--label', 'probe1', '--out', str(out)])
    text = capsys.readouterr().out
    rsyncs = [c for c in lab['calls'] if c[0] == 'rsync']
    assert rsyncs[0][-2:] == ['root@gpu.example.net:/workspace/devobot/runs/probe1/', f'{out}/']
    assert rsyncs[1][-2:] == ['root@gpu.example.net:/workspace/devobot/logs/probe1.log', f'{out}/probe1.log']
    assert checked == [(out / 'adapter', ktr.UPLOAD_CODE / 'sample_adapter_config.json')]
    assert 'verdict PASS' in text and '8000' in text and '500.0 tokens/s' in text and 'OutOfMemoryError' in text
    assert 'projected hours: 5.56' in text


def test_pull_without_a_label_takes_the_one_run_there(lab, monkeypatch):
    monkeypatch.setattr(rg, 'run', fake_run(lab['calls'], {'ls -1': (0, 'probe1\n')}))
    monkeypatch.setattr(rg, 'check_adapter', lambda adapter, sample: 0)
    rg.main(['pull', '--out', str(lab['tmp'] / 'pulled')])
    assert any(c[0] == 'rsync' and c[-2].endswith('runs/probe1/') for c in lab['calls'])


def test_pull_without_a_label_refuses_when_several_runs_are_there(lab, monkeypatch):
    monkeypatch.setattr(rg, 'run', fake_run(lab['calls'], {'ls -1': (0, 'probe1\ntrain1\n')}))
    with pytest.raises(SystemExit, match='probe1, train1'):
        rg.main(['pull', '--out', str(lab['tmp'] / 'pulled')])


def test_check_adapter_runs_the_trainer_check_with_the_sample_as_adapter_config(tmp_path, monkeypatch):
    import train_lora as tl
    seen = []
    monkeypatch.setattr(tl, 'main', lambda argv: seen.append((argv, (Path(argv[3]) / 'adapter_config.json')
                                                              .read_text())) or 0)
    sample = tmp_path / 'sample_adapter_config.json'
    sample.write_text('{"r": 4}\n')
    assert rg.check_adapter(tmp_path / 'adapter', sample) == 0
    assert seen[0][0][:3] == ['check', str(tmp_path / 'adapter'), '--sample'] and seen[0][1] == '{"r": 4}\n'


def exit_code(argv: list[str]) -> int:
    try:
        return rg.main(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1


def hang(argv):
    raise subprocess.TimeoutExpired(argv, 90)


ENDED_PASS = (0, '@@pid gone 4242\n@@step \n@@rent\nrent: verdict PASS minutes=1.0\n@@pass 1\n@@tail\n')
SHORT_CALLS = [['status'], ['tail'], ['tail', '--log', 'probe1'], ['setup'], ['probe', '--label', 'p1'],
               ['train', '--label', 't1'], ['wipe'], ['follow', '--label', 't1']]


@pytest.mark.parametrize('argv', SHORT_CALLS)
def test_every_short_call_has_the_short_limit_and_ssh_timeout_overrides_it(lab, monkeypatch, argv):
    monkeypatch.setattr(rg, 'run', fake_run(lab['calls'], {'@@rent': ENDED_PASS}, lab['limits']))
    assert rg.main(argv) == 0
    assert lab['limits'] == [('ssh', 90)]
    lab['limits'].clear()
    assert rg.main([*argv, '--ssh-timeout', '30']) == 0
    assert lab['limits'] == [('ssh', 30)]


def test_push_and_pull_give_rsync_the_transfer_limit_and_ssh_the_short_one(lab, monkeypatch):
    bundle = build(lab)
    monkeypatch.setattr(rg, 'run', fake_run(lab['calls'], {'sha256sum': remote_sums(bundle), 'ls -1': (0, 'p1\n')},
                                            lab['limits']))
    monkeypatch.setattr(rg, 'check_adapter', lambda adapter, sample: 0)
    assert rg.main(['push', '--bundle', str(bundle)]) == 0
    assert lab['limits'] == [('ssh', 90), ('rsync', 1800), ('ssh', 90)]
    lab['limits'].clear()
    assert rg.main(['pull', '--out', str(lab['tmp'] / 'a')]) == 0
    assert lab['limits'] == [('ssh', 90), ('rsync', 1800), ('rsync', 1800)]
    lab['limits'].clear()
    assert rg.main(['pull', '--out', str(lab['tmp'] / 'b'), '--ssh-timeout', '45', '--transfer-timeout', '600']) == 0
    assert lab['limits'] == [('ssh', 45), ('rsync', 600), ('rsync', 600)]


def test_ssh_gives_up_on_a_dead_connection_by_itself_too_also_under_rsync(lab, monkeypatch):
    monkeypatch.setattr(rg, 'check_adapter', lambda adapter, sample: 0)
    rg.main(['pull', '--label', 'p1', '--out', str(lab['tmp'] / 'pulled')])
    rsync = next(c for c in lab['calls'] if c[0] == 'rsync')
    rg.main(['status'])
    for call in (lab['calls'][-1], shlex.split(rsync[rsync.index('-e') + 1])):
        for option in ('BatchMode=yes', 'ConnectTimeout=20', 'ServerAliveInterval=15', 'ServerAliveCountMax=3'):
            assert option in call


@pytest.mark.parametrize('seconds', ['0', '-5', 'x', 'inf', 'nan'])
def test_a_limit_that_is_not_a_positive_number_is_refused(lab, seconds):
    with pytest.raises(SystemExit):
        rg.main(['status', '--ssh-timeout', seconds])
    assert lab['calls'] == []


@pytest.mark.parametrize('argv, kind', [(['status'], 'status'), (['tail'], 'tail'), (['wipe'], 'wipe')])
def test_a_short_call_past_its_limit_ends_with_124_and_one_line(lab, monkeypatch, capsys, argv, kind):
    monkeypatch.setattr(rg, 'run', fake_run(lab['calls'], {'': hang}))
    assert rg.main(argv) == 124
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith('ssh gpu.example.net: ')
    assert lines[1:] == [f'{kind}: no answer within 90 s; the call was stopped (exit 124)']


@pytest.mark.parametrize('argv, kind', [(['setup'], 'setup start'), (['probe', '--label', 'p1'], 'probe start'),
                                        (['train', '--label', 't1', '--ssh-timeout', '20'], 'train start')])
def test_a_start_line_past_its_limit_says_the_state_is_unknown(lab, monkeypatch, capsys, argv, kind):
    monkeypatch.setattr(rg, 'run', fake_run(lab['calls'], {'': hang}))
    assert rg.main(argv) == 124
    line = capsys.readouterr().out.splitlines()[-1]
    limit = '20' if '--ssh-timeout' in argv else '90'
    assert line.startswith(f'{kind}: no answer within {limit} s. The state is unknown')
    assert 'may have started' in line and 'Run status before starting anything again' in line
    assert 'fail' not in line.lower()


def test_status_fails_when_nvidia_smi_fails_on_the_remote_side(lab, tmp_path):
    rg.main(['status', '--work', str(tmp_path / 'w' / 'x')])
    stub = tmp_path / 'bin'
    stub.mkdir()
    (stub / 'nvidia-smi').write_text('#!/bin/sh\nexit 9\n')
    (stub / 'nvidia-smi').chmod(0o755)
    env = {**os.environ, 'PATH': f'{stub}:/usr/bin:/bin'}
    done = subprocess.run(['sh', '-c', ssh_command(lab['calls'][0])], env=env, capture_output=True)
    assert done.returncode == 9


def bundle_for(lab) -> list[str]:
    return ['push', '--bundle', str(build(lab))]


@pytest.mark.parametrize('argv', [*SHORT_CALLS[:-1], 'push', ['pull', '--label', 'p1'], ['pull'],
                                  ['follow', '--label', 't1', '--max-minutes', '5']])
def test_each_command_returns_nonzero_when_its_remote_call_fails(lab, monkeypatch, argv):
    if argv == 'push':
        argv = bundle_for(lab)
    elif argv[0] == 'pull':
        argv = [*argv, '--out', str(lab['tmp'] / 'pulled')]
    monkeypatch.setattr(rg, 'run', fake_run(lab['calls'], {'': (255, '')}))
    assert exit_code(argv) != 0


def test_pull_returns_nonzero_when_only_the_log_is_not_copied(lab, monkeypatch, capsys):
    monkeypatch.setattr(rg, 'run', fake_run(lab['calls'], {'.log': (23, '')}))
    monkeypatch.setattr(rg, 'check_adapter', lambda adapter, sample: 0)
    assert rg.main(['pull', '--label', 'p1', '--out', str(lab['tmp'] / 'pulled')]) == 23
    assert 'the log logs/p1.log was not copied' in capsys.readouterr().out


def test_pull_removes_its_own_empty_folder_when_the_transfer_fails(lab, monkeypatch, capsys):
    monkeypatch.setattr(rg, 'run', fake_run(lab['calls'], {'runs/p1/': (12, '')}))
    out = lab['tmp'] / 'results' / 'p1'
    assert rg.main(['pull', '--label', 'p1', '--out', str(out)]) == 12
    text = capsys.readouterr().out
    assert not out.exists() and (lab['tmp'] / 'results').is_dir()
    assert f'removed {out}' in text
    assert f'retry: .venv/bin/python tools/rent_gpu.py pull --label p1 --out {out}\n' in text


def test_pull_keeps_a_partly_filled_folder_and_names_the_retry_with_resume(lab, monkeypatch, capsys):
    def part_then_hang(argv):
        (Path(argv[-1]) / 'adapter').mkdir()
        raise subprocess.TimeoutExpired(argv, 1800)

    monkeypatch.setattr(rg, 'run', fake_run(lab['calls'], {'runs/p1/': part_then_hang}))
    out = lab['tmp'] / 'pulled'
    assert rg.main(['pull', '--label', 'p1', '--out', str(out), '--transfer-timeout', '900']) == 124
    text = capsys.readouterr().out
    assert (out / 'adapter').is_dir()
    assert 'pull transfer: no answer within 900 s; the call was stopped (exit 124)' in text
    assert f'{out} holds part of runs/p1 and is kept' in text
    assert (f'retry: .venv/bin/python tools/rent_gpu.py pull --label p1 --out {out} --transfer-timeout 900 '
            f'--resume\n') in text
    assert len([c for c in lab['calls'] if c[0] == 'rsync']) == 1


def test_pull_takes_an_empty_existing_folder(lab, monkeypatch):
    monkeypatch.setattr(rg, 'check_adapter', lambda adapter, sample: 0)
    out = lab['tmp'] / 'pulled'
    out.mkdir()
    assert rg.main(['pull', '--label', 'p1', '--out', str(out)]) == 0
    assert any(c[0] == 'rsync' and c[-1] == f'{out}/' for c in lab['calls'])


def test_pull_leaves_an_empty_folder_it_did_not_make_when_the_transfer_fails(lab, monkeypatch):
    monkeypatch.setattr(rg, 'run', fake_run(lab['calls'], {'runs/p1/': (12, '')}))
    out = lab['tmp'] / 'pulled'
    out.mkdir()
    assert rg.main(['pull', '--label', 'p1', '--out', str(out)]) == 12
    assert out.is_dir()


@pytest.mark.parametrize('check', [0, 1])
def test_pull_resume_continues_into_a_filled_folder_and_the_check_still_decides(lab, monkeypatch, check):
    def rest(argv):
        (Path(argv[-1]) / 'adapter').mkdir(exist_ok=True)
        return 0, ''

    monkeypatch.setattr(rg, 'run', fake_run(lab['calls'], {'runs/p1/': rest}))
    checked = []
    monkeypatch.setattr(rg, 'check_adapter', lambda adapter, sample: checked.append(adapter) or check)
    out = lab['tmp'] / 'pulled'
    (out / 'adapter').mkdir(parents=True)
    (out / 'adapter' / 'part').write_text('x')
    assert rg.main(['pull', '--label', 'p1', '--out', str(out), '--resume']) == check
    assert checked == [out / 'adapter'] and (out / 'adapter' / 'part').exists()
    assert [c[-1] for c in lab['calls'] if c[0] == 'rsync'] == [f'{out}/', f'{out}/p1.log']


def remote_log(polls: list, clock: Clock | None = None, passes: int | None = None, tail: list | None = None):
    """The remote side of follow, one entry per poll: 'fail', 'hang' (which takes the 90 s of its limit on CLOCK),
    or (alive, the rent lines the log holds by then). It answers from the line the poll asks for on, as the remote
    tail -n +K does; once the run is gone it counts the verdict PASS lines (or sends PASSES) and the TAIL lines."""
    left = iter(polls)

    def answer(argv):
        entry = next(left)
        if entry == 'fail':
            return 255, ''
        if entry == 'hang':
            if clock:
                clock.t += timedelta(seconds=90)
            raise subprocess.TimeoutExpired(argv, 90)
        alive, rent = entry
        start = int(re.search(r"tail -n \+(\d+)", argv[-1]).group(1))
        text = (f'@@pid {"alive" if alive else "gone"} 4242\n@@step step 3/9 loss=1.0\n@@rent\n'
                + ''.join(line + '\n' for line in rent[start - 1:]))
        if not alive:
            count = sum(bool(re.fullmatch(r'rent: verdict PASS( .*)?', line)) for line in rent)
            text += f'@@pass {count if passes is None else passes}\n@@tail\n'
            text += ''.join(line + '\n' for line in (tail or [f'log line {i}' for i in range(30)]))
        return 0, text
    return answer


def follow(lab, monkeypatch, capsys, polls, *extra, **remote) -> tuple[int, str]:
    monkeypatch.setattr(rg, 'run', fake_run(lab['calls'], {'@@rent': remote_log(polls, lab['clock'], **remote)}))
    code = rg.main(['follow', '--label', 't1', *extra])
    return code, capsys.readouterr().out


def test_follow_prints_each_rent_line_once_survives_failed_polls_and_ends_with_0_on_pass(lab, monkeypatch, capsys):
    a, b, verdict = 'rent: load seconds=40', 'rent: targets modules=258 ok', 'rent: verdict PASS best=20 minutes=9'
    polls = [(True, [a]), 'fail', 'hang', 'fail', (True, [a, b]), (False, [a, b, verdict])]
    code, out = follow(lab, monkeypatch, capsys, polls)
    assert code == 0
    for line in (a, b, verdict):
        assert out.count(line) == 1
    assert '2026-11-16 12:00:00Z rent: load seconds=40' in out
    assert '2026-11-16 12:08:00Z rent: targets modules=258 ok' in out
    failed = [line for line in out.splitlines() if 'follow: poll failed' in line]
    assert len(failed) == 3 and failed[0].startswith('2026-11-16 12:02:00Z follow: poll failed (exit 255')
    assert 'no answer within 90 s' in failed[1] and failed[2].endswith('3 in a row')
    assert lab['clock'].slept == [120, 120, 30, 120, 120]
    commands = [c[-1] for c in lab['calls']]
    assert 'tail -n +1;' in commands[0] and 'tail -n +2;' in commands[4] and 'tail -n +3;' in commands[5]
    assert 'step 3/9 loss=1.0' in out and 'log line' not in out


def test_follow_ends_with_3_and_the_last_log_lines_without_a_pass(lab, monkeypatch, capsys):
    polls = [(True, ['rent: load seconds=40']), (False, ['rent: load seconds=40', 'rent: verdict FAIL train (x)'])]
    code, out = follow(lab, monkeypatch, capsys, polls, '--every', '60')
    assert code == 3
    assert 'ended without a verdict PASS' in out and 'log line 0' in out and 'log line 29' in out
    assert lab['clock'].slept == [60]


def test_follow_does_not_take_a_pass_of_another_line_for_the_verdict(lab, monkeypatch, capsys):
    polls = [(False, ['rent: overfit steps=100 PASS', 'rent: verdict PASSED-NOT'])]
    assert follow(lab, monkeypatch, capsys, polls)[0] == 3


def test_follow_ends_with_4_at_its_minutes_while_the_run_lives(lab, monkeypatch, capsys):
    code, out = follow(lab, monkeypatch, capsys, [(True, [])] * 6, '--max-minutes', '10')
    assert code == 4
    assert sum(lab['clock'].slept) == 600 and len(lab['calls']) == 6
    assert 'may still be alive' in out.splitlines()[-1]


def test_follow_flushes_every_line(lab, monkeypatch, capsys):
    flushed = []
    real = print
    monkeypatch.setattr('builtins.print', lambda *a, **k: flushed.append(k.get('flush')) or real(*a, **k))
    follow(lab, monkeypatch, capsys, [(True, ['rent: a']), 'fail', (False, ['rent: a', 'rent: verdict PASS'])])
    assert flushed and all(flushed)


def test_the_follow_poll_reads_a_real_log_and_pid_with_the_local_shell(tmp_path):
    work = tmp_path / 'w'
    (work / 'logs').mkdir(parents=True)
    log = work / 'logs' / 't1.log'
    log.write_text('rent: load seconds=4\nstep 1/9 loss=2.0\nnoise\nrent: targets ok\nstep 2/9 loss=1.5\n')
    child = subprocess.Popen(['sleep', '30'])
    try:
        (work / 'logs' / 't1.pid').write_text(f'{child.pid}\n')
        done = subprocess.run(['sh', '-c', rg.follow_command(str(work), 't1', 1)], capture_output=True, text=True)
        assert done.returncode == 0
        assert rg.parse_poll(done.stdout) == ('alive', 'step 2/9 loss=1.5', ['rent: targets ok'], [], 0)
    finally:
        child.kill()
        child.wait()
    log.write_text(log.read_text() + 'rent: verdict PASS\n')
    done = subprocess.run(['sh', '-c', rg.follow_command(str(work), 't1', 2)], capture_output=True, text=True)
    state, step, rent, tail, passes = rg.parse_poll(done.stdout)
    assert (state, rent, passes) == ('gone', ['rent: verdict PASS'], 1)
    assert tail[-1] == 'rent: verdict PASS' and len(tail) == 6


def gone(pid: int) -> bool:
    """Gone or a zombie that only its new parent has yet to reap."""
    try:
        return Path(f'/proc/{pid}/status').read_text().split('State:')[1].split()[0] == 'Z'
    except (OSError, IndexError):
        return True


def ends(pid: int, seconds: float = 5) -> bool:
    deadline = time.monotonic() + seconds
    while not gone(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    return gone(pid)


@pytest.mark.parametrize('capture', [False, True])
def test_the_real_run_stops_at_its_limit_and_leaves_no_child(tmp_path, capture):
    pid_file = tmp_path / 'child.pid'
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        rg.run(['sh', '-c', f'sleep 30 & echo $! > {pid_file}; sleep 30'], timeout=1, capture=capture)
    assert time.monotonic() - started < 5
    assert ends(int(pid_file.read_text()))


def test_the_start_line_returns_at_once_while_its_process_runs_on(tmp_path):
    """The local shell with captured output stands in for sshd, which also waits until no process holds the
    session's output: a started process that kept it would hold the call to its end."""
    started = time.monotonic()
    done = rg.run(['sh', '-c', rg.detached(str(tmp_path), 'x', 'sleep 30')], timeout=20, capture=True)
    pid = int((tmp_path / 'logs' / 'x.pid').read_text())
    try:
        assert time.monotonic() - started < 5 and done.returncode == 0
        assert done.stdout.startswith(f'started x, pid {pid}') and not gone(pid)
    finally:
        os.kill(pid, 9)


def test_the_real_run_sends_sigterm_first_so_a_child_can_end_cleanly(tmp_path):
    mark = tmp_path / 'mark'
    with pytest.raises(subprocess.TimeoutExpired):
        rg.run(['sh', '-c', f'trap "echo term > {mark}; exit 0" TERM; sleep 30 & wait'], timeout=1)
    assert mark.read_text() == 'term\n'


@pytest.mark.parametrize('capture', [False, True])
def test_the_real_run_kills_a_group_that_ignores_sigterm_after_the_grace(tmp_path, monkeypatch, capture):
    monkeypatch.setattr(rg, 'KILL_GRACE', 1)
    pid_file = tmp_path / 'child.pid'
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        rg.run(['sh', '-c', f'trap "" TERM; sleep 30 & echo $! > {pid_file}; sleep 30'], timeout=1, capture=capture)
    assert 1.8 < time.monotonic() - started < 6
    assert ends(int(pid_file.read_text()))


@pytest.mark.skipif(shutil.which('rsync') is None, reason='no rsync on this machine')
def test_a_real_rsync_past_its_limit_keeps_the_file_in_flight_under_its_own_name(tmp_path):
    source, dest = tmp_path / 'source', tmp_path / 'dest'
    source.mkdir()
    dest.mkdir()
    (source / 'big.bin').write_bytes(os.urandom(20 << 20))
    with pytest.raises(subprocess.TimeoutExpired):
        rg.run(['rsync', '-rt', '--partial', '--bwlimit=500', f'{source}/', f'{dest}/'], timeout=2)
    assert 0 < (dest / 'big.bin').stat().st_size < 20 << 20
    assert rg.rsync_leftovers(dest) == []


@pytest.mark.parametrize('argv, kind', [(['setup'], 'setup start'), (['probe', '--label', 'p1'], 'probe start'),
                                        (['train', '--label', 't1'], 'train start')])
def test_a_start_line_whose_ssh_ends_with_255_says_the_state_is_unknown(lab, monkeypatch, capsys, argv, kind):
    monkeypatch.setattr(rg, 'run', fake_run(lab['calls'], {'': (255, '')}))
    assert rg.main(argv) == 255
    line = capsys.readouterr().out.splitlines()[-1]
    assert line.startswith(f'{kind}: ssh ended with exit 255') and 'The state is unknown' in line
    assert 'Run status before starting anything again' in line
    assert 'did not start' not in line and 'fail' not in line.lower()


def test_a_start_line_the_remote_guard_refuses_did_not_start(lab, monkeypatch):
    monkeypatch.setattr(rg, 'run', fake_run(lab['calls'], {'': (3, '')}))
    with pytest.raises(SystemExit, match='did not start'):
        rg.main(['train', '--label', 't1'])


def test_push_tells_a_lost_link_from_a_missing_rsync_or_file(lab, monkeypatch, capsys):
    bundle = build(lab)
    capsys.readouterr()
    monkeypatch.setattr(rg, 'run', fake_run(lab['calls'], {'command -v rsync': (255, '')}))
    assert rg.main(['push', '--bundle', str(bundle)]) == 255
    text = capsys.readouterr().out
    assert 'push check: ssh ended with exit 255' in text and 'no rsync' not in text
    monkeypatch.setattr(rg, 'run', fake_run(lab['calls'], {'sha256sum': (255, '')}))
    assert rg.main(['push', '--bundle', str(bundle)]) == 255
    text = capsys.readouterr().out
    assert 'push sums: ssh ended with exit 255' in text and 'push again' in text and 'missing' not in text


def test_pull_names_the_temporary_files_of_a_killed_rsync_when_kept_and_after_the_resume(lab, monkeypatch, capsys):
    temp = Path('adapter') / '.adapter_model.safetensors.uT2wrF'

    def killed(argv):
        (Path(argv[-1]) / 'adapter').mkdir(exist_ok=True)
        (Path(argv[-1]) / temp).write_text('x')
        raise subprocess.TimeoutExpired(argv, 1800)

    monkeypatch.setattr(rg, 'run', fake_run(lab['calls'], {'runs/p1/': killed}))
    out = lab['tmp'] / 'pulled'
    (out / 'adapter').mkdir(parents=True)
    (out / 'adapter' / '.hidden').write_text('not rsync')
    assert rg.main(['pull', '--label', 'p1', '--out', str(out), '--resume']) == 124
    assert f'rsync temporary files there, not part of the run: {temp}\n' in capsys.readouterr().out
    monkeypatch.setattr(rg, 'run', fake_run(lab['calls']))
    monkeypatch.setattr(rg, 'check_adapter', lambda adapter, sample: 0)
    assert rg.main(['pull', '--label', 'p1', '--out', str(out), '--resume']) == 0
    assert f'Remove them before the folder is used: {temp}\n' in capsys.readouterr().out


def test_follow_takes_the_verdict_from_the_whole_log_once_the_run_has_ended(lab, monkeypatch, capsys):
    code, out = follow(lab, monkeypatch, capsys, [(False, ['rent: load seconds=40'])], passes=1)
    assert code == 0 and 'ended with verdict PASS' in out


@pytest.mark.parametrize('last, said', [
    ('setup: ok', 'passed: its last line is "setup: ok"'),
    ('setup: FAIL no card visible', 'did not pass: its last line is not "setup: ok"'),
])
def test_follow_of_setup_says_whether_its_last_line_is_setup_ok(lab, monkeypatch, capsys, last, said):
    remote = remote_log([(False, [])], tail=['setup: tests passed', last, ''])
    monkeypatch.setattr(rg, 'run', fake_run(lab['calls'], {'@@rent': remote}))
    assert rg.main(['follow', '--label', 'setup']) == 3
    assert capsys.readouterr().out.splitlines()[-1].endswith(f'follow: setup {said}')


@pytest.mark.parametrize('option', ['--every', '--max-minutes'])
def test_follow_refuses_an_endless_number(lab, option):
    with pytest.raises(SystemExit):
        rg.main(['follow', '--label', 't1', option, 'inf'])
    assert lab['calls'] == []


def test_the_follow_poll_reads_whole_lines_only_and_lines_after_a_carriage_return(tmp_path):
    work = tmp_path / 'w'
    (work / 'logs').mkdir(parents=True)
    log = work / 'logs' / 't1.log'

    def poll(printed):
        done = subprocess.run(['sh', '-c', rg.follow_command(str(work), 't1', printed)], capture_output=True,
                              text=True)
        assert done.returncode == 0, done.stderr
        return rg.parse_poll(done.stdout)

    log.write_text('rent: load seconds=4\nbar 10%\rrent: targets ok\nrent: canary ha')
    child = subprocess.Popen(['sleep', '30'])
    try:
        (work / 'logs' / 't1.pid').write_text(f'{child.pid}\n')
        assert poll(0)[2] == ['rent: load seconds=4', 'rent: targets ok']
        with log.open('a') as f:
            f.write('lf done\nstep 2/9 loss=1.5\r')
        assert poll(2)[1:3] == ('step 2/9 loss=1.5', ['rent: canary half done'])
    finally:
        child.kill()
        child.wait()
    with log.open('a') as f:
        f.write('bar 99%\rrent: verdict PASSED-NOT\nbar 100%\rrent: verdict PASS best=20 minutes=3')
    state, step, rent, tail, passes = poll(3)
    assert (state, rent, passes) == ('gone', ['rent: verdict PASSED-NOT', 'rent: verdict PASS best=20 minutes=3'], 1)
    assert poll(99)[4] == 1


def test_follow_reads_bytes_that_are_not_utf8_through_the_real_run_and_ends_with_0(lab, monkeypatch, capsys):
    """The local shell stands in for the remote one under the real run; the log holds a byte that is not UTF-8 and,
    once the run has ended, half a three-byte character with no line end, as a kill in the middle of a write leaves."""
    work = lab['tmp'] / 'w' / 'run'
    (work / 'logs').mkdir(parents=True)
    log = work / 'logs' / 't1.log'
    log.write_bytes(b'rent: load seconds=4 \xe9\nstep 1/9 loss=2.0\n')
    child = subprocess.Popen(['sleep', '30'])
    (work / 'logs' / 't1.pid').write_text(f'{child.pid}\n')

    def local(argv, timeout, capture=False):
        lab['calls'].append(list(argv))
        return REAL_RUN(['sh', '-c', argv[-1]], timeout=timeout, capture=capture)

    def end_the_run(seconds):
        child.kill()
        child.wait()
        with log.open('ab') as f:
            f.write(b'rent: verdict PASS best=20 minutes=3\nbar \xe2\x96')
        lab['clock'].sleep(seconds)

    monkeypatch.setattr(rg, 'run', local)
    monkeypatch.setattr(rg, 'sleep', end_the_run)
    try:
        code = rg.main(['follow', '--label', 't1', '--work', str(work)])
    finally:
        child.kill()
        child.wait()
    out = capsys.readouterr().out
    assert code == 0 and len(lab['calls']) == 2
    assert 'rent: load seconds=4 �' in out and 'alive, step 1/9 loss=2.0' in out
    assert 'poll failed' not in out and 'ended with verdict PASS' in out


def undecodable(argv):
    raise UnicodeDecodeError('utf-8', b'\xe9', 0, 1, 'invalid continuation byte')


@pytest.mark.parametrize('answer, why', [
    ('', 'no @@pid line'),
    ('@@step step 1/9\n@@rent\nrent: load seconds=4\n', 'no @@pid line'),
    ('@@pid\n@@step\n@@rent\n', "malformed line '@@pid'"),
    ('@@pid running 4242\n@@step\n@@rent\n', "malformed line '@@pid running 4242'"),
    ('@@pid gone 4242\n@@step\n@@rent\nrent: load seconds=4\n@@pass \n@@tail\n', "malformed line '@@pass '"),
    ('@@pid gone 4242\n@@step\n@@rent\nrent: load seconds=4\n@@pass many\n@@tail\n', "malformed line '@@pass many'"),
    ('@@pid gone 4242\n@@step\n@@rent\nrent: load seconds=4\n', 'no @@pass line for an ended run'),
    (undecodable, "'utf-8' codec can't decode byte 0xe9"),
])
def test_follow_counts_an_unreadable_answer_as_a_failed_poll_and_a_later_pass_still_ends_it_with_0(
        lab, monkeypatch, capsys, answer, why):
    good = remote_log([(False, ['rent: load seconds=4', 'rent: verdict PASS'])])
    answers = iter([answer if callable(answer) else lambda argv: (0, answer), good])
    monkeypatch.setattr(rg, 'run', fake_run(lab['calls'], {'@@rent': lambda argv: next(answers)(argv)}))
    assert rg.main(['follow', '--label', 't1']) == 0
    out = capsys.readouterr().out
    failed = [line for line in out.splitlines() if 'follow: poll failed' in line]
    assert len(failed) == 1 and failed[0].startswith('2026-11-16 12:00:00Z follow: poll failed (unreadable answer: ')
    assert why in failed[0] and failed[0].endswith('1 in a row')
    assert 'tail -n +1;' in lab['calls'][1][-1]
    assert out.count('rent: load seconds=4') == 1 and 'ended with verdict PASS' in out


# The A/B of steps 2 and 3 (.docs/sdd/2026-11-17-selfdistill/plan.md): B's windows, the guard and its prompts, and
# the round-1 adapter for the guard's smoke run go in the same bundle.

def ab_files(lab, b_spans=None, prompt_name='bench-control-1/served-g31base/o__r-1/s0#4'):
    data = lab['data']
    window = json.loads((data / 'train.jsonl').read_text())
    b = {**window, 'spans': b_spans if b_spans is not None else window['spans']}
    (data / 'train_b.jsonl').write_text(json.dumps(b) + '\n')
    (data / 'heldout_b.jsonl').write_text(json.dumps(b) + '\n')
    (data / 'guard_prompts.jsonl').write_text(json.dumps({'name': prompt_name, 'kind': 'call1',
                                                          'input_ids': [5, 6, 7]}) + '\n')
    adapter = lab['tmp'] / 'round1' / 'adapter'
    adapter.mkdir(parents=True)
    (adapter / 'adapter_config.json').write_text('{"r": 16, "lora_alpha": 16}\n')
    (adapter / 'adapter_model.safetensors').write_bytes(b'\x08\x00\x00\x00\x00\x00\x00\x00{}      ')
    return {'train_b': data / 'train_b.jsonl', 'heldout_b': data / 'heldout_b.jsonl',
            'guard_prompts': data / 'guard_prompts.jsonl', 'smoke_adapter': adapter}


def bundle_ab(lab, **files):
    argv = bundle_args(lab)
    for key, path in files.items():
        if path is not None:
            argv += [f'--{key.replace("_", "-")}', str(path)]
    return argv


def test_the_ab_bundle_ships_b_the_guard_its_prompts_and_the_smoke_adapter(lab, capsys):
    rg.main(bundle_ab(lab, **ab_files(lab)))
    out = lab['tmp'] / 'bundle'
    manifest = json.loads((out / 'bundle.json').read_text())['files']
    assert sorted(manifest) == sorted(CODE_NAMES + [
        'canary.jsonl', 'expected.json', 'heldout.jsonl', 'sample_adapter_config.json', 'train.jsonl',
        'train_b.jsonl', 'heldout_b.jsonl', 'guard_prompts.jsonl', 'train_guard.py',
        'smoke_adapter/adapter_config.json', 'smoke_adapter/adapter_model.safetensors'])
    assert (out / 'train_guard.py').read_bytes() == (ROOT / 'tools' / 'rent' / 'train_guard.py').read_bytes()
    assert (out / 'smoke_adapter' / 'adapter_config.json').is_file()
    assert rg.check_bundle(out) == manifest
    assert 'in 17 files' in capsys.readouterr().out


def test_the_default_bundle_has_no_guard(lab):
    out = build(lab)
    assert not (out / 'train_guard.py').exists() and not (out / 'smoke_adapter').exists()


def test_the_bundle_refuses_b_windows_that_are_not_a_with_other_labels(lab, capsys):
    files = ab_files(lab)
    rows = [json.loads(line) for line in files['train_b'].read_text().splitlines()]
    files['train_b'].write_text(json.dumps({**rows[0], 'input_ids': rows[0]['input_ids'][:-1]}) + '\n')
    with pytest.raises(SystemExit):
        rg.main(bundle_ab(lab, **files))
    text = capsys.readouterr().out
    assert 'train_b.jsonl' in text and 'input ids differ' in text and not (lab['tmp'] / 'bundle').exists()


def test_the_bundle_refuses_b_labels_beyond_a(lab, capsys):
    with pytest.raises(SystemExit):
        rg.main(bundle_ab(lab, **ab_files(lab, b_spans=[[5, 35]])))
    assert 'labelled in B and not in A' in capsys.readouterr().out


@pytest.mark.parametrize('leave_out, why', [('train_b', '--heldout-b needs --train-b'),
                                            ('heldout_b', '--train-b needs --heldout-b')])
def test_the_bundle_wants_b_whole(lab, leave_out, why):
    files = ab_files(lab)
    files[leave_out] = None
    with pytest.raises(SystemExit, match=why):
        rg.main(bundle_ab(lab, **files))


def test_the_bundle_refuses_guard_prompts_of_a_competition_run_or_with_a_secret(lab, capsys):
    files = ab_files(lab, prompt_name='results/kaggle/31b-v3-dev40/output/requests/request_0008.json#0')
    with pytest.raises(SystemExit):
        rg.main(bundle_ab(lab, **files))
    assert 'guard_prompts.jsonl' in capsys.readouterr().out
    files['guard_prompts'].write_text(json.dumps({'name': 'bench-control-1/x/s0#1', 'kind': 'cut',
                                                  'input_ids': [5, KEY_ID]}) + '\n')
    with pytest.raises(SystemExit):
        rg.main(bundle_ab(lab, **files))
    text = capsys.readouterr().out
    assert 'guard_prompts.jsonl' in text and 'looks like an API key' in text and OPENROUTER_KEY[12:] not in text


def test_the_bundle_refuses_a_smoke_adapter_under_a_hold_path_or_without_its_files(lab, capsys):
    files = ab_files(lab)
    held = lab['tmp'] / 'holdout-adapter'
    shutil.copytree(files['smoke_adapter'], held)
    with pytest.raises(SystemExit):
        rg.main(bundle_ab(lab, **{**files, 'smoke_adapter': held}))
    assert 'holdout-adapter' in capsys.readouterr().out
    (files['smoke_adapter'] / 'adapter_model.safetensors').unlink()
    with pytest.raises(SystemExit, match='missing'):
        rg.main(bundle_ab(lab, **files))


def test_push_compares_the_files_of_the_smoke_adapter_folder_too(lab, monkeypatch, capsys):
    rg.main(bundle_ab(lab, **ab_files(lab)))
    bundle = lab['tmp'] / 'bundle'
    monkeypatch.setattr(rg, 'run', fake_run([], {'sha256sum': remote_sums(bundle)}))
    rg.main(['push', '--bundle', str(bundle)])
    assert 'push: 17 files match bundle.json' in capsys.readouterr().out
    monkeypatch.setattr(rg, 'run', fake_run([], {'sha256sum': remote_sums(
        bundle, wrong='smoke_adapter/adapter_model.safetensors')}))
    with pytest.raises(SystemExit, match='smoke_adapter/adapter_model.safetensors'):
        rg.main(['push', '--bundle', str(bundle)])
    (bundle / 'smoke_adapter' / 'extra.json').write_text('{}')
    with pytest.raises(SystemExit, match='smoke_adapter/extra.json not in bundle.json'):
        rg.check_bundle(bundle)


def test_guard_starts_the_guard_detached_with_its_samples_under_the_label(lab):
    rg.main(['guard', '--label', 'guardA', '--', '--adapter', 'runs/sdA/adapter', '--time-limit-minutes', '40'])
    command = ssh_command(lab['calls'][0])
    assert ('nohup venv/bin/python train_guard.py run --model model --prompts guard_prompts.jsonl --out '
            'runs/guardA/samples.jsonl --adapter runs/sdA/adapter --time-limit-minutes 40 '
            '> logs/guardA.log') in command
    assert 'if [ -e runs/guardA ] || [ -e logs/guardA.log ]; then' in command
    assert '[ -e train_guard.py ] && [ -e guard_prompts.jsonl ]' in command
    rg.main(['guard', '--label', 'smoke1', '--smoke', '--', '--adapter', 'smoke_adapter'])
    assert 'train_guard.py smoke --model model --prompts guard_prompts.jsonl --out runs/smoke1/samples.jsonl ' \
        '--adapter smoke_adapter >' in ssh_command(lab['calls'][1])


@pytest.mark.parametrize('options', [['--out', 'x.jsonl', '--adapter', 'a'], ['--model', 'm', '--adapter', 'a'],
                                     ['--adapter', 'a', '--learning-rate', '1'], []])
def test_guard_refuses_options_it_sets_or_the_guard_does_not_know(lab, options):
    with pytest.raises(SystemExit):
        rg.main(['guard', '--label', 'g1', '--', *options])
    assert lab['calls'] == []
