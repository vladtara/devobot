import hashlib
import json
import shlex
import subprocess
from pathlib import Path

import pytest

import kaggle_train as ktr
import rent_gpu as rg

ROOT = Path(__file__).resolve().parent.parent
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
    calls = []
    monkeypatch.setattr(rg, 'run', fake_run(calls))
    return {'tmp': tmp_path, 'data': data, 'calls': calls}


OPENROUTER_KEY = 'sk-or-v1-' + '0123456789abcdef' * 4
KEY_ID, NAME_ID = 100, 101


def tiny_tokenizer(path: Path) -> Path:
    """Ids 0 to 99 decode to t0 to t99; KEY_ID to a key of OpenRouter's shape, NAME_ID to the teacher key's name."""
    from tokenizers import Tokenizer, models
    vocab = {f't{i}': i for i in range(100)}
    vocab.update({OPENROUTER_KEY: KEY_ID, 'TEACHER_API_KEY=x': NAME_ID})
    Tokenizer(models.WordLevel(vocab, unk_token='t0')).save(str(path))
    return path


def fake_run(calls: list, answers: dict | None = None):
    """Records every argv; ANSWERS maps a piece of the remote command to (returncode, stdout) or to a function of
    the argv that writes what the remote side would send."""
    answers = answers or {}

    def run(argv, capture=False):
        calls.append(list(argv))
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


def test_pull_refuses_an_existing_folder_before_any_call(lab):
    (lab['tmp'] / 'pulled').mkdir()
    with pytest.raises(SystemExit, match='exists'):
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
