import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

import pytest

import kaggle_train as ktr

ROOT = Path(__file__).resolve().parent.parent
GUARD_LINE = "EXPECTED_RUN_SHA256 = ''"
QUOTA = ('Type     Used    Remaining  Total   Refresh\n'
         'GPU       {used:.2f}h  {left:.2f}h     30.00h  2026-11-21T00:00:00+00:00\n'
         'TPU       0.00h  20.00h     20.00h  2026-11-21T00:00:00+00:00\n')
FREE = "Cannot access kernel 'own/devobot-train-gpu' (Permission 'kernels.get' was denied)."
COMPLETE = 'own/devobot-train-gpu has status "KernelWorkerStatus.COMPLETE"\n'
RUNNING = 'own/devobot-train-gpu has status "KernelWorkerStatus.RUNNING"\n'


def tree_code() -> dict[str, bytes]:
    return {name: (ROOT / 'tools' / name).read_bytes() for name in ktr.CODE_CHECKED}


def fake_kaggle(calls: list, left: float = 0.67, status: str = FREE, output=None, quota: str | None = None,
                exists: bool = True, code: dict | None = None, zipped: bool = False):
    """Stands in for the kaggle CLI: the quota table with LEFT hours remaining, a dataset that serves the uploaded
    run.json at once (one that EXISTS, or is not found once and then ready), a code dataset that serves CODE (this
    tree's files by default; a file left out is not served), each wrapped in a zip when ZIPPED, and OUTPUT writing
    what `kernels output` would download."""
    uploads, missing = [], [not exists]
    code = tree_code() if code is None else code

    def fake(*args, check=True, capture=False):
        calls.append(args)
        out = ''
        if args[0] == 'quota':
            out = QUOTA.format(used=30 - left, left=left) if quota is None else quota
        elif args[:2] in (('datasets', 'version'), ('datasets', 'create')):
            uploads.append(Path(args[args.index('-p') + 1]))
        elif args[:2] == ('datasets', 'status'):
            out = '404 not found' if missing and missing.pop() else 'ready'
        elif args[:3] == ('datasets', 'download', ktr.CODE_DATASET):
            name, folder = args[args.index('-f') + 1], Path(args[args.index('-p') + 1])
            if name in code and zipped:
                with zipfile.ZipFile(folder / f'{name}.zip', 'w') as archive:
                    archive.writestr(name, code[name])
            elif name in code:
                (folder / name).write_bytes(code[name])
        elif args[:2] == ('datasets', 'download'):
            (Path(args[args.index('-p') + 1]) / 'run.json').write_text((uploads[-1] / 'run.json').read_text())
        elif args[:2] == ('kernels', 'status'):
            out = status
        elif args[:2] == ('kernels', 'output') and output is not None:
            output(Path(args[args.index('-p') + 1]))
        return subprocess.CompletedProcess(args, 0, out, '')
    return fake


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """Data files of a first session, the two small files of the code dataset, and results under tmp_path."""
    side = tmp_path / 'upload-code'
    side.mkdir()
    (side / 'expected.json').write_text('{"modules": 205}\n')
    (side / 'sample_adapter_config.json').write_text('{"r": 4}\n')
    monkeypatch.setattr(ktr, 'UPLOAD_CODE', side)
    monkeypatch.setattr(ktr, 'RUNS_DIR', tmp_path / 'results' / 'train')
    window = {'input_ids': list(range(5, 40)), 'spans': [[10, 35]]}
    (tmp_path / 'train.jsonl').write_text(json.dumps(window) + '\n' + json.dumps(window) + '\n')
    (tmp_path / 'heldout.jsonl').write_text(json.dumps(window) + '\n')
    names = ['probe0', 'probe1', 'probe2', 'probe3', 'first_request']
    (tmp_path / 'canary.jsonl').write_text(''.join(json.dumps({'name': n, 'input_ids': [2, 3]}) + '\n' for n in names))
    calls = []
    monkeypatch.setattr(ktr.ke, 'kaggle', fake_kaggle(calls))
    return {'tmp': tmp_path, 'calls': calls}


def run_args(lab, *extra, estimate='9', limit='19') -> list[str]:
    t = lab['tmp']
    return ['run', '--label', 'e4b-t1', '--model', 'e4b', '--mode', 'train', '--train', str(t / 'train.jsonl'),
            '--heldout', str(t / 'heldout.jsonl'), '--canary', str(t / 'canary.jsonl'), '--estimate-minutes', estimate,
            '--limit-minutes', limit, '--train-minutes', '6', '--steps', '20', '--crop', '2048', '--save-every', '10',
            *extra]


def pushes(calls: list) -> list[tuple]:
    return [c for c in calls if c[:2] == ('kernels', 'push')]


def test_a_label_with_a_folder_is_refused_before_any_kaggle_call(lab):
    (ktr.RUNS_DIR / 'e4b-t1').mkdir(parents=True)
    with pytest.raises(SystemExit, match='new label'):
        ktr.main(run_args(lab))
    assert lab['calls'] == []


@pytest.mark.parametrize('estimate,limit', [('9', '30'), ('9', '13'), ('0', '19')])
def test_a_limit_far_from_twice_the_estimate_is_refused_before_any_kaggle_call(lab, estimate, limit):
    with pytest.raises(SystemExit, match='times'):
        ktr.main(run_args(lab, estimate=estimate, limit=limit))
    assert lab['calls'] == [] and not ktr.RUNS_DIR.exists()


@pytest.mark.parametrize('estimate,limit', [('10', '15'), ('10', '22')])
def test_the_limit_may_be_one_and_a_half_to_two_point_two_times_the_estimate(lab, monkeypatch, estimate, limit):
    calls = []
    monkeypatch.setattr(ktr.ke, 'kaggle', fake_kaggle(calls, left=2.0))
    ktr.main(run_args(lab, estimate=estimate, limit=limit))
    assert len(pushes(calls)) == 1


def test_a_limit_that_costs_more_than_the_quota_left_is_refused(lab, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(ktr.ke, 'kaggle', fake_kaggle(calls, left=0.6))
    with pytest.raises(SystemExit, match='0.63 quota-hours and 0.60 are left'):
        ktr.main(run_args(lab))
    assert calls == [('quota',)] and not ktr.RUNS_DIR.exists()
    assert '0.60 of 30.00 hours left' in capsys.readouterr().out


def test_an_unreadable_quota_refuses_the_run(lab, monkeypatch):
    calls = []
    monkeypatch.setattr(ktr.ke, 'kaggle', fake_kaggle(calls, quota='Authentication required\n'))
    with pytest.raises(SystemExit, match='no GPU row'):
        ktr.main(run_args(lab))
    assert pushes(calls) == []


def test_the_quota_row_reads_used_remaining_and_total():
    assert ktr.parse_quota(QUOTA.format(used=29.33, left=0.67)) == (29.33, 0.67, 30.0)


def test_a_busy_kernel_is_refused_before_the_upload(lab, monkeypatch):
    calls = []
    monkeypatch.setattr(ktr.ke, 'kaggle', fake_kaggle(calls, status=RUNNING))
    with pytest.raises(SystemExit, match='RUNNING'):
        ktr.main(run_args(lab))
    assert not any(c[0] == 'datasets' for c in calls) and pushes(calls) == []


@pytest.mark.parametrize('model,device', [('31b', 'cuda:0'), ('e4b', 'auto')])
def test_a_device_the_model_cannot_use_is_refused(lab, model, device):
    args = run_args(lab, '--device', device)
    args[args.index('--model') + 1] = model
    with pytest.raises(SystemExit, match='--device'):
        ktr.main(args)
    assert lab['calls'] == []


def test_a_canary_that_g3_would_refuse_is_refused(lab):
    (lab['tmp'] / 'canary.jsonl').write_text(json.dumps({'name': 'probe0', 'input_ids': [2]}) + '\n')
    with pytest.raises(SystemExit, match='first_request'):
        ktr.main(run_args(lab))
    assert lab['calls'] == []


def test_training_needs_its_own_minutes_below_the_session_guard(lab):
    args = run_args(lab)
    args[args.index('--train-minutes') + 1] = '17'
    with pytest.raises(SystemExit, match='--train-minutes'):
        ktr.main(args)
    assert lab['calls'] == []


def test_run_json_holds_every_setting_and_the_hash_of_each_data_file(lab):
    ktr.main(run_args(lab))
    run_dir = ktr.RUNS_DIR / 'e4b-t1'
    run = json.loads((run_dir / 'run.json').read_text())
    upload = run_dir / 'upload'
    assert (run_dir / 'run.json').read_bytes() == (upload / 'run.json').read_bytes()
    assert run['files'] == {name: hashlib.sha256((upload / name).read_bytes()).hexdigest()
                            for name in ('canary.jsonl', 'expected.json', 'heldout.jsonl', 'sample_adapter_config.json',
                                         'train.jsonl')}
    assert (upload / 'expected.json').read_text() == (ktr.UPLOAD_CODE / 'expected.json').read_text()
    assert (upload / 'train.jsonl').read_bytes() == (lab['tmp'] / 'train.jsonl').read_bytes()
    assert set(ktr.SETTINGS) <= set(run) and run['steps'] == 20 and run['crop'] == 2048 and run['save_every'] == 10
    assert run['lr'] == ktr.DEFAULTS['lr'] and run['accum'] == ktr.DEFAULTS['accum']
    assert run['model'] == 'gemma-4-e4b-it-qat-w4a16-ct' and run['base_name'] == 'google/gemma-4-e4b-it-qat-w4a16-ct'
    assert (run['mode'], run['device'], run['rank'], run['alpha']) == ('train', 'cuda:0', 16, 16)
    assert run['measure_lengths'] == [2048, 8192, 16384] and run['train_minutes'] == 6
    assert run['session_minutes'] == 17 and (run['estimate_minutes'], run['limit_minutes']) == (9, 19)
    assert run['code_sha256'] == {n: hashlib.sha256((ROOT / 'tools' / n).read_bytes()).hexdigest()
                                  for n in ('train_lora.py', 'adapter_probe.py')}
    assert json.loads((upload / 'dataset-metadata.json').read_text())['id'] == ktr.DATASET
    assert (run_dir / 'kernel.txt').read_text() == 'devobot-train-gpu' and (run_dir / 'pushed_at.txt').exists()


def test_the_pushed_kernel_names_the_hash_of_the_uploaded_run_json(lab):
    source = (ktr.KERNEL_DIR / ktr.CODE_FILE).read_text()
    ktr.main(run_args(lab))
    push = pushes(lab['calls'])[0]
    kernel_dir = Path(push[push.index('-p') + 1])
    run_sha = hashlib.sha256((ktr.RUNS_DIR / 'e4b-t1' / 'upload' / 'run.json').read_bytes()).hexdigest()
    assert source.split('\n').count(GUARD_LINE) == 1
    assert (kernel_dir / ktr.CODE_FILE).read_text() == source.replace(GUARD_LINE, f"EXPECTED_RUN_SHA256 = '{run_sha}'")
    assert (ktr.KERNEL_DIR / ktr.CODE_FILE).read_text() == source
    meta = json.loads((kernel_dir / 'kernel-metadata.json').read_text())
    assert meta['id'] == f'{ktr.ke.OWNER}/devobot-train-gpu' and meta['code_file'] == ktr.CODE_FILE
    assert kernel_dir == ktr.RUNS_DIR / 'e4b-t1' / 'kernel'


def test_the_served_run_json_is_checked_before_the_push_and_the_push_carries_the_limit(lab):
    ktr.main(run_args(lab))
    calls = lab['calls']
    names = [c[:2] for c in calls]
    assert names.index(('quota',)) < names.index(('kernels', 'status')) < names.index(('datasets', 'version'))
    downloads = [i for i, c in enumerate(calls) if c[:2] == ('datasets', 'download')]
    (push,) = pushes(calls)
    assert downloads and downloads[-1] < calls.index(push)
    assert all(c[2] == ktr.DATASET for c in calls if c[:2] == ('datasets', 'download') and 'run.json' in c)
    assert push[push.index('-t') + 1] == str(19 * 60)


def test_the_served_code_is_checked_before_the_upload(lab):
    ktr.main(run_args(lab))
    calls = lab['calls']
    code = [i for i, c in enumerate(calls) if c[:3] == ('datasets', 'download', ktr.CODE_DATASET)]
    assert sorted(calls[i][calls[i].index('-f') + 1] for i in code) == sorted(ktr.CODE_CHECKED)
    upload = next(i for i, c in enumerate(calls) if c[:2] == ('datasets', 'version'))
    assert code and max(code) < upload and all('--unzip' in calls[i] for i in code)


@pytest.mark.parametrize('served', ['stale', 'missing'])
def test_a_code_dataset_that_serves_other_code_is_refused_before_the_upload(lab, monkeypatch, served):
    code = tree_code()
    if served == 'stale':
        code['train_lora.py'] += b'# an older version\n'
    else:
        del code['adapter_probe.py']
    calls = []
    monkeypatch.setattr(ktr.ke, 'kaggle', fake_kaggle(calls, code=code))
    with pytest.raises(SystemExit, match='serves other code than this tree'):
        ktr.main(run_args(lab))
    assert not any(c[:2] in (('datasets', 'version'), ('datasets', 'create')) for c in calls) and pushes(calls) == []
    assert not (ktr.RUNS_DIR / 'e4b-t1').exists()


def test_code_the_server_wrapped_in_a_zip_is_read_from_the_zip(lab, monkeypatch):
    calls = []
    monkeypatch.setattr(ktr.ke, 'kaggle', fake_kaggle(calls, zipped=True))
    ktr.main(run_args(lab))
    assert len(pushes(calls)) == 1


def test_a_dataset_that_does_not_exist_yet_is_created(lab, monkeypatch):
    calls = []
    monkeypatch.setattr(ktr.ke, 'kaggle', fake_kaggle(calls, exists=False))
    ktr.main(run_args(lab))
    created = [c for c in calls if c[:2] == ('datasets', 'create')]
    assert len(created) == 1 and '--public' not in created[0] and len(pushes(calls)) == 1


def test_the_dataset_is_versioned_under_the_label(lab):
    ktr.main(run_args(lab))
    version = [c for c in lab['calls'] if c[:2] == ('datasets', 'version')]
    assert len(version) == 1 and version[0][version[0].index('-m') + 1] == 'e4b-t1'


def test_a_kernel_text_without_the_guard_line_once_is_refused(lab, monkeypatch, tmp_path):
    src = tmp_path / 'kernel-src'
    src.mkdir()
    (src / ktr.CODE_FILE).write_text('print(1)\n')
    monkeypatch.setattr(ktr, 'KERNEL_DIR', src)
    with pytest.raises(SystemExit, match='EXPECTED_RUN_SHA256'):
        ktr.main(run_args(lab))
    assert lab['calls'] == []


def pushed(lab) -> Path:
    ktr.main(run_args(lab))
    return ktr.RUNS_DIR / 'e4b-t1'


def kernel_output(run_sha: str, log: str):
    def write(target: Path) -> None:
        record = {'run_sha256_expected': run_sha, 'verdict': 'verdict FAIL measure (length 16384: OutOfMemoryError)',
                  'measure': [{'length': 2048, 'seconds': 1.5, 'tokens_per_s': 1365.3, 'peak_gb': 14.2},
                              {'length': 16384, 'error': 'OutOfMemoryError: CUDA out of memory'}]}
        (target / 'traingpu.json').write_text(json.dumps(record))
        (target / 'devobot-train-gpu.log').write_text(log)
    return write


def test_pull_moves_the_output_and_prints_the_verdict_the_measure_rows_and_the_guard_line(lab, monkeypatch, capsys):
    run_dir = pushed(lab)
    run_sha = hashlib.sha256((run_dir / 'run.json').read_bytes()).hexdigest()
    log = '[{"data": "traingpu: the mounted run.json is the pushed one: sha256 0123456789ab\\n"}]'
    monkeypatch.setattr(ktr.ke, 'kaggle', fake_kaggle([], status=COMPLETE, output=kernel_output(run_sha, log)))
    ktr.main(['pull', '--label', 'e4b-t1'])
    out = capsys.readouterr().out
    assert (run_dir / 'output' / 'traingpu.json').exists()
    assert 'verdict FAIL measure (length 16384' in out and '1365.3 tokens/s' in out and 'CUDA out of memory' in out
    assert 'guard line in the log: yes' in out


def test_pull_refuses_the_output_of_another_push(lab, monkeypatch):
    run_dir = pushed(lab)
    monkeypatch.setattr(ktr.ke, 'kaggle', fake_kaggle([], status=COMPLETE, output=kernel_output('f' * 64, '')))
    with pytest.raises(SystemExit, match='another|not'):
        ktr.main(['pull', '--label', 'e4b-t1'])
    assert not (run_dir / 'output').exists()


def test_pull_waits_for_a_finished_session(lab, monkeypatch):
    pushed(lab)
    calls = []
    monkeypatch.setattr(ktr.ke, 'kaggle', fake_kaggle(calls, status=RUNNING))
    with pytest.raises(SystemExit, match='not finished'):
        ktr.main(['pull', '--label', 'e4b-t1'])
    assert not any(c[:2] == ('kernels', 'output') for c in calls)


def test_pull_says_when_the_log_lacks_the_guard_line(lab, monkeypatch, capsys):
    run_dir = pushed(lab)
    run_sha = hashlib.sha256((run_dir / 'run.json').read_bytes()).hexdigest()
    monkeypatch.setattr(ktr.ke, 'kaggle', fake_kaggle([], status=COMPLETE, output=kernel_output(run_sha, 'nothing')))
    ktr.main(['pull', '--label', 'e4b-t1'])
    assert 'guard line in the log: no' in capsys.readouterr().out


NOT_FOUND = '404 Client Error: Not Found for url: https://www.kaggle.com/api/v1/kernels/status\n'


def test_a_kernel_name_kaggle_answers_404_for_is_free(lab, monkeypatch):
    calls = []
    monkeypatch.setattr(ktr.ke, 'kaggle', fake_kaggle(calls, status=NOT_FOUND))
    ktr.main(run_args(lab))
    assert len(pushes(calls)) == 1


def test_a_status_answer_with_no_status_and_no_known_text_is_refused(lab, monkeypatch):
    calls = []
    monkeypatch.setattr(ktr.ke, 'kaggle', fake_kaggle(calls, status='Authentication required\n'))
    with pytest.raises(SystemExit, match='could not read the status'):
        ktr.main(run_args(lab))
    assert not any(c[0] == 'datasets' for c in calls) and pushes(calls) == []


def test_offload_table_reaches_run_json_and_is_off_by_default(lab):
    ktr.main(run_args(lab, '--offload-table', '--measure-lengths', '8192,16384,18000'))
    run = json.loads((ktr.RUNS_DIR / 'e4b-t1' / 'run.json').read_text())
    assert run['offload_table'] is True and run['measure_lengths'] == [8192, 16384, 18000]
    args = run_args(lab)
    args[args.index('--label') + 1] = 'e4b-t2'
    ktr.main(args)
    assert json.loads((ktr.RUNS_DIR / 'e4b-t2' / 'run.json').read_text())['offload_table'] is False


def test_offload_table_is_refused_for_the_large_model(lab):
    args = run_args(lab, '--device', 'auto', '--offload-table')
    args[args.index('--model') + 1] = '31b'
    with pytest.raises(SystemExit, match='--offload-table'):
        ktr.main(args)
    assert lab['calls'] == []
