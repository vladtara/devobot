import argparse
import hashlib
import itertools
import json
import subprocess

import pytest

import kaggle_sweep as ks
from test_kaggle_eval import fake_kaggle

MANIFEST = {'tasks': {'flat-1': {'has_src_dir': False}, 'src-1': {'has_src_dir': True}, 'src-2': {'has_src_dir': True}}}


def row(arm, iid, sound):
    return {'arm': arm, 'instance_id': iid, 'repo': 'r/r', 'sound': sound}


def test_sound_lists_need_every_run_and_inherit_for_flat_tasks():
    a = [row('plain', 'flat-1', True), row('plain', 'src-1', False), row('paths', 'src-1', True),
         row('plain', 'src-2', False), row('paths', 'src-2', True)]
    b = [row('plain', 'flat-1', True), row('plain', 'src-1', False), row('paths', 'src-1', True),
         row('plain', 'src-2', False), row('paths', 'src-2', False)]
    assert ks.sound_lists({'a': a, 'b': b}, MANIFEST) == {'plain': ['flat-1'], 'paths': ['flat-1', 'src-1']}


def test_kernel_metadata_adds_each_dataset_once_and_stays_cpu():
    base = {'id': 'own/devobot-soundness', 'title': 'devobot-soundness', 'enable_gpu': 'false',
            'dataset_sources': ['metric/gemma-4-developer-agent-wheelhouse']}
    meta = ks.sweep_kernel_metadata(base, 'own', 'devobot-soundness-fresh', ['own/devobot-fresh', 'own/devobot-fresh'])
    assert meta['id'] == 'own/devobot-soundness-fresh' and meta['enable_gpu'] == 'false'
    assert meta['dataset_sources'] == ['metric/gemma-4-developer-agent-wheelhouse', 'own/devobot-fresh']


def test_stage_refuses_gold_in_a_task_file(tmp_path):
    data = make_data(tmp_path, patch='diff --git a/x b/x\n')       # writes the files of Task 1 with this patch value
    with pytest.raises(SystemExit, match='patch'):
        ks.stage(data, tmp_path / 'upload')
    assert not (tmp_path / 'upload' / 'devobot-fresh').exists()


def test_stage_writes_two_folders_with_gold_only_in_the_second(tmp_path):
    data = make_data(tmp_path, patch='')
    folders = ks.stage(data, tmp_path / 'upload')
    assert sorted(p.name for p in folders['devobot-fresh'].iterdir()) == [
        'NOTICE.md', 'dataset-metadata.json', 'manifest.json', 'snapshots.bundle', 'tasks_issue.jsonl', 'tasks_pr.jsonl']
    assert sorted(p.name for p in folders['devobot-fresh-gold'].iterdir()) == ['dataset-metadata.json', 'gold.jsonl']


GOLD = 'diff --git a/x b/x\n'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_data(tmp_path, patch, bundle='snapshots.bundle'):
    """The files of Task 1 in a data folder, with `patch` as the value of every task record's patch."""
    data = tmp_path / 'data'
    (data / 'snapshots').mkdir(parents=True)
    (data / 'snapshots' / 'flat-1.tgz').write_bytes(b'snapshot')
    (data / bundle).write_bytes(b'bundle of snapshots')
    records = [{'instance_id': i, 'repo': 'r/r', 'base_commit': '0' * 40, 'patch': patch, 'test_patch': GOLD,
                'problem_statement': 'text', 'hints_text': '', 'created_at': '2026-01-01'} for i in MANIFEST['tasks']]
    for name in ('tasks_pr.jsonl', 'tasks_issue.jsonl'):
        (data / name).write_text(''.join(json.dumps(r) + '\n' for r in records))
    (data / 'tasks_local.jsonl').write_text(''.join(json.dumps({**r, 'patch': GOLD}) + '\n' for r in records))
    (data / 'gold.jsonl').write_text(''.join(json.dumps({'instance_id': i, 'patch': GOLD}) + '\n'
                                             for i in MANIFEST['tasks']))
    (data / 'NOTICE.md').write_text('# Notice\n')
    manifest = {'bundle': {'file': bundle, 'sha256': sha(data / bundle), 'bytes': (data / bundle).stat().st_size},
                'files': {n: {'sha256': sha(data / n)} for n in ('tasks_pr.jsonl', 'tasks_issue.jsonl')},
                'tasks': {i: {**t, 'repo': 'r/r'} for i, t in MANIFEST['tasks'].items()}}
    (data / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return data


def test_sound_lists_count_a_missing_row_or_an_uncollected_gold_as_not_sound():
    full = [row('plain', 'flat-1', True), row('plain', 'src-1', True), row('paths', 'src-1', True),
            row('plain', 'src-2', True), row('paths', 'src-2', True)]
    short = [r for r in full if r['instance_id'] != 'src-2']
    uncollected = [{**r, 'collected': r['instance_id'] != 'flat-1'} for r in full]
    assert ks.sound_lists({'a': full, 'b': short}, MANIFEST) == {'plain': ['flat-1', 'src-1'],
                                                                 'paths': ['flat-1', 'src-1']}
    assert ks.sound_lists({'a': full, 'b': uncollected}, MANIFEST) == {'plain': ['src-1', 'src-2'],
                                                                       'paths': ['src-1', 'src-2']}


@pytest.mark.parametrize('changed', ['snapshots.bundle', 'tasks_pr.jsonl'])
def test_stage_refuses_a_file_that_differs_from_the_manifest(tmp_path, changed):
    data = make_data(tmp_path, patch='')
    (data / changed).write_bytes((data / changed).read_bytes() + b'\n')
    with pytest.raises(SystemExit, match=f'{changed}: sha256'):
        ks.stage(data, tmp_path / 'upload')
    assert not (tmp_path / 'upload').exists()


def test_stage_refuses_an_archive_name_that_kaggle_would_unpack(tmp_path):
    data = make_data(tmp_path, patch='', bundle='snapshots.tar')
    with pytest.raises(SystemExit, match='snapshots.tar'):
        ks.stage(data, tmp_path / 'upload')


def test_stage_writes_private_metadata_and_drops_the_listing_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(ks.ke, 'OWNER', 'own')
    data = make_data(tmp_path, patch='')
    (tmp_path / 'upload').mkdir()
    (tmp_path / 'upload' / ks.LISTING_MARKER).write_text('old')
    folders = ks.stage(data, tmp_path / 'upload')
    meta = json.loads((folders['devobot-fresh-gold'] / 'dataset-metadata.json').read_text())
    assert meta == {'title': 'devobot-fresh-gold', 'id': 'own/devobot-fresh-gold', 'licenses': [{'name': 'other'}]}
    assert (folders['devobot-fresh'] / 'snapshots.bundle').read_bytes() == (data / 'snapshots.bundle').read_bytes()
    assert not (tmp_path / 'upload' / ks.LISTING_MARKER).exists()


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Staged folders, a soundness kernel source and a results folder, all under tmp_path."""
    monkeypatch.setattr(ks.ke, 'OWNER', 'own')
    monkeypatch.setattr(ks, 'POLL_SECONDS', 0)
    monkeypatch.setattr(ks, 'RUNS_DIR', tmp_path / 'runs')
    monkeypatch.setattr(ks, 'UPLOAD_DIR', tmp_path / 'upload')
    monkeypatch.setattr(ks, 'VERSIONED_DIR', tmp_path / 'versioned')
    kernel_src = tmp_path / 'kernel-src'
    kernel_src.mkdir()
    (kernel_src / 'soundness.py').write_text('print(1)\n')
    (kernel_src / 'kernel-metadata.json').write_text(json.dumps({
        'id': 'own/devobot-soundness', 'title': 'devobot-soundness', 'code_file': 'soundness.py',
        'enable_gpu': 'false', 'enable_internet': 'false',
        'dataset_sources': ['metric/gemma-4-developer-agent-wheelhouse']}))
    monkeypatch.setattr(ks, 'SOUNDNESS_DIR', kernel_src)
    data = make_data(tmp_path, patch='')
    ks.stage(data, tmp_path / 'upload')
    (tmp_path / 'versioned').mkdir()
    (tmp_path / 'versioned' / 'manifest.json').write_text((data / 'manifest.json').read_text())
    return tmp_path


def dataset_cli(calls, exists, files=('snapshots.bundle', 'gold.jsonl'), upload_out=''):
    """Stands in for the dataset commands: status says ready once created, files lists `files`,
    create and version print `upload_out` and exit 0, as the CLI does when the API refuses an upload."""
    created = set(exists)

    def fake(*args, check=True, capture=False):
        calls.append(args)
        if args[:2] == ('datasets', 'status'):
            if args[2] in created:
                return subprocess.CompletedProcess(args, 0, 'ready', '')
            return subprocess.CompletedProcess(args, 1, '', '404 Client Error: Not Found')
        if args[:2] in (('datasets', 'create'), ('datasets', 'version')):
            if args[1] == 'create' and not upload_out:
                meta = json.loads((ks.Path(args[args.index('-p') + 1]) / 'dataset-metadata.json').read_text())
                created.add(meta['id'])
            return subprocess.CompletedProcess(args, 0, upload_out or 'Upload successful', '')
        if args[:2] == ('datasets', 'files'):
            table = 'name  size  creationDate\n' + ''.join(f'{f}  1KB  2026-11-14\n' for f in files)
            return subprocess.CompletedProcess(args, 0, table, '')
        return subprocess.CompletedProcess(args, 0, '', '')
    return fake


BOTH = ('own/devobot-fresh', 'own/devobot-fresh-gold')


def test_create_refused_when_a_dataset_exists(env, monkeypatch):
    calls = []
    monkeypatch.setattr(ks.ke, 'kaggle', dataset_cli(calls, exists={'own/devobot-fresh-gold'}))
    with pytest.raises(SystemExit, match='own/devobot-fresh-gold exists'):
        ks.cmd_create(argparse.Namespace())
    assert all(c[:2] == ('datasets', 'status') for c in calls)


def test_create_uploads_privately_checks_the_listing_and_marks_it(env, monkeypatch):
    calls = []
    monkeypatch.setattr(ks.ke, 'kaggle', dataset_cli(calls, exists=set()))
    ks.cmd_create(argparse.Namespace())
    creates = [c for c in calls if c[:2] == ('datasets', 'create')]
    assert [ks.Path(c[c.index('-p') + 1]).name for c in creates] == ['devobot-fresh', 'devobot-fresh-gold']
    assert not any('--public' in c for c in calls)
    assert [c for c in calls if c[:2] == ('datasets', 'files')] == [('datasets', 'files', s) for s in BOTH]
    assert (env / 'upload' / ks.LISTING_MARKER).is_file()


def test_listing_without_the_bundle_leaves_no_marker(env, monkeypatch):
    monkeypatch.setattr(ks.ke, 'kaggle', dataset_cli([], exists=set(BOTH), files=('gold.jsonl',)))
    with pytest.raises(SystemExit, match='snapshots.bundle'):
        ks.check_listing()
    assert not (env / 'upload' / ks.LISTING_MARKER).exists()


def test_version_refused_when_a_dataset_is_missing(env, monkeypatch):
    calls = []
    monkeypatch.setattr(ks.ke, 'kaggle', dataset_cli(calls, exists={'own/devobot-fresh'}))
    with pytest.raises(SystemExit, match='own/devobot-fresh-gold does not exist'):
        ks.cmd_version(argparse.Namespace(message='rebuilt'))
    assert all(c[:2] == ('datasets', 'status') for c in calls)


def test_version_uploads_both_privately_and_checks_the_listing(env, monkeypatch):
    calls = []
    monkeypatch.setattr(ks.ke, 'kaggle', dataset_cli(calls, exists=set(BOTH)))
    ks.cmd_version(argparse.Namespace(message='rebuilt'))
    versions = [c for c in calls if c[:2] == ('datasets', 'version')]
    assert [c[c.index('-m') + 1] for c in versions] == ['rebuilt', 'rebuilt']
    assert not any('--public' in c for c in calls)
    assert (env / 'upload' / ks.LISTING_MARKER).is_file()


RUNNING = 'own/devobot-soundness-fresh has status "KernelWorkerStatus.RUNNING"\n'
COMPLETE = 'own/devobot-soundness-fresh has status "KernelWorkerStatus.COMPLETE"\n'
NEVER_PUSHED = "Cannot access kernel 'own/devobot-soundness-fresh' (Permission 'kernels.get' was denied)."
RUN = argparse.Namespace(label='sweep-a', kernel='devobot-soundness-fresh')


def test_run_refused_before_the_listing_check(env, monkeypatch):
    calls = []
    monkeypatch.setattr(ks.ke, 'kaggle', fake_kaggle(calls, '', NEVER_PUSHED))
    with pytest.raises(SystemExit, match='listing'):
        ks.cmd_run(RUN)
    assert calls == []


def test_run_on_a_running_kernel_makes_no_push(env, monkeypatch):
    (env / 'upload' / ks.LISTING_MARKER).write_text(ks.staged_bundle_sha())
    calls = []
    monkeypatch.setattr(ks.ke, 'kaggle', fake_kaggle(calls, RUNNING))
    with pytest.raises(SystemExit, match='RUNNING'):
        ks.cmd_run(RUN)
    assert ('kernels', 'push') not in [c[:2] for c in calls]
    assert not (env / 'runs' / 'sweep-a' / 'kernel.txt').exists()


def test_run_pushes_a_cpu_kernel_that_mounts_both_datasets(env, monkeypatch):
    (env / 'upload' / ks.LISTING_MARKER).write_text(ks.staged_bundle_sha())
    calls = []
    monkeypatch.setattr(ks.ke, 'kaggle', fake_kaggle(calls, '', NEVER_PUSHED))
    ks.cmd_run(RUN)
    kernel = env / 'runs' / 'sweep-a' / 'kernel'
    assert calls[-1] == ('kernels', 'push', '-p', str(kernel))
    meta = json.loads((kernel / 'kernel-metadata.json').read_text())
    assert meta['id'] == 'own/devobot-soundness-fresh' and meta['enable_gpu'] == 'false'
    assert meta['dataset_sources'] == ['metric/gemma-4-developer-agent-wheelhouse', *BOTH]
    assert (kernel / 'soundness.py').read_text() == 'print(1)\n'
    assert (env / 'runs' / 'sweep-a' / 'kernel.txt').read_text() == 'devobot-soundness-fresh'


@pytest.mark.parametrize('key', ['enable_gpu', 'enable_internet'])
def test_run_refuses_a_kernel_with_gpu_or_network(env, monkeypatch, key):
    (env / 'upload' / ks.LISTING_MARKER).write_text(ks.staged_bundle_sha())
    meta_path = env / 'kernel-src' / 'kernel-metadata.json'
    meta_path.write_text(json.dumps({**json.loads(meta_path.read_text()), key: 'true'}))
    calls = []
    monkeypatch.setattr(ks.ke, 'kaggle', fake_kaggle(calls, '', NEVER_PUSHED))
    with pytest.raises(SystemExit, match=key):
        ks.cmd_run(RUN)
    assert ('kernels', 'push') not in [c[:2] for c in calls]


def test_pull_of_a_kernel_that_is_not_complete_downloads_nothing(env, monkeypatch):
    (env / 'runs' / 'sweep-a').mkdir(parents=True)
    (env / 'runs' / 'sweep-a' / 'kernel.txt').write_text('devobot-soundness-fresh')
    calls = []
    monkeypatch.setattr(ks.ke, 'kaggle', fake_kaggle(calls, RUNNING))
    with pytest.raises(SystemExit, match='RUNNING'):
        ks.cmd_pull(argparse.Namespace(label='sweep-a'))
    assert [c[:2] for c in calls] == [('kernels', 'status')]
    assert not (env / 'runs' / 'sweep-a' / 'output').exists()


def test_pull_of_a_complete_kernel_places_the_output(env, monkeypatch):
    (env / 'runs' / 'sweep-a').mkdir(parents=True)
    (env / 'runs' / 'sweep-a' / 'kernel.txt').write_text('devobot-soundness-fresh')
    monkeypatch.setattr(ks.ke, 'kaggle', fake_kaggle(
        [], COMPLETE, output=lambda d: (d / 'soundness.jsonl').write_text(json.dumps(row('plain', 'flat-1', True)))))
    ks.cmd_pull(argparse.Namespace(label='sweep-a'))
    assert (env / 'runs' / 'sweep-a' / 'output' / 'soundness.jsonl').is_file()


TIMINGS = itertools.count(1)


def write_output(env, label, rows, bundle_sha, tasks_sha, kernel=None, environment=None):
    """A pulled sweep; its rows carry a timing of their own, as two real runs never time alike."""
    out = env / 'runs' / label / 'output'
    out.mkdir(parents=True)
    (env / 'runs' / label / 'kernel.txt').write_text(kernel or f'devobot-soundness-{label}')
    (out / 'soundness.jsonl').write_text(''.join(json.dumps({**r, 'gold_seconds': next(TIMINGS)}) + '\n' for r in rows))
    (out / 'environment.json').write_text(json.dumps({'python': '3.12', 'bundle_sha256': bundle_sha,
                                                      'tasks_sha256': tasks_sha, **(environment or {})}))


def versioned_manifest(env):
    manifest = json.loads((env / 'versioned' / 'manifest.json').read_text())
    return manifest['bundle']['sha256'], manifest['files']['tasks_pr.jsonl']['sha256']


SWEEP = [{**row('plain', 'flat-1', True), 'missing': []}, {**row('plain', 'src-1', False), 'missing': ['module:pkg']},
         {**row('paths', 'src-1', True), 'missing': []}, {**row('plain', 'src-2', False), 'missing': ['module:pkg']},
         {**row('paths', 'src-2', False), 'missing': ['fixture:mocker']}]


def test_summarize_writes_the_lists_rows_and_environment(env, capsys):
    bundle_sha, tasks_sha = versioned_manifest(env)
    write_output(env, 'sweep-a', SWEEP, bundle_sha, tasks_sha)
    write_output(env, 'sweep-b', SWEEP, bundle_sha, tasks_sha)
    ks.cmd_summarize(argparse.Namespace(label=['sweep-a', 'sweep-b']))
    out = env / 'versioned'
    assert (out / 'sound_plain.txt').read_text() == 'flat-1\n'
    assert (out / 'sound_paths.txt').read_text() == 'flat-1\nsrc-1\n'
    rows = [json.loads(l) for l in (out / 'soundness.jsonl').read_text().splitlines()]
    assert [r['label'] for r in rows] == ['sweep-a'] * 5 + ['sweep-b'] * 5
    assert json.loads((out / 'environment.json').read_text())['python'] == '3.12'
    printed = capsys.readouterr().out
    assert "'module:pkg': 2 tasks" in printed and "'fixture:mocker': 1 task" in printed


@pytest.mark.parametrize('which', ['label', 'manifest'])
def test_summarize_refuses_hashes_that_disagree(env, which):
    bundle_sha, tasks_sha = versioned_manifest(env)
    write_output(env, 'sweep-a', SWEEP, bundle_sha, tasks_sha)
    other = 'f' * 64
    if which == 'label':
        write_output(env, 'sweep-b', SWEEP, other, tasks_sha)
        labels = ['sweep-a', 'sweep-b']
    else:
        (env / 'runs' / 'sweep-a' / 'output' / 'environment.json').write_text(
            json.dumps({'bundle_sha256': bundle_sha, 'tasks_sha256': other}))
        labels = ['sweep-a']
    with pytest.raises(SystemExit) as exc:
        ks.cmd_summarize(argparse.Namespace(label=labels))
    assert 'sha256' in str(exc.value)
    assert sorted(p.name for p in (env / 'versioned').iterdir()) == ['manifest.json']


def test_summarize_refuses_two_labels_swept_by_one_kernel(env):
    bundle_sha, tasks_sha = versioned_manifest(env)
    write_output(env, 'sweep-a', SWEEP, bundle_sha, tasks_sha, kernel='devobot-soundness-fresh')
    write_output(env, 'sweep-b', SWEEP, bundle_sha, tasks_sha, kernel='devobot-soundness-fresh')
    with pytest.raises(SystemExit, match='devobot-soundness-fresh'):
        ks.cmd_summarize(argparse.Namespace(label=['sweep-a', 'sweep-b']))
    assert sorted(p.name for p in (env / 'versioned').iterdir()) == ['manifest.json']


def test_summarize_refuses_two_labels_with_the_same_rows(env):
    """A push that failed with exit 0 leaves the kernel's older output, which a pull then takes for the new run."""
    bundle_sha, tasks_sha = versioned_manifest(env)
    write_output(env, 'sweep-a', SWEEP, bundle_sha, tasks_sha)
    write_output(env, 'sweep-b', SWEEP, bundle_sha, tasks_sha)
    rows = env / 'runs' / 'sweep-a' / 'output' / 'soundness.jsonl'
    (env / 'runs' / 'sweep-b' / 'output' / 'soundness.jsonl').write_bytes(rows.read_bytes())
    with pytest.raises(SystemExit, match='identical'):
        ks.cmd_summarize(argparse.Namespace(label=['sweep-a', 'sweep-b']))
    assert sorted(p.name for p in (env / 'versioned').iterdir()) == ['manifest.json']


@pytest.mark.parametrize('command', ['create', 'version'])
def test_an_upload_the_api_refused_leaves_no_marker(env, monkeypatch, capsys, command):
    calls = []
    refused = 'Dataset version creation error: The request is invalid'
    exists = set() if command == 'create' else set(BOTH)
    monkeypatch.setattr(ks.ke, 'kaggle', dataset_cli(calls, exists=exists, upload_out=refused))
    monkeypatch.setattr(ks, 'READY_TIMEOUT', 0)
    (env / 'upload' / ks.LISTING_MARKER).write_text(ks.staged_bundle_sha())
    with pytest.raises(SystemExit, match='upload'):
        ks.cmd_create(argparse.Namespace()) if command == 'create' else ks.cmd_version(
            argparse.Namespace(message='rebuilt'))
    assert refused in capsys.readouterr().out
    assert not (env / 'upload' / ks.LISTING_MARKER).exists()
    assert [c[:2] for c in calls if c[1] != 'status'] == [('datasets', command)]


def test_run_refused_when_the_staged_manifest_is_not_the_versioned_one(env, monkeypatch):
    (env / 'upload' / ks.LISTING_MARKER).write_text(ks.staged_bundle_sha())
    versioned = env / 'versioned' / 'manifest.json'
    rebuilt = json.loads(versioned.read_text())
    rebuilt['bundle']['sha256'] = 'f' * 64
    versioned.write_text(json.dumps(rebuilt))
    calls = []
    monkeypatch.setattr(ks.ke, 'kaggle', fake_kaggle(calls, '', NEVER_PUSHED))
    with pytest.raises(SystemExit, match='manifest'):
        ks.cmd_run(RUN)
    assert calls == []
    assert not (env / 'runs' / 'sweep-a').exists()


def test_status_pull_and_summarize_refuse_a_label_outside_the_pattern(env, monkeypatch):
    (env / 'elsewhere').mkdir()
    (env / 'elsewhere' / 'kernel.txt').write_text('devobot-soundness-fresh')
    calls = []
    monkeypatch.setattr(ks.ke, 'kaggle', fake_kaggle(calls, COMPLETE))
    for fn, label in ((ks.cmd_status, '../elsewhere'), (ks.cmd_pull, '../elsewhere'),
                      (ks.cmd_summarize, ['sweep-a', '../elsewhere'])):
        with pytest.raises(SystemExit, match='label'):
            fn(argparse.Namespace(label=label))
    assert calls == []
    assert not (env / 'elsewhere' / 'output').exists()


def test_summary_prints_a_missing_name_as_one_quoted_line(env, capsys):
    bundle_sha, tasks_sha = versioned_manifest(env)
    forged = [{**r, 'missing': ['pkg\n  total: plain 3/3, paths 3/3']} for r in SWEEP]
    write_output(env, 'sweep-a', forged, bundle_sha, tasks_sha)
    ks.cmd_summarize(argparse.Namespace(label=['sweep-a']))
    lines = capsys.readouterr().out.splitlines()
    assert [l for l in lines if l.lstrip().startswith('total:')] == ['  total: plain 1/3, paths 2/3']
    assert "missing 'pkg\\n  total: plain 3/3, paths 3/3': 3 tasks" in lines


SET_NAMES = ('FRESH', 'GOLD', 'LISTED', 'DATA_DIR', 'UPLOAD_DIR', 'VERSIONED_DIR')


def set_seen_by_a_command(monkeypatch, argv):
    """Run main with argv and return the set names the command saw; the module is restored afterwards."""
    for name in SET_NAMES:
        monkeypatch.setattr(ks, name, getattr(ks, name))
    seen = {}
    monkeypatch.setattr(ks, 'cmd_status', lambda args: seen.update({n: getattr(ks, n) for n in SET_NAMES}))
    ks.main(argv)
    return seen


def test_train_set_uses_its_own_datasets_and_folders(monkeypatch):
    for argv in (['--set', 'train', 'status', '--label', 'a'], ['status', '--set', 'train', '--label', 'a']):
        seen = set_seen_by_a_command(monkeypatch, argv)
        assert seen['FRESH'] == 'devobot-train' and seen['GOLD'] == 'devobot-train-gold'
        assert seen['LISTED'] == {'devobot-train': 'snapshots.bundle', 'devobot-train-gold': 'gold.jsonl'}
        assert seen['DATA_DIR'] == ks.Path.home() / 'data' / 'train'
        assert seen['UPLOAD_DIR'] == ks.Path.home() / 'data' / 'train' / 'upload'
        assert seen['VERSIONED_DIR'] == ks.ke.ROOT / 'data' / 'train'


def test_fresh_is_the_default_set(monkeypatch):
    before = {n: getattr(ks, n) for n in SET_NAMES}
    assert before['FRESH'] == 'devobot-fresh' and before['VERSIONED_DIR'] == ks.ke.ROOT / 'data' / 'fresh'
    assert before['DATA_DIR'] == ks.Path.home() / 'data' / 'fresh'
    assert set_seen_by_a_command(monkeypatch, ['status', '--label', 'a']) == before
    assert set_seen_by_a_command(monkeypatch, ['--set', 'fresh', 'status', '--label', 'a']) == before


def test_train_set_stages_and_pushes_with_the_train_datasets(env, monkeypatch):
    for name in SET_NAMES:
        monkeypatch.setattr(ks, name, getattr(ks, name))
    upload, versioned = ks.UPLOAD_DIR, ks.VERSIONED_DIR
    ks.use_set('train')
    monkeypatch.setattr(ks, 'UPLOAD_DIR', upload)
    monkeypatch.setattr(ks, 'VERSIONED_DIR', versioned)
    folders = ks.stage(env / 'data', upload)
    meta = json.loads((folders['devobot-train-gold'] / 'dataset-metadata.json').read_text())
    assert meta['id'] == 'own/devobot-train-gold' and sorted(folders) == ['devobot-train', 'devobot-train-gold']
    (upload / ks.LISTING_MARKER).write_text(ks.staged_bundle_sha())
    calls = []
    monkeypatch.setattr(ks.ke, 'kaggle', fake_kaggle(calls, '', NEVER_PUSHED))
    ks.cmd_run(argparse.Namespace(label='train-a', kernel='devobot-soundness-train'))
    meta = json.loads((env / 'runs' / 'train-a' / 'kernel' / 'kernel-metadata.json').read_text())
    assert meta['dataset_sources'] == ['metric/gemma-4-developer-agent-wheelhouse', 'own/devobot-train',
                                       'own/devobot-train-gold']


def train_env(env, monkeypatch, install=True):
    """The env of the train set, with a kernel source that holds the options line and, when install, an
    install.jsonl listed in the manifests."""
    for name in SET_NAMES:
        monkeypatch.setattr(ks, name, getattr(ks, name))
    ks.use_set('train')
    monkeypatch.setattr(ks, 'UPLOAD_DIR', env / 'upload')
    monkeypatch.setattr(ks, 'VERSIONED_DIR', env / 'versioned')
    monkeypatch.setattr(ks, 'DATA_DIR', env / 'data')
    (env / 'kernel-src' / 'soundness.py').write_text("import json\nSWEEP_OPTIONS = '{}'\nprint(1)\n")
    data = env / 'data'
    if install:
        (data / 'install.jsonl').write_text(''.join(json.dumps(
            {'instance_id': i, 'install': ['pip install -q -e .'] if i != 'src-2' else ['make init'],
             'base_image_name': 'python_base_310'}) + '\n' for i in MANIFEST['tasks']))
        manifest = json.loads((data / 'manifest.json').read_text())
        manifest['files']['install.jsonl'] = {'sha256': sha(data / 'install.jsonl')}
        (data / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        (env / 'versioned' / 'manifest.json').write_text((data / 'manifest.json').read_text())
    folders = ks.stage(data, env / 'upload')
    (env / 'upload' / ks.LISTING_MARKER).write_text(ks.staged_bundle_sha())
    return folders


def run_args(**extra):
    return argparse.Namespace(label='deps-a', kernel='devobot-soundness-train-deps', **extra)


def test_stage_carries_install_jsonl_when_the_manifest_lists_it(env, monkeypatch):
    folders = train_env(env, monkeypatch)
    assert 'install.jsonl' in [p.name for p in folders['devobot-train'].iterdir()]
    (env / 'data' / 'install.jsonl').write_text('changed\n')
    with pytest.raises(SystemExit, match='install.jsonl: sha256'):
        ks.stage(env / 'data', env / 'upload')


def test_run_of_arm_deps_turns_internet_on_and_writes_the_options(env, monkeypatch):
    train_env(env, monkeypatch)
    tasks = env / 'trial.txt'
    tasks.write_text('flat-1\nsrc-2\n')
    calls = []
    monkeypatch.setattr(ks.ke, 'kaggle', fake_kaggle(calls, '', NEVER_PUSHED))
    ks.cmd_run(run_args(arms='deps', tasks=str(tasks), install_concurrency=3))
    kernel = env / 'runs' / 'deps-a' / 'kernel'
    meta = json.loads((kernel / 'kernel-metadata.json').read_text())
    assert meta['enable_internet'] == 'true' and meta['enable_gpu'] == 'false'
    space = {}
    exec((kernel / 'soundness.py').read_text().replace('print(1)\n', ''), space)
    assert json.loads(space['SWEEP_OPTIONS']) == {'arms': ['deps'], 'task_ids': ['flat-1', 'src-2'],
                                                  'install_concurrency': 3, 'internet': True}
    assert calls[-1] == ('kernels', 'push', '-p', str(kernel))


def test_a_trial_of_the_plain_arms_keeps_internet_off(env, monkeypatch):
    train_env(env, monkeypatch)
    tasks = env / 'trial.txt'
    tasks.write_text('flat-1\n')
    monkeypatch.setattr(ks.ke, 'kaggle', fake_kaggle([], '', NEVER_PUSHED))
    ks.cmd_run(run_args(arms=None, tasks=str(tasks), install_concurrency=None))
    kernel = env / 'runs' / 'deps-a' / 'kernel'
    assert json.loads((kernel / 'kernel-metadata.json').read_text())['enable_internet'] == 'false'
    assert "SWEEP_OPTIONS = '{\"arms\": [\"plain\", \"paths\"], \"task_ids\": [\"flat-1\"], \"internet\": false}'" in (
        kernel / 'soundness.py').read_text()


@pytest.mark.parametrize('arms, tasks, install, match', [
    ('deps', None, False, 'install.jsonl'),
    ('deps,deps', None, True, 'at most once'),
    ('plain,other', None, True, 'at most once'),
    ('plain,deps', None, True, 'arm deps runs alone'),
    ('deps,paths', None, True, 'arm deps runs alone'),
    ('plain,paths,deps', None, True, 'arm deps runs alone'),
    ('deps', 'flat-1\nnot-there\n', True, 'not-there'),
])
def test_run_refuses_options_it_cannot_sweep(env, monkeypatch, arms, tasks, install, match):
    train_env(env, monkeypatch, install=install)
    task_file = None
    if tasks:
        task_file = env / 'trial.txt'
        task_file.write_text(tasks)
    calls = []
    monkeypatch.setattr(ks.ke, 'kaggle', fake_kaggle(calls, '', NEVER_PUSHED))
    with pytest.raises(SystemExit, match=match):
        ks.cmd_run(run_args(arms=arms, tasks=str(task_file) if task_file else None, install_concurrency=None))
    assert calls == [] and not (env / 'runs' / 'deps-a').exists()


def test_arm_deps_is_refused_for_the_fresh_set(env, monkeypatch):
    calls = []
    monkeypatch.setattr(ks.ke, 'kaggle', fake_kaggle(calls, '', NEVER_PUSHED))
    with pytest.raises(SystemExit, match='--set train'):
        ks.cmd_run(argparse.Namespace(label='sweep-a', kernel='devobot-soundness-fresh', arms='deps', tasks=None,
                                      install_concurrency=None))
    assert calls == []


def deps_row(iid, sound, error=None):
    return {**row('deps', iid, sound), 'missing': [], 'install_error': error, 'install_seconds': 3.0,
            'install_commands': 1}


def test_summarize_writes_sound_deps_from_two_deps_sweeps_and_keeps_the_plain_lists(env, monkeypatch, capsys):
    train_env(env, monkeypatch)
    bundle_sha, tasks_sha = versioned_manifest(env)
    write_output(env, 'sweep-a', SWEEP, bundle_sha, tasks_sha)
    write_output(env, 'sweep-b', SWEEP, bundle_sha, tasks_sha)
    write_output(env, 'deps-a', [deps_row('flat-1', True), deps_row('src-1', True)], bundle_sha, tasks_sha)
    write_output(env, 'deps-b', [deps_row('flat-1', True), deps_row('src-1', False, 'command 1 exited 1')],
                 bundle_sha, tasks_sha)
    ks.cmd_summarize(argparse.Namespace(label=['sweep-a', 'sweep-b', 'deps-a', 'deps-b']))
    out = env / 'versioned'
    assert (out / 'sound_plain.txt').read_text() == 'flat-1\n'
    assert (out / 'sound_paths.txt').read_text() == 'flat-1\nsrc-1\n'
    assert (out / 'sound_deps.txt').read_text() == 'flat-1\n'
    printed = capsys.readouterr().out
    assert 'deps-a: rows for 2 of 2 planned pairs' in printed and 'sweep-a: rows for 5 of 5 planned pairs' in printed
    assert 'deps-b: 1 of 2 installs failed' in printed
    assert '  total: plain 1/3, paths 2/3, deps 1/3' in printed
    assert 'arm deps: 1 sound of 2 with an install plan, over labels deps-a, deps-b' in printed


def test_summarize_writes_no_sound_deps_from_one_deps_sweep(env, monkeypatch, capsys):
    train_env(env, monkeypatch)
    bundle_sha, tasks_sha = versioned_manifest(env)
    write_output(env, 'sweep-a', SWEEP, bundle_sha, tasks_sha)
    write_output(env, 'deps-a', [deps_row('flat-1', True), deps_row('src-1', True)], bundle_sha, tasks_sha)
    ks.cmd_summarize(argparse.Namespace(label=['sweep-a', 'deps-a']))
    assert not (env / 'versioned' / 'sound_deps.txt').exists()
    assert (env / 'versioned' / 'sound_plain.txt').read_text() == 'flat-1\n'
    assert 'sound_deps.txt needs 2; not written' in capsys.readouterr().out


def test_the_real_sweep_kernel_takes_the_options_line(tmp_path):
    text = (ks.SOUNDNESS_DIR / 'soundness.py').read_text()
    assert text.count(ks.OPTIONS_LINE) == 1
    options = {'arms': ['deps'], 'task_ids': ["it's-1"], 'install_concurrency': 4}
    changed = ks.with_options(text, options)
    line = next(line for line in changed.splitlines() if line.startswith('SWEEP_OPTIONS = '))
    space = {}
    exec(line, space)
    assert json.loads(space['SWEEP_OPTIONS']) == options
    compile(changed, 'soundness.py', 'exec')


def test_summarize_of_deps_sweeps_alone_writes_nothing(env, monkeypatch):
    train_env(env, monkeypatch)
    bundle_sha, tasks_sha = versioned_manifest(env)
    for label in ('deps-a', 'deps-b'):
        write_output(env, label, [deps_row('flat-1', True)], bundle_sha, tasks_sha)
    before = sorted(p.name for p in (env / 'versioned').iterdir())
    with pytest.raises(SystemExit, match='plain sweeps too'):
        ks.cmd_summarize(argparse.Namespace(label=['deps-a', 'deps-b']))
    assert sorted(p.name for p in (env / 'versioned').iterdir()) == before


@pytest.mark.parametrize('environment', [{'options': {'arms': ['plain', 'deps']}},
                                         {'options': {'arms': ['plain']}, 'internet': True}])
def test_summarize_refuses_plain_rows_swept_with_internet_on(env, monkeypatch, environment):
    train_env(env, monkeypatch)
    bundle_sha, tasks_sha = versioned_manifest(env)
    write_output(env, 'sweep-a', SWEEP, bundle_sha, tasks_sha)
    write_output(env, 'mixed-a', [*SWEEP, deps_row('flat-1', True)], bundle_sha, tasks_sha, environment=environment)
    write_output(env, 'deps-b', [deps_row('flat-1', True)], bundle_sha, tasks_sha,
                 environment={'options': {'arms': ['deps'], 'internet': True}, 'internet': True})
    before = sorted(p.name for p in (env / 'versioned').iterdir())
    with pytest.raises(SystemExit, match='mixed-a: rows of arm plain, paths come from a sweep with internet on'):
        ks.cmd_summarize(argparse.Namespace(label=['sweep-a', 'mixed-a', 'deps-b']))
    assert sorted(p.name for p in (env / 'versioned').iterdir()) == before


def test_summarize_takes_a_deps_sweep_that_recorded_internet_on(env, monkeypatch):
    train_env(env, monkeypatch)
    bundle_sha, tasks_sha = versioned_manifest(env)
    write_output(env, 'sweep-a', SWEEP, bundle_sha, tasks_sha, environment={'internet': False})
    for label in ('deps-a', 'deps-b'):
        write_output(env, label, [deps_row('flat-1', True)], bundle_sha, tasks_sha,
                     environment={'options': {'arms': ['deps'], 'internet': True}, 'internet': True})
    ks.cmd_summarize(argparse.Namespace(label=['sweep-a', 'deps-a', 'deps-b']))
    assert (env / 'versioned' / 'sound_deps.txt').read_text() == 'flat-1\n'
