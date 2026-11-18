import hashlib
import json

import pytest

import review_select as rs

ARM = 'served-g31base'


def patch_text(files, line='y'):
    return ''.join(f'diff --git a/{f} b/{f}\nindex 111..222 100644\n--- a/{f}\n+++ b/{f}\n@@ -1 +1 @@\n-x\n+{line}\n'
                   for f in files)


def write_run(runs, label, sessions, patches=(), arm=ARM):
    """sessions: (task, sample, resolved, more fields); patches: (task, sample, text)."""
    out = runs / label / 'output' / arm
    out.mkdir(parents=True)
    rows = [{'task': task, 'sample': sample, 'resolved': resolved, 'skipped': None, 'model_error': None, **more}
            for task, sample, resolved, more in sessions]
    (out / 'sessions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (out / 'calls.jsonl').write_text('')
    for task, sample, text in patches:
        folder = out / 'results' / f's{sample}' / 'patches'
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f'{task}.patch').write_bytes(text.encode())


@pytest.fixture
def runs(tmp_path):
    # t1 has a source patch in all three runs, t2 the same patch in two, t3 one only in the third; t4 and t5 none.
    write_run(tmp_path, 'run-a', [
        ('t1', 0, True, {}), ('t2', 0, False, {}), ('t3', 0, False, {}), ('t4', 0, False, {}),
        ('t5', 0, None, {'skipped': 'install'}),
    ], [('t1', 0, patch_text(['pkg/a.py'], 'a1')), ('t2', 0, patch_text(['pkg/b.py', 'tests/test_b.py'])),
        ('t3', 0, patch_text(['tests/test_c.py', 'setup.cfg'])), ('t5', 0, patch_text(['pkg/e.py']))])
    write_run(tmp_path, 'run-b', [('t1', 0, False, {}), ('t2', 0, False, {})],
              [('t1', 0, patch_text(['pkg/a.py'], 'a2')), ('t2', 0, patch_text(['pkg/b.py', 'tests/test_b.py']))])
    write_run(tmp_path, 'run-c', [('t1', 0, True, {}), ('t3', 0, True, {}), ('t4', 0, False, {})],
              [('t1', 0, patch_text(['pkg/a.py'], 'a3')), ('t3', 0, patch_text(['pkg/c.py'])),
               ('t4', 0, 'placeholder')])
    # A patch that is not UTF-8 is left out: the run tool would refuse the whole folder for it.
    bad = tmp_path / 'run-c' / 'output' / ARM / 'results' / 's0' / 'patches' / 't4.patch'
    bad.write_bytes(b'diff --git a/pkg/d.py b/pkg/d.py\n+caf\xe9\n')
    return tmp_path


def select(runs, capsys, *extra):
    out = runs / 'review' / 'upload'
    assert rs.main(['select', 'run-a', 'run-b', 'run-c', '--out', str(out), '--runs-dir', str(runs), *extra]) == 0
    return out, capsys.readouterr().out


def test_select_writes_one_patch_per_source_run_without_gaps_and_a_list_per_patch_count(runs, capsys):
    out, text = select(runs, capsys)
    assert sorted(p.name for p in out.iterdir()) == [
        't1.s0.patch', 't1.s1.patch', 't1.s2.patch', 't2.s0.patch', 't2.s1.patch', 't3.s0.patch',
        'tasks.samples1.txt', 'tasks.samples2.txt', 'tasks.samples3.txt']
    assert (out / 't1.s1.patch').read_text() == patch_text(['pkg/a.py'], 'a2')
    # t3 has no source patch in the first two runs, so its patch of the third run is sample 0.
    assert (out / 't3.s0.patch').read_text() == patch_text(['pkg/c.py'])
    assert [(out / f'tasks.samples{n}.txt').read_text() for n in (1, 2, 3)] == ['t3\n', 't2\n', 't1\n']
    lines = text.splitlines()
    assert lines[0] == ('6 start patches of 3 tasks from 3 runs; left out: 1 sessions not run, 1 without a patch '
                        'file, 1 without a non-test Python source file, 1 not UTF-8')
    table = [line.split() for line in lines[1:6]]
    assert table == [['sample', 'failed', 'passed', 'total'], ['0', '1', '2', '3'], ['1', '2', '0', '2'],
                     ['2', '0', '1', '1'], ['all', '3', '3', '6']]
    assert '1 patches repeat another patch of their task byte for byte' in text
    assert 'tasks.samples3.txt: 1 tasks, run with --samples 3 (3 sessions)' in text


def test_key_lies_outside_the_upload_folder_and_the_folder_names_no_run_and_no_verdict(runs, capsys):
    out, _ = select(runs, capsys)
    key_path = out.parent / 'upload.key.NOT-UPLOADED.json'
    key = json.loads(key_path.read_text())
    assert out not in key_path.parents and key['kind'] == 'review-test' and key['runs'] == ['run-a', 'run-b', 'run-c']
    by_place = {(e['task'], e['sample']): e for e in key['entries']}
    assert [(by_place[('t1', n)]['run'], by_place[('t1', n)]['resolved']) for n in range(3)] == [
        ('run-a', True), ('run-b', False), ('run-c', True)]
    assert by_place[('t3', 0)]['run'] == 'run-c' and by_place[('t3', 0)]['resolved'] is True
    data = (out / 't2.s1.patch').read_bytes()
    assert by_place[('t2', 1)]['sha256'] == hashlib.sha256(data).hexdigest()
    assert by_place[('t2', 1)]['bytes'] == len(data)
    for path in out.iterdir():
        text = path.name + path.read_text()
        assert not any(word in text for word in ('run-a', 'run-b', 'run-c', 'resolved', 'passed', 'failed'))


def test_select_refuses_a_folder_with_files_and_a_key_inside_the_folder(runs, capsys):
    out, _ = select(runs, capsys)
    with pytest.raises(SystemExit, match='not an empty folder'):
        rs.main(['select', 'run-a', '--out', str(out), '--runs-dir', str(runs)])
    new = runs / 'review' / 'other'
    with pytest.raises(SystemExit, match='inside'):
        rs.main(['select', 'run-a', '--out', str(new), '--key', str(new / 'key.json'), '--runs-dir', str(runs)])
    assert not new.exists()


def test_lists_hold_each_task_once_and_a_limit_joins_the_levels_that_repeat_least():
    counts = {'a': 1, 'b': 2, 'c': 5, 'd': 6, 'e': 6}
    assert rs.sample_lists(counts) == {1: ['a'], 2: ['b'], 5: ['c'], 6: ['d', 'e']}
    assert rs.sample_lists(counts, 4) == {1: ['a'], 2: ['b'], 5: ['c'], 6: ['d', 'e']}
    # Two lists: a joins b (1 repeat) and c joins d and e (1 repeat); any other cut repeats more.
    assert rs.sample_lists(counts, 2) == {2: ['a', 'b'], 6: ['c', 'd', 'e']}
    assert rs.sample_lists(counts, 3) in ({2: ['a', 'b'], 5: ['c'], 6: ['d', 'e']},
                                          {1: ['a'], 2: ['b'], 6: ['c', 'd', 'e']})
    assert rs.sample_lists(counts, 1) == {6: ['a', 'b', 'c', 'd', 'e']}


@pytest.fixture
def reviewed(runs, capsys):
    out, _ = select(runs, capsys)
    key = json.loads((out.parent / 'upload.key.NOT-UPLOADED.json').read_text())
    sha = {(e['task'], e['sample']): e['sha256'] for e in key['entries']}
    start = {name: (out / f'{name}.patch').read_text() for name in ('t1.s0', 't1.s1', 't1.s2', 't2.s0', 't2.s1',
                                                                    't3.s0')}
    # t1: s0 passed and stays, untouched; s1 failed and is rescued by a revision; s2 passed and is broken.
    write_run(runs, 'rev-3', [
        ('t1', 0, True, {'start_patch_sha256': sha[('t1', 0)], 'seconds': 50.0, 'llm_calls': 4}),
        ('t1', 1, True, {'start_patch_sha256': sha[('t1', 1)], 'seconds': 90.0, 'llm_calls': 9}),
        ('t1', 2, False, {'start_patch_sha256': sha[('t1', 2)], 'seconds': 70.0, 'llm_calls': 6}),
    ], [('t1', 0, start['t1.s0'].replace('index 111..222', 'index 999..888')),
        ('t1', 1, start['t1.s1'] + patch_text(['pkg/z.py'])), ('t1', 2, patch_text(['pkg/a.py'], 'broken'))])
    # t2: the two samples hold the same patch, so the sample pairs them; s1 ended in a model error.
    write_run(runs, 'rev-2', [
        ('t2', 0, False, {'start_patch_sha256': sha[('t2', 0)], 'seconds': 30.0, 'calls': 3}),
        ('t2', 1, False, {'start_patch_sha256': sha[('t2', 1)], 'seconds': 10.0, 'calls': 1,
                          'model_error': 'APIConnectionError'}),
    ], [('t2', 0, start['t2.s0'])])
    # t3: a row without the sha256 pairs by task and sample; the patch did not apply.
    write_run(runs, 'rev-1', [('t3', 0, None, {'skipped': 'start_patch'})])
    write_run(runs, 'ver-3', [
        ('t1', 0, True, {'start_patch_sha256': sha[('t1', 0)]}),
        ('t1', 1, True, {'start_patch_sha256': sha[('t1', 1)]}),
        ('t1', 2, True, {}), ('t9', 0, False, {}),
    ], arm='verify-only')
    write_run(runs, 'ver-2', [('t2', 0, False, {}), ('t2', 1, None, {'skipped': 'start_patch'})], arm='verify-only')
    return runs, out.parent / 'upload.key.NOT-UPLOADED.json'


def test_review_reading_splits_the_sessions_by_original_verdict(reviewed):
    runs, key_path = reviewed
    key = json.loads(key_path.read_text())
    r = rs.review_reading(key['entries'], runs, ['rev-3', 'rev-2', 'rev-1'], runs / 'review' / 'upload')
    failed, passed = r['rows']['failed'], r['rows']['passed']
    # Originally failed: t1.s1 rescued by a revision, t2.s0 unchanged, t2.s1 a model error.
    assert (failed['sessions'], failed['out'], failed['flipped_changed'], failed['unchanged']) == (3, 1, 1, 1)
    # Originally passed: t1.s0 unchanged, t1.s2 broken by a revision, t3.s0 skipped.
    assert (passed['sessions'], passed['out'], passed['flipped_changed'], passed['unchanged']) == (3, 1, 1, 1)
    assert failed['flipped_same'] == passed['flipped_same'] == 0
    # The final patch of t1.s0 differs from its start patch in the index line only; t2.s0 is byte for byte.
    assert (failed['equal'], passed['equal']) == (1, 1)
    assert failed['seconds'] == [90.0, 30.0] and failed['calls'] == [9, 3]
    assert r['out_lines'] == ['t2 s1: model error', 't3 s0: skipped start_patch']
    assert r['no_session'] == 0 and r['unknown'] == [] and r['doubles'] == [] and r['left_lines'] == []


def test_a_start_patch_whose_verdict_does_not_reproduce_is_left_out_of_every_count(reviewed):
    runs, key_path = reviewed
    key = json.loads(key_path.read_text())
    v = rs.verify_reading(key['entries'], runs, ['ver-3', 'ver-2'])
    assert v['differ_places'] == {('t1', 1)}
    r = rs.review_reading(key['entries'], runs, ['rev-3', 'rev-2', 'rev-1'], runs / 'review' / 'upload',
                          frozenset(v['differ_places']))
    failed = r['rows']['failed']
    # t1.s1, the one rescue, verified as passed without any review: it is no rescue and no session.
    assert (failed['sessions'], failed['out'], failed['flipped_changed'], failed['unchanged']) == (2, 1, 0, 1)
    assert failed['seconds'] == [30.0] and r['left_lines'] == ['t1 s1'] and r['rows']['passed']['sessions'] == 3


def test_a_verdict_that_changes_with_an_unchanged_patch_is_no_rescue_and_no_break(reviewed):
    runs, key_path = reviewed
    key = json.loads(key_path.read_text())
    start = runs / 'review' / 'upload'
    # t2.s0 failed and now resolves on the very patch it started with; t1.s0 passed and now fails on its own.
    write_run(runs, 'rev-flip', [('t2', 0, True, {'seconds': 20.0, 'calls': 2}),
                                 ('t1', 0, False, {'seconds': 20.0, 'calls': 2}),
                                 ('t1', 1, True, {'seconds': 20.0, 'calls': 2})],
              [('t2', 0, (start / 't2.s0.patch').read_text()), ('t1', 0, (start / 't1.s0.patch').read_text())])
    r = rs.review_reading(key['entries'], runs, ['rev-flip'], start)
    failed, passed = r['rows']['failed'], r['rows']['passed']
    assert (failed['flipped_same'], failed['flipped_changed'], failed['flipped_unknown']) == (1, 0, 1)
    assert (passed['flipped_same'], passed['flipped_changed'], passed['unchanged']) == (1, 0, 0)
    assert failed['flipped_patches'] == set() and passed['flipped_patches'] == set()


def test_an_entry_with_sessions_in_two_runs_is_read_from_the_first_and_warned_about(reviewed, capsys):
    runs, key_path = reviewed
    key = json.loads(key_path.read_text())
    start = runs / 'review' / 'upload'
    # A second review run holds t1.s1 again, this time not rescued, and t2.s1 rescued: the same patch as t2.s0.
    write_run(runs, 'rev-again', [('t1', 1, False, {}), ('t2', 1, True, {})],
              [('t1', 1, (start / 't1.s1.patch').read_text()), ('t2', 1, patch_text(['pkg/b.py'], 'revised'))])
    r = rs.review_reading(key['entries'], runs, ['rev-3', 'rev-2', 'rev-again'], start)
    failed = r['rows']['failed']
    assert r['doubles'] == ['t1 s1: 2 sessions, the first is used', 't2 s1: 2 sessions, the first is used']
    assert (failed['sessions'], failed['flipped_changed'], failed['out']) == (3, 1, 1)
    # Named first, the second run decides: t1.s1 is unchanged, t2.s1 a rescue of the patch t2.s0 leaves failing.
    r = rs.review_reading(key['entries'], runs, ['rev-again', 'rev-3', 'rev-2'], start)
    failed = r['rows']['failed']
    assert (failed['sessions'], failed['flipped_changed'], failed['unchanged'], failed['out']) == (3, 1, 2, 0)
    # t2.s0 and t2.s1 are one patch: two failed patches in three sessions, one of them rescued.
    assert len(failed['patches']) == 2 and len(failed['flipped_patches']) == 1
    assert rs.main(['report', '--key', str(key_path), '--review', 'rev-again', 'rev-3', 'rev-2', '--runs-dir',
                    str(runs)]) == 0
    text = capsys.readouterr().out
    assert '  WARNING, more than one review session: t1 s1: 2 sessions, the first is used' in text
    assert 'by distinct start patch (task and sha256): rescued 1 of 2 failed, broken 1 of 2 passed' in text
    assert 'no verify-only run given' in text


def test_verify_reading_counts_the_reproduced_verdicts_and_lists_the_others(reviewed):
    runs, key_path = reviewed
    key = json.loads(key_path.read_text())
    v = rs.verify_reading(key['entries'], runs, ['ver-3', 'ver-2'])
    assert v['same'] == 3 and v['differs'] == ['t1 s1: failed in run-b, passed now']
    assert v['skipped'] == ['t2 s1: start_patch'] and v['not_verified'] == 1
    assert v['unknown'] == ['ver-3 t9 s0']


def test_a_session_on_another_patch_than_the_key_names_is_not_paired(reviewed):
    runs, key_path = reviewed
    key = json.loads(key_path.read_text())
    write_run(runs, 'stale', [('t1', 0, True, {'start_patch_sha256': 'f' * 64})])
    paired, unknown = rs.pair_sessions(key['entries'], runs, ['stale'])
    assert paired == [] and unknown == ['stale t1 s0']
    # The sha256 wins over the sample: a session that ran the patch of sample 2 under another index is that entry.
    sha = next(e['sha256'] for e in key['entries'] if (e['task'], e['sample']) == ('t1', 2))
    write_run(runs, 'moved', [('t1', 0, True, {'start_patch_sha256': sha})])
    paired, _ = rs.pair_sessions(key['entries'], runs, ['moved'])
    assert [(e['task'], e['sample']) for e, _, _ in paired] == [('t1', 2)]


def test_report_prints_the_health_figure_and_the_table(reviewed, capsys):
    runs, key_path = reviewed
    assert rs.main(['report', '--key', str(key_path), '--review', 'rev-3', 'rev-2', 'rev-1', '--verify', 'ver-3',
                    'ver-2', '--runs-dir', str(runs)]) == 0
    text = capsys.readouterr().out
    assert '6 start patches, 3 failed and 3 passed originally' in text
    assert ('verify-only: 3 of 4 start patches reproduce their original verdict; 1 skipped, 1 without a session'
            in text)
    assert '  differs: t1 s1: failed in run-b, passed now' in text
    rows = {' '.join(line.split()[:-2]): line.split()[-2:] for line in text.splitlines() if len(line.split()) > 2}
    # t1.s1 verified as passed with no review, so the one rescue of the review runs is in no count.
    assert ('1 review sessions left out of every count below, the verify-only verdict of their start patch '
            'differs from the original: t1 s1') in text
    assert rows['sessions'] == ['2', '3'] and rows['skipped or model error'] == ['1', '1']
    assert rows['rescued (failed, now resolved, patch changed)'] == ['0', '-']
    assert rows['broken (passed, now unresolved, patch changed)'] == ['-', '1']
    assert rows['verdict changed with an unchanged patch'] == ['0', '0']
    assert rows['unchanged failing'] == ['1', '-'] and rows['unchanged passing'] == ['-', '1']
    assert rows['final equals start'] == ['1', '1']
    assert rows['median seconds'] == ['30', '60'] and rows['median model calls'] == ['3', '5']
    assert 'by distinct start patch (task and sha256): rescued 0 of 1 failed, broken 1 of 2 passed' in text
    assert '0 start patches without a session in the review runs' in text


def test_report_refuses_a_key_of_another_kind(tmp_path):
    key = tmp_path / 'key.json'
    key.write_text(json.dumps({'kind': 'branch-test', 'patches': []}))
    with pytest.raises(SystemExit, match='not a key of kind review-test'):
        rs.main(['report', '--key', str(key), '--review', 'x', '--runs-dir', str(tmp_path)])


def test_a_session_that_ended_without_a_patch_does_not_equal_its_start_patch(reviewed):
    runs, key_path = reviewed
    entry = next(e for e in json.loads(key_path.read_text())['entries'] if (e['task'], e['sample']) == ('t3', 0))
    path, start = runs / 'rev-1' / 'output' / ARM, runs / 'review' / 'upload'
    assert rs.final_equals_start(entry, {'task': 't3', 'sample': 0, 'patch_chars': 0}, path, start) is False
    # Without the patch size the missing file says nothing.
    assert rs.final_equals_start(entry, {'task': 't3', 'sample': 0}, path, start) is None


def test_report_reads_a_verify_only_run_alone_and_needs_one_kind_of_run(reviewed, capsys):
    runs, key_path = reviewed
    assert rs.main(['report', '--key', str(key_path), '--verify', 'ver-3', 'ver-2', '--runs-dir', str(runs)]) == 0
    text = capsys.readouterr().out
    assert 'verify-only: 3 of 4 start patches' in text and 'review run' not in text
    with pytest.raises(SystemExit):
        rs.main(['report', '--key', str(key_path), '--runs-dir', str(runs)])
