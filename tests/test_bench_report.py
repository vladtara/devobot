import json
import math

import pytest

import bench_report as br

ARM = 'served-g31base'


def call(task, n, end_ts, latency, tools=(), tokens=100, finish='stop', kind='agent'):
    return {'task': task, 'sample': 0, 'call': n, 'kind': kind, 'end_ts': end_ts, 'latency_s': latency,
            'usage': {'completion_tokens': tokens},
            'response_record': {'content': '', 'finish_reason': finish, 'reasoning': '',
                                'tool_calls': [{'name': t, 'arguments': '{}'} for t in tools]}}


def session(task, resolved, patch_chars, error=None, submitted=False, skipped=None, model_error=None):
    return {'task': task, 'sample': 0, 'resolved': resolved, 'patch_chars': patch_chars, 'skipped': skipped,
            'model_error': model_error, 'error': None, 'agent': {'error': error, 'patch_submitted': submitted}}


CAP = 'Agent exceeded session timeout (3.9 min)'


def write_run(runs, label, sessions, calls, served=True):
    out = runs / label / 'output'
    (out / ARM).mkdir(parents=True)
    if served:
        (out / 'run_meta.json').write_text(json.dumps({'run_cfg': {'served': {'base': 'http://h:1/v1',
                                                                              'model': 'g31base'}}}, indent=1))
    (out / ARM / 'sessions.jsonl').write_text(''.join(json.dumps(s) + '\n' for s in sessions))
    (out / ARM / 'calls.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in calls))


@pytest.fixture
def runs(tmp_path):
    # Control: t1 resolved by submit, t2 resolved at the cap, t3 unresolved with no edit, t4 unresolved.
    write_run(tmp_path, 'bench-control-1', [
        session('t1', True, 300, submitted=True),
        session('t2', True, 200, error=CAP),
        session('t3', False, 0, error=CAP),
        session('t4', False, 50, error=CAP),
    ], [
        call('t1', 0, 1010.0, 10.0, ['run_command']),
        call('t1', 1, 1040.0, 25.0, ['edit_file'], tokens=2500),
        call('t1', 2, 1050.0, 5.0, ['submit_patch']),
        call('t2', 0, 2005.0, 5.0, ['read_file']),
        call('t2', 1, 2100.0, 90.0, ['write_file'], tokens=2000),
        call('t3', 0, 3020.0, 20.0, ['run_command'], tokens=1999, finish='length'),
        call('t3', 1, 3030.0, 4.0, [], kind='compaction'),
        call('t4', 0, 4002.0, 2.0, ['edit_file']),
    ])
    # Variant: t1 lost, t3 and t4 gained, plus t5 that the control never ran.
    write_run(tmp_path, 'bench-t1024-1', [
        session('t1', False, 0, error=CAP),
        session('t2', True, 100, submitted=True),
        session('t3', True, 80, submitted=True),
        session('t4', True, 90, error=CAP),
        session('t5', False, 0, skipped='install'),
    ], [
        call('t1', 0, 10.0, 10.0, ['run_command']),
        call('t2', 0, 20.0, 20.0, ['edit_file']),
        call('t3', 0, 30.0, 30.0, ['edit_file']),
        call('t4', 0, 40.0, 40.0, ['edit_file']),
    ])
    return tmp_path


def test_rows_read_endings_edits_and_long_calls(runs):
    _, path = br.arm_dir(runs, 'bench-control-1')
    rows = {r['task']: r for r in br.session_rows(path)}
    assert rows['t1']['ending'] == 'submitted' and rows['t2']['ending'] == 'time cap'
    # Seconds count from the start of the first call: t1 starts at 1000, its edit call ends at 1040.
    assert rows['t1']['edit_s'] == 40.0 and rows['t2']['edit_s'] == 100.0 and rows['t4']['edit_s'] == 2.0
    assert rows['t3']['edit_s'] is None and not rows['t3']['edit_asked']
    # The compaction call is no agent call; 2,000 output tokens count as long, 1,999 do not.
    assert [rows[t]['model_calls'] for t in ('t1', 't2', 't3', 't4')] == [3, 2, 1, 1]
    assert [rows[t]['long_calls'] for t in ('t1', 't2', 't3', 't4')] == [1, 1, 0, 0]
    assert rows['t3']['length_calls'] == 1


def test_totals_of_one_arm(runs):
    _, path = br.arm_dir(runs, 'bench-control-1')
    t = br.arm_totals(br.session_rows(path))
    assert {k: t[k] for k in ('tasks', 'resolved', 'patch', 'submit', 'cap', 'calls', 'edit_s', 'no_edit',
                              'long_calls', 'length_calls', 'not_run')} == {
        'tasks': 4, 'resolved': 2, 'patch': 3, 'submit': 1, 'cap': 3, 'calls': 7, 'edit_s': 40.0, 'no_edit': 1,
        'long_calls': 2, 'length_calls': 1, 'not_run': 0}


def test_a_skipped_session_is_not_a_task_of_the_arm(runs):
    _, path = br.arm_dir(runs, 'bench-t1024-1')
    t = br.arm_totals(br.session_rows(path))
    assert t['tasks'] == 4 and t['not_run'] == 1 and t['resolved'] == 3


@pytest.mark.parametrize('wins,losses,p', [
    (0, 0, 1.0), (1, 0, 1.0), (5, 0, 0.0625), (6, 0, 0.03125), (7, 1, 0.0703125), (3, 3, 1.0), (2, 4, 0.6875),
])
def test_sign_test_is_exact_and_two_sided(wins, losses, p):
    assert math.isclose(br.sign_test(wins, losses), p)
    assert math.isclose(br.sign_test(losses, wins), p)


def test_pair_counts_discordant_tasks_on_shared_tasks_only():
    a = {'t1': True, 't2': True, 't3': False, 't4': False}
    b = {'t1': False, 't2': True, 't3': True, 't4': True, 't5': False}
    r = br.pair(a, b)
    assert r['paired'] == 4 and r['both'] == 1 and r['only_a'] == ['t1'] and r['only_b'] == ['t3', 't4']
    assert r['unpaired'] == ['t5'] and math.isclose(r['p'], 1.0)


def test_pairs_cover_each_label_against_each_control_and_the_controls_together():
    pairs = br.pairs_to_read(['v1', 'c1', 'v2', 'c2'], ['c1', 'c2'], [['v1', 'v2']])
    assert pairs == [('v1', 'v2'), ('v1', 'c1'), ('v2', 'c1'), ('v1', 'c2'), ('v2', 'c2'), ('c1', 'c2')]


def test_two_sessions_of_one_task_refuse_pairing():
    rows = [{'task': 't1', 'ran': True, 'resolved': True}, {'task': 't1', 'ran': True, 'resolved': False}]
    with pytest.raises(SystemExit):
        br.resolved_by_task(rows, 'x')


def test_arm_is_found_without_run_meta_or_given_by_name(tmp_path):
    write_run(tmp_path, 'old', [session('t1', True, 10)], [], served=False)
    assert br.arm_dir(tmp_path, 'old')[1].name == ARM
    assert br.arm_dir(tmp_path, f'old:{ARM}')[1].name == ARM
    with pytest.raises(SystemExit):
        br.arm_dir(tmp_path, 'old:other')
    with pytest.raises(SystemExit):
        br.arm_dir(tmp_path, '../escape')


def test_main_prints_the_table_and_the_paired_reading(runs, capsys):
    assert br.main(['bench-t1024-1', '--control', 'bench-control-1', '--runs-dir', str(runs)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].split() == ['arm', 'tasks', 'resolved', 'patch', 'submit', 'cap', 'calls', 'edit_s', 'no_edit',
                              '2k_calls']
    assert out[1].split() == ['bench-t1024-1', '4', '3', '3', '2', '2', '4', '30.0', '1', '0']
    assert out[2].split() == ['bench-control-1', '4', '2', '3', '1', '3', '7', '40.0', '1', '2']
    text = '\n'.join(out)
    assert ('bench-t1024-1 against bench-control-1: 4 paired tasks, 1 resolved by both, 2 only by bench-t1024-1, '
            '1 only by bench-control-1, sign test p 1.000') in text
    assert '  only bench-t1024-1: t3, t4' in text and '  only bench-control-1: t1' in text
    assert 'ran in one only' not in text
