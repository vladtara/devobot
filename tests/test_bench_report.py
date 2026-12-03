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


def budget_call(task, n, latency, tokens, budget=2048):
    c = call(task, n, 100.0 + n, latency, ['run_command'], tokens=tokens)
    c['sent_params'] = {'temperature': 0.2, 'extra_body': {'thinking_token_budget': budget}}
    return c


def write_patch(runs, label, task, files):
    d = runs / label / 'output' / ARM / 'results' / 's0' / 'patches'
    d.mkdir(parents=True, exist_ok=True)
    (d / f'{task}.patch').write_text(''.join(f'diff --git a/{f} b/{f}\n--- a/{f}\n+++ b/{f}\n@@ -1 +1 @@\n-x\n+y\n'
                                             for f in files))


@pytest.fixture
def extra_runs(tmp_path):
    # Arm a: t1 has two long calls (one cut at the budget), a patch on two source files; t2 has an empty patch and
    # a call without sent parameters; t3 touches one source file and two test files.
    write_run(tmp_path, 'a', [session('t1', True, 400), session('t2', False, 0), session('t3', False, 90)], [
        budget_call('t1', 0, 30.0, 2046),
        budget_call('t1', 1, 12.5, 1001),
        budget_call('t1', 2, 3.0, 1000),
        call('t2', 0, 10.0, 9.0, ['read_file'], tokens=3000),
        budget_call('t3', 0, 2.0, 50),
    ])
    write_patch(tmp_path, 'a', 't1', ['pkg/core.py', 'pkg/util.py', 'README.md'])
    write_patch(tmp_path, 'a', 't3', ['pkg/core.py', 'tests/test_core.py', 'pkg/core_test.py', 'testing/x.py'])
    write_run(tmp_path, 'b', [session('t1', False, 10), session('t2', True, 10), session('t3', True, 10)],
              [budget_call('t1', 0, 1.0, 1022, budget=1024)])
    write_run(tmp_path, 'c1', [session('t1', True, 10), session('t2', False, 0), session('t3', True, 10)], [])
    write_run(tmp_path, 'c2', [session('t1', False, 0), session('t2', False, 0), session('t3', True, 10)], [])
    return tmp_path


def test_source_files_leave_out_tests_and_other_files():
    text = ''.join(f'diff --git a/{f} b/{f}\n' for f in ['a/b.py', 'tests/c.py', 'a/test_d.py', 'a/e_test.py',
                                                         'testing/f.py', 'g.txt', 'h/test/i.py', 'j.py'])
    assert br.source_files(text) == {'a/b.py', 'j.py'}


def test_extra_counters_per_session_and_per_arm(extra_runs):
    _, path = br.arm_dir(extra_runs, 'a')
    rows = {r['task']: r for r in br.session_rows(path)}
    # Over 1,000 output tokens is slow (1,001 counts, 1,000 does not); a call at the budget minus 2 is cut.
    assert rows['t1']['slow_s'] == 42.5 and rows['t1']['cut_calls'] == 1 and rows['t1']['sources'] == 2
    assert rows['t2']['slow_s'] == 9.0 and rows['t2']['cut_calls'] == 0 and rows['t2']['budgets'] == []
    assert rows['t3']['sources'] == 1
    e = br.extra_totals(list(rows.values()))
    assert e == {'slow_s': 17.2, 'empty': 1, 'multi_src': 1, 'cut': 1, 'cut_pct': 20.0, 'budgets': [2048],
                 'calls_per_session': 1.7}


def test_a_label_is_paired_against_each_control_and_compared_with_their_mean_count():
    x = {'t1': True, 't2': False, 't3': True, 't4': False, 't5': True}
    c1 = {'t1': True, 't2': True, 't3': False, 't4': False}
    c2 = {'t1': False, 't2': True, 't3': False, 't4': False, 't5': True}
    r = br.against_controls(x, {'c1': c1, 'c2': c2})
    # t5 is not in c1, so nothing reads it, not even the pairing with c2.
    assert r['paired'] == 4 and r['resolved'] == 2 and r['counts'] == {'c1': 2, 'c2': 1}
    assert r['mean'] == 1.5 and r['difference'] == 0.5 and r['noise'] == [('c1', 'c2', 1)]
    assert r['pairs']['c1']['only_a'] == ['t3'] and r['pairs']['c1']['only_b'] == ['t2']
    assert r['pairs']['c2']['only_a'] == ['t1', 't3'] and r['pairs']['c2']['only_b'] == ['t2']
    assert r['pairs']['c2']['unpaired'] == [] and math.isclose(r['pairs']['c1']['p'], 1.0)
    assert not hasattr(br, 'pair_mean')


def test_main_prints_the_second_table_the_subset_and_the_mean_pairing(extra_runs, tmp_path, capsys):
    subset = tmp_path / 'subset.txt'
    subset.write_text('t1\nt3\n')
    assert br.main(['a', 'b', '--controls', 'c1', 'c2', '--runs-dir', str(extra_runs)]) == 0
    out = capsys.readouterr().out.splitlines()
    head = out.index(next(line for line in out if line.split()[:2] == ['arm', 'long_s']))
    assert out[head].split() == ['arm', 'long_s', 'empty', '2src', 'cut', 'cut_pct', 'budget', 'calls/s']
    assert out[head + 1].split() == ['a', '17.2', '1', '1', '1', '20.0', '2048', '1.7']
    assert out[head + 2].split() == ['b', '0.3', '0', '0', '1', '100.0', '1024', '0.3']
    text = '\n'.join(out)
    assert ('a against the controls on 3 tasks that ran in all: a resolved 1; c1 2, c2 1; mean 1.5; difference '
            '-0.5; control against control: c1 minus c2 +1') in text
    assert '  against c1: b 0, c 1, sign test p 1.000; only a: -; only c1: t3' in text
    assert '  against c2: b 1, c 1, sign test p 1.000; only a: t1; only c2: t3' in text
    assert ('b against the controls on 3 tasks that ran in all: b resolved 2; c1 2, c2 1; mean 1.5; difference '
            '+0.5') in text
    assert '  against c2: b 1, c 0, sign test p 1.000; only b: t2; only c2: -' in text
    assert 'c1 against the controls' not in text and 'per-task mean' not in text
    assert br.main(['a', 'b', '--controls', 'c1', 'c2', '--subset', str(subset), '--runs-dir', str(extra_runs)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith('subset ') and out[0].endswith('2 task ids; every table below holds only those tasks')
    assert next(line for line in out if line.startswith('a ')).split()[:3] == ['a', '2', '1']
    assert 'a against the controls on 2 tasks that ran in all: a resolved 1; c1 2, c2 1' in '\n'.join(out)


def test_one_label_after_controls_is_refused(extra_runs):
    with pytest.raises(SystemExit):
        br.main(['a', '--controls', 'c1', '--runs-dir', str(extra_runs)])
