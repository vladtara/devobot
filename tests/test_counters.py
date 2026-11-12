import json
from pathlib import Path

import pytest

import counters

REPO = Path(__file__).resolve().parent.parent
REAL_RUN = REPO / 'results' / 'kaggle' / '31b-v3-dev40'
SOURCE = {'pkg/mod.py'}
EDIT_ARGS = {'filepath': 'pkg/mod.py', 'old_string': 'a', 'new_string': 'b'}
PATCH = """diff --git a/pkg/mod.py b/pkg/mod.py
--- a/pkg/mod.py
+++ b/pkg/mod.py
@@ -1,1 +1,1 @@
-a
+b
"""
JOINT = "python3 -c 'CHECK' 2>&1 | head -n 20; timeout 30 pytest -q --tb=line tests/test_x.py | tail -n 30"
BUDGET_REFUSAL = {'status': 'error', 'error_type': 'BudgetExceeded', 'error_message': 'tool call budget spent'}


def call(name, args, issue, ret, result=None):
    return {'name': name, 'args': args, 'issue': issue, 'ret': ret, 'result': result or {'status': 'ok'}}


def edit(issue, ret):
    return call('edit_file', EDIT_ARGS, issue, ret)


def read(issue, ret):
    return call('read_file', {'filepath': 'pkg/mod.py'}, issue, ret)


def run(command, issue, ret):
    return call('run_command', {'command': command}, issue, ret)


def submit(issue, ret):
    return call('submit_patch', {}, issue, ret)


def events(calls, extra=()):
    out = [{'type': 'task_prompt', 'ts': 1000.0, 'content': 'task'}, *extra]
    for c in calls:
        out.append({'type': 'tool_call', 'name': c['name'], 'args': c['args'], 'ts': 1000.0 + c['issue'],
                    'usage': None})
        if c['ret'] is not None:
            out.append({'type': 'tool_response', 'name': c['name'], 'result': json.dumps(c['result']),
                        'ts': 1000.0 + c['ret']})
    return sorted(out, key=lambda e: e.get('ts') or 0.0)


ROW = {'id': 't', 'end': 'submit', 'resolved': True, 'agent_s': 100.0, 'no_edit': False, 'compactions': 1,
       'failed_edit_attempts': 2, 'failed_edit_attempts_s': 7.5}


def values(calls, row=None, extra=(), max_calls=40, patch_paths=None):
    paths = {'pkg/mod.py', 'scratch.py'} if patch_paths is None else patch_paths
    return counters.session_values({**ROW, **(row or {})}, events(calls, extra), paths, max_calls)


def test_edit_call_counts_counted_calls_before_the_first_source_edit():
    calls = [read(1, 2), submit(3, 4), call('read_file', {}, 5, 6, BUDGET_REFUSAL), read(7, 8), read(9, 10),
             edit(20, 25), edit(30, 33)]
    out = values(calls)
    # the submit and the refused call are free, so the edit is the 4th counted call and 3 counted calls precede it
    assert out['edit_call'] == 3
    assert out['edit_s'] == 20.0
    assert out['counted_calls'] == 5


def test_fifth_counted_call_gives_edit_call_four():
    out = values([read(1, 2), read(3, 4), read(5, 6), read(7, 8), edit(9, 10)])
    assert out['edit_call'] == 4 and out['edit_s'] == 9.0


def test_no_source_edit_gives_none():
    out = values([read(1, 2), run(JOINT, 3, 4), submit(5, 6)])
    assert out['edit_call'] is None and out['edit_s'] is None
    assert out['after_edit_calls'] is None and out['after_edit_s'] is None and out['verify'] is None


def test_edit_outside_the_patch_is_not_a_source_edit():
    assert values([edit(1, 2)], patch_paths={'other/x.py'})['edit_call'] is None


def test_after_edit_counts_calls_between_the_last_edit_and_the_first_later_submit():
    calls = [edit(10, 12), submit(14, 15), read(20, 22), edit(30, 35), read(40, 41), read(50, 51), submit(60, 61),
             submit(70, 71)]
    out = values(calls)
    # the submit at 14 is before the last edit; the answer to the last edit is at 35 and the submit is issued at 60
    assert out['submits'] == 3
    assert out['after_edit_calls'] == 2
    assert out['after_edit_s'] == 25.0


def test_after_edit_is_none_without_a_submit_after_the_last_edit():
    out = values([submit(1, 2), edit(10, 12), read(20, 22)])
    assert out['after_edit_calls'] is None and out['after_edit_s'] is None
    assert out['submits'] == 1


def test_an_unanswered_edit_is_not_a_source_edit():
    out = values([edit(10, 12), edit(30, None), submit(60, 61)])
    assert out['after_edit_calls'] == 1 and out['after_edit_s'] == 48.0


def test_submit_issued_before_the_last_edit_answers_does_not_count():
    out = values([edit(10, 40), submit(20, 21), submit(50, 51)])
    assert out['after_edit_calls'] == 0 and out['after_edit_s'] == 10.0


def test_verify_joint_for_one_command_that_checks_and_runs_pytest():
    assert values([edit(1, 2), run(JOINT, 3, 4)])['verify'] == 'joint'


def test_verify_separate_single_none():
    check = run("python3 -c 'print(1)'", 3, 4)
    tests = run('pytest -q tests/test_x.py', 5, 6)
    assert values([edit(1, 2), check, tests])['verify'] == 'separate'
    assert values([edit(1, 2), check])['verify'] == 'single'
    assert values([edit(1, 2), tests])['verify'] == 'single'
    assert values([edit(1, 2), read(3, 4), run('git diff', 5, 6)])['verify'] == 'none'


def test_verify_ignores_calls_before_the_first_source_edit():
    assert values([run(JOINT, 1, 2), edit(5, 6)])['verify'] == 'none'
    assert values([run(JOINT, 1, 2), edit(5, 6), run('pytest -q', 7, 8)])['verify'] == 'single'


def test_scripted_edit_after_the_first_edit_is_not_a_check():
    script = "python3 - <<'EOF'\nopen('pkg/mod.py', 'w').write('x')\nEOF"
    assert values([edit(1, 2), run(script, 3, 4)])['verify'] == 'none'


def test_python_dash_m_pytest_is_pytest_and_not_a_check():
    assert values([edit(1, 2), run('python -m pytest -q tests/test_x.py', 3, 4)])['verify'] == 'single'
    out = values([edit(1, 2), run('python3 -m pytest -q tests/test_x.py', 3, 4), run('python3 -c "import pkg"', 5, 6)])
    assert out['verify'] == 'separate'


def test_check_after_wrappers_and_env_words_is_a_check():
    out = values([edit(1, 2), run('cd pkg && FOO=1 timeout 30 python3.12 -c "print(1)"', 3, 4)])
    assert out['verify'] == 'single'
    assert values([edit(1, 2), run('cat python3.txt', 3, 4)])['verify'] == 'none'


def test_refused_command_is_not_a_verification():
    refused = call('run_command', {'command': 'pytest -q'}, 3, 4, BUDGET_REFUSAL)
    assert values([edit(1, 2), refused])['verify'] == 'none'


def test_over_limit_at_the_limit_below_it_and_unanswered():
    calls = [read(10, 20), read(30, 40), read(50, 60), read(70, 80)]
    assert values(calls, max_calls=3)['over_limit_s'] == pytest.approx(100.0 - 60.0)
    assert values(calls, max_calls=4)['over_limit_s'] == pytest.approx(100.0 - 80.0)
    assert values(calls, max_calls=5)['over_limit_s'] is None
    assert values(calls, max_calls=None)['over_limit_s'] is None
    assert values(calls, max_calls=2, row={'agent_s': 30.0})['over_limit_s'] == 0.0
    open_kth = [read(10, 20), read(30, 40), read(50, None)]
    assert values(open_kth, max_calls=3)['over_limit_s'] == 0.0


def test_output_tokens_and_thoughts_against_a_hand_count():
    model = [
        {'type': 'thinking', 'ts': 1001.0, 'content': 'abcde', 'usage': {'prompt_tokens': 10, 'completion_tokens': 30}},
        {'type': 'thinking', 'ts': 1002.0, 'content': 'xy', 'usage': None},
        {'type': 'text', 'ts': 1003.0, 'content': 'hello', 'usage': {'prompt_tokens': 12, 'completion_tokens': 5}},
        {'type': 'text', 'ts': 1004.0, 'content': 'no usage', 'usage': {'prompt_tokens': 0, 'completion_tokens': 99}},
    ]
    out = values([read(5, 6)], extra=model)
    assert out['output_tokens'] == 35
    assert out['thoughts'] == 2 and out['thought_chars'] == 7


def test_stale_submit_needs_a_submit_that_no_later_submit_follows_the_last_edit():
    assert values([submit(1, 2), edit(10, 11)])['stale_submit'] is True
    assert values([edit(10, 11), submit(20, 21)])['stale_submit'] is False
    assert values([edit(5, 6), submit(10, 11), edit(20, 21), submit(30, 31)])['stale_submit'] is False
    assert values([submit(1, 2), edit(5, 6), submit(10, 11)])['stale_submit'] is False
    assert values([edit(10, 11), read(20, 21)])['stale_submit'] is False
    assert values([read(10, 11), submit(20, 21)])['stale_submit'] is False
    assert values([submit(1, 2), edit(10, 11), edit(20, 21)])['stale_submit'] is True


def test_end_comes_from_the_report_row():
    assert values([read(1, 2)], row={'end': 'turn_cap'})['end'] == 'turn_cap'
    assert values([read(1, 2)], row={'end': None})['end'] is None


def test_end_and_stale_counters_count_sessions():
    rows = sessions_of({'end': 'turn_cap', 'stale_submit': True}, {'end': 'time_cap'}, {'end': 'turn_cap'},
                       {'end': None, 'stale_submit': True}, {})
    out = counters.run_counters(rows, None)
    assert out['turn_cap_sessions'] == 2 and out['time_cap_sessions'] == 1 and out['stale_submits'] == 2
    names = list(counters.COUNTERS)
    assert names[names.index('no_submit') + 1:names.index('no_submit') + 5] == [
        'turn_cap_sessions', 'time_cap_sessions', 'stale_submits', 'test_look_sessions']
    assert out['test_look_sessions'] == 0
    assert counters.run_counters(sessions_of({'test_look': True}, {}, {'test_look': True}), None)[
        'test_look_sessions'] == 2


def read_test(issue, ret, path='tests/test_x.py'):
    return call('read_file', {'filepath': path}, issue, ret)


def test_test_look_for_a_test_file_read_before_the_first_source_edit():
    assert values([read_test(1, 2), edit(5, 6)])['test_look'] is True
    assert values([read(1, 2), edit(5, 6), read_test(10, 11)])['test_look'] is False
    assert values([read_test(1, 2), read(3, 4)])['test_look'] is True
    assert values([read(1, 2), edit(5, 6)])['test_look'] is False
    assert values([read_test(1, 2, './tests/test_x.py'), edit(5, 6)])['test_look'] is True
    assert values([read_test(1, 2, '/workspace/pkg/util_test.py'), edit(5, 6)])['test_look'] is True
    assert values([read_test(1, 2, 'pkg/latest.py'), edit(5, 6)])['test_look'] is False


@pytest.mark.parametrize('command, expected', [
    ("sed -n '1,40p' tests/test_x.py", True),
    ("git grep -n 'name' tests/", True),
    ('grep -rn name tests', True),
    ('cat pkg/test_util.py', True),
    ('cat src/pkg/tests/helpers.py', True),
    ('cat ./tests/test_x.py | head', True),
    ('FOO=1 timeout 30 cat tests/test_x.py', True),
    ('timeout 30 pytest -q tests/test_x.py | tail -n 30', False),
    ('ls tests', False),
    ("find tests -name '*x*'", False),
    ('cat pkg/latest.py', False),
    ("git grep -n 'test' pkg/", False),
    ('grep -n --include=tests x pkg/', False),
    ('python3 test_scratch.py', False),
    ('cd pkg && python3.12 tests/test_x.py', False),
    ('grep -v "tests" out.txt', False),
    ("git grep -nF 'append_tokens' tests", True),
    ('grep -r "3104" tests/', True),
    ('grep -rn tests pkg/', False),
    ('rg -e tests src/', False),
    ('rg -e name tests/', True),
    ("cat > test_repro.py <<'EOF'\nprint(1)\nEOF", False),
    ('echo x > tests/test_scratch.py', False),
    ('touch tests/test_x.py', False),
    ('mkdir -p tests', False),
    ('rm tests/test_x.py', False),
    ('cd tests && ls', False),
    ('echo tests', False),
    ('wc -l tests/test_a.py', False),
    ("sed -i 's/a/b/' tests/test_x.py", False),
    ('sed -n -i 1p tests/test_x.py', False),
    ('grep -m 5 tests pkg/', False),
    ('grep -A 3 tests pkg/x.py', False),
    ("grep -rn --include '*.py' tests pkg", False),
    ('grep -rn name . --exclude-dir tests', False),
    ('git -C /workspace grep -n tests pkg/', False),
    ('grep --regexp=name tests/', True),
    ('git --no-pager grep -n name tests/', True),
    ('git -C /workspace grep -n name tests/', True),
    ("git grep -n -e 'name' -- tests", True),
    ('grep -rn "name" --include=\'*.py\' tests', True),
    ("cd /workspace && sed -n '1,60p' tests/test_a.py", True),
    ('cat tests/test_a.py | head -n 40', True),
    ('head -n 30 ./tests/test_a.py', True),
    ('pytest -q tests/test_x.py; cat tests/test_y.py', True),
    ('python3 tests/test_a.py', False),
    ('python3 -m pytest tests/test_a.py', False),
    ('ls tests; cat tests/test_a.py', True),
    ("find tests -name 'test_a*' | xargs cat", False),
    ('egrep -n name tests/test_x.py', True),
])
def test_test_look_for_a_command_that_names_a_test_path(command, expected):
    assert values([run(command, 1, 2), edit(5, 6)])['test_look'] is expected


def test_test_look_ignores_refused_calls():
    refused = call('read_file', {'filepath': 'tests/test_x.py'}, 1, 2, BUDGET_REFUSAL)
    assert values([refused, edit(5, 6)])['test_look'] is False
    refused_command = call('run_command', {'command': 'cat tests/test_x.py'}, 1, 2, BUDGET_REFUSAL)
    assert values([refused_command, edit(5, 6)])['test_look'] is False


def test_report_values_pass_through_and_none_stays_none():
    out = values([read(1, 2)], row={'compactions': None, 'failed_edit_attempts': None, 'no_edit': None})
    assert out['resolved'] is True and out['agent_s'] == 100.0 and out['failed_edit_attempts_s'] == 7.5
    assert out['compactions'] is None and out['failed_edit_attempts'] is None and out['no_edit'] is None


def test_call_without_a_timestamp_is_an_error():
    broken = events([read(1, 2)])
    broken[1]['ts'] = None
    with pytest.raises(counters.CountersError, match='timestamp'):
        counters.session_values(ROW, broken, SOURCE, 40)


def sessions_of(*rows):
    base = {'resolved': False, 'agent_s': None, 'no_edit': False, 'compactions': None, 'failed_edit_attempts': None,
            'failed_edit_attempts_s': None, 'output_tokens': 0, 'thoughts': 0, 'thought_chars': 0, 'counted_calls': 0,
            'edit_call': None, 'edit_s': None, 'submits': 0, 'after_edit_calls': None, 'after_edit_s': None,
            'verify': None, 'over_limit_s': None, 'end': 'submit', 'stale_submit': False,
            'test_look': False}
    return [{**base, 'id': f's{i}', **row} for i, row in enumerate(rows)]


def test_run_counters_follow_their_definitions():
    rows = sessions_of(
        {'resolved': True, 'agent_s': 100.0, 'output_tokens': 10, 'thoughts': 2, 'thought_chars': 20, 'edit_call': 4,
         'edit_s': 40.0, 'submits': 1, 'verify': 'joint', 'compactions': 1, 'failed_edit_attempts': 2,
         'failed_edit_attempts_s': 5.0, 'over_limit_s': 8.0},
        {'agent_s': 200.0, 'output_tokens': 30, 'thoughts': 3, 'thought_chars': 40, 'edit_call': 8, 'edit_s': 80.0,
         'verify': 'single', 'compactions': 3, 'failed_edit_attempts': 1, 'failed_edit_attempts_s': 2.0,
         'no_edit': True, 'after_edit_calls': 6, 'after_edit_s': 30.0},
        {'agent_s': None, 'output_tokens': 20, 'verify': None, 'submits': 2, 'over_limit_s': 0.0})
    out = counters.run_counters(rows, 33.5)
    assert out['tasks'] == 3 and out['resolved'] == 1
    assert out['no_source_edit'] == 1 and out['empty_patch'] == 1 and out['no_submit'] == 1
    assert out['agent_s'] == 150.0 and out['output_tokens'] == 20.0
    assert out['thought_chars'] == pytest.approx(60 / 5)
    assert out['edit_call'] == 6.0 and out['edit_s'] == 60.0
    assert out['after_edit_calls'] == 6.0 and out['after_edit_s'] == 30.0
    assert out['verify_sessions'] == 2 and out['verify_joint'] == 1 and out['verify_joint_share'] == 0.5
    assert out['compactions'] == 2.0
    assert out['failed_edit_attempts'] == 3 and out['failed_edit_attempts_s'] == 7.0
    assert out['over_limit_sessions'] == 2 and out['over_limit_s'] == 4.0
    assert out['tokens_per_s'] == 33.5


def test_run_counters_with_no_value_are_none():
    out = counters.run_counters(sessions_of({}), None)
    assert out['thought_chars'] is None and out['edit_call'] is None and out['verify_joint_share'] is None
    assert out['agent_s'] is None and out['over_limit_s'] is None and out['compactions'] is None
    assert out['failed_edit_attempts'] is None and out['tokens_per_s'] is None
    assert out['tasks'] == 1 and out['no_source_edit'] == 1 and out['over_limit_sessions'] == 0


def by_name(table):
    return {row['counter']: row for row in table}


def test_paired_means_use_only_tasks_where_both_runs_have_the_value():
    base = sessions_of({'edit_call': 2}, {'edit_call': 10}, {'edit_call': None})
    this = sessions_of({'edit_call': 4}, {'edit_call': None}, {'edit_call': 6})
    row = by_name(counters.compare(base, this, 10.0, 10.0, False))['edit_call']
    assert row['n'] == 1 and row['base'] == 2.0 and row['this'] == 4.0
    assert row['diff'] == 2.0 and row['ratio'] == 2.0
    assert by_name(counters.compare(base, this, 10.0, 10.0, False))['tasks']['base'] == 3


def test_pairing_is_by_task_id_when_the_runs_list_tasks_in_another_order():
    def pair(base_values, this_values):
        base = [{**s, 'id': i} for i, s in zip('ab', sessions_of(*({'edit_call': v} for v in base_values)))]
        this = [{**s, 'id': i} for i, s in zip('ba', sessions_of(*({'edit_call': v} for v in this_values)))]
        return by_name(counters.compare(base, this, 10.0, 10.0, False))['edit_call']

    row = pair([1, 9], [7, None])
    assert row['n'] == 1 and row['base'] == 9.0 and row['this'] == 7.0 and row['diff'] == -2.0
    assert pair([1, None], [7, None])['n'] == 0


def test_unpaired_counters_use_all_shared_tasks_and_only_shared_tasks():
    base = sessions_of({'resolved': True, 'agent_s': 100.0}, {'agent_s': 300.0}, {'resolved': True})
    this = sessions_of({'resolved': True, 'agent_s': 50.0}, {'resolved': True, 'agent_s': None}, {})
    this[2]['id'] = 'other'
    table = by_name(counters.compare(base, this, 10.0, 20.0, False))
    assert table['tasks']['base'] == 2 and table['tasks']['this'] == 2
    assert table['resolved']['base'] == 1 and table['resolved']['this'] == 2 and table['resolved']['diff'] == 1
    assert table['agent_s']['base'] == 200.0 and table['agent_s']['this'] == 50.0
    assert table['tokens_per_s']['base'] == 10.0 and table['tokens_per_s']['this'] == 20.0


def test_ratio_is_none_with_a_base_of_zero_or_a_missing_side():
    base = sessions_of({'submits': 1}, {'submits': 1})
    this = sessions_of({}, {'submits': 1})
    table = by_name(counters.compare(base, this, 10.0, 10.0, False))
    assert table['no_submit']['base'] == 0 and table['no_submit']['this'] == 1
    assert table['no_submit']['diff'] == 1 and table['no_submit']['ratio'] is None
    assert table['edit_call']['this'] is None and table['edit_call']['diff'] is None
    assert table['edit_call']['ratio'] is None


def test_scale_seconds_multiplies_this_runs_seconds_by_the_speed_ratio():
    base = sessions_of({'agent_s': 100.0, 'edit_s': 10.0, 'failed_edit_attempts_s': 4.0, 'edit_call': 3})
    this = sessions_of({'agent_s': 100.0, 'edit_s': 20.0, 'failed_edit_attempts_s': 4.0, 'edit_call': 3})
    table = by_name(counters.compare(base, this, 20.0, 30.0, True))
    # the factor is 30 / 20 = 1.5
    assert table['agent_s']['this'] == 150.0 and table['agent_s']['diff'] == 50.0
    assert table['agent_s']['ratio'] == 1.5
    assert table['edit_s']['this'] == 30.0 and table['edit_s']['ratio'] == 3.0
    assert table['failed_edit_attempts_s']['this'] == 6.0
    assert table['edit_call']['this'] == 3.0
    assert table['tokens_per_s']['this'] == 30.0


def test_rule_verdicts_on_value_diff_and_ratio():
    rows = {
        'edit_call': {'base': 4.0, 'this': 6.0, 'diff': 2.0, 'ratio': 1.5},
        'resolved': {'base': 0, 'this': 1, 'diff': 1, 'ratio': None},
        'agent_s': {'base': None, 'this': None, 'diff': None, 'ratio': None},
        'solo': {'base': None, 'this': 3.0, 'diff': None, 'ratio': None},
    }

    def verdict(counter, on, high, low):
        return counters.apply_rule(counters.Rule('a', counter, on, high, low), rows)['verdict']

    assert verdict('edit_call', 'value', 7, 5) == 'PASS'
    assert verdict('edit_call', 'value', 5, None) == 'FAIL'
    assert verdict('edit_call', 'value', None, 6) == 'PASS'
    assert verdict('edit_call', 'diff', 1, None) == 'FAIL'
    assert verdict('edit_call', 'diff', 2, 2) == 'PASS'
    assert verdict('edit_call', 'ratio', None, 1.6) == 'FAIL'
    assert verdict('edit_call', 'ratio', 2, 1) == 'PASS'
    assert verdict('resolved', 'ratio', 2, None) == 'UNKNOWN'
    assert verdict('agent_s', 'value', 2, None) == 'UNKNOWN'
    assert verdict('solo', 'diff', 3, None) == 'UNKNOWN'
    assert verdict('solo', 'ratio', 3, None) == 'UNKNOWN'
    assert verdict('solo', 'value', 3, 3) == 'PASS'


def write_rules(path, rules, **extra):
    path.write_text(json.dumps({'rules': rules, **extra}))
    return path


def test_rules_file_errors(tmp_path):
    good = {'name': 'n', 'counter': 'edit_call', 'on': 'value', 'max': 3}
    for bad in ({**good, 'counter': 'nope'}, {k: v for k, v in good.items() if k != 'max'}, {**good, 'on': 'sum'},
                {**good, 'max': 'x'}, {'counter': 'edit_call', 'on': 'value', 'max': 1}):
        with pytest.raises(counters.CountersError):
            counters.load_rules(write_rules(tmp_path / 'r.json', [bad]))
    (tmp_path / 'r.json').write_text('not json')
    with pytest.raises(counters.CountersError, match='r.json'):
        counters.load_rules(tmp_path / 'r.json')
    with pytest.raises(counters.CountersError, match='missing'):
        counters.load_rules(tmp_path / 'absent.json')
    rules = counters.load_rules(write_rules(tmp_path / 'ok.json', [good, {**good, 'min': 1}], notes='free text'))
    assert [r.name for r in rules] == ['n', 'n'] and rules[0].min is None and rules[1].min == 1


def write_run(root, name, tasks, label=None, calls=10, speed=(100, 2.0), complete=True):
    """tasks: dicts with id, resolved, agent_s, patch (bool), calls (as call())."""
    top = root / name
    results = top / 'output' / 'results'
    (results / 'traces').mkdir(parents=True)
    (results / 'patches').mkdir()
    lines, per_task = [], []
    for k, t in enumerate(tasks):
        lines.append(json.dumps({'instance_id': t['id'], 'resolved': t['resolved'], 'task_index': k,
                                 'agent_patch_size': 10 if t.get('patch', True) else 0, 'duration_seconds': 200.0,
                                 'total_llm_calls': 3, 'tool_calls': len(t['calls'])}))
        per_task.append({'id': t['id'], 'agent_s': t['agent_s'], 'agent_error': t.get('agent_error'),
                         'patch_submitted': True})
        steps = [{'step_id': 1, 'source': 'user', 'message': 'task',
                  'extra': {'event_type': 'task_prompt', 'timestamp': 1000.0}}]
        for i, c in enumerate(t['calls'], start=2):
            step = {'step_id': i, 'source': 'agent', 'tool_calls': [
                {'function_name': c['name'], 'arguments': c['args'], 'extra': {'timestamp': 1000.0 + c['issue']}}]}
            if c['ret'] is not None:
                step['observation'] = {'content': json.dumps(c['result']),
                                       'extra': {'tool_name': c['name'], 'timestamp': 1000.0 + c['ret']}}
            steps.append(step)
        (results / 'traces' / f'trace_{t["id"]}.json').write_text(json.dumps({'steps': steps}))
        (results / 'patches' / f'{t["id"]}.patch').write_text(PATCH)
    (results / 'task_results.jsonl').write_text('\n'.join(lines) + '\n')
    if complete:
        meta = {'label': label or name, 'run_cfg': {'concurrency': 1, 'task_ids': [t['id'] for t in tasks]},
                'vllm_startup_s': 10.0, 'budgets': {'max_tool_calls': calls, 'max_time_minutes': 7.0},
                'recording': {'agent_hook': True}, 'per_task': per_task}
        (results / 'run_meta.json').write_text(json.dumps(meta))
    tokens, latency = speed
    (results / 'llm_calls.json').write_text(json.dumps([{'completion_tokens': tokens, 'latency_s': latency}]))
    return top


def three_tasks(shift=0.0):
    return [
        {'id': 'a', 'resolved': True, 'agent_s': 100.0,
         'calls': [read(5, 8), edit(20 + shift, 25 + shift), run(JOINT, 30, 35), submit(40, 41)]},
        {'id': 'b', 'resolved': False, 'agent_s': 60.0, 'patch': False, 'calls': [read(5, 8)]},
        {'id': 'c', 'resolved': True, 'agent_s': 90.0, 'calls': [edit(10, 15), read(30, 35), submit(50, 51)]},
    ]


def test_cli_prints_header_and_table_for_one_run(tmp_path, capsys):
    top = write_run(tmp_path, 'one', three_tasks())
    assert counters.main([str(top)]) == 0
    out = capsys.readouterr().out
    assert 'one' in out and 'healthy' in out and '3 tasks' in out and '50' in out
    row = next(line for line in out.splitlines() if line.startswith('edit_call'))
    # sessions a and c edit at counted calls 1 and 0
    assert row.split()[-1] == '0.50'
    assert next(line for line in out.splitlines() if line.startswith('no_source_edit')).split()[-1] == '1'


def test_cli_accepts_the_output_directory_too(tmp_path, capsys):
    top = write_run(tmp_path, 'one', three_tasks())
    assert counters.main([str(top / 'output')]) == 0
    assert 'edit_call' in capsys.readouterr().out


def test_cli_compares_with_a_base_on_shared_tasks_and_names_the_others(tmp_path, capsys):
    base = write_run(tmp_path, 'base', three_tasks()[:2])
    this = write_run(tmp_path, 'this', three_tasks()[1:])
    assert counters.main([str(this), '--base', str(base)]) == 0
    out = capsys.readouterr().out
    assert '1 tasks' in out
    assert 'only in this run: c' in out and 'only in base: a' in out


def test_tasks_file_restricts_both_runs_and_missing_ids_are_errors(tmp_path, capsys):
    base = write_run(tmp_path, 'base', three_tasks())
    this = write_run(tmp_path, 'this', three_tasks()[:2])
    ids = tmp_path / 'ids.txt'
    ids.write_text('a b\n')
    assert counters.main([str(this), '--base', str(base), '--tasks', str(ids)]) == 0
    assert '2 tasks' in capsys.readouterr().out
    ids.write_text('a c\n')
    assert counters.main([str(this), '--base', str(base), '--tasks', str(ids)]) != 0
    err = capsys.readouterr().err
    assert err.count('\n') == 1 and 'c' in err and 'Traceback' not in err
    ids.write_text('a c\n')
    assert counters.main([str(base), '--base', str(this), '--tasks', str(ids)]) != 0
    assert counters.main([str(this), '--tasks', str(ids)]) != 0
    capsys.readouterr()
    assert counters.main([str(this), '--tasks', str(tmp_path / 'absent.txt')]) != 0
    assert capsys.readouterr().err.count('\n') == 1


def test_missing_run_directory_is_a_one_line_error(tmp_path, capsys):
    assert counters.main([str(tmp_path / 'nope')]) != 0
    err = capsys.readouterr().err
    assert err.count('\n') == 1 and 'nope' in err
    assert counters.main([str(tmp_path)]) != 0
    assert capsys.readouterr().err.count('\n') == 1


def test_json_inside_a_run_directory_is_refused(tmp_path, capsys):
    top = write_run(tmp_path, 'one', three_tasks())
    other = write_run(tmp_path, 'two', three_tasks())
    for dest in (top / 'out.json', top / 'output' / 'results' / 'out.json'):
        assert counters.main([str(top), '--json', str(dest)]) != 0
        assert 'inside' in capsys.readouterr().err
        assert not dest.exists()
    assert counters.main([str(top), '--base', str(other), '--json', str(other / 'output' / 'x.json')]) != 0
    assert counters.main([str(top / 'output'), '--json', str(top / 'x.json')]) != 0
    assert not (other / 'output' / 'x.json').exists()


def test_json_output_holds_counters_comparison_rules_and_sessions(tmp_path):
    base = write_run(tmp_path, 'base', three_tasks())
    this = write_run(tmp_path, 'this', three_tasks(shift=5.0), speed=(100, 1.0))
    rules = write_rules(tmp_path / 'rules.json', [{'name': 'edit later', 'counter': 'edit_s', 'on': 'diff', 'min': 1}])
    dest = tmp_path / 'out' / 'c.json'
    dest.parent.mkdir()
    assert counters.main([str(this), '--base', str(base), '--rules', str(rules), '--json', str(dest)]) == 0
    data = json.loads(dest.read_text())
    assert {'counters', 'base_counters', 'comparison', 'rules', 'sessions', 'base_sessions'} <= set(data)
    assert [s['id'] for s in data['sessions']] == ['a', 'b', 'c']
    assert data['rules'][0]['verdict'] == 'PASS'
    assert any(r['counter'] == 'edit_s' for r in data['comparison'])


def test_rules_block_prints_one_line_each_and_a_count_line(tmp_path, capsys):
    base = write_run(tmp_path, 'base', three_tasks())
    this = write_run(tmp_path, 'this', three_tasks(shift=5.0))
    rules = write_rules(tmp_path / 'rules.json', [
        {'name': 'late edit', 'counter': 'edit_s', 'on': 'diff', 'min': 1},
        {'name': 'few unsubmitted', 'counter': 'no_submit', 'on': 'value', 'max': 0},
        {'name': 'no after edit', 'counter': 'agent_s', 'on': 'ratio', 'max': 0.5},
        {'name': 'thoughts', 'counter': 'thought_chars', 'on': 'value', 'max': 1}], notes='x')
    assert counters.main([str(this), '--base', str(base), '--rules', str(rules)]) == 0
    lines = capsys.readouterr().out.splitlines()
    shown = [line for line in lines if line.startswith(('late edit', 'few unsubmitted', 'no after edit', 'thoughts'))]
    assert [line.split()[-1] for line in shown] == ['PASS', 'FAIL', 'FAIL', 'UNKNOWN']
    assert lines[-1] == 'PASS 1, FAIL 2, UNKNOWN 1'


def test_unknown_counter_in_a_rule_is_a_one_line_error(tmp_path, capsys):
    top = write_run(tmp_path, 'one', three_tasks())
    rules = write_rules(tmp_path / 'rules.json', [{'name': 'x', 'counter': 'bogus', 'on': 'value', 'max': 1}])
    assert counters.main([str(top), '--rules', str(rules)]) != 0
    err = capsys.readouterr().err
    assert err.count('\n') == 1 and 'bogus' in err
    rules = write_rules(tmp_path / 'rules.json', [{'name': 'x', 'counter': 'tasks', 'on': 'value'}])
    assert counters.main([str(top), '--rules', str(rules)]) != 0


def test_unhealthy_run_prints_the_table_but_not_the_rules(tmp_path, capsys):
    top = write_run(tmp_path, 'sick', three_tasks(), complete=False)
    rules = write_rules(tmp_path / 'rules.json', [{'name': 'x', 'counter': 'tasks', 'on': 'value', 'max': 5}])
    assert counters.main([str(top), '--rules', str(rules)]) != 0
    out = capsys.readouterr().out
    assert 'edit_call' in out and 'rules not applied: sick is not healthy' in out
    assert 'PASS' not in out


def test_unhealthy_base_stops_the_rules_too(tmp_path, capsys):
    base = write_run(tmp_path, 'sickbase', three_tasks(), complete=False)
    this = write_run(tmp_path, 'fine', three_tasks())
    rules = write_rules(tmp_path / 'rules.json', [{'name': 'x', 'counter': 'tasks', 'on': 'value', 'max': 5}])
    assert counters.main([str(this), '--base', str(base), '--rules', str(rules)]) != 0
    assert 'rules not applied: sickbase is not healthy' in capsys.readouterr().out


def test_scale_seconds_from_the_command_line_and_its_errors(tmp_path, capsys):
    base = write_run(tmp_path, 'base', three_tasks(), speed=(100, 4.0))
    this = write_run(tmp_path, 'this', three_tasks(), speed=(100, 2.0))
    assert counters.main([str(this), '--base', str(base), '--scale-seconds']) == 0
    out = capsys.readouterr().out
    assert 'scaled' in out and '2' in out
    agent = next(line for line in out.splitlines() if line.startswith('agent_s'))
    # this run is twice as fast, so its 83.33 s mean becomes 166.67 s against the base's 83.33 s
    assert agent.split()[-1] == '2.000'
    assert counters.main([str(this), '--scale-seconds']) != 0
    assert capsys.readouterr().err.count('\n') == 1
    mute = write_run(tmp_path, 'mute', three_tasks())
    (mute / 'output' / 'results' / 'llm_calls.json').write_text('[]')
    assert counters.main([str(this), '--base', str(mute), '--scale-seconds']) != 0
    assert capsys.readouterr().err.count('\n') == 1


@pytest.mark.skipif(not (REAL_RUN / 'output').is_dir(), reason='results/ is not in git')
def test_real_run_regression_on_the_mechanism_tasks():
    ids = (REPO / 'data' / 'dev_mech12.txt').read_text().split()
    run = counters.load_run(REAL_RUN, ids)
    out = counters.run_counters(run.sessions, run.tokens_per_s)
    assert run.health == 'healthy'
    assert out['tasks'] == 12 and out['resolved'] == 11
    assert sum(s['thoughts'] for s in run.sessions) == 341
    assert round(out['thought_chars'], 1) == 430.6
    assert out['over_limit_sessions'] == 1
    assert out['failed_edit_attempts'] == 32
    # read by hand from the trace: calls 1 to 14 are counted, the 6th is the first and last source edit, answered at
    # 74.5 s, and the submit is issued at 123.5 s with calls 7 to 14 between
    mid = next(s for s in run.sessions if s['id'] == 'rich_3894')
    assert (mid['counted_calls'], mid['edit_call'], mid['after_edit_calls'], mid['verify']) == (14, 5, 8, 'separate')
    assert mid['edit_s'] == pytest.approx(74.5, abs=0.05) and mid['after_edit_s'] == pytest.approx(49.0, abs=0.05)
    assert (mid['thoughts'], mid['thought_chars'], mid['over_limit_s']) == (16, 8972, None)
    # the 40th counted call answers at 241.7 s and the session lasts 286.9 s
    late = next(s for s in run.sessions if s['id'] == 'rich_3676')
    assert late['counted_calls'] == 40 and late['over_limit_s'] == pytest.approx(45.2, abs=0.05)


def test_cli_pairs_by_task_id_when_the_task_order_differs(tmp_path, capsys):
    tasks = [
        {'id': 'a', 'resolved': True, 'agent_s': 100.0, 'calls': [edit(10, 11)]},
        {'id': 'b', 'resolved': True, 'agent_s': 100.0, 'calls': [read(1, 2), read(3, 4), read(5, 6), edit(10, 11)]},
    ]
    other = [dict(tasks[1]), {**tasks[0], 'calls': [read(1, 2)]}]
    base = write_run(tmp_path, 'base', tasks)
    this = write_run(tmp_path, 'this', other)
    assert counters.main([str(this), '--base', str(base)]) == 0
    row = next(line for line in capsys.readouterr().out.splitlines() if line.startswith('edit_call')).split()
    # a has no source edit in this run, so only b is paired: 3 against 3
    assert row[1:] == ['1', '3.00', '3.00', '0.00', '1.000']


def capped_tasks():
    stale = [submit(1, 2), edit(10, 11), read(20, 21)]
    return [
        {'id': 'a', 'resolved': False, 'agent_s': 100.0, 'calls': stale,
         'agent_error': 'Agent exceeded turns budget: 60'},
        {'id': 'b', 'resolved': False, 'agent_s': 100.0, 'calls': [edit(5, 6), submit(10, 11)],
         'agent_error': 'Agent exceeded session timeout'},
        {'id': 'c', 'resolved': True, 'agent_s': 100.0, 'calls': [edit(5, 6), submit(10, 11)]},
    ]


def test_cli_counts_turn_cap_time_cap_and_stale_submits_from_synthetic_runs(tmp_path, capsys):
    top = write_run(tmp_path, 'capped', capped_tasks())
    assert counters.main([str(top)]) == 0
    rows = {line.split()[0]: line.split()[-1] for line in capsys.readouterr().out.splitlines()[2:]}
    assert (rows['turn_cap_sessions'], rows['time_cap_sessions'], rows['stale_submits']) == ('1', '1', '1')


def test_rule_on_stale_submits_passes_and_fails(tmp_path, capsys):
    rule = write_rules(tmp_path / 'r.json', [{'name': 'no stale', 'counter': 'stale_submits', 'on': 'value', 'max': 0}])
    clean = write_run(tmp_path, 'clean', three_tasks())
    assert counters.main([str(clean), '--rules', str(rule)]) == 0
    assert 'PASS 1, FAIL 0, UNKNOWN 0' in capsys.readouterr().out
    stale = write_run(tmp_path, 'stale', capped_tasks())
    assert counters.main([str(stale), '--rules', str(rule)]) == 0
    assert 'PASS 0, FAIL 1, UNKNOWN 0' in capsys.readouterr().out


@pytest.mark.skipif(not (REAL_RUN / 'output').is_dir(), reason='results/ is not in git')
def test_real_run_end_classes_and_stale_submits_over_all_tasks():
    run = counters.load_run(REAL_RUN)
    out = counters.run_counters(run.sessions, run.tokens_per_s)
    assert out['tasks'] == 40
    assert out['stale_submits'] == 0 and out['turn_cap_sessions'] == 0
    # the report's own end classes for this run: 33 submit and 7 time_cap
    assert out['time_cap_sessions'] == 7


def test_rule_on_test_look_sessions_with_a_minimum(tmp_path, capsys):
    rule = write_rules(tmp_path / 'r.json', [{'name': 'looks', 'counter': 'test_look_sessions', 'on': 'value',
                                              'min': 1}])
    looking = [{'id': 'a', 'resolved': True, 'agent_s': 50.0, 'calls': [read_test(1, 2), edit(5, 6), submit(7, 8)]}]
    assert counters.main([str(write_run(tmp_path, 'looks', looking)), '--rules', str(rule)]) == 0
    assert 'PASS 1, FAIL 0, UNKNOWN 0' in capsys.readouterr().out
    assert counters.main([str(write_run(tmp_path, 'blind', three_tasks())), '--rules', str(rule)]) == 0
    assert 'PASS 0, FAIL 1, UNKNOWN 0' in capsys.readouterr().out


@pytest.mark.skipif(not (REAL_RUN / 'output').is_dir(), reason='results/ is not in git')
def test_real_run_test_look_sessions_on_the_two_dev_lists():
    def looking(name):
        ids = (REPO / 'data' / name).read_text().split()
        return {s['id'] for s in counters.load_run(REAL_RUN, ids).sessions if s['test_look']}

    assert looking('dev_mech12.txt') == set()
    # rich_3471 greps tests/ at its 4th call, 12 calls before its first source edit; rich_3894 opens nothing under a
    # test path before its first edit (its find tests and pytest calls come after it)
    fail = looking('dev_fail18.txt')
    assert fail == {'rich_3471', 'rich_3105'}
