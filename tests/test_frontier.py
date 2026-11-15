import json
import math
import re
import statistics
from pathlib import Path

import pytest

import frontier
import timing

REAL_RUN = Path(__file__).resolve().parent.parent / 'results' / 'kaggle' / '31b-v3-dev40' / 'output'

PATCH = """diff --git a/pkg/mod.py b/pkg/mod.py
--- a/pkg/mod.py
+++ b/pkg/mod.py
@@ -1,1 +1,1 @@
-a
+b
"""


def task(tid='t', resolved=True, agent_s=300.0, duration_s=310.0, responses=(), edit=None, model_times=()):
    last = frontier.Edit(issue=edit[0], rank=edit[1]) if edit else None
    return frontier.Task(tid, resolved, agent_s, duration_s, list(responses), sorted(model_times), last)


def cell(tasks, cap=5.0, calls=10, factor=1.0, startup=0.0, **kw):
    return frontier.replay(tasks, startup, cap, calls, factor, **kw)


def ten_calls(step=20.0):
    return [step * i for i in range(1, 11)]


def test_call_limit_cuts_only_when_more_calls_than_limit():
    t = task(agent_s=300.0, duration_s=310.0, responses=ten_calls(), resolved=False)
    assert cell([t, t], cap=10, calls=10).mean_s == pytest.approx(310.0)
    # n = 10 > K = 4: the session ends when the 4th counted call answers, at 80 s
    assert cell([t, t], cap=10, calls=4).mean_s == pytest.approx(10.0 + 80.0)


def test_kept_needs_last_edit_within_call_limit_and_cap():
    base = dict(agent_s=300.0, duration_s=310.0, responses=ten_calls())
    inside = task('a', edit=(50.0, 3), **base)
    late_call = task('b', edit=(100.0, 8), **base)
    late_time = task('c', edit=(130.0, 6), **base)
    no_edit = task('d', **base)
    unresolved = task('e', resolved=False, edit=(50.0, 3), **base)
    out = cell([inside, late_call, late_time, no_edit, unresolved], cap=2.0, calls=7)
    assert out.kept == 1
    lost = {x['id']: x for x in out.lost}
    assert set(lost) == {'b', 'c', 'd'}
    assert lost['b']['cut_by'] == 'calls'
    assert lost['c']['cut_by'] == 'time'
    assert lost['b']['last_edit_call'] == 8 and lost['b']['last_edit_s'] == 100.0
    assert lost['d']['cut_by'] == 'no edit' and lost['d']['last_edit_s'] is None
    both = task('e', edit=(150.0, 8), **base)
    assert cell([both, inside], cap=2.0, calls=7).lost[0]['cut_by'] == 'time+calls'


def test_kept_ids_are_the_resolved_tasks_the_cell_did_not_lose():
    base = dict(agent_s=300.0, duration_s=310.0, responses=ten_calls())
    tasks = [task('a', edit=(50.0, 3), **base), task('b', edit=(100.0, 8), **base),
             task('c', edit=(130.0, 6), **base), task('d', resolved=False, edit=(50.0, 3), **base)]
    out = cell(tasks, cap=2.0, calls=7)
    assert frontier.kept_ids(tasks, out) == {'a'} and len(frontier.kept_ids(tasks, out)) == out.kept
    full = cell(tasks, cap=5.0, calls=10)
    assert frontier.kept_ids(tasks, full) == {'a', 'b', 'c'} == {t.id for t in tasks if t.resolved}


def test_edit_at_the_cap_is_not_kept():
    t = task(edit=(120.0, 3), responses=ten_calls())
    assert cell([t, t], cap=2.0, calls=10).kept == 0


def test_time_cap_share_and_call_cap_share():
    by_calls = task('a', agent_s=300.0, responses=ten_calls())
    by_time = task('b', agent_s=300.0, responses=[25.0 * i for i in range(1, 11)])
    neither = task('c', agent_s=60.0, responses=[20.0, 40.0, 60.0])
    out = cell([by_calls, by_time, neither], cap=2.0, calls=5)
    # a ends at its 5th answer, 100 s, before the 120 s cap; b is cut by the cap at 120 s, before its 5th answer at 125 s
    assert out.call_share == pytest.approx(1 / 3)
    assert out.time_share == pytest.approx(1 / 3)


def test_extra_turn_adds_time_to_the_next_model_event():
    t = task(agent_s=300.0, duration_s=310.0, responses=ten_calls(), model_times=[70.0, 90.0, 95.0])
    assert cell([t, t], cap=10, calls=4).mean_s == pytest.approx(10.0 + 80.0)
    assert cell([t, t], cap=10, calls=4, extra_turn=True).mean_s == pytest.approx(10.0 + 90.0)


def test_extra_turn_is_zero_when_no_model_event_follows():
    t = task(agent_s=300.0, duration_s=310.0, responses=ten_calls(), model_times=[10.0])
    assert cell([t, t], cap=10, calls=4, extra_turn=True).mean_s == pytest.approx(10.0 + 80.0)


def test_projection_matches_hand_computation():
    a = task('a', agent_s=100.0, duration_s=120.0)
    b = task('b', agent_s=200.0, duration_s=230.0)
    out = cell([a, b], cap=10, calls=10, factor=1.5, startup=400.0)
    mean, sd = (120.0 + 230.0) / 2, statistics.stdev([120.0, 230.0])
    expected = (400.0 + timing.HIDDEN_TASKS * 1.5 * mean + 3 * sd * math.sqrt(timing.HIDDEN_TASKS)) / 3600
    assert out.projected_h == pytest.approx(expected)
    assert out.mean_s == pytest.approx(mean)
    assert out.sd_s == pytest.approx(sd)
    assert out.under_limit == (expected < timing.PROJECTION_LIMIT_H)
    assert cell([a, b], cap=10, calls=10, factor=1.5, startup=400.0, limit_h=expected).under_limit is False


def test_frontier_picks_the_lowest_projection_for_each_kept_count():
    def c(kept, proj, under=True):
        return frontier.Cell(3.0, 16, kept, 1.0, 1.0, 0.0, 0.0, proj, under, [])
    cells = [c(5, 9.0), c(5, 8.0), c(7, 12.0, False), c(6, 10.0), c(6, 10.5, False)]
    assert [(x.kept, x.projected_h) for x in frontier.frontier(cells)] == [(6, 10.0), (5, 8.0)]


def write_run(root: Path, tasks: list[dict], cap=5.0, calls=10, patches=True) -> Path:
    out = root / 'run' / 'output'
    (out / 'results' / 'traces').mkdir(parents=True)
    (out / 'results' / 'patches').mkdir()
    rows = []
    for t in tasks:
        rows.append({'id': t['id'], 'resolved': t['resolved'], 'agent_s': t['agent_s'], 'duration_s': t['duration_s']})
        steps = [{'step_id': 1, 'source': 'user', 'message': 'task',
                  'extra': {'event_type': 'task_prompt', 'timestamp': 1000.0}}]
        for k, (name, args, issue, ret) in enumerate(t['calls'], start=2):
            step = {'step_id': k, 'source': 'agent',
                    'tool_calls': [{'function_name': name, 'arguments': args, 'extra': {'timestamp': 1000.0 + issue}}]}
            if ret is not None:
                step['observation'] = {'content': json.dumps({'status': 'ok'}),
                                       'extra': {'tool_name': name, 'timestamp': 1000.0 + ret}}
            steps.append(step)
        (out / 'results' / 'traces' / f'trace_{t["id"]}.json').write_text(json.dumps({'steps': steps}))
        if patches:
            (out / 'results' / 'patches' / f'{t["id"]}.patch').write_text(PATCH)
    (out / 'report.json').write_text(json.dumps({'tasks': rows}))
    meta = {'label': 'synthetic', 'vllm_startup_s': 100.0, 'pre_vllm_s': 20.0,
            'budgets': {'max_time_minutes': cap, 'max_tool_calls': calls}}
    (out / 'timing_meta.json').write_text(json.dumps(meta))
    return out


def edit_call(issue, ret):
    return ('edit_file', {'filepath': 'pkg/mod.py', 'old_string': 'a', 'new_string': 'b'}, issue, ret)


def read_call(issue, ret):
    return ('read_file', {'filepath': 'pkg/mod.py'}, issue, ret)


def good_tasks():
    return [
        {'id': 'a', 'resolved': True, 'agent_s': 60.0, 'duration_s': 80.0,
         'calls': [read_call(5, 8), edit_call(20, 25), read_call(40, 44)]},
        {'id': 'b', 'resolved': False, 'agent_s': 50.0, 'duration_s': 70.0, 'calls': [read_call(5, 8)]},
        {'id': 'c', 'resolved': True, 'agent_s': 90.0, 'duration_s': 100.0,
         'calls': [edit_call(10, 15), read_call(30, 35)]},
    ]


def test_load_run_finds_the_last_source_edit_and_counts_calls(tmp_path):
    run = frontier.load_run(write_run(tmp_path, good_tasks()))
    a = next(t for t in run.tasks if t.id == 'a')
    assert a.responses == [8.0, 25.0, 44.0]
    assert a.last_edit == frontier.Edit(issue=20.0, rank=2)
    assert run.startup_s == 120.0 and run.label == 'synthetic' and run.cap_min == 5.0 and run.max_calls == 10


def test_self_check_passes_on_a_consistent_run(tmp_path, capsys):
    out = write_run(tmp_path, good_tasks())
    code = frontier.main([str(out), '--hidden-factor', '1.2', '--caps', '1,5', '--calls', '2,10'])
    text = capsys.readouterr().out
    assert code == 0
    assert 'self-check: ok' in text
    assert 'hidden factor 1.2' in text


def test_self_check_fails_and_names_a_resolved_task_without_an_edit(tmp_path, capsys):
    tasks = good_tasks()
    tasks[2]['calls'] = [read_call(10, 15), read_call(30, 35)]
    code = frontier.main([str(write_run(tmp_path, tasks)), '--hidden-factor', '1.2'])
    captured = capsys.readouterr()
    assert code != 0
    assert 'resolved with no detected source edit: c' in captured.err
    assert 'self-check' in captured.err
    assert '| C' not in captured.out and 'frontier' not in captured.out


def test_json_inside_the_run_directory_is_refused(tmp_path, capsys):
    out = write_run(tmp_path, good_tasks())
    code = frontier.main([str(out), '--hidden-factor', '1.2', '--json', str(out / 'results' / 'cells.json')])
    err = capsys.readouterr().err
    assert code != 0 and err.count('\n') == 1 and 'inside' in err
    assert not (out / 'results' / 'cells.json').exists()


def test_json_output_lists_cells_and_lost_tasks(tmp_path):
    out = write_run(tmp_path, good_tasks())
    dest = tmp_path / 'cells.json'
    assert frontier.main([str(out), '--hidden-factor', '1.2', '--caps', '5', '--calls', '1,10', '--json', str(dest)]) == 0
    cells = json.loads(dest.read_text())['cells']
    assert [(c['cap_min'], c['calls']) for c in cells] == [(5.0, 1), (5.0, 10)]
    lost = {x['id']: x for x in cells[0]['lost']}
    assert lost['a']['cut_by'] == 'calls' and lost['a']['last_edit_call'] == 2 and lost['a']['last_edit_s'] == 20.0
    assert cells[1]['lost'] == []


def test_missing_run_directory_gives_one_line_error(tmp_path, capsys):
    code = frontier.main([str(tmp_path / 'nope')])
    err = capsys.readouterr().err
    assert code != 0 and err.count('\n') == 1 and 'Traceback' not in err


@pytest.mark.parametrize('flag, value', [('--caps', '3,0'), ('--caps', 'x'), ('--calls', '16,-4'), ('--calls', '2.5'),
                                        ('--caps', 'nan'), ('--hidden-factor', '0')])
def test_bad_numbers_give_one_line_error(tmp_path, capsys, flag, value):
    out = write_run(tmp_path, good_tasks())
    code = frontier.main([str(out), flag, value, '--hidden-factor', '1.2'] if flag != '--hidden-factor'
                         else [str(out), flag, value])
    err = capsys.readouterr().err
    assert code != 0 and err.count('\n') == 1


def test_unreadable_report_gives_one_line_error(tmp_path, capsys):
    out = write_run(tmp_path, good_tasks())
    (out / 'report.json').write_text('{not json')
    code = frontier.main([str(out), '--hidden-factor', '1.2'])
    err = capsys.readouterr().err
    assert code != 0 and err.count('\n') == 1


def test_default_grids_include_the_measured_values():
    assert frontier.default_caps(7.0)[-1] == 7.0 and frontier.default_caps(7.0)[0] == 3.0
    assert frontier.default_caps(4.2) == [3.0, 3.5, 3.75, 4.0, 4.2]
    assert frontier.default_calls(40) == [16, 20, 24, 28, 32, 36, 40]
    assert frontier.default_calls(30)[-1] == 30 and frontier.default_calls(10) == [10]


@pytest.mark.skipif(not REAL_RUN.is_dir(), reason='the real dev run is not on this machine')
def test_regression_on_the_real_v3_run():
    run = frontier.load_run(REAL_RUN)

    def at(cap, calls):
        return frontier.replay(run.tasks, run.startup_s, cap, calls, 1.44)

    full = at(7.0, 40)
    assert full.kept == 22 and round(full.mean_s, 2) == 287.26
    c = at(4.5, 40)
    assert c.kept == 18 and round(c.mean_s, 2) == 233.62 and round(c.sd_s, 2) == 91.48
    c = at(5.0, 24)
    assert c.kept == 18 and round(c.projected_h, 2) == 10.97
    c = at(3.75, 24)
    assert c.kept == 16 and round(c.mean_s, 1) == 186.7


def test_self_check_fails_when_the_replay_mean_differs_from_duration(tmp_path, capsys):
    tasks = good_tasks()
    # 400 s of agent time under a 300 s cap: the replay clips it, the real duration_s does not
    tasks[1].update(agent_s=400.0, duration_s=420.0)
    code = frontier.main([str(write_run(tmp_path, tasks)), '--hidden-factor', '1.2'])
    captured = capsys.readouterr()
    assert code != 0
    assert 'replay mean' in captured.err and 'resolved' not in captured.err
    assert '| C' not in captured.out and 'frontier' not in captured.out


def test_no_cell_under_the_limit_is_said_and_exits_zero(tmp_path, capsys):
    out = write_run(tmp_path, good_tasks())
    code = frontier.main([str(out), '--hidden-factor', '1.2', '--limit-h', '0.001'])
    assert code == 0
    assert 'frontier: no cell is under the limit' in capsys.readouterr().out


@pytest.mark.parametrize('flag, value', [('--hidden-factor', '1,2'), ('--limit-h', '10,11')])
def test_single_value_flags_refuse_a_list(tmp_path, capsys, flag, value):
    out = write_run(tmp_path, good_tasks())
    args = [str(out), '--hidden-factor', '1.2', flag, value] if flag != '--hidden-factor' else [str(out), flag, value]
    assert frontier.main(args) == 2
    err = capsys.readouterr().err
    assert err.count('\n') == 1 and flag in err


@pytest.mark.parametrize('flag, value, named', [('--caps', '9', '5'), ('--calls', '50', '10')])
def test_limits_above_the_measured_ones_are_refused(tmp_path, capsys, flag, value, named):
    out = write_run(tmp_path, good_tasks(), cap=5.0, calls=10)
    assert frontier.main([str(out), '--hidden-factor', '1.2', flag, value]) == 2
    captured = capsys.readouterr()
    assert captured.err.count('\n') == 1 and f'measured at, {named} ' in captured.err and flag in captured.err
    assert captured.out == ''


def test_counted_calls_are_ordered_by_issue_time(tmp_path):
    tasks = good_tasks()
    tasks[0]['calls'] = [read_call(40, 44), read_call(5, 8), edit_call(20, 25)]
    a = next(t for t in frontier.load_run(write_run(tmp_path, tasks)).tasks if t.id == 'a')
    assert a.responses == [8.0, 25.0, 44.0]
    assert a.last_edit == frontier.Edit(issue=20.0, rank=2)


def test_a_counted_call_without_a_response_does_not_end_a_replayed_session(tmp_path):
    tasks = good_tasks()
    tasks[0]['calls'] = [read_call(5, 8), ('run_command', {'command': 'ls'}, 10, None), edit_call(20, 25)]
    run = frontier.load_run(write_run(tmp_path, tasks))
    a = next(t for t in run.tasks if t.id == 'a')
    assert a.responses == [8.0, math.inf, 25.0]
    # K = 2 reaches the unanswered call: no response time to end at, so the session runs to its real end
    out = frontier.replay([a, a], 0.0, 5.0, 2, 1.0)
    assert out.mean_s == pytest.approx(80.0) and out.call_share == 0.0


PATCH_PATHS = {'pkg/mod.py', 'repro.py', 'tests/data.txt', 'pkg/test_mod.py'}


def tool(name, args, ok=True, result=None):
    return {'name': name, 'args': args, 'ok': ok, 'result': result if result is not None else {'status': 'ok'}}


def write_to(path, name='write_file', ok=True):
    return tool(name, {'filepath': path}, ok)


def shell(command, ok=True):
    return tool('run_command', {'command': command}, ok)


SCRIPT = "python3 - <<'EOF'\nopen('pkg/mod.py', 'w').write('x')\nEOF"

SOURCE_EDIT_CASES = [
    (write_to('pkg/mod.py'), True),
    (write_to('/workspace/pkg/mod.py', 'edit_file'), True),
    (write_to('pkg/mod.py', ok=False), False),
    (write_to('repro.py'), False),
    (write_to('tests/data.txt'), False),
    (write_to('pkg/test_mod.py'), False),
    (write_to('pkg/other.py'), False),
    (shell("sed -i 's/a/b/' pkg/mod.py"), True),
    (shell('echo x > pkg/mod.py'), True),
    (shell('echo x >> /workspace/pkg/mod.py'), True),
    (shell("sed -i 's/a/b/' pkg/other.py"), False),
    (shell("sed -i 's/a/b/' pkg/mod.py", ok=False), False),
    (shell('cat pkg/mod.py'), False),
    (tool('read_file', {'filepath': 'pkg/mod.py'}), False),
]


@pytest.mark.parametrize('call, expected', SOURCE_EDIT_CASES)
def test_source_edit_decision_table(call, expected):
    assert frontier.is_source_edit(call, frontier.source_paths(PATCH_PATHS)) is expected


def test_source_paths_keep_only_non_root_unprotected_non_test_paths():
    assert frontier.source_paths(PATCH_PATHS) == {'pkg/mod.py'}


CREATED_PATCH = """diff --git a/semver.py b/semver.py
index 1..2 100644
--- a/semver.py
+++ b/semver.py
@@ -1,1 +1,1 @@
--- /dev/null
+++ b/inside.py
diff --git a/repro.py b/repro.py
new file mode 100644
--- /dev/null
+++ b/repro.py
@@ -0,0 +1 @@
+print(1)
diff --git a/empty.py b/empty.py
new file mode 100644
index 0000000..e69de29
diff --git a/gone.py b/gone.py
deleted file mode 100644
--- a/gone.py
+++ /dev/null
@@ -1 +0,0 @@
-x
diff --git a/before.py b/after.py
similarity index 90%
rename from before.py
rename to after.py
diff --git a/semver.py b/copied.py
similarity index 100%
copy from semver.py
copy to copied.py
--- /dev/null
+++ bare.py
@@ -0,0 +1 @@
+y
--- setup.py
+++ setup.py
@@ -1 +1 @@
-a
+b
"""


def test_created_paths_reads_new_files_from_git_and_bare_headers_but_not_from_hunk_lines():
    # A removed line '-- /dev/null' and an added line '++ b/inside.py' of semver.py look like headers.
    assert frontier.created_paths(CREATED_PATCH) == {'repro.py', 'empty.py', 'copied.py', 'bare.py'}
    assert set(frontier.report.patch_spans(CREATED_PATCH)) == {'semver.py', 'repro.py', 'empty.py', 'gone.py',
                                                               'after.py', 'copied.py', 'bare.py', 'setup.py'}
    # A deleted file and a renamed one had an old side, so at the root they are source.
    spans = set(frontier.report.patch_spans(CREATED_PATCH))
    assert frontier.source_paths(spans, frontier.created_paths(CREATED_PATCH)) == {'semver.py', 'gone.py', 'after.py',
                                                                                   'setup.py'}


def test_root_level_paths_are_source_only_when_the_patch_changes_an_existing_file():
    paths = {'semver.py', 'repro.py', 'test_x.py', 'conftest.py', 'pkg/mod.py', 'pkg/new.py', 'tests/data.txt'}
    created = {'repro.py', 'pkg/new.py'}
    assert frontier.source_paths(paths, created) == {'semver.py', 'pkg/mod.py', 'pkg/new.py'}
    # Without the patch text nothing tells a created root-level file from a changed one.
    assert frontier.source_paths(paths) == {'pkg/mod.py', 'pkg/new.py'}


ROOT_PATCH = """diff --git a/semver.py b/semver.py
index 1111111..2222222 100644
--- a/semver.py
+++ b/semver.py
@@ -1,1 +1,1 @@
-a
+b
"""

SCRIPT_PATCH = PATCH + """diff --git a/repro.py b/repro.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/repro.py
@@ -0,0 +1,1 @@
+print(1)
"""


ROOT_COMMAND_CASES = [
    ("sed -i 's/a/b/' semver.py", True),
    ('echo x > /workspace/semver.py', True),
    ("python3 - <<'EOF'\nopen('./semver.py', 'w').write('x')\nEOF", True),
    ("python3 - <<'EOF'\nopen('test_semver.py', 'w').write('x')\nEOF", False),
    ('echo x > test_semver.py', False),
    ("sed -i 's/a/b/' docs/semver.py", False),
    ("sed -i 's/a/b/' semver.py.orig", False),
]


@pytest.mark.parametrize('command, expected', ROOT_COMMAND_CASES)
def test_a_root_level_name_in_a_command_is_matched_whole(command, expected):
    assert frontier.is_source_edit(shell(command), {'semver.py', 'pkg/mod.py'}) is expected


def test_a_resolved_task_whose_patch_changes_only_a_root_level_file_is_kept(tmp_path, capsys):
    tasks = good_tasks()
    root_edit = ('edit_file', {'filepath': 'semver.py', 'old_string': 'a', 'new_string': 'b'}, 10, 15)
    tasks[2]['calls'] = [root_edit, read_call(30, 35)]
    out = write_run(tmp_path, tasks)
    (out / 'results' / 'patches' / 'c.patch').write_text(ROOT_PATCH)
    run = frontier.load_run(out)
    c = next(t for t in run.tasks if t.id == 'c')
    assert c.last_edit == frontier.Edit(issue=10.0, rank=1)
    assert frontier.self_check(run, 1.0) is None
    assert frontier.main([str(out), '--hidden-factor', '1.2']) == 0
    assert 'self-check: ok' in capsys.readouterr().out


def test_a_created_root_level_script_is_not_the_last_source_edit(tmp_path):
    tasks = good_tasks()
    script = ('write_file', {'filepath': 'repro.py', 'content': 'print(1)'}, 30, 32)
    tasks[0]['calls'] = [read_call(5, 8), edit_call(20, 25), script, read_call(40, 44)]
    out = write_run(tmp_path, tasks)
    (out / 'results' / 'patches' / 'a.patch').write_text(SCRIPT_PATCH)
    a = next(t for t in frontier.load_run(out).tasks if t.id == 'a')
    assert a.last_edit == frontier.Edit(issue=20.0, rank=2)


def test_source_edit_through_the_report_helpers(monkeypatch):
    # With the sed and redirect rule switched off, only report.edit_written and report.source_edit_call can say yes
    monkeypatch.setattr(frontier, 'WRITE', re.compile('(?!)'))
    paths = frontier.source_paths(PATCH_PATHS)
    assert frontier.is_source_edit(shell(SCRIPT), paths) is True
    assert frontier.is_source_edit(shell(SCRIPT.replace('pkg/mod.py', 'pkg/other.py')), paths) is False
    assert frontier.is_source_edit(shell(SCRIPT, ok=False), paths) is False


def turn_task(tid='t', resolved=True, agent_s=300.0, duration_s=310.0, steps=(), submits=(), edit=None, responses=()):
    t = task(tid, resolved, agent_s, duration_s, responses, edit)
    t.steps, t.submits = list(steps), list(submits)
    return t


def every(step, n=10):
    return [step * i for i in range(1, n + 1)]


def test_turn_cut_needs_at_least_t_steps_and_ends_at_the_t_th_step():
    t = turn_task(steps=every(10.0), responses=every(20.0))
    assert cell([t, t], cap=10, calls=10, turns=4).mean_s == pytest.approx(10.0 + 40.0)
    assert cell([t, t], cap=10, calls=10, turns=10).mean_s == pytest.approx(10.0 + 100.0)
    # 10 steps, T = 11: the session never reached the cap and ends as it really did
    assert cell([t, t], cap=10, calls=10, turns=11).mean_s == pytest.approx(310.0)


def test_turn_cap_at_or_above_the_measured_one_does_not_cut():
    t = turn_task(steps=every(10.0))
    assert cell([t, t], cap=10, calls=10, turns=4, max_turns=4).mean_s == pytest.approx(310.0)
    assert cell([t, t], cap=10, calls=10, turns=4, max_turns=5).mean_s == pytest.approx(10.0 + 40.0)
    assert cell([t, t], cap=10, calls=10, turns=4, max_turns=None).mean_s == pytest.approx(10.0 + 40.0)


def test_kept_needs_the_last_edit_before_the_end_under_the_turn_cap():
    base = dict(steps=every(10.0), responses=every(10.0))
    early = turn_task('a', edit=(35.0, 3), **base)
    late = turn_task('b', edit=(45.0, 4), **base)
    at_end = turn_task('c', edit=(40.0, 4), **base)
    out = cell([early, late, at_end], cap=10, calls=10, turns=4)
    assert out.kept == 1
    lost = {x['id']: x for x in out.lost}
    assert set(lost) == {'b', 'c'} and lost['b']['cut_by'] == 'turns' and lost['c']['cut_by'] == 'turns'


def stale_session(**kw):
    base = dict(steps=every(10.0), responses=every(10.0), submits=[10.0], edit=(30.0, 3))
    return turn_task(**{**base, **kw})


def test_stale_rule_for_a_turn_cut():
    stale = cell([stale_session(), stale_session()], cap=10, calls=10, turns=4)
    assert stale.kept == 0 and stale.lost[0]['cut_by'] == 'stale'
    resubmitted = stale_session(submits=[10.0, 35.0])
    assert cell([resubmitted, resubmitted], cap=10, calls=10, turns=4).kept == 2
    never = stale_session(submits=[])
    assert cell([never, never], cap=10, calls=10, turns=4).kept == 2
    # no turn cut and no time cut: nothing ended the session early
    assert cell([stale_session(), stale_session()], cap=10, calls=10).kept == 2


def test_stale_rule_for_a_time_cut_but_not_for_a_call_cut():
    s = stale_session()
    assert cell([s, s], cap=0.6, calls=10).kept == 0
    # K = 4 cuts at the 4th answer, 40 s; submit_patch still works after the call limit
    assert cell([s, s], cap=10, calls=4).kept == 2
    # a call cut that comes before the turn cut is a call cut
    assert cell([s, s], cap=10, calls=4, turns=6).kept == 2


def test_turn_cap_share_time_cap_share_and_call_cap_share():
    by_calls = turn_task('a', responses=every(10.0), steps=every(20.0))
    by_turns = turn_task('b', responses=every(20.0), steps=every(10.0))
    by_time = turn_task('c', responses=every(25.0), steps=every(40.0))
    out = cell([by_calls, by_turns, by_time], cap=2.0, calls=5, turns=4)
    # a: K ends at 50 s, before T at 80 s and the cap; b: T ends at 40 s, before K at 100 s; c: the cap at 120 s
    assert out.call_share == pytest.approx(1 / 3)
    assert out.turn_share == pytest.approx(1 / 3)
    assert out.time_share == pytest.approx(1 / 3)
    assert out.turns == 4


def test_call_tail_is_added_only_to_a_session_cut_by_the_call_limit():
    t = turn_task(responses=every(20.0))
    assert cell([t, t], cap=10, calls=4, call_tail_s=0.0).mean_s == pytest.approx(10.0 + 80.0)
    assert cell([t, t], cap=10, calls=4, call_tail_s=52.0).mean_s == pytest.approx(10.0 + 132.0)
    # n = 10 is not above K = 10 and the cap ends this session: no tail
    assert cell([t, t], cap=1, calls=10, call_tail_s=52.0).mean_s == pytest.approx(10.0 + 60.0)
    assert cell([t, t], cap=10, calls=10, call_tail_s=52.0).mean_s == pytest.approx(310.0)


def test_call_tail_with_an_extra_turn_adds_both():
    t = task(agent_s=300.0, duration_s=310.0, responses=ten_calls(), model_times=[70.0, 90.0, 95.0])
    out = cell([t, t], cap=10, calls=4, extra_turn=True, call_tail_s=5.0)
    assert out.mean_s == pytest.approx(10.0 + 90.0 + 5.0)


def write_turn_run(root: Path, tasks: list[dict], max_turns=60) -> Path:
    out = write_run(root, tasks)
    for t in tasks:
        path = out / 'results' / 'traces' / f'trace_{t["id"]}.json'
        trace = json.loads(path.read_text())
        for step in trace['steps'][1:]:
            step['tool_calls'][0]['extra']['usage'] = {'prompt_tokens': 100, 'completion_tokens': 5}
        path.write_text(json.dumps(trace))
    meta = json.loads((out / 'timing_meta.json').read_text())
    if max_turns is not None:
        meta['budgets']['max_turns'] = max_turns
    (out / 'timing_meta.json').write_text(json.dumps(meta))
    return out


def test_load_run_reads_steps_submits_and_max_turns(tmp_path):
    tasks = good_tasks()
    tasks[0]['calls'] = [read_call(5, 8), edit_call(20, 25), ('submit_patch', {}, 30, 31), read_call(40, 44)]
    run = frontier.load_run(write_turn_run(tmp_path, tasks, max_turns=12))
    a = next(t for t in run.tasks if t.id == 'a')
    assert a.steps == [5.0, 20.0, 30.0, 40.0]
    assert a.submits == [30.0]
    assert run.max_turns == 12
    assert frontier.load_run(write_turn_run(tmp_path / 'none', good_tasks(), max_turns=None)).max_turns is None


def test_a_step_ends_at_the_latest_tool_call_that_follows_it(tmp_path):
    tasks = good_tasks()
    tasks[0]['calls'] = [read_call(5, 8), edit_call(20, 25), read_call(40, 44)]
    out = write_turn_run(tmp_path, tasks)
    path = out / 'results' / 'traces' / 'trace_a.json'
    trace = json.loads(path.read_text())
    # a second call in the same model step carries no usage of its own
    extra_call = {'function_name': 'read_file', 'arguments': {}, 'extra': {'timestamp': 1000.0 + 12}}
    trace['steps'][1]['tool_calls'].append(extra_call)
    path.write_text(json.dumps(trace))
    a = next(t for t in frontier.load_run(out).tasks if t.id == 'a')
    assert a.steps == [12.0, 20.0, 40.0]


def run_cli(tmp_path, *extra, max_turns=60):
    out = write_turn_run(tmp_path, good_tasks(), max_turns=max_turns)
    return frontier.main([str(out), '--hidden-factor', '1.2', *extra])


def test_turns_above_the_measured_max_turns_are_refused(tmp_path, capsys):
    assert run_cli(tmp_path, '--turns', '30,61') == 2
    captured = capsys.readouterr()
    assert captured.err.count('\n') == 1 and '--turns 61' in captured.err and 'measured at, 60 ' in captured.err
    assert captured.out == ''


@pytest.mark.parametrize('value', ['0', '2.5', 'x', '4,-1'])
def test_bad_turn_values_give_one_line_error(tmp_path, capsys, value):
    assert run_cli(tmp_path, '--turns', value) == 2
    assert capsys.readouterr().err.count('\n') == 1


def test_a_comma_list_of_turns_makes_a_grid_and_json_cells_hold_turns(tmp_path, capsys):
    dest = tmp_path / 'cells.json'
    assert run_cli(tmp_path, '--caps', '5', '--calls', '10', '--turns', '2,3', '--json', str(dest)) == 0
    text = capsys.readouterr().out
    assert 'self-check: ok' in text and 'T=2' in text and 'T=3' in text
    cells = json.loads(dest.read_text())['cells']
    assert [c['turns'] for c in cells] == [2, 3]
    assert all('turn_share' in c for c in cells)


def test_default_grid_shows_the_measured_max_turns_or_a_dash(tmp_path, capsys):
    assert run_cli(tmp_path / 'a', '--caps', '5', '--calls', '10') == 0
    assert 'T=60' in capsys.readouterr().out
    assert run_cli(tmp_path / 'b', '--caps', '5', '--calls', '10', max_turns=None) == 0
    assert 'T=-' in capsys.readouterr().out


def test_call_tail_flag_must_not_be_negative(tmp_path, capsys):
    assert run_cli(tmp_path, '--call-tail-s', '-1') == 2
    assert capsys.readouterr().err.count('\n') == 1
    assert run_cli(tmp_path / 'ok', '--call-tail-s', '0') == 0


@pytest.mark.skipif(not REAL_RUN.is_dir(), reason='the real dev run is not on this machine')
def test_regression_on_the_real_v3_run_with_turn_caps_and_a_call_tail():
    run = frontier.load_run(REAL_RUN)

    def at(cap, calls, turns=None, **kw):
        return frontier.replay(run.tasks, run.startup_s, cap, calls, 1.44, turns=turns, max_turns=run.max_turns, **kw)

    for cap, turns, kept, mean in [(5.5, 26, 19, 215.7), (5.5, 29, 20, 225.2), (5.5, 32, 21, 235.2),
                                   (4.0, 28, 16, 200.2), (7.0, 28, 19, 231.4)]:
        c = at(cap, 40, turns)
        assert (c.kept, round(c.mean_s, 1)) == (kept, mean), (cap, turns)
    c = at(5.5, 24, call_tail_s=52.2)
    assert c.kept == 20 and round(c.mean_s, 1) == 236.1
