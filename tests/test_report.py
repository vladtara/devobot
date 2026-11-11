import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import report

FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 'report'
RUN = FIXTURES / 'fx-run'
TASKS = FIXTURES / 'tasks.jsonl'
REPORT_PY = Path(report.__file__)
CAPS = [4.5, 5.0, 5.5, 6.0, 6.5, 7.0]
# report.json of the fixture run as it was before scripted edits were counted, without the paths in run.
BASELINE = FIXTURES / 'fx-run-report.base.json'

# One row per fixture task: the class the report must assign.
EXPECTED = {
    'fx_submit': dict(end='submit', error_class=None, agent_s=66.0, agent_s_source='harness', no_edit=False, wrong_file=False,
                      near_miss=False, malformed_edit_calls=0, unknown_tool_calls=0, truncated_calls=0,
                      context_overflow=False, compactions=1, stripped_paths=[], patch_differs=False,
                      zero_model_calls=False, first_edit_s=21.0, patch_final_s=60.0),
    'fx_timecap': dict(end='time_cap', error_class=None, agent_s=420.6, no_edit=False, wrong_file=False,
                       near_miss=True, malformed_edit_calls=3, unknown_tool_calls=0, truncated_calls=1,
                       context_overflow=False, compactions=2, stripped_paths=[], patch_differs=True,
                       zero_model_calls=False, first_edit_s=51.0, patch_final_s=201.0),
    'fx_toolcap': dict(end='tool_cap', error_class=None, agent_s=150.0, no_edit=False, wrong_file=True,
                       near_miss=False, malformed_edit_calls=1, unknown_tool_calls=1, truncated_calls=0,
                       context_overflow=False, compactions=0, stripped_paths=['tests/test_util.py'],
                       patch_differs=False, zero_model_calls=False, first_edit_s=41.0, patch_final_s=41.0),
    'fx_turncap': dict(end='turn_cap', error_class=None, agent_s=200.0, no_edit=True, wrong_file=False,
                       near_miss=False, malformed_edit_calls=0, unknown_tool_calls=0, truncated_calls=0,
                       context_overflow=False, compactions=0, stripped_paths=[], patch_differs=False,
                       zero_model_calls=False, first_edit_s=None, patch_final_s=None),
    'fx_nudge': dict(end='nudge_exit', error_class=None, agent_s=298.0, no_edit=False, wrong_file=False,
                     near_miss=False, malformed_edit_calls=0, unknown_tool_calls=0, truncated_calls=0,
                     context_overflow=False, compactions=0, stripped_paths=[], patch_differs=False,
                     zero_model_calls=False, first_edit_s=31.0, patch_final_s=290.0),
    'fx_overflow': dict(end='error', error_class='context_overflow', agent_s=90.0, no_edit=False,
                        wrong_file=False, near_miss=False, malformed_edit_calls=0, unknown_tool_calls=0,
                        truncated_calls=0, context_overflow=True, compactions=0, stripped_paths=[],
                        patch_differs=False, zero_model_calls=False, first_edit_s=6.0, patch_final_s=6.0),
    'fx_zero': dict(end='error', error_class='APIConnectionError', agent_s=0.5, no_edit=True, wrong_file=False,
                    near_miss=False, malformed_edit_calls=0, unknown_tool_calls=0, truncated_calls=0,
                    context_overflow=False, compactions=0, stripped_paths=[], patch_differs=False,
                    zero_model_calls=True, first_edit_s=None, patch_final_s=None),
    'fx_late': dict(end='submit', error_class=None, agent_s=361.0, no_edit=False, wrong_file=False,
                    near_miss=False, malformed_edit_calls=0, unknown_tool_calls=0, truncated_calls=0,
                    context_overflow=False, compactions=0, stripped_paths=[], patch_differs=False,
                    zero_model_calls=False, first_edit_s=101.0, patch_final_s=350.0),
    'fx_setup': dict(end='error', error_class='before_agent_loop', agent_s=None, no_edit=True, wrong_file=False,
                     near_miss=False, malformed_edit_calls=0, unknown_tool_calls=0, truncated_calls=0,
                     context_overflow=False, compactions=0, stripped_paths=[], patch_differs=False,
                     zero_model_calls=True, first_edit_s=None, patch_final_s=None),
}


# agent_s derived from the traces when run_meta.json does not carry it: max(cap, last event) for the timed-out
# task (7 min from run_cfg), else task prompt to last event; null without a trace or a model call.
TRACE_AGENT_S = {'fx_submit': 65.0, 'fx_timecap': 420.0, 'fx_toolcap': 149.0, 'fx_turncap': 180.5,
                 'fx_nudge': 298.0, 'fx_overflow': 61.0, 'fx_zero': None, 'fx_late': 360.0, 'fx_setup': None}
# duration_s minus the trace's setup before the task prompt (10 s in the fixture).
TRACE_AGENT_MAX = {'fx_submit': 96.0, 'fx_timecap': 445.6, 'fx_toolcap': 178.0, 'fx_turncap': 200.0,
                   'fx_nudge': 325.0, 'fx_overflow': 116.0, 'fx_zero': 0.5, 'fx_late': 392.0, 'fx_setup': None}
# Only the unknown end (fx_nudge, resolved without a record) and the error ending are lower bounds.
TRACE_LOWER = {'fx_submit': False, 'fx_timecap': False, 'fx_toolcap': False, 'fx_turncap': False, 'fx_nudge': True,
               'fx_overflow': True, 'fx_zero': None, 'fx_late': False, 'fx_setup': None}
# What timing_meta.json hands the timing tool: the upper bound wherever the trace value is only a lower bound or
# missing, since a missing value may hide a loop that ran. fx_zero has a trace without a model call, so its bound is
# agent_s_max; fx_setup has no trace, so its bound is the whole duration.
TIMING_AGENT_S = {**TRACE_AGENT_S, 'fx_nudge': 325.0, 'fx_overflow': 116.0, 'fx_zero': 0.5, 'fx_setup': 12.0}
TIMING_SOURCES = {k: 'trace_upper_bound' if TRACE_LOWER[k] is not False else 'trace' for k in TRACE_AGENT_S}
HASH_KEYS = ('submission_sha256', 'config_sha256', 'submission_sha256_reason')


def by_id(rep: dict) -> dict:
    return {t['id']: t for t in rep['tasks']}


@pytest.fixture(scope='module')
def full() -> dict:
    return report.build_report(RUN, TASKS, CAPS)


def strip_recorded(run_dir: Path) -> None:
    """Rewrite a run as notebooks/eval/eval.py wrote it before the agent hook and the tap fields."""
    results = run_dir / 'output' / 'results'
    meta = json.loads((results / 'run_meta.json').read_text())
    for key in ('budgets', 'pre_vllm_s', 'recording'):
        meta.pop(key)
    added = {'agent_s', 'setup_s', 'verify_s', 'agent_error', 'raised', 'patch_submitted', 'stripped_paths',
             'window_ts'}
    meta['per_task'] = [{k: v for k, v in row.items() if k not in added} for row in meta['per_task']]
    (results / 'run_meta.json').write_text(json.dumps(meta, indent=1))
    calls = json.loads((results / 'llm_calls.json').read_text())
    calls = [{k: v for k, v in c.items() if k not in ('task', 'finish_reason', 'kind', 'end_ts')} for c in calls]
    (results / 'llm_calls.json').write_text(json.dumps(calls))


@pytest.mark.parametrize('task_id', sorted(EXPECTED))
def test_task_classes(full, task_id):
    got = by_id(full)[task_id]
    for key, want in EXPECTED[task_id].items():
        assert got[key] == want, f'{task_id}.{key}: {got[key]!r} != {want!r}'


def test_fixture_covers_every_class(full):
    for name, entry in full['classes'].items():
        assert entry['count'], f'class {name} has no task in the fixture'


def test_session_end_counts(full):
    classes = full['classes']
    assert [classes[f'end_{k}']['count'] for k in ('submit', 'time_cap', 'tool_cap', 'turn_cap', 'nudge_exit',
                                                    'error')] == [2, 1, 1, 1, 1, 3]
    assert classes['end_error']['by_class'] == {'APIConnectionError': 1, 'before_agent_loop': 1,
                                                'context_overflow': 1}
    assert classes['no_edit'] == {'count': 3, 'share': pytest.approx(3 / 9), 'known': 9, 'unknown': 0,
                                  'reasons': {}}


def test_totals(full):
    assert full['totals'] == {
        'edit_file_calls': 13, 'malformed_edit_calls': 4,
        'malformed_by_kind': {'no_match': 1, 'multiple_matches': 2, 'missing_argument': 1, 'other': 0},
        'unknown_tool_calls': 1, 'truncated_calls': 1, 'truncated_sources': {'tap': 9}, 'compaction_events': 3,
        'compaction_sources': {'tap': 9},
        'tool_errors': {'edit_file': {'BudgetExceeded': 1, 'FileEditError: Failed to replace': 1,
                                      'FileEditError: Target string occurs N times in pkg/core.py': 2,
                                      'missing argument': 1},
                        'run_command': {'CommandError': 1},
                        'search_code': {"ValueError: Tool 'search_code' not found": 1},
                        'write_file': {'FileWriteError: Path traversal detected': 1}},
        'undeclared_arg_calls': 1}


def test_tool_errors_and_undeclared_args(full):
    tasks = by_id(full)
    assert tasks['fx_submit']['tool_errors'] == {'write_file': {'FileWriteError: Path traversal detected': 1}}
    assert tasks['fx_submit']['undeclared_arg_calls'] == 1
    assert tasks['fx_submit']['undeclared_args'] == {'read_file: start_line"': 1}
    assert tasks['fx_late']['tool_errors'] == {} and tasks['fx_late']['undeclared_arg_calls'] == 0


def test_harness_agent_s_has_no_bounds(full):
    for t in full['tasks']:
        assert (t['agent_s_source'], t['agent_s_max'], t['agent_s_lower_bound']) == ('harness', None, False)


def test_time_cap_keeps_an_overrun_seen_in_the_trace():
    events = [{'type': 'task_prompt', 'ts': 100.0}, {'type': 'tool_call', 'name': 'run_command', 'ts': 375.0}]
    row = {'model_calls': 30}
    assert report.trace_agent_seconds(row, events, 'time_cap', 270.0) == (275.0, None, False)
    assert report.trace_agent_seconds(row, events[:1] + [{'type': 'final', 'ts': 300.0}], 'time_cap', 270.0) == \
        (270.0, None, False)
    assert report.trace_agent_seconds(row, events, 'error', 270.0) == (275.0, None, True)


def test_agent_seconds(full):
    stats = full['agent_seconds']
    assert stats['known'] == 8 and stats['not_started'] == 1
    assert stats['mean'] == pytest.approx(1586.1 / 8)
    assert stats['median'] == pytest.approx(175.0)
    assert stats['p90'] == pytest.approx(361 + 0.3 * (420.6 - 361))


def test_cap_curve(full):
    curve = {row['cap_min']: row for row in full['cap_curve']}
    assert [curve[c]['resolved_final_before'] for c in CAPS] == [1, 2, 2, 3, 3, 3]
    assert [curve[c]['resolved_final_unknown'] for c in CAPS] == [0] * 6
    assert [curve[c]['running_share'] for c in CAPS] == pytest.approx([3 / 9, 2 / 9, 2 / 9, 2 / 9, 1 / 9, 1 / 9])


def test_cap_curve_censored_above_run_cap():
    tasks = [{'resolved': True, 'patch_final_s': 100.0, 'agent_s': 120.0, 'agent_started': True},
             {'resolved': False, 'patch_final_s': None, 'agent_s': 270.0, 'agent_started': True}]
    curve = report.cap_curve(tasks, [4.5, 5.0], run_cap=4.5)
    assert curve[0]['running_share'] == 0.5
    assert curve[1]['running_share'] is None and '4.5' in curve[1]['running_reason']
    assert [row['resolved_final_before'] for row in curve] == [1, None]
    assert '4.5' in curve[1]['resolved_final_reason'] and 'resolved_final_reason' not in curve[0]
    unknown = report.cap_curve(tasks, [4.5], run_cap=None)[0]
    assert unknown['running_share'] is None and unknown['resolved_final_before'] is None
    assert unknown['resolved_final_reason']


def test_harness_only_run(tmp_path):
    run = tmp_path / 'fx-run'
    shutil.copytree(RUN, run)
    strip_recorded(run)
    rep = report.build_report(run, TASKS, CAPS)
    tasks = by_id(rep)
    ends = {k: t['end'] for k, t in tasks.items()}
    assert ends == {'fx_submit': 'submit', 'fx_timecap': 'time_cap', 'fx_toolcap': 'tool_cap',
                    'fx_turncap': 'turn_cap', 'fx_nudge': None, 'fx_overflow': 'error', 'fx_zero': 'error',
                    'fx_late': 'submit', 'fx_setup': 'error'}
    assert tasks['fx_nudge']['null_reasons']['end']
    assert tasks['fx_nudge']['context_overflow'] is None
    assert tasks['fx_overflow']['context_overflow'] is True
    assert tasks['fx_setup']['error_class'] == 'worker_error'
    for t in tasks.values():
        assert t['stripped_paths'] is None and t['null_reasons']['stripped_paths'], t['id']
    assert {k: t['agent_s'] for k, t in tasks.items()} == TRACE_AGENT_S
    assert {k: t['agent_s_max'] for k, t in tasks.items()} == TRACE_AGENT_MAX
    assert {k: t['agent_s_lower_bound'] for k, t in tasks.items()} == TRACE_LOWER
    assert tasks['fx_zero']['null_reasons']['agent_s'] and tasks['fx_setup']['null_reasons']['agent_s']
    assert {t['agent_s_source'] for t in tasks.values()} == {'trace'}
    assert tasks['fx_timecap']['near_miss'] is True and tasks['fx_toolcap']['wrong_file'] is True
    # Without the tap: compactions from the old llm_calls.json, truncations from the nudges in the trace.
    assert {k: t['compactions'] for k, t in tasks.items() if t['compactions']} == {'fx_submit': 1, 'fx_timecap': 2}
    assert {k: t['truncated_calls'] for k, t in tasks.items() if t['truncated_calls']} == {'fx_timecap': 1}
    assert rep['totals']['compaction_sources'] == {'llm_calls_match': 8}
    assert rep['totals']['truncated_sources'] == {'trace_nudges': 8}
    assert tasks['fx_setup']['compactions'] is None and tasks['fx_setup']['null_reasons']['compactions']
    assert rep['run']['agent_calls_matched'] == sum(t['model_calls'] for t in tasks.values())
    assert rep['run']['agent_calls_unmatched'] == 0
    entry = rep['classes']['stripped_test_edits']
    assert entry['count'] is None and entry['share'] is None and entry['reasons']
    assert rep['agent_seconds']['known'] == 7 and rep['agent_seconds']['unknown'] == 2
    curve = rep['cap_curve']
    assert [row['resolved_final_before'] for row in curve] == [1, 2, 2, 3, 3, 3]
    assert all(row['running_share'] is None and row['running_reason'] for row in curve)


def test_run_without_the_agent_hook_is_reported_as_unrecorded(tmp_path):
    """eval.py writes agent_s: null for every task when its agent hook recorded nothing (task_fields)."""
    run = copy_run(tmp_path)
    strip_recorded(run)
    meta_path = run / 'output' / 'results' / 'run_meta.json'
    meta = json.loads(meta_path.read_text())
    meta['recording'] = {'agent_hook': False, 'llm_tap': False, 'strip_hook': True}
    for row in meta['per_task']:
        row['agent_s'] = None
    meta_path.write_text(json.dumps(meta))
    assert run_cli(run).returncode == 0
    rep = json.loads((run / 'report.json').read_text())
    tasks = by_id(rep)
    assert rep['classes']['end_error']['by_class'] == {'APIConnectionError': 1, 'context_overflow': 1,
                                                       'worker_error': 1}
    assert {k: t['agent_s'] for k, t in tasks.items()} == TRACE_AGENT_S
    assert {t['agent_s_source'] for t in tasks.values()} == {'trace'}
    assert {t['agent_started'] for t in tasks.values()} == {None}
    assert 'agent hook recorded no task' in (run / 'report.md').read_text()
    timing = json.loads((run / 'timing_meta.json').read_text())
    assert {r['id']: r['agent_s'] for r in timing['per_task']} == TIMING_AGENT_S
    assert 'harness' not in {r['agent_s_source'] for r in timing['per_task']}


def test_unknown_patch_size_leaves_no_edit_unknown(tmp_path):
    run = copy_run(tmp_path)
    path = run / 'output' / 'results' / 'task_results.jsonl'
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    for line in lines:
        if line['instance_id'] == 'fx_turncap':
            del line['agent_patch_size']
    path.write_text(''.join(json.dumps(line) + '\n' for line in lines))
    rep = report.build_report(run, TASKS, CAPS)
    turncap = by_id(rep)['fx_turncap']
    assert turncap['no_edit'] is None and 'patch size' in turncap['null_reasons']['no_edit']
    assert rep['classes']['no_edit']['known'] == 8 and rep['classes']['no_edit']['count'] == 2


def test_compactions_from_prompt_drops_without_llm_calls(tmp_path):
    run = copy_run(tmp_path)
    strip_recorded(run)
    (run / 'output' / 'results' / 'llm_calls.json').unlink()
    tasks = by_id(report.build_report(run, TASKS, CAPS))
    assert {k: t['compactions'] for k, t in tasks.items() if t['compactions']} == {'fx_submit': 1, 'fx_timecap': 2}
    assert {t['compactions_source'] for t in tasks.values() if t['compactions'] is not None} == {'trace_drops'}


def test_failed_record_falls_back_to_the_trace(tmp_path):
    run = copy_run(tmp_path)
    meta_path = run / 'output' / 'results' / 'run_meta.json'
    meta = json.loads(meta_path.read_text())
    meta['per_task'][0]['record_error'] = "AttributeError('x')"
    meta_path.write_text(json.dumps(meta))
    assert run_cli(run).returncode == 0
    row = json.loads((run / 'timing_meta.json').read_text())['per_task'][0]
    assert (row['id'], row['agent_s'], row['agent_s_source']) == ('fx_submit', 65.0, 'trace')


def test_missing_optional_files(tmp_path):
    run = tmp_path / 'bare'
    (run / 'output' / 'results').mkdir(parents=True)
    shutil.copy(RUN / 'output' / 'results' / 'task_results.jsonl', run / 'output' / 'results')
    res = subprocess.run([sys.executable, str(REPORT_PY), str(run), '--tasks', str(tmp_path / 'absent.jsonl')],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert res.stdout.count('\n') == 2 and res.stdout.startswith('| ')
    rep = json.loads((run / 'report.json').read_text())
    assert (run / 'report.md').is_file()
    tasks = by_id(rep)
    assert len(tasks) == 9
    for key in ('agent_s', 'first_edit_s', 'patch_final_s', 'malformed_edit_calls', 'truncated_calls',
                'compactions', 'stripped_paths', 'patch_differs'):
        assert tasks['fx_submit'][key] is None and tasks['fx_submit']['null_reasons'][key], key
    assert tasks['fx_timecap']['wrong_file'] is None and tasks['fx_timecap']['null_reasons']['wrong_file']
    assert tasks['fx_timecap']['end'] == 'time_cap'
    assert tasks['fx_turncap']['no_edit'] is True and tasks['fx_zero']['zero_model_calls'] is True
    for name in ('malformed_calls', 'patch_differs', 'compaction'):
        entry = rep['classes'][name]
        assert entry['count'] is None and entry['reasons'], name
    # Tasks without a patch are known not to be wrong-file; the six with a patch lack it on disk.
    assert rep['classes']['wrong_file']['known'] == 3 and rep['classes']['wrong_file']['unknown'] == 6


def test_cli_writes_reports_and_row(tmp_path):
    run = copy_run(tmp_path)
    res = run_cli(run)
    assert res.returncode == 0, res.stderr
    cells = [c.strip() for c in res.stdout.splitlines()[0].strip('|').split('|')]
    assert len(cells) == 8
    assert cells[:2] == ['2026-11-10', 'fx-run'] and cells[5] == '3/9'
    assert json.loads((run / 'report.json').read_text())['run']['tasks'] == 9
    assert '| fx_timecap |' in (run / 'report.md').read_text()


def run_cli(run: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(REPORT_PY), str(run), '--tasks', str(TASKS)],
                          capture_output=True, text=True)


def copy_run(tmp_path: Path) -> Path:
    run = tmp_path / 'fx-run'
    shutil.copytree(RUN, run, ignore=shutil.ignore_patterns('report.json', 'report.md', 'timing_meta.json'))
    return run


def test_timing_meta_passes_harness_fields_through(tmp_path):
    run = copy_run(tmp_path)
    assert run_cli(run).returncode == 0
    meta = json.loads((run / 'output' / 'results' / 'run_meta.json').read_text())
    timing = json.loads((run / 'timing_meta.json').read_text())
    for row in meta['per_task']:
        row['agent_s_source'] = 'harness'
    assert {k: v for k, v in timing.items() if k not in HASH_KEYS + ('health',)} == meta
    # The fixture run carries no output/submission directory.
    assert timing['submission_sha256'] is None and timing['config_sha256'] is None
    assert 'no submission directory' in timing['submission_sha256_reason']


def test_timing_meta_from_traces(tmp_path):
    run = copy_run(tmp_path)
    strip_recorded(run)
    output = run / 'output'
    (output / 'submission').mkdir()
    (output / 'submission' / 'agent.yaml').write_text('name: coder\n')
    (output / 'submission' / 'eval_config.yaml').write_text(
        'evaluation:\n  timeout_seconds: 120\n  max_tool_calls: 30\n  max_time_minutes: 4.5\n  max_turns: 60\n')
    (output / 'submission' / 'configs').mkdir()
    (output / 'submission' / 'configs' / 'sampling.yaml').write_text('temperature: 0.2\nmax_output_tokens: 4096\n')
    log = [{'stream_name': 'stdout', 'time': 1.7, 'data': '[      0s] installing 41 wheels\n'},
           {'stream_name': 'stdout', 'time': 706.0,
            'data': '[    705s] vLLM up at http://127.0.0.1:8000/v1 (tp=4, lora=False) after 610s\n'}]
    (output / 'devobot-eval.log').write_text(json.dumps(log))
    assert run_cli(run).returncode == 0
    meta = json.loads((output / 'results' / 'run_meta.json').read_text())
    timing = json.loads((run / 'timing_meta.json').read_text())
    assert timing['budgets'] == {'timeout_seconds': 120, 'max_tool_calls': 30, 'max_time_minutes': 7.0,
                                 'max_turns': 60}
    assert timing['pre_vllm_s'] == 95.0
    assert {r['id']: r['agent_s'] for r in timing['per_task']} == TIMING_AGENT_S
    assert {r['id']: r['agent_s_source'] for r in timing['per_task']} == TIMING_SOURCES
    rep = by_id(json.loads((run / 'report.json').read_text()))
    assert (rep['fx_timecap']['truncated_calls'], rep['fx_timecap']['truncated_source']) == (1, 'trace')
    for before, after in zip(meta['per_task'], timing['per_task']):
        assert {k: v for k, v in after.items() if k not in ('agent_s', 'agent_s_source')} == before
    assert {k: v for k, v in timing.items() if k not in ('per_task', 'budgets', 'pre_vllm_s', 'health') + HASH_KEYS} == \
        {k: v for k, v in meta.items() if k != 'per_task'}
    full, config = report.submission_hashes(output / 'submission')
    assert (timing['submission_sha256'], timing['config_sha256']) == (full, config)
    assert 'submission_sha256_reason' not in timing


def test_time_capped_task_without_a_trace_counts_the_cap(tmp_path):
    run = copy_run(tmp_path)
    strip_recorded(run)
    (run / 'output' / 'results' / 'traces' / 'trace_fx_timecap.json').unlink()
    assert run_cli(run).returncode == 0
    rows = {r['id']: r for r in json.loads((run / 'timing_meta.json').read_text())['per_task']}
    assert (rows['fx_timecap']['agent_s'], rows['fx_timecap']['agent_s_source']) == (420.0, 'time_cap')


def test_timing_agent_s_is_never_below_the_trace_value():
    base = {'agent_s': None, 'agent_s_max': None, 'agent_s_lower_bound': None, 'end': 'error', 'duration_s': 50.0}
    cases = [
        ({**base, 'agent_s': 30.0, 'agent_s_lower_bound': False}, (30.0, 'trace')),
        ({**base, 'agent_s': 30.0, 'agent_s_max': 40.0, 'agent_s_lower_bound': True}, (40.0, 'trace_upper_bound')),
        ({**base, 'agent_s': 45.0, 'agent_s_max': 40.0, 'agent_s_lower_bound': True}, (45.0, 'trace_upper_bound')),
        ({**base, 'agent_s': 30.0, 'agent_s_lower_bound': True}, (50.0, 'trace_upper_bound')),
        (base, (50.0, 'trace_upper_bound')),
        ({**base, 'end': 'time_cap'}, (270.0, 'time_cap')),
        ({**base, 'duration_s': None}, (None, 'unknown')),
        (None, (60.0, 'trace_upper_bound')),
    ]
    for task, want in cases:
        assert report.timing_agent_s(task, {'duration_s': 60.0}, 270.0) == want, task
    assert report.timing_agent_s(None, {}, 270.0) == (None, 'unknown')


def test_submission_hashes_leave_eval_config_out_of_the_config_hash(tmp_path):
    sub = tmp_path / 'submission'
    (sub / 'prompts').mkdir(parents=True)
    (sub / 'agent.yaml').write_text('name: coder\n')
    (sub / 'prompts' / 'system.md').write_text('Fix the bug.\n')
    (sub / 'eval_config.yaml').write_text('evaluation:\n  max_time_minutes: 4.5\n')
    full, config = report.submission_hashes(sub)
    (sub / 'eval_config.yaml').write_text('evaluation:\n  max_time_minutes: 6\n')
    assert report.submission_hashes(sub)[1] == config and report.submission_hashes(sub)[0] != full
    (sub / 'prompts' / 'system.md').write_text('Fix the bug quickly.\n')
    assert report.submission_hashes(sub)[1] != config
    # The path is part of the hash, not only the bytes.
    (sub / 'prompts' / 'system.md').rename(sub / 'prompts' / 'other.md')
    renamed = report.submission_hashes(sub)
    (sub / 'prompts' / 'other.md').rename(sub / 'prompts' / 'system.md')
    assert renamed != report.submission_hashes(sub)


@pytest.mark.parametrize('kernel, logs, found', [
    (None, ['devobot-eval.log'], 'devobot-eval.log'),
    ('devobot-eval-b', ['devobot-eval-b.log', 'devobot-eval.log'], 'devobot-eval-b.log'),
    ('devobot-eval-b', ['other.log'], 'other.log'),
    (None, ['a.log', 'b.log'], None),
    ('devobot-eval-b', [], None),
])
def test_pre_vllm_reads_the_kernel_log_pull_wrote(tmp_path, kernel, logs, found):
    output = tmp_path / 'lab' / 'output'
    output.mkdir(parents=True)
    if kernel:
        (tmp_path / 'lab' / 'kernel.txt').write_text(kernel + '\n')
    for name in logs:
        (output / name).write_text(f'[    705s] vLLM up at http://127.0.0.1:8000/v1 (tp=4, lora=False) after 610s\n'
                                   if name == found else 'nothing\n')
    want = (95.0, found) if found else (None, None)
    assert report.pre_vllm_seconds(None, output) == want


def test_timing_meta_needs_the_time_cap(tmp_path):
    run = copy_run(tmp_path)
    strip_recorded(run)
    meta_path = run / 'output' / 'results' / 'run_meta.json'
    meta = json.loads(meta_path.read_text())
    del meta['run_cfg']['max_time_minutes']
    meta_path.write_text(json.dumps(meta))
    res = run_cli(run)
    assert res.returncode == 1 and 'max_time_minutes' in res.stderr
    assert (run / 'report.json').is_file() and not (run / 'timing_meta.json').exists()


def test_calls_fall_back_to_context_when_windows_overlap():
    rows = [{'id': 'a', 'recorded': {'window_ts': [0.0, 10.0]}}, {'id': 'b', 'recorded': {'window_ts': [5.0, 15.0]}}]
    calls = [{'end_ts': 6.0, 'task': 'b', 'kind': 'agent'}, {'end_ts': 7.0, 'task': 'a', 'kind': 'agent'}]
    per_task, method, _ = report.attribute_calls(calls, rows)
    assert method == 'context' and per_task == {'a': [calls[1]], 'b': [calls[0]]}
    rows[1]['recorded']['window_ts'] = [11.0, 15.0]
    per_task, method, info = report.attribute_calls(calls, rows)
    assert method == 'window' and len(per_task['a']) == 2 and info['context_agrees'] == 1
    calls[0]['end_ts'] = None
    assert report.attribute_calls(calls, rows)[1] == 'context'


def test_empty_run_dir_fails(tmp_path):
    res = subprocess.run([sys.executable, str(REPORT_PY), str(tmp_path)], capture_output=True, text=True)
    assert res.returncode == 2 and 'task_results.jsonl' in res.stderr


@pytest.mark.parametrize('line, near', [(85, True), (86, False), (20, True), (19, False)])
def test_near_gold_boundary(line, near):
    gold = '--- a/m.py\n+++ b/m.py\n@@ -50,6 +50,7 @@\n a\n b\n c\n+d\n e\n f\n g\n'
    agent = f'diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n@@ -{line},1 +{line},1 @@\n-x\n+y\n'
    assert report.near_gold(report.patch_spans(agent), report.patch_spans(gold)) is near


def test_patch_spans_formats():
    text = ('diff --git a/new.py b/new.py\nnew file mode 100644\n--- /dev/null\n+++ b/new.py\n'
            '@@ -0,0 +1,2 @@\n+a\n+b\n'
            'diff --git a/old.py b/old.py\ndeleted file mode 100644\n--- a/old.py\n+++ /dev/null\n'
            '@@ -1,2 +0,0 @@\n-a\n--- b\n'
            '--- a/m.py\n+++ b/m.py\n@@ -5 +5 @@\n-x\n+y\n')
    spans = report.patch_spans(text)
    assert set(spans) == {'new.py', 'old.py', 'm.py'}
    assert spans['old.py'] == [((1, 2), (1, 2))]
    assert spans['m.py'] == [((5, 5), (5, 5))]


@pytest.mark.parametrize('row, recorded, end', [
    ({'resolved': False, 'error': None}, {}, 'submit'),
    ({'resolved': False, 'error': None}, {'agent_error': None, 'patch_submitted': False}, 'nudge_exit'),
    ({'resolved': True, 'error': None}, {'agent_error': 'Agent exceeded tool call budget (30 calls)'}, 'tool_cap'),
    ({'resolved': False, 'error': 'Agent completed execution without calling submit_patch.'}, {}, 'nudge_exit'),
])
def test_session_end_rules(row, recorded, end):
    events = [{'type': 'task_prompt', 'ts': 0.0},
              {'type': 'tool_call', 'name': 'submit_patch', 'args': {}, 'ts': 1.0},
              {'type': 'tool_response', 'name': 'submit_patch', 'result': '{"status": "ok"}', 'ts': 2.0},
              {'type': 'tool_call', 'name': 'run_command', 'args': {}, 'ts': 3.0}]
    assert report.session_end(row, recorded, events)[0] == end


def test_resolved_without_record_or_final_text_is_unknown():
    events = [{'type': 'task_prompt', 'ts': 0.0},
              {'type': 'tool_call', 'name': 'submit_patch', 'args': {}, 'ts': 1.0},
              {'type': 'tool_response', 'name': 'submit_patch', 'result': '{"status": "ok"}', 'ts': 2.0},
              {'type': 'tool_call', 'name': 'run_command', 'args': {}, 'ts': 3.0}]
    end, _, reason = report.session_end({'resolved': True, 'error': None}, {}, events)
    assert end is None and reason


@pytest.fixture(scope='module')
def builder():
    spec = importlib.util.spec_from_file_location('build_fixture', FIXTURES / 'build_fixture.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fixture_matches_harness_writers(builder, tmp_path):
    builder.build(tmp_path)
    written = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob('*') if p.is_file())
    committed = sorted(p.relative_to(FIXTURES) for p in FIXTURES.rglob('*')
                       if p.is_file() and p.name not in ('build_fixture.py', 'report.json', 'report.md',
                                                         'timing_meta.json', BASELINE.name)
                       and '__pycache__' not in p.parts)
    assert written == committed
    for rel in written:
        assert (tmp_path / rel).read_bytes() == (FIXTURES / rel).read_bytes(), rel


def test_protected_rule_matches_harness(builder):
    from swegemma.harness.verification import _is_protected_test_or_config_path

    paths = ['pkg/core.py', 'tests/helpers.py', 'tests/data.json', 'test_x.py', 'pkg/x_test.py', 'conftest.py',
             'pkg/pyproject.toml', 'setup.cfg', 'a.pth', 'Testing/util.py', 'pkg/testing.py', 'docs/test.md']
    assert [report.is_protected(p) for p in paths] == [_is_protected_test_or_config_path(p) for p in paths]


# New behaviour values per fixture task, with the thinking budget at 1024 (long step at 1003.52 tokens). Latency in
# the fixture is 1 + completion / 150 s per agent call and 5 s per summarizer call.
BEHAVIOUR = {
    'fx_submit': dict(first_edit_call=3, long_steps=1, long_step_s=8.3, long_steps_then_edit=0, model_s=24.1,
                      tool_s=10.5, compaction_s=5.0, completion_tokens_by_third=[610.0, 120.0, 120.0], test_runs=1,
                      test_runs_after_last_edit=1, test_runs_whole_file=1, test_runs_cut=0, repeated_calls=0,
                      failed_edit_repeats=0, scratch_write_failures=1, submit_calls=1),
    'fx_timecap': dict(first_edit_call=4, long_steps=1, long_step_s=28.3, long_steps_then_edit=0, model_s=54.5,
                       tool_s=66.0, compaction_s=10.0,
                       completion_tokens_by_third=[120.0, pytest.approx(4336 / 3), 120.0], test_runs=3,
                       test_runs_after_last_edit=2, test_runs_whole_file=3, test_runs_cut=1, repeated_calls=1,
                       failed_edit_repeats=1, scratch_write_failures=0, submit_calls=1),
    'fx_toolcap': dict(first_edit_call=2, long_steps=0, long_step_s=0.0, long_steps_then_edit=0, model_s=61.2,
                       tool_s=32.2, compaction_s=0.0, completion_tokens_by_third=[120.0] * 3, test_runs=0,
                       test_runs_after_last_edit=0, test_runs_whole_file=0, test_runs_cut=0, repeated_calls=0,
                       failed_edit_repeats=0, scratch_write_failures=0, submit_calls=0),
    'fx_turncap': dict(first_edit_call=None, long_steps=0, long_step_s=0.0, long_steps_then_edit=0, model_s=108.0,
                       tool_s=30.0, compaction_s=0.0, completion_tokens_by_third=[120.0] * 3, test_runs=0,
                       test_runs_after_last_edit=None, test_runs_whole_file=0, test_runs_cut=0, repeated_calls=0,
                       failed_edit_repeats=0, scratch_write_failures=0, submit_calls=0),
    'fx_nudge': dict(first_edit_call=2, long_steps=0, long_step_s=0.0, long_steps_then_edit=0, model_s=14.4,
                     tool_s=3.0, compaction_s=0.0, completion_tokens_by_third=[120.0] * 3, test_runs=0,
                     test_runs_after_last_edit=0, test_runs_whole_file=0, test_runs_cut=0, repeated_calls=0,
                     failed_edit_repeats=0, scratch_write_failures=0, submit_calls=0),
    'fx_overflow': dict(first_edit_call=1, long_steps=0, long_step_s=0.0, long_steps_then_edit=0, model_s=5.4,
                        tool_s=22.0, compaction_s=0.0, completion_tokens_by_third=[120.0] * 3, test_runs=1,
                        test_runs_after_last_edit=1, test_runs_whole_file=0, test_runs_cut=1, repeated_calls=0,
                        failed_edit_repeats=0, scratch_write_failures=0, submit_calls=0),
    'fx_zero': dict(first_edit_call=None, long_steps=0, long_step_s=0.0, long_steps_then_edit=0, model_s=0.0,
                    tool_s=0.0, compaction_s=0.0, completion_tokens_by_third=None, test_runs=0,
                    test_runs_after_last_edit=None, test_runs_whole_file=0, test_runs_cut=0, repeated_calls=0,
                    failed_edit_repeats=0, scratch_write_failures=0, submit_calls=0),
    'fx_late': dict(first_edit_call=1, long_steps=1, long_step_s=7.9, long_steps_then_edit=1, model_s=13.3,
                    tool_s=42.0, compaction_s=0.0, completion_tokens_by_third=[1030.0, 120.0, 120.0], test_runs=1,
                    test_runs_after_last_edit=1, test_runs_whole_file=0, test_runs_cut=0, repeated_calls=0,
                    failed_edit_repeats=0, scratch_write_failures=0, submit_calls=1),
    'fx_setup': dict(first_edit_call=None, long_steps=0, long_step_s=0.0, long_steps_then_edit=0, model_s=0.0,
                     tool_s=0.0, compaction_s=0.0, completion_tokens_by_third=None, test_runs=0,
                     test_runs_after_last_edit=None, test_runs_whole_file=0, test_runs_cut=0, repeated_calls=0,
                     failed_edit_repeats=0, scratch_write_failures=0, submit_calls=0),
}
BEHAVIOUR_FIELDS = tuple(BEHAVIOUR['fx_submit'])
BUDGET_FIELDS = ('long_steps', 'long_step_s', 'long_steps_then_edit')


def add_sampling(run: Path, thinking_budget: int | None) -> None:
    """The submission's sampling.yaml the way a pulled run carries it; the builder leaves it out so older-run tests
    keep reading max_output_tokens from the trace."""
    configs = run / 'output' / 'submission' / 'configs'
    configs.mkdir(parents=True, exist_ok=True)
    text = 'temperature: 0.2\nmax_output_tokens: 4096\n'
    if thinking_budget is not None:
        text += f'thinking_config:\n  thinking_budget: {thinking_budget}\n  include_thoughts: true\n'
    (configs / 'sampling.yaml').write_text(text)


@pytest.fixture(scope='module')
def behaviour(tmp_path_factory) -> dict:
    run = copy_run(tmp_path_factory.mktemp('behaviour'))
    add_sampling(run, 1024)
    return report.build_report(run, TASKS, CAPS)


@pytest.mark.parametrize('task_id', sorted(BEHAVIOUR))
def test_behaviour_values(behaviour, task_id):
    got = by_id(behaviour)[task_id]
    for key, want in BEHAVIOUR[task_id].items():
        assert got[key] == want, f'{task_id}.{key}: {got[key]!r} != {want!r}'


def test_behaviour_null_reasons(behaviour):
    tasks = by_id(behaviour)
    for task_id, reason in (('fx_turncap', 'no successful'), ('fx_zero', 'no successful'),
                            ('fx_setup', 'never started')):
        assert reason in tasks[task_id]['null_reasons']['first_edit_call'], task_id
    for task_id in ('fx_turncap', 'fx_zero', 'fx_setup'):
        assert 'no successful' in tasks[task_id]['null_reasons']['test_runs_after_last_edit'] or \
            'never started' in tasks[task_id]['null_reasons']['test_runs_after_last_edit']
    for task_id in ('fx_zero', 'fx_setup'):
        assert 'three' in tasks[task_id]['null_reasons']['completion_tokens_by_third']
    assert 'first_edit_call' not in tasks['fx_late']['null_reasons']


def test_behaviour_aggregates(behaviour):
    agg = behaviour['behaviour']
    assert agg['first_edit_call']['known'] == 6 and agg['first_edit_call']['unknown'] == 3
    assert agg['first_edit_call']['mean'] == pytest.approx(13 / 6)
    assert sum(agg['first_edit_call']['reasons'].values()) == 3
    assert agg['test_runs']['total'] == 6 and agg['test_runs']['known'] == 9
    assert agg['test_runs_after_last_edit']['total'] == 5 and agg['test_runs_after_last_edit']['unknown'] == 3
    assert agg['submit_calls']['total'] == 3
    assert agg['long_steps']['total'] == 3 and agg['long_steps_then_edit']['total'] == 1
    assert agg['model_s']['total'] == pytest.approx(24.1 + 54.5 + 61.2 + 108.0 + 14.4 + 5.4 + 13.3)
    assert agg['completion_tokens_by_third']['known'] == 7
    assert agg['completion_tokens_by_third']['mean'][0] == pytest.approx((610 + 120 * 5 + 1030) / 7)


def test_behaviour_needs_the_thinking_budget(full):
    for t in full['tasks']:
        for key in BUDGET_FIELDS:
            assert t[key] is None and 'thinking_budget' in t['null_reasons'][key], (t['id'], key)
    assert full['behaviour']['long_steps']['total'] is None and full['behaviour']['long_steps']['known'] == 0
    assert by_id(full)['fx_late']['first_edit_call'] == 1


def test_thinking_budget_must_be_set(tmp_path):
    run = copy_run(tmp_path)
    add_sampling(run, None)
    tasks = by_id(report.build_report(run, TASKS, CAPS))
    assert tasks['fx_late']['long_steps'] is None and 'thinking_budget' in tasks['fx_late']['null_reasons']['long_steps']


def test_long_step_threshold_has_two_percent_tolerance():
    assert [report.is_long(n, 1024) for n in (1003, 1004, 1024, 500)] == [False, True, True, False]
    assert report.is_long(1, None) is None


def test_behaviour_without_the_tap_matches_calls_by_prompt_size(tmp_path):
    run = copy_run(tmp_path)
    strip_recorded(run)
    add_sampling(run, 1024)
    tasks = by_id(report.build_report(run, TASKS, CAPS))
    for task_id, want in BEHAVIOUR.items():
        for key in ('model_s', 'compaction_s', 'long_step_s'):
            # Without the agent hook fx_setup has no trace, so its long step seconds are unknown.
            expected = None if (task_id, key) == ('fx_setup', 'long_step_s') else want[key]
            assert tasks[task_id][key] == expected, f'{task_id}.{key}'
    assert tasks['fx_setup']['null_reasons']['long_step_s'] == 'trace missing'


def test_behaviour_without_llm_calls(tmp_path):
    run = copy_run(tmp_path)
    strip_recorded(run)
    add_sampling(run, 1024)
    (run / 'output' / 'results' / 'llm_calls.json').unlink()
    tasks = by_id(report.build_report(run, TASKS, CAPS))
    late = tasks['fx_late']
    for key in ('model_s', 'compaction_s', 'long_step_s'):
        assert late[key] is None and late['null_reasons'][key], key
    assert (late['long_steps'], late['long_steps_then_edit'], late['tool_s']) == (1, 1, 42.0)


def test_behaviour_without_a_trace(tmp_path):
    run = tmp_path / 'bare'
    (run / 'output' / 'results').mkdir(parents=True)
    shutil.copy(RUN / 'output' / 'results' / 'task_results.jsonl', run / 'output' / 'results')
    add_sampling(run, 1024)
    task = by_id(report.build_report(run, TASKS, CAPS))['fx_submit']
    for key in BEHAVIOUR_FIELDS:
        assert task[key] is None and task['null_reasons'][key], key


@pytest.mark.parametrize('command, runs', [
    ('pytest', True), ('pytest tests -q', True), ('py.test -x', True), ('python -m pytest tests', True),
    ('python3 -m pytest', True), ('.venv/bin/python -m pytest -q', True), ('python3.12 -m pytest x', True),
    ('timeout 30 pytest tests | tail -n 30', True), ('timeout -s KILL 30 python -m pytest x', True),
    ('cd /workspace && python -m pytest tests/test_a.py', True), ('PYTHONPATH=. pytest', True),
    ('(cd sub; pytest -q)', True), ('pytest 2>&1 | tail', True), ('( pytest -q )', True),
    ('bash -c "cd /workspace && timeout 30 pytest tests -q | tail -n 30"', True), ("sh -c 'pytest -q'", True),
    ('python -B -m pytest', True), ('python3 -W error -m pytest x', True),
    ("bash -c 'echo pytest'", False), ('echo "done; pytest"', False),
    ("python3 - <<'EOF'\npytest -q\nEOF", False), ("cat > notes.txt <<EOF\npytest -q\nEOF\npytest tests", True),
    ("cat <<-EOF\n\tpytest\n\tEOF", False),
    ('grep -rn pytest .', False), ('pip show pytest', False), ('cat pytest.ini', False),
    ('python -c "import pytest; print(1)"', False), ('ls tests | grep test_', False), ('echo pytest', False),
    ('python -m pip install pytest', False), ('git grep "pytest"', False), ('', False),
])
def test_pytest_commands(command, runs):
    assert (report.pytest_args(command) is not None) is runs


@pytest.mark.parametrize('command, whole', [
    ('pytest tests/test_a.py -q', True), ('pytest', True), ('python -m pytest tests/test_k.py', True),
    ('pytest -k foo', False), ('pytest -kfoo tests/a.py', False), ('pytest tests/a.py::test_x', False),
    ('timeout 30 python -m pytest tests/a.py -q -k "a or b" | tail', False),
])
def test_whole_file_runs(command, whole):
    assert report.is_whole_file(report.pytest_args(command)) is whole


@pytest.mark.parametrize('text, summary', [
    ('1 passed in 0.12s', True), ('===== 3 passed, 1 warning in 2.31s =====', True),
    ('1 failed, 2 passed in 0.12s', True), ('no tests ran in 0.01s', True), ('2 errors in 0.5s', True),
    ('1 passed in 61.00s (0:01:01)', True), ('', False), ('1 passed', False), ('....F.', False),
    ('collected 3 items\n\ntests/test_a.py ..', False),
])
def test_pytest_summary_line(text, summary):
    assert report.has_summary_line(text) is summary


def test_counted_calls_follow_the_budget_gate():
    def outcome(name, result, args=None):
        return {'name': name, 'args': args or {}, 'result': result, 'ok': result is not None and
                result.get('status') == 'ok'}

    ok = {'status': 'ok'}
    refused = [outcome('submit_patch', ok), outcome('get_status', ok),
               outcome('search_code', {'status': 'error', 'error': "Tool 'search_code' not found.\nAvailable"}),
               outcome('edit_file', {'error': 'mandatory input parameters are not present: old_string'}),
               outcome('read_file', {'status': 'error', 'error_type': 'BudgetExceeded'}),
               outcome('read_file', {'status': 'error', 'error_type': 'TimeoutExceeded',
                                     'error_message': 'Session time budget exhausted (4.5 minutes)'})]
    counted = [outcome('read_file', ok), outcome('write_file', {'status': 'error', 'error_type': 'FileWriteError'}),
               outcome('run_command', None),
               outcome('run_command', {'status': 'error', 'error_type': 'TimeoutExceeded',
                                       'error_message': 'Command timed out after 120 seconds'})]
    assert [report.is_counted(c) for c in refused + counted] == [False] * 6 + [True] * 4


def test_tool_seconds_merge_overlapping_calls():
    outcomes = [{'ts': 12.0, 'at': 0, 'call_ts': 10.0}, {'ts': 13.0, 'at': 1, 'call_ts': 10.0},
                {'ts': 25.0, 'at': 2, 'call_ts': 20.0}, {'ts': None, 'at': 3, 'call_ts': 30.0}]
    assert report.tool_seconds(outcomes) == 8.0


def drop_task(run: Path, task_id: str) -> None:
    results = run / 'output' / 'results'
    path = results / 'task_results.jsonl'
    path.write_text(''.join(line for line in path.read_text().splitlines(keepends=True)
                            if json.loads(line)['instance_id'] != task_id))
    meta = json.loads((results / 'run_meta.json').read_text())
    meta['per_task'] = [r for r in meta['per_task'] if r['id'] != task_id]
    (results / 'run_meta.json').write_text(json.dumps(meta))


def edit_task(run: Path, task_id: str, **changes) -> None:
    results = run / 'output' / 'results'
    path = results / 'task_results.jsonl'
    lines = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row['instance_id'] == task_id and 'resolved' in changes:
            row['resolved'] = changes['resolved']
        lines.append(json.dumps(row))
    path.write_text('\n'.join(lines) + '\n')
    meta = json.loads((results / 'run_meta.json').read_text())
    for row in meta['per_task']:
        if row['id'] == task_id:
            row.update({k: v for k, v in changes.items() if k != 'resolved'})
    (results / 'run_meta.json').write_text(json.dumps(meta))


@pytest.fixture
def pair(tmp_path):
    """Reference and this run share seven tasks: the reference lacks fx_zero and this run lacks fx_late. They differ
    in the thinking budget, one resolve and one recorded agent time."""
    ref, this = copy_run(tmp_path / 'ref'), copy_run(tmp_path / 'this')
    add_sampling(ref, 1024)
    add_sampling(this, 2048)
    drop_task(ref, 'fx_zero')
    drop_task(this, 'fx_late')
    edit_task(ref, 'fx_nudge', resolved=False)
    edit_task(ref, 'fx_submit', agent_s=100.0)
    return ref, this


def compare_rows(cmp: dict) -> dict:
    return {row['metric']: row for row in cmp['metrics']}


def test_compare_two_runs(pair):
    ref_dir, this_dir = pair
    cmp = report.compare_reports(report.build_report(this_dir, TASKS, CAPS), report.build_report(ref_dir, TASKS, CAPS))
    assert cmp['shared'] == 7 and cmp['only_this'] == ['fx_zero'] and cmp['only_reference'] == ['fx_late']
    rows = compare_rows(cmp)
    assert (rows['resolved']['reference'], rows['resolved']['this'], rows['resolved']['diff']) == (1, 2, 1)
    assert rows['resolved']['n'] == 7
    assert rows['end: submit']['diff'] == 0 and rows['empty patches']['diff'] == 0
    agent = rows['agent seconds, mean']
    assert agent['n'] == 6 and agent['diff'] == pytest.approx(-34 / 6)
    assert (rows['long steps']['reference'], rows['long steps']['this'], rows['long steps']['diff']) == (2, 1, -1)
    assert rows['long step seconds, mean']['diff'] == pytest.approx(-8.3 / 7)
    assert rows['first edit call, mean']['n'] == 5 and rows['first edit call, mean']['diff'] == 0
    assert rows['malformed edit_file calls']['diff'] == 0 and rows['test runs']['reference'] == 5
    assert cmp['first_edit'] == {'both': 5, 'only_this': 0, 'only_reference': 0, 'neither': 2, 'unknown': 0}
    per_task = {t['id']: t for t in cmp['tasks']}
    assert set(per_task) == {'fx_submit', 'fx_timecap', 'fx_toolcap', 'fx_turncap', 'fx_nudge', 'fx_overflow',
                             'fx_setup'}
    assert per_task['fx_nudge']['reference']['resolved'] is False and per_task['fx_nudge']['this']['resolved'] is True
    assert per_task['fx_submit']['reference']['agent_s'] == 100.0 and per_task['fx_submit']['this']['long_steps'] == 0
    assert per_task['fx_submit']['reference']['long_steps'] == 1
    text = report.render_compare(cmp)
    assert 'fx_zero' in text and 'fx_late' in text and 'Shared tasks: 7' in text
    assert 'significan' not in text.replace('makes no claim about significance', '')
    budgets = "{'timeout_seconds': 120, 'max_tool_calls': 30, 'max_time_minutes': 7.0, 'max_turns': 60}"
    assert f'Budgets: reference {budgets} (run_meta.json); this run {budgets} (run_meta.json).' in text
    assert 'Model-call attribution: reference window; this run window.' in text
    assert cmp['warnings'] == [] and 'warning' not in text


def test_compare_warns_when_the_time_caps_differ(pair):
    ref_dir, this_dir = pair
    meta_path = ref_dir / 'output' / 'results' / 'run_meta.json'
    meta = json.loads(meta_path.read_text())
    meta['budgets']['max_time_minutes'] = 4.5
    meta_path.write_text(json.dumps(meta))
    cmp = report.compare_reports(report.build_report(this_dir, TASKS, CAPS), report.build_report(ref_dir, TASKS, CAPS))
    assert len(cmp['warnings']) == 1 and '4.5 min' in cmp['warnings'][0] and '7 min' in cmp['warnings'][0]
    assert f'warning: {cmp["warnings"][0]}' in report.render_compare(cmp)


def test_compare_run_with_itself_has_no_differences(tmp_path):
    run = copy_run(tmp_path)
    add_sampling(run, 1024)
    rep = report.build_report(run, TASKS, CAPS)
    cmp = report.compare_reports(rep, report.build_report(run, TASKS, CAPS))
    assert cmp['shared'] == 9 and cmp['only_this'] == [] and cmp['only_reference'] == []
    assert all(row['diff'] in (0, 0.0, None) for row in cmp['metrics'])
    assert all(row['reference'] == row['this'] for row in cmp['metrics'])
    assert any(row['diff'] == 0 for row in cmp['metrics'])


def test_compare_leaves_missing_values_out_of_the_pairs(tmp_path):
    ref = copy_run(tmp_path / 'ref')
    this = copy_run(tmp_path / 'this')
    add_sampling(this, 1024)
    cmp = report.compare_reports(report.build_report(this, TASKS, CAPS), report.build_report(ref, TASKS, CAPS))
    row = compare_rows(cmp)['long steps']
    assert row['n'] == 0 and row['reference'] is None and row['this'] is None and row['diff'] is None


def test_compare_cli_writes_files(pair):
    ref, this = pair
    res = subprocess.run([sys.executable, str(REPORT_PY), str(this), '--tasks', str(TASKS), '--compare', str(ref)],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert res.stdout.count('\n') > 2 and 'Shared tasks: 7' in res.stdout
    cmp = json.loads((this / 'compare.json').read_text())
    assert cmp['shared'] == 7 and (this / 'compare.md').read_text() == report.render_compare(cmp)
    assert (this / 'report.json').is_file() and not (ref / 'report.json').exists()
    assert not (ref / 'compare.json').exists()


def test_compare_cli_needs_the_other_run(tmp_path):
    run = copy_run(tmp_path)
    res = subprocess.run([sys.executable, str(REPORT_PY), str(run), '--tasks', str(TASKS), '--compare',
                          str(tmp_path / 'absent')], capture_output=True, text=True)
    assert res.returncode == 2 and 'no task_results.jsonl' in res.stderr


def test_scratch_write_inside_the_workspace_is_not_the_first_edit(behaviour):
    nudge = by_id(behaviour)['fx_nudge']
    assert (nudge['first_edit_call'], nudge['first_edit_s']) == (2, 31.0)
    assert 'first_edit_call' not in nudge['null_reasons']


def test_source_edits():
    patch_paths = {'pkg/core.py', 'pkg/new.py'}
    cases = [('edit_file', {'filepath': 'pkg/core.py'}, True), ('edit_file', {'filepath': 'tests/test_a.py'}, False),
             ('write_file', {'filepath': '/workspace/pkg/new.py'}, True), ('write_file', {'filepath': 'scratch.py'}, False),
             ('write_file', {'filepath': 'tests/test_b.py'}, False), ('read_file', {'filepath': 'pkg/core.py'}, False)]
    assert [report.source_edit_call(n, a, patch_paths) for n, a, _ in cases] == [w for _, _, w in cases]
    assert report.source_edit_call('write_file', {'filepath': 'scratch.py'}, None) is True
    assert report.source_edit_call('write_file', {'filepath': 'scratch.py'}, set()) is False


def test_edit_attempts_after_a_long_step_must_be_source_edits():
    steps = [{'prompt': 1, 'completion': 1100, 'calls': [{'name': 'write_file', 'args': {'filepath': '/tmp/r.py'}}]},
             {'prompt': 2, 'completion': 1100, 'calls': [{'name': 'edit_file', 'args': {'filepath': 'pkg/a.py'}}]},
             {'prompt': 3, 'completion': 1100, 'calls': [{'name': 'write_file', 'args': {'filepath': 'scratch.py'}}]},
             {'prompt': 4, 'completion': 50, 'calls': [{'name': 'edit_file', 'args': {'filepath': 'pkg/a.py'}}]}]
    out, _ = report.step_behaviour(steps, (1024, None), None, 'no calls', {'pkg/a.py'})
    assert (out['long_steps'], out['long_steps_then_edit']) == (3, 1)


def test_write_without_a_patch_keeps_the_old_rule(tmp_path):
    run = copy_run(tmp_path)
    (run / 'output' / 'results' / 'patches' / 'fx_nudge.patch').unlink()
    nudge = by_id(report.build_report(run, TASKS, CAPS))['fx_nudge']
    assert nudge['first_edit_call'] == 1


def outcome_at(at, name, args, ok=True, result=None):
    return {'name': name, 'args': args, 'at': at, 'ok': ok, 'result': result or {'status': 'ok'}, 'ts': at + 0.5,
            'call_ts': at}


def test_repeat_after_an_edit_is_a_recheck():
    probe = {'command': 'python3 -c "import pkg"'}
    outcomes = [outcome_at(0, 'run_command', probe), outcome_at(1, 'run_command', probe),
                outcome_at(2, 'edit_file', {'filepath': 'pkg/a.py'}), outcome_at(3, 'run_command', probe),
                outcome_at(4, 'run_command', probe)]
    got, _ = report.trace_behaviour(outcomes, [outcomes[2]], True)
    assert got['repeated_calls'] == 2
    failed = outcome_at(5, 'write_file', {'filepath': 'x.py'}, ok=False, result={'status': 'error'})
    got, _ = report.trace_behaviour(outcomes[:2] + [failed, outcome_at(6, 'run_command', probe)], [], True)
    assert got['repeated_calls'] == 2


def command_error(stdout='', stderr='', code=1):
    return {'status': 'error', 'error_type': 'CommandError', 'error_message': stderr or stdout,
            'details': {'stdout': stdout, 'stderr': stderr, 'exit_code': code}}


@pytest.mark.parametrize('result, kind', [
    (command_error(), 'no_output'),
    (command_error(stderr='Traceback (most recent call last):\n  File "<string>", line 1\nStopIteration\n'),
     'python_error'),
    (command_error(stdout='x: True\n', stderr='Traceback (most recent call last):\nAssertionError\n'), 'python_error'),
    (command_error(stderr='  File "<string>", line 1\n    a b\n      ^\nSyntaxError: invalid syntax\n'),
     'python_syntax'),
    (command_error(stderr='  File "<stdin>", line 3\n    print(x\n         ^\nSyntaxError: \'(\' was never closed\n'),
     'python_syntax'),
    (command_error(stderr='  File "<string>", line 2\n    y = 1\nIndentationError: unexpected indent\n'),
     'python_syntax'),
    (command_error(stderr='bash: -c: line 1: syntax error near unexpected token `)\'', code=2), 'shell_error'),
    (command_error(stderr='  File "/tmp/r.py", line 1\n    a b\nSyntaxError: invalid syntax\n'), 'shell_error'),
    (command_error(stderr="python3: can't open file 'x.py': [Errno 2] No such file or directory", code=2), 'shell_error'),
    (command_error(stderr='bash: foo: command not found', code=127), 'shell_error'),
    (command_error(stdout='1 failed in 0.3s'), 'other'),
    ({'status': 'error', 'error_type': 'TimeoutExceeded', 'error_message': 'Command timed out after 120 seconds'},
     'timeout'),
    ({'status': 'error', 'error_type': 'TimeoutExceeded',
      'error_message': 'Session time budget exhausted (4.5 minutes)'}, 'refused'),
    ({'status': 'error', 'error_type': 'BudgetExceeded', 'error_message': 'Tool call budget exhausted (30 calls)'},
     'refused'),
])
def test_failed_command_kinds(result, kind):
    assert report.failed_command_kind(result) == kind


def test_failed_commands_in_the_fixture(behaviour):
    for t in behaviour['tasks']:
        want = {'other': 1} if t['id'] == 'fx_timecap' else {}
        assert t['failed_commands'] == sum(want.values()), t['id']
        for kind in report.FAILED_KINDS:
            assert t[f'failed_commands_{kind}'] == want.get(kind, 0), (t['id'], kind)
    assert behaviour['behaviour']['failed_commands']['total'] == 1
    assert behaviour['behaviour']['failed_commands_other']['total'] == 1


def edit_meta(run: Path, **changes) -> None:
    path = run / 'output' / 'results' / 'run_meta.json'
    meta = json.loads(path.read_text())
    for key, value in changes.items():
        if value is None:
            meta.pop(key, None)
        else:
            meta[key] = value
    path.write_text(json.dumps(meta))


def edit_result(run: Path, task_id: str, **fields) -> None:
    path = run / 'output' / 'results' / 'task_results.jsonl'
    lines = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row['instance_id'] == task_id:
            row.update(fields)
        lines.append(json.dumps(row))
    path.write_text('\n'.join(lines) + '\n')


def healthy_run(tmp_path: Path) -> Path:
    """The fixture without its two infrastructure failures (fx_zero, fx_setup) and with nothing resolved or missing."""
    run = copy_run(tmp_path)
    for task_id in ('fx_zero', 'fx_setup'):
        drop_task(run, task_id)
    meta = json.loads((run / 'output' / 'results' / 'run_meta.json').read_text())
    edit_meta(run, run_cfg={**meta['run_cfg'], 'task_ids': [r['id'] for r in meta['per_task']]})
    return run


def checks_of(run: Path) -> dict:
    return report.build_report(run, TASKS, CAPS)['health']['checks']


def test_fixture_run_is_unhealthy(full):
    health = full['health']
    assert health['verdict'] == 'unhealthy'
    assert health['reasons'] == ['harness_error: fx_zero, fx_setup', 'no_model_call: fx_zero, fx_setup',
                                 'llm_error: fx_zero']
    got = {name: (c['status'], c['count'], c['tasks']) for name, c in health['checks'].items()}
    assert got == {'run_complete': ('ok', 0, []), 'missing_tasks': ('ok', 0, []), 'harness_error': ('failed', 2, ['fx_zero', 'fx_setup']),
                   'no_model_call': ('failed', 2, ['fx_zero', 'fx_setup']), 'record_error': ('ok', 0, []),
                   'llm_error': ('failed', 1, ['fx_zero']), 'verification_error': ('ok', 0, []),
                   'server_start': ('ok', 0, [])}
    assert all(c['note'] for c in health['checks'].values())


def test_zero_resolved_without_errors_is_healthy(tmp_path):
    run = healthy_run(tmp_path)
    for task_id in ('fx_submit', 'fx_nudge', 'fx_late'):
        edit_task(run, task_id, resolved=False)
    health = report.build_report(run, TASKS, CAPS)['health']
    assert report.build_report(run, TASKS, CAPS)['run']['resolved'] == 0
    assert health['verdict'] == 'healthy' and health['reasons'] == []
    assert {c['status'] for c in health['checks'].values()} == {'ok'}


def test_missing_task_is_named(tmp_path):
    run = healthy_run(tmp_path)
    cfg = json.loads((run / 'output' / 'results' / 'run_meta.json').read_text())['run_cfg']
    edit_meta(run, run_cfg={**cfg, 'task_ids': cfg['task_ids'] + ['fx_ghost']})
    health = report.build_report(run, TASKS, CAPS)['health']
    assert health['checks']['missing_tasks']['tasks'] == ['fx_ghost']
    assert health['checks']['missing_tasks']['status'] == 'failed' and health['verdict'] == 'unhealthy'


def test_harness_exception_in_a_row_is_a_harness_error(tmp_path):
    run = healthy_run(tmp_path)
    edit_task(run, 'fx_submit', raised='RuntimeError')
    checks = checks_of(run)
    assert checks['harness_error']['tasks'] == ['fx_submit'] and checks['harness_error']['status'] == 'failed'
    assert checks['llm_error']['status'] == 'ok'


def test_task_without_a_model_call_is_named(tmp_path):
    run = healthy_run(tmp_path)
    edit_result(run, 'fx_late', total_llm_calls=0)
    checks = checks_of(run)
    assert checks['no_model_call']['tasks'] == ['fx_late'] and checks['no_model_call']['status'] == 'failed'
    assert checks['harness_error']['status'] == 'ok'


def test_failed_eval_record_is_named(tmp_path):
    run = healthy_run(tmp_path)
    edit_task(run, 'fx_nudge', record_error="AttributeError('x')")
    checks = checks_of(run)
    assert checks['record_error']['tasks'] == ['fx_nudge'] and checks['record_error']['status'] == 'failed'


def test_server_error_ending_is_an_llm_error_but_overflow_is_not(tmp_path):
    run = healthy_run(tmp_path)
    edit_task(run, 'fx_late', agent_error='Sandbox execution error: litellm.InternalServerError: boom')
    checks = checks_of(run)
    assert checks['llm_error']['tasks'] == ['fx_late'] and checks['harness_error']['tasks'] == ['fx_late']
    assert 'fx_overflow' not in checks['llm_error']['tasks'] + checks['harness_error']['tasks']


def test_verification_that_could_not_run_is_told_from_tests_that_failed(tmp_path):
    run = healthy_run(tmp_path)
    edit_result(run, 'fx_toolcap', error='Failed to apply test_patch: patch does not apply', test_exit_code=-1,
                agent_patch_size=0)
    edit_result(run, 'fx_nudge', error='Failed to apply agent patch: corrupt patch', test_exit_code=1)
    edit_result(run, 'fx_late', error='Evaluation error: docker went away', test_exit_code=-1)
    checks = checks_of(run)
    assert checks['verification_error']['tasks'] == ['fx_toolcap', 'fx_late']
    assert checks['verification_error']['status'] == 'failed'


def test_missing_vllm_startup_fails_server_start(tmp_path):
    run = healthy_run(tmp_path)
    edit_meta(run, vllm_startup_s=None)
    health = report.build_report(run, TASKS, CAPS)['health']
    check = health['checks']['server_start']
    assert (check['status'], check['count'], check['tasks']) == ('failed', 1, [])
    assert health['reasons'] == ['server_start: vllm_startup_s not recorded in run_meta.json']


def test_checks_the_data_cannot_decide_are_unknown(tmp_path):
    run = healthy_run(tmp_path)
    cfg = json.loads((run / 'output' / 'results' / 'run_meta.json').read_text())['run_cfg']
    cfg.pop('task_ids')
    edit_meta(run, run_cfg=cfg)
    health = report.build_report(run, TASKS, CAPS)['health']
    check = health['checks']['missing_tasks']
    assert (check['status'], check['count'], check['tasks']) == ('unknown', None, []) and 'task_ids' in check['note']
    assert health['verdict'] == 'healthy'
    assert report.health_line(health) == 'Health: healthy (1 check unknown)'


def test_run_without_run_meta_did_not_finish(tmp_path):
    run = tmp_path / 'bare'
    (run / 'output' / 'results').mkdir(parents=True)
    shutil.copy(RUN / 'output' / 'results' / 'task_results.jsonl', run / 'output' / 'results')
    health = report.build_report(run, TASKS, CAPS)['health']
    checks = health['checks']
    assert checks['run_complete']['status'] == 'failed' and 'eval.py:588' in checks['run_complete']['note']
    assert 'run did not finish: no run_meta.json' in health['reasons']
    assert health['verdict'] == 'unhealthy'
    for name in ('missing_tasks', 'record_error', 'server_start'):
        assert checks[name]['status'] == 'unknown' and checks[name]['note'], name


def test_finished_run_is_complete(tmp_path):
    assert checks_of(healthy_run(tmp_path))['run_complete']['status'] == 'ok'


def test_health_line_forms():
    ok = {'verdict': 'healthy', 'reasons': [], 'checks': {'a': {'status': 'ok'}, 'b': {'status': 'unknown'},
                                                         'c': {'status': 'unknown'}}}
    assert report.health_line(ok) == 'Health: healthy (2 checks unknown)'
    assert report.health_line({'verdict': 'healthy', 'reasons': [], 'checks': {}}) == 'Health: healthy'
    bad = {'verdict': 'unhealthy', 'reasons': ['x: t1', 'y: t2'], 'checks': {}}
    assert report.health_line(bad) == 'Health: unhealthy (x: t1; y: t2)'


def test_report_md_and_stdout_carry_the_health_line(tmp_path):
    run = copy_run(tmp_path)
    res = run_cli(run)
    assert res.returncode == 0, res.stderr
    health = json.loads((run / 'report.json').read_text())['health']
    line = report.health_line(health)
    md = (run / 'report.md').read_text().splitlines()
    assert md[0].startswith('# Run report') and md[2] == line and line.startswith('Health: unhealthy (')
    assert res.stdout.splitlines()[1] == line


def test_healthy_run_prints_a_healthy_line_and_keeps_the_exit_code(tmp_path):
    run = healthy_run(tmp_path)
    res = run_cli(run)
    assert res.returncode == 0 and res.stdout.splitlines()[1] == 'Health: healthy'


def test_timing_meta_carries_the_health_object(tmp_path):
    run = copy_run(tmp_path)
    assert run_cli(run).returncode == 0
    rep = json.loads((run / 'report.json').read_text())
    timing = json.loads((run / 'timing_meta.json').read_text())
    assert timing['health'] == rep['health'] and timing['health']['verdict'] == 'unhealthy'


def compare_pair(tmp_path: Path, sick: bool) -> tuple[dict, str]:
    ref, this = healthy_run(tmp_path / 'ref'), healthy_run(tmp_path / 'this')
    if sick:
        edit_task(this, 'fx_late', raised='RuntimeError')
    cmp = report.compare_reports(report.build_report(this, TASKS, CAPS), report.build_report(ref, TASKS, CAPS))
    return cmp, report.render_compare(cmp)


def test_compare_with_an_unhealthy_run_is_not_valid(tmp_path):
    cmp, text = compare_pair(tmp_path, sick=True)
    assert cmp['valid'] is False
    assert cmp['health']['this']['verdict'] == 'unhealthy' and cmp['health']['reference']['verdict'] == 'healthy'
    first = text.splitlines()[0]
    assert first == f'Comparison not valid for a decision: this run {cmp["this"]} is unhealthy (harness_error: fx_late).'
    assert 'Shared tasks: 7' in text


def test_compare_of_two_healthy_runs_is_valid(tmp_path):
    cmp, text = compare_pair(tmp_path, sick=False)
    assert cmp['valid'] is True and cmp['health']['this']['verdict'] == 'healthy'
    assert text.startswith('# Comparison')


def test_compare_names_both_runs_when_both_are_unhealthy(pair):
    ref, this = pair
    text = report.render_compare(report.compare_reports(report.build_report(this, TASKS, CAPS),
                                                        report.build_report(ref, TASKS, CAPS)))
    first = text.splitlines()[0]
    assert first.count('is unhealthy') == 2 and first.startswith('Comparison not valid for a decision: this run')


@pytest.mark.parametrize('error_class', ['InternalServerError', 'APIError', 'ServiceUnavailableError',
                                         'BadGatewayError', 'GatewayTimeoutError', 'RateLimitError',
                                         'APIConnectionError', 'OverloadedError', 'OpenAIError', 'Timeout'])
def test_every_server_side_class_is_an_llm_error(tmp_path, error_class):
    run = healthy_run(tmp_path)
    edit_task(run, 'fx_late', agent_error=f'Sandbox execution error: litellm.{error_class}: down')
    checks = checks_of(run)
    assert checks['llm_error']['tasks'] == ['fx_late'] and checks['llm_error']['status'] == 'failed'


@pytest.mark.parametrize('error_class', ['BadRequestError', 'UnprocessableEntityError', 'NotFoundError',
                                         'AuthenticationError', 'PermissionDeniedError',
                                         'ContentPolicyViolationError', 'UnsupportedParamsError'])
def test_request_side_errors_do_not_make_a_run_unhealthy(tmp_path, error_class):
    run = healthy_run(tmp_path)
    edit_task(run, 'fx_late', agent_error=f'Sandbox execution error: litellm.{error_class}: rejected')
    health = report.build_report(run, TASKS, CAPS)['health']
    assert health['verdict'] == 'healthy'
    for name in ('harness_error', 'llm_error'):
        assert health['checks'][name]['status'] == 'ok' and health['checks'][name]['tasks'] == []
    assert f'fx_late ({error_class})' in health['checks']['harness_error']['note']


def test_context_overflow_is_listed_as_request_side(tmp_path):
    health = report.build_report(healthy_run(tmp_path), TASKS, CAPS)['health']
    assert 'fx_overflow (context_overflow)' in health['checks']['harness_error']['note']


@pytest.mark.parametrize('error', ['Missing test specification (empty test_patch)', 'Evaluation error: gone',
                                   'Snapshot file not found: x or .tgz'])
def test_every_verification_prefix_fails_the_check(tmp_path, error):
    run = healthy_run(tmp_path)
    edit_result(run, 'fx_toolcap', error=error, test_exit_code=-1)
    checks = checks_of(run)
    assert checks['verification_error']['tasks'] == ['fx_toolcap']


def test_test_patch_failure_counts_only_without_an_agent_patch(tmp_path):
    run = healthy_run(tmp_path)
    error = 'Failed to apply test_patch: conflict'
    edit_result(run, 'fx_toolcap', error=error, test_exit_code=-1, agent_patch_size=0)
    edit_result(run, 'fx_late', error=error, test_exit_code=-1, agent_patch_size=120)
    check = checks_of(run)['verification_error']
    assert check['tasks'] == ['fx_toolcap'] and check['status'] == 'failed'
    assert 'fx_late' in check['note'] and 'fx_toolcap' not in check['note']
    edit_result(run, 'fx_toolcap', agent_patch_size=5)
    check = checks_of(run)['verification_error']
    assert check['status'] == 'ok' and 'fx_late' in check['note'] and 'fx_toolcap' in check['note']


def lose_session_end(run: Path, task_id: str) -> None:
    """An unresolved task whose session end the data does not tell: no agent_error record and no trace."""
    edit_task(run, task_id, resolved=False)
    path = run / 'output' / 'results' / 'run_meta.json'
    meta = json.loads(path.read_text())
    for row in meta['per_task']:
        if row['id'] == task_id:
            row.pop('agent_error')
    path.write_text(json.dumps(meta))
    (run / 'output' / 'results' / 'traces' / f'trace_{task_id}.json').unlink()


def test_unknown_session_end_leaves_error_checks_unknown(tmp_path):
    run = healthy_run(tmp_path)
    lose_session_end(run, 'fx_late')
    health = report.build_report(run, TASKS, CAPS)['health']
    assert by_id(report.build_report(run, TASKS, CAPS))['fx_late']['end'] is None
    for name in ('harness_error', 'llm_error'):
        assert health['checks'][name]['status'] == 'unknown', name
    assert health['verdict'] == 'healthy'
    assert report.health_line(health) == 'Health: healthy (2 checks unknown)'


def test_run_without_the_agent_hook_leaves_llm_error_unknown(tmp_path):
    run = healthy_run(tmp_path)
    edit_meta(run, recording={'agent_hook': False, 'llm_tap': False, 'strip_hook': True})
    check = checks_of(run)['llm_error']
    assert check['status'] == 'unknown' and 'agent hook' in check['note']


def test_compare_with_only_the_reference_unhealthy_is_not_valid(tmp_path):
    ref, this = healthy_run(tmp_path / 'ref'), healthy_run(tmp_path / 'this')
    edit_task(ref, 'fx_late', raised='RuntimeError')
    cmp = report.compare_reports(report.build_report(this, TASKS, CAPS), report.build_report(ref, TASKS, CAPS))
    assert cmp['valid'] is False
    first = report.render_compare(cmp).splitlines()[0]
    assert f'the reference {cmp["reference"]} is unhealthy' in first and 'this run' not in first


def test_compare_without_shared_tasks_is_not_valid(tmp_path):
    ref, this = healthy_run(tmp_path / 'ref'), healthy_run(tmp_path / 'this')
    ids = json.loads((this / 'output' / 'results' / 'run_meta.json').read_text())['per_task']
    for row in ids[:4]:
        drop_task(ref, row['id'])
    for row in ids[4:]:
        drop_task(this, row['id'])
    for run, kept in ((ref, ids[4:]), (this, ids[:4])):
        edit_meta(run, run_cfg={**json.loads((run / 'output' / 'results' / 'run_meta.json').read_text())['run_cfg'],
                                'task_ids': [r['id'] for r in kept]})
    cmp = report.compare_reports(report.build_report(this, TASKS, CAPS), report.build_report(ref, TASKS, CAPS))
    assert cmp['health']['this']['verdict'] == cmp['health']['reference']['verdict'] == 'healthy'
    assert cmp['shared'] == cmp['shared_tasks'] == 0 and cmp['valid'] is False
    assert 'share no task' in report.render_compare(cmp).splitlines()[0]


def test_partial_overlap_stays_valid(tmp_path):
    cmp, text = compare_pair(tmp_path, sick=False)
    assert cmp['shared_tasks'] == 7 and cmp['valid'] is True and text.startswith('# Comparison')


def call(latency, completion, prompt=1000, kind='agent') -> dict:
    return {'latency_s': latency, 'completion_tokens': completion, 'prompt_tokens': prompt, 'kind': kind}


def write_calls(run: Path, calls: list | None) -> None:
    path = run / 'output' / 'results' / 'llm_calls.json'
    if calls is None:
        path.unlink()
    else:
        path.write_text(json.dumps(calls))


SPEED_CALLS = [call(2.0, 100, 1000), call(4.0, 100, 2000), call(5.0, 100, 3000), call(0.0, 50), call(3.0, 0),
               call(2.0, 400, 9000, kind='compaction')]


def test_speed_over_literal_calls(tmp_path):
    run = copy_run(tmp_path)
    write_calls(run, SPEED_CALLS)
    speed = report.build_report(run, TASKS, CAPS)['speed']
    # rates are 50, 25 and 20 tokens per second; the zero-latency and zero-token calls and the compaction call are out
    assert speed['concurrency'] == 1 and speed['calls'] == 3 and speed['skipped'] == 2
    assert speed['compaction_calls'] == 1 and speed['note'] is None
    assert speed['output_tokens_per_s_median'] == 25.0 and speed['output_tokens_per_s_mean'] == pytest.approx(31.67)
    # 300 tokens over 2 + 4 + 5 seconds
    assert speed['output_tokens_per_s_total'] == 27.27
    assert speed['latency_s_median'] == 4.0 and speed['prompt_tokens_median'] == 2000


@pytest.mark.parametrize('calls', [None, []])
def test_speed_without_usable_calls_is_null_with_a_note(tmp_path, calls):
    run = copy_run(tmp_path)
    write_calls(run, calls)
    speed = report.build_report(run, TASKS, CAPS)['speed']
    numbers = ('output_tokens_per_s_median', 'output_tokens_per_s_mean', 'output_tokens_per_s_total',
               'latency_s_median', 'prompt_tokens_median')
    assert all(speed[k] is None for k in numbers) and speed['calls'] == 0 and speed['note']
    assert 'Speed: not available' in report.render_md(report.build_report(run, TASKS, CAPS))


def test_speed_line_in_report_md(tmp_path):
    run = copy_run(tmp_path)
    write_calls(run, SPEED_CALLS)
    text = report.render_md(report.build_report(run, TASKS, CAPS))
    lines = text.splitlines()
    health = next(i for i, line in enumerate(lines) if line.startswith('Health:'))
    assert lines[health + 1] == ('Speed: 25.0 output tokens per second (median over 3 calls; 27.3 by totals), '
                                 'concurrency 1')


def test_speed_line_carries_the_real_concurrency(tmp_path):
    run = copy_run(tmp_path)
    write_calls(run, SPEED_CALLS)
    meta = json.loads((run / 'output' / 'results' / 'run_meta.json').read_text())
    edit_meta(run, run_cfg={**meta['run_cfg'], 'concurrency': 3})
    text = report.render_md(report.build_report(run, TASKS, CAPS))
    assert 'calls; 27.3 by totals), concurrency 3' in text


def test_speed_without_kind_field_cannot_exclude_compaction(tmp_path):
    run = copy_run(tmp_path)
    write_calls(run, [{k: v for k, v in c.items() if k != 'kind'} for c in SPEED_CALLS])
    speed = report.build_report(run, TASKS, CAPS)['speed']
    assert speed['compaction_calls'] is None and 'kind' in speed['note']
    assert speed['calls'] == 4 and speed['output_tokens_per_s_median'] == 37.5


@pytest.fixture
def speed_pair(tmp_path):
    ref, this = copy_run(tmp_path / 'ref'), copy_run(tmp_path / 'this')
    write_calls(ref, [call(2.0, 100), call(4.0, 100), call(5.0, 100)])
    write_calls(this, [call(10.0, 100), call(20.0, 100), call(40.0, 100)])
    return ref, this


def speed_compare(ref: Path, this: Path) -> tuple[dict, str]:
    cmp = report.compare_reports(report.build_report(this, TASKS, CAPS), report.build_report(ref, TASKS, CAPS))
    return cmp['speed'], report.render_compare(cmp)


def test_compare_slowdown(speed_pair):
    speed, text = speed_compare(*speed_pair)
    # medians are 25 and 5 tokens per second; totals are 300 over 11 seconds and 300 over 70 seconds
    assert speed['reference'] == 25.0 and speed['this'] == 5.0
    assert speed['reference_total'] == 27.27 and speed['this_total'] == 4.29
    assert speed['slowdown'] == 6.36
    assert 'Speed: reference 27.3 output tokens per second, this run 4.3, slowdown 6.36' in text
    assert 'not comparable' not in text


def test_compare_slowdown_is_null_when_a_run_has_no_calls(speed_pair):
    ref, this = speed_pair
    write_calls(this, None)
    speed, text = speed_compare(ref, this)
    assert speed['this'] is None and speed['slowdown'] is None and 'slowdown null' in text


def test_compare_warns_only_when_concurrency_differs(speed_pair):
    ref, this = speed_pair
    assert speed_compare(ref, this)[0]['concurrency_differs'] is False
    meta = json.loads((this / 'output' / 'results' / 'run_meta.json').read_text())
    edit_meta(this, run_cfg={**meta['run_cfg'], 'concurrency': 3})
    speed, text = speed_compare(ref, this)
    assert speed['concurrency_differs'] is True and speed['this_concurrency'] == 3
    assert 'not comparable until the time cap is scaled by the slowdown' in text


V4_SCRIPT = """python3 - <<'EOF'
p = 'pkg/core.py'
t = open(p, newline='').read()
old = r'''
x = 1
'''.strip('\\n')
n = t.count(old)
if n == 1: open(p, 'w').write(t.replace(old, 'x = 2'))
print(n, 'found,', 'written' if n == 1 else 'unchanged, reread')
EOF"""
V3_SCRIPT = """python3 - <<'EOF'
file_path = 'pkg/core.py'
with open(file_path, 'r') as f:
    content = f.read()
with open(file_path, 'w') as f:
    f.write(content.replace('a', 'b'))
print('Successfully replaced')
EOF"""


def ok_run(stdout='', stderr='', code=0):
    return {'status': 'ok', 'stdout': stdout, 'stderr': stderr, 'exit_code': code}


@pytest.mark.parametrize('result, state', [
    (ok_run('1 found, written\n'), 'written'),
    (ok_run('1 matches, written\n'), 'written'),
    (ok_run('0 found, unchanged, reread\n'), 'failed'),
    (ok_run('3 found, unchanged\n'), 'failed'),
    (ok_run('2 matches, unchanged\n'), 'failed'),
    (command_error(stderr='SyntaxError: bad', code=1), 'failed'),
    (ok_run('Traceback (most recent call last):\n  File "<stdin>", line 3\nKeyError: 1\n'), 'failed'),
    (ok_run('ok\n', code=2), 'failed'),
    (ok_run('Successfully replaced\n'), 'written'),
    (ok_run(''), 'written'),
    (ok_run('2\n'), 'written'),
    (ok_run('0 replacements\n'), 'failed'),
    (ok_run('0\n'), 'failed'),
])
def test_scripted_edit_outcome_forms(result, state):
    assert report.script_state(result) == state


@pytest.mark.parametrize('command, paths', [
    (V4_SCRIPT, ['pkg/core.py']),
    (V3_SCRIPT, ['pkg/core.py']),
    ("PYTHONPATH=. python3 - <<'EOF'\nfrom pathlib import Path\nPath('a/b.py').write_text('x')\nEOF", ['a/b.py']),
    ("python - <<EOF\nopen(\"m.py\", \"a\").write('x')\nEOF", ['m.py']),
    ("python3 - <<'EOF'\nlines = []\nwith open('pkg/a.py', 'w') as f:\n    f.writelines(lines)\nEOF", ['pkg/a.py']),
    ("python3 - <<'EOF'\nprint(1)\nEOF", None),
    ("python3 - <<'EOF'\nprint(open('a.py').read())\nEOF", None),
    ("python3 - <<'EOF'\nimport sys\nsys.stdout.write('x')\nEOF", None),
    ("cat <<'EOF' > f.py\nopen('a', 'w').write('x')\nEOF", None),
    ("python3 -c \"open('a.py', 'w').write('x')\"", None),
])
def test_script_write_paths(command, paths):
    assert report.script_write_paths(command) == paths


def scripted(at, command, result, ts=None):
    return outcome_at(at, 'run_command', {'command': command}, ok=result.get('status') == 'ok', result=result)


def source_events(command, result, edit_ts=110.0):
    return [{'type': 'task_prompt', 'ts': 100.0, 'elapsed': 5.0, 'content': ''},
            {'type': 'tool_call', 'name': 'run_command', 'args': {'command': command}, 'ts': edit_ts - 2,
             'usage': {'prompt_tokens': 10, 'completion_tokens': 5}},
            {'type': 'tool_response', 'name': 'run_command', 'result': json.dumps(result), 'ts': edit_ts},
            {'type': 'tool_call', 'name': 'run_command', 'args': {'command': 'timeout 30 pytest -q tests/test_a.py'},
             'ts': edit_ts + 3, 'usage': {'prompt_tokens': 20, 'completion_tokens': 5}},
            {'type': 'tool_response', 'name': 'run_command', 'result': json.dumps(ok_run('1 passed in 0.1s\n')),
             'ts': edit_ts + 5}]


def analyse_events(events, patch='', patch_chars=0):
    row = {'id': 't', 'resolved': False, 'error': None, 'tool_calls': 2, 'model_calls': 2, 'patch_chars': patch_chars,
           'duration_s': 50.0, 'recorded': {}}
    calls = {'tap': None, 'old': None, 'tap_reason': 'no calls', 'max_output': None}
    return report.analyse_task(row, events, patch, None, calls, False, None)


SOURCE_PATCH = '--- a/pkg/core.py\n+++ b/pkg/core.py\n@@ -1,1 +1,1 @@\n-x = 1\n+x = 2\n'


def test_scripted_edit_of_a_source_file_is_the_first_edit():
    task = analyse_events(source_events(V4_SCRIPT, ok_run('1 found, written\n')), SOURCE_PATCH, 40)
    assert task['first_edit_call'] == 1 and task['first_edit_s'] == 10.0
    assert 'first_edit_call' not in task['null_reasons'] and 'first_edit_s' not in task['null_reasons']
    assert task['test_runs'] == 1 and task['test_runs_after_last_edit'] == 1
    assert (task['scripted_edits'], task['failed_scripted_edits'], task['failed_scripted_edit_repeats']) == (1, 0, 0)
    assert task['script_writes'] == 1


def test_failed_scripted_edit_is_not_an_edit():
    task = analyse_events(source_events(V4_SCRIPT, ok_run('0 found, unchanged, reread\n')))
    assert task['first_edit_call'] is None and 'no successful' in task['null_reasons']['first_edit_call']
    assert task['test_runs_after_last_edit'] is None
    assert (task['scripted_edits'], task['failed_scripted_edits']) == (0, 1)
    assert task['failed_edit_attempts'] == 1


@pytest.mark.parametrize('command, stdout', [
    (V4_SCRIPT.replace('pkg/core.py', 'tests/test_core.py'), '1 found, written\n'),
    (V3_SCRIPT.replace('pkg/core.py', 'tests/test_core.py'), 'Successfully replaced\n'),
    (V3_SCRIPT.replace('pkg/core.py', 'scratch.py'), 'Successfully replaced\n')])
def test_scripted_write_of_a_test_or_scratch_file_is_not_a_source_edit(command, stdout):
    task = analyse_events(source_events(command, ok_run(stdout)), SOURCE_PATCH, 40)
    assert task['first_edit_call'] is None and task['first_edit_s'] is None
    assert task['test_runs_after_last_edit'] is None
    assert (task['scripted_edits'], task['script_writes']) == (0, 1)


def test_template_script_is_judged_like_edit_file_on_an_empty_patch():
    scripted_task = analyse_events(source_events(V4_SCRIPT, ok_run('1 found, written\n')))
    edit_events = [{'type': 'task_prompt', 'ts': 100.0, 'elapsed': 5.0, 'content': ''},
                   {'type': 'tool_call', 'name': 'edit_file', 'args': {'filepath': 'pkg/core.py'}, 'ts': 108.0,
                    'usage': {'prompt_tokens': 10, 'completion_tokens': 5}},
                   {'type': 'tool_response', 'name': 'edit_file', 'result': json.dumps({'status': 'ok'}), 'ts': 110.0}]
    assert analyse_events(edit_events)['first_edit_call'] == scripted_task['first_edit_call'] == 1
    assert scripted_task['scripted_edits'] == 1
    free = analyse_events(source_events(V3_SCRIPT, ok_run('Successfully replaced\n')))
    assert free['first_edit_call'] is None and free['scripted_edits'] == 0


def test_template_form_of_the_output_alone_selects_the_edit_file_rule():
    script = V3_SCRIPT.replace('pkg/core.py', 'pkg/lib.py')
    task = analyse_events(source_events(script, ok_run('1 found, written\n')))
    assert task['first_edit_call'] == 1


@pytest.mark.parametrize('stdout', ['Old string not found\n', 'Old block not found\n', 'Old string not found in f\n',
                                    'Could not find x in rich/ansi.py\nprint of the file\n', "Couldn't find it\n",
                                    'No matches\n', 'Nothing to replace\n'])
def test_free_form_script_that_announces_a_miss_is_failed(stdout):
    assert report.script_state(ok_run(stdout)) == 'failed'
    task = analyse_events(source_events(V3_SCRIPT, ok_run(stdout)), SOURCE_PATCH, 40)
    assert (task['scripted_edits'], task['failed_scripted_edits'], task['first_edit_call']) == (0, 1, None)


@pytest.mark.parametrize('stdout', ['Successfully replaced\n', 'Successfully replaced X with Y\n',
                                    'Processed 1 occurrences\n', 'found it, replaced\n'])
def test_free_form_script_without_a_miss_line_is_written(stdout):
    assert report.script_state(ok_run(stdout)) == 'written'


def test_scratch_script_is_not_a_failed_edit_attempt():
    scratch = V3_SCRIPT.replace('pkg/core.py', '/tmp/x.txt')
    task = analyse_events(source_events(scratch, ok_run('Traceback (most recent call last):\nKeyError\n')))
    assert (task['script_writes'], task['scripted_edits'], task['failed_scripted_edits']) == (1, 0, 0)
    assert task['failed_edit_attempts'] == 0
    task = analyse_events(source_events(V4_SCRIPT.replace('pkg/core.py', '/tmp/x.txt'),
                                        ok_run('0 found, unchanged, reread\n')))
    assert task['failed_scripted_edits'] == 1


def test_script_then_identical_command_is_a_recheck():
    probe = {'command': 'python3 -c "import pkg"'}
    outcomes = [outcome_at(0, 'run_command', probe), scripted(1, V4_SCRIPT, ok_run('1 found, written\n')),
                outcome_at(2, 'run_command', probe)]
    assert report.trace_behaviour(outcomes, [outcomes[1]], True)[0]['repeated_calls'] == 0
    assert report.trace_behaviour([outcomes[0], outcome_at(1, 'run_command', {'command': 'ls'}), outcomes[2]], [],
                                  True)[0]['repeated_calls'] == 1


def test_script_refused_by_the_budget_gate_is_not_an_attempt():
    refused = {'status': 'error', 'error_type': 'BudgetExceeded', 'error_message': 'tool call budget spent'}
    got, _ = report.trace_behaviour([scripted(0, V4_SCRIPT, refused)], [], True)
    assert (got['failed_scripted_edits'], got['failed_edit_attempts'], got['script_writes']) == (0, 0, 1)


def test_script_output_is_read_from_stderr_and_from_details():
    miss = '0 found, unchanged, reread\n'
    assert report.script_state(ok_run('', miss)) == 'failed'
    assert report.script_state({'status': 'ok', 'details': {'stdout': miss}, 'exit_code': 0}) == 'failed'
    assert report.script_state({'status': 'ok', 'details': {'stderr': 'Traceback (most recent call last):'}}) == 'failed'


def test_identical_failed_scripts_are_repeats():
    failed = ok_run('0 found, unchanged, reread\n')
    other = V4_SCRIPT.replace("'x = 2'", "'x = 3'")
    outcomes = [scripted(0, V4_SCRIPT, failed), scripted(1, V4_SCRIPT, failed), scripted(2, other, failed),
                scripted(3, V4_SCRIPT, failed)]
    got, _ = report.trace_behaviour(outcomes, [], True)
    assert (got['scripted_edits'], got['failed_scripted_edits'], got['failed_scripted_edit_repeats']) == (0, 4, 2)


def test_failed_edit_attempts_cover_every_way_to_edit():
    refusal = {'status': 'error', 'error_message': 'mandatory input parameters are not present: old_string'}
    budget = {'status': 'error', 'error_type': 'BudgetExceeded'}
    outcomes = [outcome_at(0, 'edit_file', {'filepath': 'a.py'}, ok=False, result=refusal),
                outcome_at(1, 'write_file', {'filepath': 'a.py'}, ok=False, result=refusal),
                outcome_at(2, 'edit_file', {'filepath': 'b.py'}, ok=False, result=budget),
                scripted(3, V4_SCRIPT, ok_run('0 found, unchanged\n')),
                scripted(4, V4_SCRIPT, ok_run('1 found, written\n'))]
    got, _ = report.trace_behaviour(outcomes, [outcomes[4]], True)
    assert got['failed_edit_attempts'] == 3 and got['failed_edit_repeats'] == 0
    assert got['failed_edit_attempts_s'] == pytest.approx(2.5)


def test_scripted_edit_after_a_submit_makes_the_patch_differ():
    events = source_events(V4_SCRIPT, ok_run('1 found, written\n'))
    submit = [{'type': 'tool_call', 'name': 'submit_patch', 'args': {}, 'ts': 104.0,
               'usage': {'prompt_tokens': 9, 'completion_tokens': 5}},
              {'type': 'tool_response', 'name': 'submit_patch', 'result': json.dumps({'status': 'ok'}), 'ts': 105.0}]
    task = analyse_events(events[:1] + submit + events[1:], SOURCE_PATCH, 40)
    assert task['patch_differs'] is True


def test_scripted_edit_attempt_after_a_long_step_must_target_source():
    def step(prompt, path):
        return {'prompt': prompt, 'completion': 1100,
                'calls': [{'name': 'run_command', 'args': {'command': V3_SCRIPT.replace('pkg/core.py', path)}}]}
    out, _ = report.step_behaviour([step(1, 'pkg/core.py'), step(2, 'scratch.py')], (1024, None), None, 'x',
                                   {'pkg/core.py'})
    assert out['long_steps_then_edit'] == 1


def test_compare_table_has_the_scripted_edit_rows(pair):
    ref_dir, this_dir = pair
    cmp = report.compare_reports(report.build_report(this_dir, TASKS, CAPS), report.build_report(ref_dir, TASKS, CAPS))
    rows = compare_rows(cmp)
    for label in ('scripted edits', 'failed scripted edits', 'failed scripted edit repeats',
                  'failed edit attempts (all kinds)', 'failed edit attempts (all kinds), step seconds, mean'):
        assert label in rows, label
        assert 'diff' in rows[label]
    assert rows['failed edit attempts (all kinds)']['this'] == rows['malformed edit_file calls']['this'] + \
        rows['scratch write failures']['this']
    assert '| scripted edits |' in report.render_compare(cmp)


NEW_TASK_FIELDS = ('script_writes', 'scripted_edits', 'failed_scripted_edits', 'failed_scripted_edit_repeats', 'failed_edit_attempts',
                   'failed_edit_attempts_s')


def test_run_without_scripted_edits_reports_what_it_did_before():
    rep = report.build_report(RUN, TASKS, CAPS)
    want = json.loads(BASELINE.read_text())
    for key in ('results_dir', 'run_dir', 'tasks_file'):
        rep['run'].pop(key)
    for task in rep['tasks']:
        assert task['scripted_edits'] == task['failed_scripted_edits'] == task['failed_scripted_edit_repeats'] == 0
        # The combined count adds the refused write_file calls that the old fields keep apart.
        assert task['failed_edit_attempts'] == task['malformed_edit_calls'] + task['scratch_write_failures']
        for key in NEW_TASK_FIELDS:
            task.pop(key)
    for key in NEW_TASK_FIELDS:
        rep['behaviour'].pop(key)
    # first_edit_call now names scripted edits; every other source text is as before.
    assert set(rep['sources']) - set(want['sources']) == {
        'scripted_edits, failed_scripted_edits, failed_scripted_edit_repeats, script_writes',
        'failed_edit_attempts, failed_edit_attempts_s'}
    assert 'scripted edit' in rep['sources'].pop('first_edit_call')
    want['sources'].pop('first_edit_call')
    rep['sources'] = {k: v for k, v in rep['sources'].items() if k in want['sources']}
    assert json.loads(json.dumps(rep, sort_keys=True)) == want


def test_failed_free_form_script_on_a_repro_file_is_not_a_failed_attempt():
    repro = V3_SCRIPT.replace('pkg/core.py', 'repro.py')
    task = analyse_events(source_events(repro, ok_run('Traceback (most recent call last):\nKeyError\n')),
                          SOURCE_PATCH, 40)
    assert (task['script_writes'], task['failed_scripted_edits'], task['failed_edit_attempts']) == (1, 0, 0)


def test_failed_free_form_script_on_a_file_the_task_edits_elsewhere_counts():
    traceback = ok_run('Traceback (most recent call last):\nKeyError\n')
    events = source_events(V3_SCRIPT, traceback)
    edit = [{'type': 'tool_call', 'name': 'edit_file', 'args': {'filepath': '/workspace/pkg/core.py'}, 'ts': 120.0,
             'usage': {'prompt_tokens': 30, 'completion_tokens': 5}},
            {'type': 'tool_response', 'name': 'edit_file', 'result': json.dumps({'status': 'ok'}), 'ts': 122.0}]
    task = analyse_events(events + edit)
    assert (task['failed_scripted_edits'], task['failed_edit_attempts']) == (1, 1)
    assert analyse_events(events)['failed_edit_attempts'] == 0


def test_miss_phrase_in_the_middle_of_a_line_is_not_an_announced_miss():
    assert report.script_state(ok_run('replaced 1 place, old text not found again\n')) == 'written'
    assert report.script_state(ok_run('replaced 1 place\nold text not found\n')) == 'failed'


def test_template_is_recognized_by_its_count_print_when_there_is_no_output():
    template = V4_SCRIPT.replace('pkg/core.py', 'pkg/lib.py')
    assert report.source_edit_call('run_command', {'command': template}, set()) is True
    free = V3_SCRIPT.replace('pkg/core.py', 'pkg/lib.py')
    assert report.source_edit_call('run_command', {'command': free}, set()) is False


def test_failed_free_form_script_counts_when_a_later_script_writes_the_same_file():
    failed = scripted(0, V3_SCRIPT, ok_run('Traceback (most recent call last):\nKeyError\n'))
    written = scripted(1, V3_SCRIPT.replace("'a'", "'c'"), ok_run('Successfully replaced\n'))
    assert report.trace_behaviour([failed, written], [written], True, None, set())[0]['failed_scripted_edits'] == 1
    assert report.trace_behaviour([failed], [], True, None, set())[0]['failed_scripted_edits'] == 0
