import dataclasses
import itertools
import math
import statistics
from datetime import datetime

import pytest

import timing

MODEL = 'gemma-4-31b-it-qat-w4a16-ct'


def make_run(tasks, cap=7.0, startup=100.0, pre_vllm=None, concurrency=1, budgets=True, label='run-a'):
    """tasks is a list of dicts with agent_s, duration_s and optionally setup_s, verify_s."""
    meta = {
        'label': label,
        'model': MODEL,
        'vllm_startup_s': startup,
        'eval_wall_s': 99999.0,
        'run_cfg': {'concurrency': concurrency},
        'per_task': [dict(t) for t in tasks],
    }
    if budgets:
        meta['budgets'] = {'max_time_minutes': cap}
    if pre_vllm is not None:
        meta['pre_vllm_s'] = pre_vllm
    return meta


def task(agent_s, setup_s=0.0, verify_s=None):
    t = {'agent_s': agent_s, 'duration_s': agent_s + setup_s + (verify_s or 0.0), 'setup_s': setup_s}
    if verify_s is not None:
        t['verify_s'] = verify_s
    return t


def run_model(runs, **kwargs):
    kwargs.setdefault('startup_minutes', 20.0)
    return timing.project(runs, **kwargs)


def row_for(result, cap):
    return next(r for r in result.rows if r.cap == cap)


def test_projection_matches_hand_computation():
    # s_i = duration_s - agent_s = 20: 15 s of setup and 5 s of verification (ADR-011).
    # t = [120, 220, 320, 420], mean 270, sample variance 50000 / 3.
    tasks = [task(a, setup_s=15, verify_s=5) for a in (100, 200, 300, 400)]
    result = run_model([make_run(tasks, cap=7)], startup_minutes=10.0, caps=[7.0])
    row = row_for(result, 7.0)
    expected = (600 + 120 * 1.1 * 270 + 3 * math.sqrt(2_000_000)) / 3600
    assert row.mean_t == pytest.approx(270.0, abs=1e-9)
    assert row.sd_t == pytest.approx(math.sqrt(50000 / 3), abs=1e-9)
    assert row.projection_h == pytest.approx(expected, abs=1e-6)
    assert row.projection_h == pytest.approx(11.245177968644247, abs=1e-6)
    assert row.worst_h == pytest.approx((600 + 120 * (420 + 1.1 * 20)) / 3600, abs=1e-9)
    assert row.hit_share == 0.0


def test_truncation_and_overshoot():
    # Cap 5 min = 300 s. Two tasks ran past it by 5 s and 11 s, so o = 8.
    tasks = [task(a, setup_s=10) for a in (100, 200, 305, 311)]
    result = run_model([make_run(tasks, cap=5)], caps=[4.0])
    assert result.overshoot_s == pytest.approx(8.0)
    row = row_for(result, 4.0)
    # a(C) = [100, 200, 248, 248], t = a(C) + 10
    assert row.mean_t == pytest.approx(209.0)
    assert row.hit_share == pytest.approx(0.5)
    assert row.worst_h == pytest.approx((1200 + 120 * (240 + 8 + 1.1 * 10)) / 3600)


def test_overshoot_is_zero_when_no_task_reaches_the_cap():
    tasks = [task(a, setup_s=10) for a in (100, 200, 250)]
    result = run_model([make_run(tasks, cap=5)], caps=[4.0])
    assert result.overshoot_s == 0.0
    assert row_for(result, 4.0).mean_t == pytest.approx((110 + 210 + 250) / 3)


def test_setup_is_duration_minus_agent_for_every_row():
    tasks = [
        {'agent_s': 60, 'duration_s': 100, 'setup_s': 5, 'verify_s': 10},
        {'agent_s': 60, 'duration_s': 100, 'verify_s': 10},
        {'agent_s': 60, 'duration_s': 100},
        {'agent_s': 60, 'duration_s': 50},
    ]
    result = run_model([make_run(tasks)], caps=[7.0])
    assert result.setup_s == [40.0, 40.0, 40.0, 0.0]
    assert result.setup_sources == ['duration_s - agent_s (setup and verification)']


def test_setup_and_verify_means_are_information_only():
    tasks = [{'agent_s': 60, 'duration_s': 100, 'setup_s': 5, 'verify_s': 10},
             {'agent_s': 60, 'duration_s': 100, 'setup_s': 7}]
    text = timing.format_table(run_model([make_run(tasks)], caps=[7.0]))
    assert 'mean setup_s 6.0 s over 2 tasks' in text and 'mean verify_s 10.0 s over 1 task' in text
    text = timing.format_table(run_model([make_run([{'agent_s': 60, 'duration_s': 100}] * 2)], caps=[7.0]))
    assert 'mean setup_s' not in text and 'mean verify_s' not in text


def test_missing_agent_s_is_an_error():
    tasks = [task(100), {'duration_s': 120}]
    with pytest.raises(timing.TimingError, match='predates the agent-time field'):
        run_model([make_run(tasks)])


def test_eval_wall_s_is_not_read():
    run = make_run([task(100), task(200)])
    del run['eval_wall_s']
    run_model([run], caps=[7.0])


def test_hit_share_warns_without_deciding_the_choice():
    tasks = [task(100) for _ in range(18)] + [task(300), task(419)]
    result = run_model([make_run(tasks, cap=7)])
    for cap in (4.5, 5.0):
        row = row_for(result, cap)
        assert row.failed == [] and row.eligible
        assert row.hit_warning == 'hit share 0.10: the cap binds for 2 of 20 dev tasks'
    assert row_for(result, 5.5).hit_warning is None
    assert result.chosen == 7.0
    text = timing.format_table(result)
    assert 'eligible (projection); warning: hit share 0.10' in text
    assert 'hit share falls under 0.10 first at 5.5 min' in text


def test_hit_share_never_blocks_the_choice():
    # Every measurable cap has a hit share of 0.20; 6.5 and 7 fail the worst case, so 6 is chosen.
    tasks = [task(100) for _ in range(8)] + [task(500), task(500)]
    result = run_model([make_run(tasks, cap=7)])
    assert result.chosen == 6.0
    assert row_for(result, 6.0).hit_share == pytest.approx(0.2) and row_for(result, 6.0).eligible
    assert row_for(result, 6.5).failed == ['worst case'] and row_for(result, 7.0).failed == ['worst case']
    text = timing.format_table(result)
    assert 'hit share stays at 0.10 or more at every measurable candidate' in text
    assert text.split('\n')[-1] == 'chosen cap: 6 min'


def test_no_eligible_candidate():
    tasks = [task(260, setup_s=100) for _ in range(20)]
    result = run_model([make_run(tasks, cap=7)])
    assert result.chosen is None
    assert all('projection' in r.failed for r in result.rows)
    assert timing.format_table(result).split('\n')[-1] == 'no candidate cap is eligible'
    assert any('not eligible' in p for p in timing.judge_cap(result, 4.5))


def test_projection_decides_the_choice():
    tasks = [task(100 + 16 * k) for k in range(20)]
    result = run_model([make_run(tasks, cap=7)], hidden_factor=1.17)
    top = row_for(result, 7.0)
    assert top.failed == ['projection']
    assert row_for(result, 6.5).eligible
    assert result.chosen == 6.5


def test_worst_case_decides_the_choice():
    tasks = [task(60, setup_s=60) for _ in range(19)] + [task(419, setup_s=60)]
    result = run_model([make_run(tasks, cap=7)])
    assert row_for(result, 7.0).failed == ['worst case']
    assert row_for(result, 6.5).eligible
    assert result.chosen == 6.5


def test_candidate_above_measured_cap_is_not_measurable():
    tasks = [task(a) for a in (100, 150, 200)]
    result = run_model([make_run(tasks, cap=5)], caps=[4.5, 5.0, 6.0])
    assert not row_for(result, 6.0).measurable
    assert row_for(result, 5.0).measurable
    assert result.chosen == 5.0
    assert 'not measurable' in timing.format_table(result)


def test_concurrency_other_than_one_is_an_error():
    with pytest.raises(timing.TimingError, match='concurrency'):
        run_model([make_run([task(100), task(200)], concurrency=3)])


def test_mixed_measured_caps_are_an_error():
    a = make_run([task(100), task(200)], cap=7)
    b = make_run([task(100), task(200)], cap=6)
    with pytest.raises(timing.TimingError, match='different caps'):
        run_model([a, b])


def test_hidden_factor_below_floor_is_an_error():
    with pytest.raises(timing.TimingError, match='1.10'):
        run_model([make_run([task(100), task(200)])], hidden_factor=1.09)


def test_candidate_of_eight_minutes_is_an_error():
    with pytest.raises(timing.TimingError, match='8 minutes'):
        run_model([make_run([task(100), task(200)], cap=9)], caps=[7.0, 8.0])


def test_measured_cap_comes_from_run_cfg_then_flag():
    tasks = [task(100), task(200)]
    run = make_run(tasks, budgets=False)
    run['run_cfg']['max_time_minutes'] = 6
    assert run_model([run], caps=[6.0]).measured_cap_minutes == 6
    run = make_run(tasks, budgets=False)
    assert run_model([run], caps=[6.0], measured_cap_minutes=5.5).measured_cap_minutes == 5.5
    with pytest.raises(timing.TimingError, match='measured-cap-minutes'):
        run_model([run], caps=[6.0])


def test_ignored_measured_cap_flag_is_noted():
    result = run_model([make_run([task(100), task(200)], cap=7)], caps=[7.0], measured_cap_minutes=5.0)
    assert result.measured_cap_minutes == 7.0
    assert 'note: --measured-cap-minutes is ignored' in timing.format_table(result)
    result = run_model([make_run([task(100), task(200)], cap=7)], caps=[7.0])
    assert 'note:' not in timing.format_table(result)


def test_startup_is_the_largest_measured_value_unless_given():
    tasks = [task(100), task(200)]
    runs = [make_run(tasks, startup=300.0, pre_vllm=60.0), make_run(tasks, startup=340.0, label='run-b')]
    assert timing.project(runs, caps=[7.0]).startup_s == 360.0
    assert timing.project(runs, caps=[7.0], startup_minutes=10.0).startup_s == 600.0


def test_startup_without_pre_vllm_s_is_flagged_per_run():
    tasks = [task(100), task(200)]
    runs = [make_run(tasks, startup=300.0, pre_vllm=60.0), make_run(tasks, startup=340.0, label='run-b')]
    result = timing.project(runs, caps=[7.0])
    assert [(r.label, r.startup_s) for r in result.runs] == [('run-a', 360.0), ('run-b', 340.0)]
    lines = timing.format_table(result).split('\n')
    run_a = next(line for line in lines if line.startswith('run run-a:'))
    run_b = next(line for line in lines if line.startswith('run run-b:'))
    assert 'startup 360.0 s (vllm_startup_s + pre_vllm_s)' in run_a
    assert 'startup 340.0 s (vllm_startup_s only' in run_b and 'understated by an unknown amount' in run_b


def test_run_lines_name_what_was_given():
    tasks = [dict(task(100), agent_s_source='harness'), dict(task(200), agent_s_source='trace'),
             dict(task(420), agent_s_source='time_cap')]
    run = make_run(tasks, cap=7, startup=300.0, pre_vllm=60.0)
    run['submission_sha256'] = 'abcdef0123456789'
    text = timing.format_table(run_model([run], caps=[7.0]))
    assert ('run run-a: 3 tasks, model gemma-4-31b-it-qat-w4a16-ct, cap 7 min (budgets), '
            'startup 360.0 s (vllm_startup_s + pre_vllm_s), agent_s harness 1, time_cap 1, trace 1, '
            'submission abcdef01') in text
    assert 'agent_s sources: harness 1, time_cap 1, trace 1' in text
    run.pop('submission_sha256')
    assert 'submission sha256 missing' in timing.format_table(run_model([run], caps=[7.0]))


def test_raw_run_meta_rows_are_counted_as_harness():
    text = timing.format_table(run_model([make_run([task(100), task(200)])], caps=[7.0]))
    assert 'agent_s sources: harness (raw run_meta.json) 2' in text


def test_runs_are_pooled():
    a = make_run([task(100), task(200)])
    b = make_run([task(300), task(400)], label='run-b')
    result = run_model([a, b], caps=[7.0])
    assert row_for(result, 7.0).mean_t == pytest.approx(250.0)


def test_judge_cap_reports_each_failure():
    tasks = [task(100 + 16 * k) for k in range(20)]
    result = run_model([make_run(tasks, cap=7)], hidden_factor=1.17)
    assert timing.judge_cap(result, 6.5) == []
    assert any('not eligible' in p for p in timing.judge_cap(result, 7.0))
    assert any('not measurable' in p for p in timing.judge_cap(result, 7.5))
    assert any('8 minutes' in p for p in timing.judge_cap(result, 8.0))


def test_hit_share_is_a_warning_for_the_submission_cap():
    tasks = [task(100) for _ in range(8)] + [task(500), task(500)]
    result = run_model([make_run(tasks, cap=7)])
    assert timing.judge_cap(result, 6.0) == []
    assert timing.cap_warning(result, 6.0) == 'hit share 0.20: the cap binds for 2 of 10 dev tasks'
    assert timing.cap_warning(result, 7.5) is None and timing.cap_warning(result, 8.0) is None


def test_submission_cap_row():
    tasks = [task(100) for _ in range(8)] + [task(500), task(500)]
    result = run_model([make_run(tasks, cap=6)], caps=[4.5])
    line = timing.format_cap(result, 5.0)
    row = result.row(5.0)
    assert line == (f'submission cap 5 min: projection {row.projection_h:.2f} h, hit share 0.20, worst case '
                    f'{row.worst_h:.2f} h (mean t {row.mean_t:.1f} s, sd t {row.sd_t:.1f} s), '
                    'paired bound not available, eligible by projection')
    assert timing.format_cap(result, 6.5) == 'submission cap 6.5 min: not measurable, the runs were taken at 6 min'


def test_cut_tasks_are_recognised_within_the_tolerance():
    # Cap 5 min = 300 s. 300 and 299.5 are cut, 298.9 is not.
    tasks = [task(a) for a in (300.0, 299.5, 298.9, 100.0)]
    result = run_model([make_run(tasks, cap=5)], caps=[5.0])
    row = row_for(result, 5.0)
    assert row.hit_share == pytest.approx(0.5)
    # the two cut tasks become c + o, the others stay as measured
    assert result.overshoot_s == pytest.approx(0.0)
    assert row.mean_t == pytest.approx((300 + 300 + 298.9 + 100) / 4)


def test_task_just_outside_the_tolerance_is_not_a_hit():
    tasks = [task(a) for a in (298.9, 100.0)]
    row = row_for(run_model([make_run(tasks, cap=5)], caps=[5.0]), 5.0)
    assert row.hit_share == 0.0
    assert row.mean_t == pytest.approx((298.9 + 100) / 2)


def test_overshoot_ignores_tasks_recorded_under_the_cap():
    tasks = [task(299.7), task(305.0), task(100.0)]
    result = run_model([make_run(tasks, cap=5)], caps=[5.0])
    assert result.overshoot_s == pytest.approx(5.0)
    tasks = [task(299.7), task(100.0)]
    assert run_model([make_run(tasks, cap=5)], caps=[5.0]).overshoot_s == 0.0


def test_task_within_tolerance_is_truncated_to_cap_plus_overshoot():
    tasks = [task(305.0), task(299.5), task(100.0)]
    result = run_model([make_run(tasks, cap=5)], caps=[5.0])
    assert result.overshoot_s == pytest.approx(5.0)
    row = row_for(result, 5.0)
    assert row.hit_share == pytest.approx(2 / 3)
    assert row.mean_t == pytest.approx((305 + 305 + 100) / 3)


def test_null_agent_s_counts_full_duration_as_setup_and_is_named():
    tasks = [
        {'id': 'repo__1', 'agent_s': None, 'duration_s': 40.0},
        {'id': 'repo__2', 'agent_s': 100.0, 'duration_s': 130.0, 'setup_s': 20.0},
    ]
    result = run_model([make_run(tasks)], caps=[7.0])
    assert result.agent_s == [0.0, 100.0]
    assert result.setup_s == [40.0, 30.0]
    assert 'duration_s (agent loop never started)' in result.setup_sources
    assert result.no_agent_ids == ['repo__1']
    assert 'repo__1' in timing.format_table(result)


def test_harness_null_agent_s_still_means_never_started():
    tasks = [{'id': 'a', 'agent_s': None, 'duration_s': 40.0, 'agent_s_source': 'harness'}, task(100)]
    assert run_model([make_run(tasks)], caps=[7.0]).no_agent_ids == ['a']


def test_absent_agent_s_key_is_still_the_old_format_error():
    tasks = [{'agent_s': None, 'duration_s': 40.0}, {'duration_s': 120.0}]
    with pytest.raises(timing.TimingError, match='predates the agent-time field'):
        run_model([make_run(tasks)])


@pytest.mark.parametrize('row, message', [
    ({'id': 'a', 'agent_s': None, 'duration_s': 40.0, 'agent_s_source': 'trace'}, 'agent time is unknown'),
    ({'id': 'a', 'agent_s': None, 'duration_s': 40.0, 'agent_s_source': 'unknown'}, 'agent time is unknown'),
    ({'id': 'a', 'agent_s': 30.0, 'duration_s': 40.0, 'agent_s_source': 'trace_lower_bound'}, 'lower bound'),
    ({'id': 'a', 'agent_s': 30.0, 'duration_s': 40.0, 'record_error': "KeyError('x')"}, 'record_error'),
    ({'id': 'a', 'agent_s': None, 'duration_s': 40.0, 'record_error': "KeyError('x')"}, 'record_error'),
    ({'id': 'a', 'agent_s': 30.0, 'duration_s': 40.0, 'agent_s_source': 'harness', 'record_error': 'x'},
     'record_error'),
])
def test_unknown_agent_time_is_refused(row, message):
    with pytest.raises(timing.TimingError, match=message):
        run_model([make_run([row, task(100)])], caps=[7.0])


def test_record_error_row_rebuilt_from_the_trace_is_used():
    row = {'id': 'a', 'agent_s': 65.0, 'duration_s': 80.0, 'agent_s_source': 'trace', 'record_error': 'x'}
    assert run_model([make_run([row, task(100)])], caps=[7.0]).agent_s == [65.0, 100.0]


def test_null_agent_s_without_the_agent_hook_is_refused():
    run = make_run([{'id': 'a', 'agent_s': None, 'duration_s': 40.0}, task(100)])
    run['recording'] = {'agent_hook': False, 'llm_tap': True, 'strip_hook': True}
    with pytest.raises(timing.TimingError, match='agent hook'):
        run_model([run], caps=[7.0])


def test_too_few_runs_or_tasks_are_errors():
    with pytest.raises(timing.TimingError, match='no run given'):
        run_model([], caps=[7.0])
    with pytest.raises(timing.TimingError, match='at least 2 tasks'):
        run_model([make_run([task(100)])], caps=[7.0])


@pytest.mark.parametrize('change, message', [
    (lambda run: run.pop('per_task'), 'per_task'),
    (lambda run: run.update(per_task=[]), 'per_task'),
    (lambda run: run.update(per_task=['agent_s']), 'per_task'),
    (lambda run: run.pop('vllm_startup_s'), 'vllm_startup_s'),
    (lambda run: run['per_task'][0].pop('duration_s'), 'duration_s'),
])
def test_malformed_run_is_a_timing_error(change, message):
    run = make_run([task(100), task(200)])
    change(run)
    with pytest.raises(timing.TimingError, match=message):
        run_model([run], caps=[7.0])


LIMITS = {'timeout_seconds': 120, 'max_tool_calls': 30, 'max_turns': 60}


def gate_run(label='run-a', n=40, sha='a' * 64, config='c' * 64, model=MODEL, **budgets):
    run = make_run([task(100)] * n, label=label)
    run.update(model=model, submission_sha256=sha, config_sha256=config, budgets={**LIMITS, **budgets},
               health={'verdict': 'healthy', 'reasons': [], 'checks': {}})
    if config is None:
        del run['config_sha256']
    return run


def test_gate_accepts_matching_runs():
    runs = [gate_run(), gate_run(label='run-b')]
    assert timing.gate(runs, MODEL, 'c' * 64) == []


@pytest.mark.parametrize('runs, message', [
    ([gate_run(), gate_run()], 'run-a is given more than once'),
    ([gate_run(model='gemma-4-12b-it-qat-w4a16-ct')], 'gemma-4-12b'),
    ([gate_run(model=None)], 'does not record its model'),
    ([gate_run(), gate_run(label='run-b', sha='b' * 64)], 'different submissions'),
    ([gate_run(n=6)], 'fewer than 40'),
    ([gate_run(config=None)], 'run run-a records no config_sha256.*cccccccc'),
    ([gate_run(), gate_run(label='run-b', config='d' * 64)], 'run run-b.*dddddddd.*cccccccc'),
])
def test_gate_refusals(runs, message):
    with pytest.raises(timing.TimingError, match=message):
        timing.gate(runs, MODEL, 'c' * 64)


def test_gate_does_not_check_config_without_a_submission_config():
    assert timing.gate([gate_run(config=None)], MODEL, None) == ['only one run given; '
                                                                 'ADR-009 sizes the cap from two sequential dev40 runs']


def test_gate_refuses_a_run_without_budgets():
    run = gate_run()
    del run['budgets']
    with pytest.raises(timing.TimingError, match='run run-a records no budgets'):
        timing.gate([run], MODEL, 'c' * 64, limits=LIMITS)


def test_gate_refuses_a_run_missing_a_limit():
    run = gate_run()
    del run['budgets']['max_turns']
    with pytest.raises(timing.TimingError, match='run run-a.*max_turns.*not recorded'):
        timing.gate([run], MODEL, 'c' * 64, limits=LIMITS)


@pytest.mark.parametrize('key, value', [('timeout_seconds', 90), ('max_tool_calls', 40), ('max_turns', 80)])
def test_gate_refuses_other_limits(key, value):
    runs = [gate_run(), gate_run(label='run-b', **{key: value})]
    with pytest.raises(timing.TimingError, match=rf'run run-b.*{key}.*{value}.*{LIMITS[key]}'):
        timing.gate(runs, MODEL, 'c' * 64, limits=LIMITS)


def test_gate_accepts_equal_limits_and_ignores_the_time_cap():
    runs = [gate_run(max_time_minutes=7.0), gate_run(label='run-b', max_time_minutes=6.0)]
    assert timing.gate(runs, MODEL, 'c' * 64, limits=LIMITS) == []


def test_gate_allows_a_small_run_on_request():
    assert timing.gate([gate_run(n=6), gate_run(label='run-b', n=6)], MODEL, 'c' * 64, allow_small_run=True) == []


def test_gate_warnings():
    warnings = timing.gate([gate_run()], MODEL, 'c' * 64)
    assert len(warnings) == 1 and 'only one run' in warnings[0]
    warnings = timing.gate([gate_run(), gate_run(label='run-b', sha=None)], MODEL, 'c' * 64)
    assert len(warnings) == 1 and 'run-b has no submission_sha256' in warnings[0]


def uncertain_run(source, cap=7.0):
    # D = 110, 420, 440. The third task runs 10 s past the 420 s cap, so o = 10.
    tasks = [task(100, setup_s=10), dict(task(400, setup_s=20), agent_s_source=source),
             dict(task(430, setup_s=10), agent_s_source='harness')]
    return make_run(tasks, cap=cap)


def expected_projection(times, startup=1200.0):
    return (startup + 120 * 1.1 * statistics.fmean(times) + 3 * statistics.stdev(times) * math.sqrt(120)) / 3600


@pytest.mark.parametrize('source', ['trace_upper_bound', 'time_cap'])
def test_uncertain_row_counts_at_full_duration_plus_overshoot(source):
    row = row_for(run_model([uncertain_run(source)], caps=[5.0]), 5.0)
    # cap 300 s: 110, then 420 + 10, then 10 + 300 + 10
    times = [110.0, 430.0, 320.0]
    assert row.mean_t == pytest.approx(860 / 3, abs=1e-9)
    assert row.projection_h == pytest.approx(expected_projection(times), abs=1e-9)
    assert row.hit_share == pytest.approx(2 / 3)


def test_uncertain_row_projects_higher_than_the_same_row_from_the_trace():
    uncertain = row_for(run_model([uncertain_run('trace_upper_bound')], caps=[5.0]), 5.0)
    exact = row_for(run_model([uncertain_run('trace')], caps=[5.0]), 5.0)
    # the trace row is 20 + 300 + 10
    assert exact.mean_t == pytest.approx((110 + 330 + 320) / 3, abs=1e-9)
    assert exact.projection_h == pytest.approx(expected_projection([110.0, 330.0, 320.0]), abs=1e-9)
    assert uncertain.projection_h > exact.projection_h


def test_uncertain_row_below_the_cap_is_still_a_hit():
    tasks = [task(100), dict(task(100), agent_s_source='trace_upper_bound'), task(100)]
    uncertain = row_for(run_model([make_run(tasks)], caps=[5.0]), 5.0)
    tasks[1]['agent_s_source'] = 'trace'
    exact = row_for(run_model([make_run(tasks)], caps=[5.0]), 5.0)
    assert uncertain.hits == 1 and uncertain.hit_share == pytest.approx(1 / 3)
    assert exact.hits == 0 and exact.hit_share == 0.0


def test_table_counts_the_uncertain_rows():
    text = timing.format_table(run_model([uncertain_run('time_cap')], caps=[5.0]))
    assert '; 1 counted at full duration (trace_upper_bound, time_cap)' in text
    text = timing.format_table(run_model([uncertain_run('trace')], caps=[5.0]))
    assert '; 0 counted at full duration' in text


def test_gate_refuses_a_run_without_a_health_record():
    run = gate_run()
    del run['health']
    with pytest.raises(timing.TimingError, match='run run-a records no health.*tools/report.py'):
        timing.gate([run], MODEL, 'c' * 64)


@pytest.mark.parametrize('health', [{'verdict': 'unhealthy', 'reasons': ['vllm restarted', 'llm errors 3']},
                                    {'reasons': []}, 'healthy'])
def test_gate_refuses_a_run_that_is_not_healthy(health):
    run = gate_run()
    run['health'] = health
    with pytest.raises(timing.TimingError, match='run run-a (records no health|is not healthy)') as exc:
        timing.gate([run], MODEL, 'c' * 64)
    if isinstance(health, dict) and health.get('reasons'):
        assert 'vllm restarted' in str(exc.value) and 'llm errors 3' in str(exc.value)


def test_worst_case_counts_the_whole_duration_of_uncertain_rows():
    # Measured at 8 min. The uncertain rows may have run 200 s of their 230 s, so 30 s outside the loop is a guess.
    exact = [task(200, setup_s=30) for _ in range(20)]
    uncertain = [dict(task(230), agent_s_source='trace_upper_bound') for _ in range(20)]
    result = run_model([make_run(exact + uncertain, cap=8)], startup_minutes=7.5, caps=[7.5])
    row = row_for(result, 7.5)
    assert row.worst_h == pytest.approx((450 + 120 * (450 + 1.1 * (20 * 30 + 20 * 230) / 40)) / 3600, abs=1e-9)
    assert row.failed == ['worst case']


def test_overshoot_comes_only_from_rows_that_are_not_uncertain():
    cap_s = 420.0
    tasks = ([task(cap_s + 8) for _ in range(10)]
             + [dict(task(cap_s), agent_s_source='time_cap') for _ in range(10)]
             + [dict(task(cap_s + 50), agent_s_source='trace_upper_bound')]
             + [task(100) for _ in range(20)])
    assert run_model([make_run(tasks, cap=7)], caps=[7.0]).overshoot_s == pytest.approx(8.0)


@pytest.mark.parametrize('source', ['unknown', 'trace_upper', 'Trace_Upper_Bound', 'estimated'])
def test_unrecognised_source_with_a_value_is_refused(source):
    row = {'id': 'a', 'agent_s': 30.0, 'duration_s': 40.0, 'agent_s_source': source}
    with pytest.raises(timing.TimingError, match=f'agent_s_source {source}'):
        run_model([make_run([row, task(100)])], caps=[7.0])


def test_gate_refuses_a_non_numeric_limit_and_a_non_string_config():
    with pytest.raises(timing.TimingError, match='max_tool_calls'):
        timing.gate([gate_run(max_tool_calls='30')], MODEL, 'c' * 64, limits=LIMITS)
    with pytest.raises(timing.TimingError, match='config_sha256'):
        timing.gate([gate_run(config=12345)], MODEL, 'c' * 64)


def scored(ref='r1', sent='2026-11-11T00:00:00Z', done='2026-11-11T10:00:00Z', task_s=200.0, startup=600.0, hidden=120):
    return {'ref': ref, 'config': 'c', 'sent_utc': sent, 'scored_by_utc': done, 'dev_mean_task_s': task_s,
            'dev_run': 'x', 'cap_minutes': 4.5, 'startup_s': startup, 'hidden_tasks': hidden, 'note': ''}


def test_implied_factor_of_the_first_scored_run():
    # 00:04:12 to 11:01:21 is 39429 s; (39429 - 450) / (120 * 226.4) = 38979 / 27168.
    entry = scored('58218140', '2026-11-11T00:04:12Z', '2026-11-11T11:01:21Z', 226.4, 450.0)
    [(ref, factor)] = timing.implied_factors([entry])
    assert ref == '58218140' and factor == pytest.approx(1.4347393992932862, abs=1e-12)
    floor = timing.hidden_factor_floor([entry])
    assert (floor.value, floor.ref) == (1.44, '58218140')
    assert floor.implied == pytest.approx(1.4347393992932862, abs=1e-12)


def test_the_largest_implied_factor_sets_the_floor():
    # 36000 s with 600 s startup over 120 tasks of 200 s is 1.475; 08:30 is 30600 s and gives 1.25.
    entries = [scored('big'), scored('small', done='2026-11-11T08:30:00Z')]
    floor = timing.hidden_factor_floor(entries)
    assert (floor.value, floor.ref) == (1.48, 'big')
    assert floor.implied == pytest.approx(1.475)
    assert timing.hidden_factor_floor(entries[::-1]).ref == 'big'


def test_an_old_floor_holds_when_no_run_implies_more():
    # 10 h with 600 s startup over 120 tasks of 290 s is 1.017, under the 1.10 guess.
    floor = timing.hidden_factor_floor([scored(task_s=290.0)])
    assert (floor.value, floor.ref) == (1.10, None)


def test_empty_list_gives_the_old_floor():
    floor = timing.hidden_factor_floor([])
    assert (floor.value, floor.ref, floor.implied) == (1.10, None, None)


def test_a_factor_that_is_exact_to_two_decimals_is_not_rounded_up():
    # 08:50 is 31800 s; (31800 - 600) / (120 * 200) = 1.3.
    assert timing.hidden_factor_floor([scored(done='2026-11-11T08:50:00Z')]).value == 1.30


@pytest.mark.parametrize('change, message', [
    ({'ref': None}, 'scored run #1: ref'),
    ({'sent_utc': 'yesterday'}, 'scored run r1: sent_utc'),
    ({'scored_by_utc': '2026-11-11 10:00'}, 'scored run r1: scored_by_utc'),
    ({'sent_utc': '2026-11-11T00:00:00'}, 'scored run r1: sent_utc'),
    ({'scored_by_utc': '2026-11-11T00:00:00Z'}, 'scored run r1: the interval is not positive'),
    ({'scored_by_utc': '2026-11-10T23:00:00Z'}, 'scored run r1: the interval is not positive'),
    ({'dev_mean_task_s': 0}, 'scored run r1: dev_mean_task_s'),
    ({'dev_mean_task_s': -5.0}, 'scored run r1: dev_mean_task_s'),
    ({'dev_mean_task_s': '226'}, 'scored run r1: dev_mean_task_s'),
    ({'startup_s': -1.0}, 'scored run r1: startup_s'),
    ({'hidden_tasks': 0}, 'scored run r1: hidden_tasks'),
])
def test_malformed_scored_runs_are_refused_by_name(change, message):
    entry = {**scored(), **change}
    with pytest.raises(timing.TimingError, match=message):
        timing.hidden_factor_floor([entry])


@pytest.mark.parametrize('key', ['ref', 'sent_utc', 'scored_by_utc', 'dev_mean_task_s', 'startup_s', 'hidden_tasks'])
def test_a_scored_run_missing_a_key_is_refused(key):
    entry = {k: v for k, v in scored().items() if k != key}
    with pytest.raises(timing.TimingError, match=f'scored run .*: {key} is missing'):
        timing.hidden_factor_floor([entry])


def test_a_scored_run_that_is_not_an_object_is_refused():
    with pytest.raises(timing.TimingError, match='scored run #2 is not an object'):
        timing.hidden_factor_floor([scored(), 'r2'])


def test_worst_case_scales_the_time_outside_the_loop_by_the_hidden_factor():
    # Outside the loop 20 s per task, factor 1.5: 30 s. Cap 7 min, overshoot 0, startup 600 s.
    tasks = [task(a, setup_s=15, verify_s=5) for a in (100, 200, 300, 400)]
    result = run_model([make_run(tasks, cap=7)], startup_minutes=10.0, caps=[7.0], hidden_factor=1.5)
    assert row_for(result, 7.0).worst_h == pytest.approx((600 + 120 * (420 + 1.5 * 20)) / 3600, abs=1e-9)


def ids(tasks, solved=''):
    """Names the tasks a, b, c, ...; those named in `solved` are resolved, the rest are not."""
    return [dict(t, id=name, resolved=name in solved) for t, name in zip(tasks, 'abcdef')]


def reference(tasks, cap=4.0, done='2026-11-11T06:00:00Z', measured=7.0, key='x.json', run_cap=None, label='x',
              model=MODEL, health=True, hidden=120, dev_run='x', ref_startup=600.0, file_sha=None, **entry):
    """A scored run whose dev run is `tasks`: 00:00 to 06:00 is T_ref = 6 h with 120 hidden tasks, startup 600 s.

    label=None leaves the label out of the dev file; file_sha is the hash of that file as the loader computed it."""
    row = {**dict(scored(done=done, hidden=hidden, task_s=1.0), cap_minutes=cap, dev_run=dev_run,
                  public_resolved=7, public_tasks=58), **entry}
    row = {k: v for k, v in row.items() if v is not None or k not in ('public_resolved', 'public_tasks')}
    if key is not None:
        row['dev_timing_meta'] = key
    run = make_run(tasks, cap=measured if run_cap is None else run_cap, label=label, startup=ref_startup)
    if label is None:
        del run['label']
    run['model'] = model
    if health:
        run['health'] = {'verdict': 'healthy', 'reasons': [], 'checks': {}}
    return timing.scored_reference(row, 1, run, None, file_sha)


def bound(cand_tasks, cap, ref, measured=7.0, **kwargs):
    kwargs.setdefault('startup_minutes', 10.0)
    result = run_model([make_run(cand_tasks, cap=measured)], caps=[cap], references=[ref], **kwargs)
    return result.row(cap)


def test_paired_bound_at_a_peak_between_two_grid_points():
    # Candidate cap 2 min (ceiling 125 s), reference cap 4 min (ceiling 240 s). D(k) = min(60k, 125) - min(20k, 240)
    # is 40 at k = 1 and peaks at the candidate's kink k = 125 / 60 = 2.0833 with 125 - 125 / 3 = 250 / 3, between
    # the old grid points 2.05 and 2.10. s_cand 15, s_ref 10, so 5 s are added.
    cand = ids([task(60, setup_s=15)] * 3)
    ref = reference(ids([task(20, setup_s=10)] * 3), cap=4.0)
    row = bound(cand, 2.0, ref)
    assert row.paired_h == pytest.approx(6 + 120 * (250 / 3 + 5) / 3600, abs=1e-9)
    assert row.paired_ref == 'r1'


def test_paired_bound_at_a_peak_beyond_k_equal_to_four():
    # Candidate [10 x 3] at cap 2 (ceiling 125) against [5 x 3] at cap 4 (ceiling 240): D(k) = min(10k, 125) - 5k
    # peaks at k = 12.5 with 125 - 62.5 = 62.5 (D(1) is 5). Setup is 10 s on both sides.
    cand = ids([task(10, setup_s=10)] * 3)
    ref = reference(ids([task(5, setup_s=10)] * 3), cap=4.0)
    assert bound(cand, 2.0, ref).paired_h == pytest.approx(6 + 120 * 62.5 / 3600, abs=1e-9)


def test_paired_bound_at_k_equal_to_one():
    # Candidate [60 x 3] at cap 2 (ceiling 125) against reference [100 x 3] at cap 4 (ceiling 240):
    # D(k) = min(60k, 125) - min(100k, 240) is -40 at k = 1 and falls after. s_cand 5 is under s_ref 10, so add 0.
    # bound = 6 + 120 * (-40) / 3600
    cand = ids([task(60, setup_s=5)] * 3)
    ref = reference(ids([task(100, setup_s=10)] * 3), cap=4.0)
    assert bound(cand, 2.0, ref).paired_h == pytest.approx(6 - 120 * 40 / 3600, abs=1e-9)


def test_paired_bound_at_the_very_large_k():
    # Same agent times [40, 100, 400] for both. Cap 3 min (ceiling 185 s) against cap 2 min (ceiling 120 s).
    # At very large k every session sits at its ceiling: (555 - 360) / 3 = 65. At k = 4 it is only
    # (160 + 185 + 185 - 160 - 120 - 120) / 3 = 43.33, and D never exceeds 65. bound = 6 + 120 * 65 / 3600
    tasks = [task(40, setup_s=10), task(100, setup_s=10), task(400, setup_s=10)]
    ref = reference(ids(tasks), cap=2.0)
    assert bound(ids(tasks), 3.0, ref).paired_h == pytest.approx(6 + 120 * 65 / 3600, abs=1e-9)


def test_a_task_that_never_started_counts_zero_agent_seconds():
    # Candidate [0, 60, 60] at cap 2 (ceiling 125), reference [10, 20, 20] at cap 4 (ceiling 240).
    # D(k) = (2 min(60k, 125)) / 3 - (min(10k, 240) + 2 min(20k, 240)) / 3 is 70 / 3 at k = 1 and peaks at
    # k = 125 / 60: (250 - 625 / 6) / 3 = 48.61. Setup: 30, 0, 0 against 0, 0, 0, so s_cand 10 is added.
    never = {'agent_s': None, 'duration_s': 30.0, 'agent_s_source': 'harness'}
    cand = ids([never, task(60), task(60)])
    ref = reference(ids([task(10), task(20), task(20)]), cap=4.0)
    row = bound(cand, 2.0, ref)
    assert row.paired_h == pytest.approx(6 + 120 * ((250 - 625 / 6) / 3 + 10) / 3600, abs=1e-9)


def test_a_reference_task_that_never_started_counts_zero_agent_seconds():
    # Reference [never, 60, 60] at cap 2 (ceiling 120) against candidate [60 x 3] at cap 2 (ceiling 125). A zero for
    # the first reference task makes D(k) = (3 min(60k, 125) - 2 min(60k, 120)) / 3, which is 20 at k = 1 and
    # 45 from k = 2.0833 on. Counted as a full session instead, it would be 5 there. s_ref 10 is over s_cand 0.
    never = {'agent_s': None, 'duration_s': 30.0, 'agent_s_source': 'harness'}
    ref = reference(ids([never, task(60), task(60)]), cap=2.0)
    assert bound(ids([task(60)] * 3), 2.0, ref).paired_h == pytest.approx(6 + 120 * 45 / 3600, abs=1e-9)


def test_duplicate_task_ids_in_a_run_are_averaged_per_id():
    # Candidate a: 60 and 100, b: 60 at cap 3 (ceiling 185), reference a: 60, b: 60 at cap 3 (ceiling 180).
    # Per id the candidate is a = (min(60k, 185) + min(100k, 185)) / 2 and b = min(60k, 185). D(k) = 10k up to
    # k = 1.85, where it is 18.5, and falls after. A plain mean of the three rows would give 24.67 there.
    cand = [dict(task(60), id='a', resolved=False), dict(task(100), id='a', resolved=False),
            dict(task(60), id='b', resolved=False)]
    ref = reference([dict(task(60), id='a', resolved=False), dict(task(60), id='b', resolved=False)], cap=3.0)
    assert bound(cand, 3.0, ref).paired_h == pytest.approx(6 + 120 * 18.5 / 3600, abs=1e-9)


def test_the_number_of_hidden_tasks_comes_from_the_entry():
    # The peak case again with 100 hidden tasks in the entry and in the run: 6 + 100 * (250 / 3 + 5) / 3600.
    cand = ids([task(60, setup_s=15)] * 3)
    ref = reference(ids([task(20, setup_s=10)] * 3), cap=4.0, hidden=100)
    assert bound(cand, 2.0, ref, hidden_tasks=100).paired_h == pytest.approx(6 + 100 * (250 / 3 + 5) / 3600, abs=1e-9)


def test_a_different_number_of_hidden_tasks_gives_no_bound():
    ref = reference(ids([task(60, setup_s=10)] * 3), cap=2.0, hidden=100)
    row = bound(ids([task(60, setup_s=10)] * 3), 2.0, ref, hidden_tasks=120)
    assert row.paired_h is None
    assert 'the entry has 100 hidden tasks and the run asks for 120' in row.paired_unavailable[0][1]


def test_a_longer_startup_than_the_reference_adds_the_difference():
    # The k = 1 case with a candidate startup of 20 min against the entry's 10 min: 600 s, one sixth of an hour.
    # A shorter startup adds nothing.
    cand = ids([task(60, setup_s=5)] * 3)
    ref = reference(ids([task(100, setup_s=10)] * 3), cap=4.0)
    longer = bound(cand, 2.0, ref, startup_minutes=20.0)
    assert longer.paired_h == pytest.approx(6 - 120 * 40 / 3600 + 600 / 3600, abs=1e-9)
    assert bound(cand, 2.0, ref, startup_minutes=5.0).paired_h == pytest.approx(6 - 120 * 40 / 3600, abs=1e-9)


def test_the_reference_bounded_against_itself_is_above_its_interval_by_the_overrun():
    # Both runs are the same [40, 100, 400] at cap 4 (ceilings 245 and 240). The overrun on the candidate's ceiling
    # only makes D(k) 5 for the task at 400 at every k, and 5 for all three from k = 245 / 40 on: D = 5 s.
    # The bound is above the interval of 10.95 h by 120 * 5 / 3600.
    tasks = [task(40, setup_s=10), task(100, setup_s=20), task(400, setup_s=15)]
    ref = reference(ids(tasks), cap=4.0, done='2026-11-11T10:57:00Z')
    assert bound(ids(tasks), 4.0, ref).paired_h == pytest.approx(10.95 + 120 * 5 / 3600, abs=1e-9)


def test_the_table_takes_the_smallest_bound_over_the_scored_runs():
    # Same tasks, D = 5 s at cap 3 against cap 3 (ceilings 185 and 180).
    tasks = ids([task(100, setup_s=10)] * 3)
    far = reference(tasks, cap=3.0, done='2026-11-11T09:00:00Z', ref='far')
    near = reference(tasks, cap=3.0, done='2026-11-11T08:00:00Z', ref='near')
    result = run_model([make_run(tasks, cap=7.0)], caps=[3.0], references=[far, near], startup_minutes=10.0)
    row = result.row(3.0)
    assert row.paired_h == pytest.approx(8 + 120 * 5 / 3600, abs=1e-9) and row.paired_ref == 'near'


@pytest.mark.parametrize('done, eligible', [('2026-11-11T10:00:00Z', True), ('2026-11-11T10:00:36Z', False)])
def test_a_bound_of_exactly_the_limit_is_eligible(done, eligible):
    # Candidate [300 x 3] at cap 2 sits at its ceiling 125 at every k, reference [95 x 3] at cap 4 gives
    # min(95k, 240): D(k) = 125 - 95k is 30 at k = 1. With T_ref 10 h the bound is exactly 10 + 120 * 30 / 3600 = 11.
    # The second case is 36 s (0.01 h) later. A factor of 3 fails the projection.
    cand = ids([task(300, setup_s=10)] * 3)
    ref = reference(ids([task(95, setup_s=10)] * 3), cap=4.0, done=done)
    row = bound(cand, 2.0, ref, hidden_factor=3.0)
    assert row.paired_h == (11.0 if eligible else pytest.approx(11.01, abs=1e-12))
    assert row.failed == ['projection'] and row.eligible is eligible
    assert row.paired_ok is eligible


def test_an_interval_of_exactly_twelve_hours_is_accepted():
    ref = reference(ids([task(60, setup_s=10)] * 3), cap=2.0, done='2026-11-11T12:00:00Z')
    row = bound(ids([task(60, setup_s=10)] * 3), 2.0, ref)
    assert row.paired_unavailable == [] and row.paired_h is not None and row.paired_h > 12.0


@pytest.mark.parametrize('why, ref_kwargs, message', [
    ('no dev timing key', {'key': None}, 'names no dev_timing_meta'),
    ('interval too long', {'done': '2026-11-11T12:00:01Z'}, 'at most 12 h'),
    ('reference measured under its cap', {'run_cap': 3.0, 'cap': 4.0}, 'measured at 3 min'),
    ('reference ids differ', {'mismatch': True}, 'task ids'),
    ('file is another run', {'label': 'other'}, "is run 'other', but the scored run names dev_run 'x'"),
    ('file is another model', {'model': 'gemma-4-12b-it-qat-w4a16-ct'}, 'model gemma-4-12b-it-qat-w4a16-ct'),
    ('file has no model', {'model': None}, 'no model'),
    ('file has no health verdict', {'health': False}, 'records no health verdict'),
])
def test_a_bound_that_does_not_exist_says_why(why, ref_kwargs, message):
    cand = ids([task(60, setup_s=10)] * 3)
    ref_tasks = ids([task(60, setup_s=10)] * 3)
    ref_kwargs = dict(ref_kwargs)
    if ref_kwargs.pop('mismatch', False):
        ref_tasks[2] = dict(ref_tasks[2], id='z')
    ref = reference(ref_tasks, **{'cap': 2.0, **ref_kwargs})
    row = bound(cand, 2.0, ref)
    assert row.paired_h is None and row.paired_ref is None
    assert [(r, text) for r, text in row.paired_unavailable if message in text] == row.paired_unavailable
    assert len(row.paired_unavailable) == 1


def test_a_scored_run_that_names_no_dev_run_has_no_bound():
    entry = {k: v for k, v in dict(scored(), cap_minutes=2.0, dev_timing_meta='x.json').items() if k != 'dev_run'}
    ref = timing.scored_reference(entry, 1, make_run(ids([task(60)] * 3), label='x'), None)
    assert 'names no dev_run' in bound(ids([task(60)] * 3), 2.0, ref).paired_unavailable[0][1]


def test_a_reference_that_is_not_healthy_has_no_bound():
    ref = reference(ids([task(60)] * 3), cap=2.0)
    ref.run['health'] = {'verdict': 'unhealthy', 'reasons': ['vllm restarted']}
    row = bound(ids([task(60)] * 3), 2.0, ref)
    assert row.paired_h is None and 'is not healthy' in row.paired_unavailable[0][1]
    assert 'vllm restarted' in row.paired_unavailable[0][1]


def test_an_interval_below_the_reference_own_dev_time_gives_no_bound():
    # Reference [60 x 3] with 10 s outside the loop at cap 2: 70 s per task, so at k = 1 the run takes
    # 600 + 120 * 70 = 9000 s = 2.50 h. An interval of 1 h would be a run faster than our kernel.
    tasks = ids([task(60, setup_s=10)] * 3)
    row = bound(tasks, 2.0, reference(tasks, cap=2.0, done='2026-11-11T01:00:00Z'))
    assert row.paired_h is None
    assert 'interval of 1.00 h' in row.paired_unavailable[0][1] and '2.50 h' in row.paired_unavailable[0][1]


def test_an_interval_equal_to_the_reference_own_dev_time_is_accepted():
    tasks = ids([task(60, setup_s=10)] * 3)
    row = bound(tasks, 2.0, reference(tasks, cap=2.0, done='2026-11-11T02:30:00Z'))
    assert row.paired_unavailable == [] and row.paired_h is not None


def test_the_reference_dev_time_counts_a_cut_session_at_the_cap_and_the_overshoot():
    # Reference [60, 300] with 10 s outside the loop, taken at cap 3 (180 s) with the 300 s task 5 s past it, so the
    # overshoot is 5 s: t = 70 and 10 + 180 + 5 = 195, mean 132.5, 600 + 120 * 132.5 = 16500 s = 4.58 h.
    ref_tasks = [dict(task(60, setup_s=10), id='a', resolved=False), dict(task(185, setup_s=10), id='b', resolved=False)]
    row = bound([dict(task(60, setup_s=10), id='a', resolved=False),
                 dict(task(185, setup_s=10), id='b', resolved=False)], 3.0,
                reference(ref_tasks, cap=3.0, measured=3.0, done='2026-11-11T04:30:00Z'))
    assert row.paired_h is None and '4.58 h' in row.paired_unavailable[0][1]


@pytest.mark.parametrize('change, message', [
    (lambda t: t.pop('agent_s'), 'not well formed'),
    (lambda t: t.update(agent_s='slow'), 'not well formed'),
    (lambda t: t.update(agent_s=None, agent_s_source='trace'), 'agent time is unknown'),
    (lambda t: t.update(agent_s_source='trace_lower_bound'), 'trace_lower_bound'),
    (lambda t: t.pop('duration_s'), 'has no duration_s'),
])
def test_a_reference_with_a_row_that_cannot_be_read_has_no_bound(change, message):
    ref_tasks = ids([task(60, setup_s=10)] * 3)
    change(ref_tasks[1])
    row = bound(ids([task(60, setup_s=10)] * 3), 2.0, reference(ref_tasks, cap=2.0))
    assert row.paired_h is None and message in row.paired_unavailable[0][1]


def test_a_missing_reference_file_is_a_reason_not_an_error():
    ref = timing.scored_reference(dict(scored(), cap_minutes=4.5, dev_timing_meta='absent.json'), 1, None,
                                  'cannot read absent.json: No such file or directory')
    row = bound(ids([task(60)] * 3), 2.0, ref)
    assert row.paired_h is None and 'cannot read absent.json' in row.paired_unavailable[0][1]


def test_a_candidate_with_a_row_at_full_duration_has_no_bound():
    cand = ids([task(60), task(60), dict(task(60), agent_s_source='time_cap')])
    ref = reference(ids([task(60)] * 3), cap=2.0)
    row = bound(cand, 2.0, ref)
    assert row.paired_h is None and 'counted at full duration' in row.paired_unavailable[0][1]


def test_a_reference_with_a_row_at_full_duration_has_no_bound():
    ref_tasks = ids([task(60), task(60), dict(task(60), agent_s_source='trace_upper_bound')])
    row = bound(ids([task(60)] * 3), 2.0, reference(ref_tasks, cap=2.0))
    assert row.paired_h is None and 'counted at full duration' in row.paired_unavailable[0][1]


def test_a_candidate_without_task_ids_has_no_bound():
    row = bound([task(60)] * 3, 2.0, reference(ids([task(60)] * 3), cap=2.0))
    assert row.paired_h is None and 'task ids' in row.paired_unavailable[0][1]


def test_a_cap_above_the_measured_cap_has_no_bound_and_is_not_measurable():
    ref = reference(ids([task(60)] * 3), cap=2.0)
    row = bound(ids([task(60)] * 3), 3.0, ref, measured=2.5)
    assert not row.measurable and row.paired_h is None and not row.eligible


def test_a_cap_that_fails_the_projection_is_eligible_by_the_bound_and_chosen():
    # a = 100 s, s = 10 s. Cap 1.5 (cut at 90 s) gives t = 100 and cap 3 gives t = 110. With factor 3 and 10 min of
    # startup: (600 + 120 * 3 * 110) / 3600 = 11.17 fails at 3, (600 + 120 * 3 * 100) / 3600 = 10.17 passes at 1.5.
    # Reference [100 x 3] at cap 3 (ceiling 180), T_ref 6 h: at cap 3 (ceiling 185) D peaks at 5 s, so 6 + 120 * 5 / 3600.
    # At cap 1.5 (ceiling 95): D = 95 - 100 = -5 at k = 1, so 6 - 120 * 5 / 3600.
    tasks = ids([task(100, setup_s=10)] * 3)
    ref = reference(tasks, cap=3.0)
    result = run_model([make_run(tasks, cap=7.0)], caps=[1.5, 3.0], hidden_factor=3.0, references=[ref],
                       startup_minutes=10.0)
    low, high = result.row(1.5), result.row(3.0)
    assert low.failed == [] and low.eligible_by == 'projection'
    assert high.failed == ['projection'] and high.eligible and high.eligible_by == 'paired bound'
    assert high.paired_h == pytest.approx(6 + 120 * 5 / 3600, abs=1e-9)
    assert low.paired_h == pytest.approx(6 - 120 * 5 / 3600, abs=1e-9)
    assert result.chosen == 3.0
    assert timing.judge_cap(result, 3.0) == []
    table = timing.format_table(result)
    both = 'plain 6.17 h, reweighted 6.17 h'
    assert f'eligible (paired bound against r1, plain sets it: {both})' in table
    assert f'eligible (projection, paired bound against r1, plain sets it: plain 5.83 h, reweighted 5.83 h)' in table
    assert 'paired h' in table


def test_a_cap_that_passes_the_projection_without_a_bound_is_eligible_by_the_projection():
    tasks = ids([task(100, setup_s=10)] * 3)
    ref = reference(tasks, cap=3.0, key=None)
    result = run_model([make_run(tasks, cap=7.0)], caps=[1.5], references=[ref])
    row = result.row(1.5)
    assert row.eligible and row.eligible_by == 'projection' and row.paired_h is None
    table = timing.format_table(result)
    assert 'eligible (projection)' in table and 'n/a' in table
    assert 'paired bound against r1 not available at 1.5 min: the scored run names no dev_timing_meta' in table


def test_a_cap_that_fails_both_rules_lists_both_failures():
    # T_ref of 11.5 h with D = 5 s gives a bound of 11.67, over the 11.0 limit; the projection fails with factor 3.
    tasks = ids([task(100, setup_s=10)] * 3)
    ref = reference(tasks, cap=3.0, done='2026-11-11T11:30:00Z')
    result = run_model([make_run(tasks, cap=7.0)], caps=[3.0], hidden_factor=3.0, references=[ref],
                       startup_minutes=10.0)
    assert not result.row(3.0).eligible and result.chosen is None
    [problem] = timing.judge_cap(result, 3.0)
    assert 'failed projection' in problem and 'paired bound 11.67 h against r1 is over 11 h' in problem
    assert 'failed: projection; paired bound 11.67 h against r1 is over 11 h' in timing.format_table(result)


def test_the_submission_cap_line_shows_both_figures_and_the_rule():
    tasks = ids([task(100, setup_s=10)] * 3)
    ref = reference(tasks, cap=3.0)
    result = run_model([make_run(tasks, cap=7.0)], caps=[3.0], hidden_factor=3.0, references=[ref],
                       startup_minutes=10.0)
    line = timing.format_cap(result, 3.0)
    row = result.row(3.0)
    assert f'projection {row.projection_h:.2f} h' in line
    assert 'paired bound 6.17 h against r1' in line and 'eligible by paired bound' in line
    plain = run_model([make_run(tasks, cap=7.0)], caps=[3.0], hidden_factor=3.0)
    assert 'paired bound not available' in timing.format_cap(plain, 3.0)
    assert 'not eligible' in timing.format_cap(plain, 3.0)


def test_an_implied_factor_below_one_refuses_the_gate_and_names_the_entry():
    # 00:00 to 05:00 is 5 h; with 600 s startup and 120 tasks of 200 s the run would have to take 24600 s = 6.83 h.
    entry = scored(done='2026-11-11T05:00:00Z')
    with pytest.raises(timing.TimingError) as exc:
        timing.hidden_factor_floor([entry])
    text = str(exc.value)
    assert 'scored run r1' in text and '5.00 h' in text and '6.83 h' in text
    assert 'sent_utc' in text and 'scored_by_utc' in text


def test_an_implied_factor_of_exactly_one_is_accepted():
    # 36000 s with 600 s startup over 120 tasks of 295 s: 35400 / 35400.
    floor = timing.hidden_factor_floor([scored(task_s=295.0)])
    assert floor.implied == 1.0 and (floor.value, floor.ref) == (1.10, None)
    with pytest.raises(timing.TimingError, match='scored run r1'):
        timing.hidden_factor_floor([scored(task_s=295.01)])


def test_a_factor_below_one_refuses_even_when_another_entry_is_fine():
    with pytest.raises(timing.TimingError, match='scored run bad'):
        timing.hidden_factor_floor([scored('good'), scored('bad', done='2026-11-11T01:00:00Z')])


PIN = 'a' * 64
OTHER = 'b' * 64


def test_a_pinned_dev_timing_file_with_the_same_hash_gives_a_bound_and_no_warning():
    tasks = ids([task(60, setup_s=10)] * 3)
    ref = reference(tasks, cap=2.0, dev_timing_sha256=PIN, file_sha=PIN)
    row = bound(tasks, 2.0, ref)
    assert row.paired_h is not None and row.paired_unavailable == []
    assert timing.reference_warnings([ref]) == []


def test_a_pinned_dev_timing_file_with_another_hash_gives_no_bound():
    tasks = ids([task(60, setup_s=10)] * 3)
    row = bound(tasks, 2.0, reference(tasks, cap=2.0, dev_timing_sha256=PIN, file_sha=OTHER))
    assert row.paired_h is None
    [(_, text)] = row.paired_unavailable
    assert PIN[:12] in text and OTHER[:12] in text and PIN[:13] not in text and OTHER[:13] not in text


def test_a_dev_timing_hash_that_is_not_a_string_gives_no_bound():
    tasks = ids([task(60, setup_s=10)] * 3)
    row = bound(tasks, 2.0, reference(tasks, cap=2.0, dev_timing_sha256=12, file_sha=OTHER))
    assert row.paired_h is None and 'dev_timing_sha256 is not a string' in row.paired_unavailable[0][1]


def test_an_unpinned_dev_timing_file_still_gives_a_bound_and_a_warning():
    tasks = ids([task(60, setup_s=10)] * 3)
    ref = reference(tasks, cap=2.0, file_sha=OTHER)
    assert bound(tasks, 2.0, ref).paired_h is not None
    assert timing.reference_warnings([ref]) == ['entry r1 does not pin its dev timing file (no dev_timing_sha256)']
    assert timing.reference_warnings([reference(tasks, cap=2.0, key=None)]) == []


@pytest.mark.parametrize('why, kwargs', [
    ('dev_run null', {'dev_run': None}),
    ('dev_run empty and label empty', {'dev_run': '', 'label': ''}),
    ('dev_run not a string', {'dev_run': 5, 'label': 5}),
    ('dev_run null and the label absent', {'dev_run': None, 'label': None}),
    ('label absent', {'label': None}),
])
def test_a_dev_run_that_is_not_a_matching_non_empty_string_gives_no_bound(why, kwargs):
    tasks = ids([task(60, setup_s=10)] * 3)
    row = bound(tasks, 2.0, reference(tasks, cap=2.0, **kwargs))
    assert row.paired_h is None and len(row.paired_unavailable) == 1


@pytest.mark.parametrize('file_startup, available', [(600.0, True), (601.0, True), (599.0, True), (601.5, False),
                                                      (598.9, False), (1200.0, False)])
def test_the_reference_startup_must_match_the_entry_within_a_second(file_startup, available):
    tasks = ids([task(60, setup_s=10)] * 3)
    row = bound(tasks, 2.0, reference(tasks, cap=2.0, ref_startup=file_startup))
    assert (row.paired_h is not None) is available
    if not available:
        [(_, text)] = row.paired_unavailable
        assert f'{file_startup:g}' in text and '600' in text


def test_a_reference_row_with_an_id_that_cannot_be_hashed_gives_no_bound_and_no_traceback():
    ref_tasks = ids([task(60, setup_s=10)] * 3)
    ref_tasks[1] = dict(ref_tasks[1], id=['b'])
    row = bound(ids([task(60, setup_s=10)] * 3), 2.0, reference(ref_tasks, cap=2.0))
    assert row.paired_h is None and 'not well formed' in row.paired_unavailable[0][1]


@pytest.mark.parametrize('field, value', [('agent_s', float('nan')), ('agent_s', float('inf')),
                                          ('duration_s', float('nan')), ('duration_s', float('inf'))])
def test_a_non_finite_reference_time_gives_no_bound(field, value):
    ref_tasks = ids([task(60, setup_s=10)] * 3)
    ref_tasks[1] = dict(ref_tasks[1], **{field: value})
    row = bound(ids([task(60, setup_s=10)] * 3), 2.0, reference(ref_tasks, cap=2.0))
    assert row.paired_h is None and 'not a finite number' in row.paired_unavailable[0][1]


@pytest.mark.parametrize('field', ['agent_s', 'duration_s'])
@pytest.mark.parametrize('value', [float('nan'), float('inf'), -5.0])
def test_a_candidate_time_that_is_not_a_finite_number_of_seconds_is_refused(field, value):
    # max(0.0, nan - agent) is 0.0, so a NaN duration used to count as no time outside the loop and a cap was chosen.
    tasks = ids([task(60, setup_s=10)] * 6)
    tasks[1] = dict(tasks[1], **{field: value})
    with pytest.raises(timing.TimingError) as exc:
        run_model([make_run(tasks)], caps=[2.0, 3.0])
    assert 'task b' in str(exc.value) and field in str(exc.value) and 'not a finite number' in str(exc.value)


@pytest.mark.parametrize('value', [float('nan'), -5.0])
def test_a_bad_duration_is_refused_when_the_agent_loop_never_started(value):
    tasks = ids([task(60, setup_s=10)] * 6)
    tasks[1] = dict(tasks[1], agent_s=None, duration_s=value)
    with pytest.raises(timing.TimingError) as exc:
        run_model([make_run(tasks)], caps=[2.0, 3.0])
    assert 'task b' in str(exc.value) and 'duration_s' in str(exc.value)


@pytest.mark.parametrize('field', ['agent_s', 'duration_s'])
def test_a_negative_reference_time_gives_no_bound(field):
    ref_tasks = ids([task(60, setup_s=10)] * 3)
    ref_tasks[1] = dict(ref_tasks[1], **{field: -5.0})
    row = bound(ids([task(60, setup_s=10)] * 3), 2.0, reference(ref_tasks, cap=2.0))
    assert row.paired_h is None and 'not a finite number' in row.paired_unavailable[0][1]


def test_a_bound_that_is_not_finite_is_not_reported(monkeypatch):
    # No dev input reaches an infinite bound (the rows themselves would fail first), so the guard is driven directly.
    values = itertools.cycle([float('inf'), 0.0])
    monkeypatch.setattr(timing, '_mean_setup', lambda by_id: next(values))
    tasks = ids([task(60, setup_s=10)] * 3)
    row = bound(tasks, 2.0, reference(tasks, cap=2.0))
    assert row.paired_h is None and 'the bound is not a finite number' in row.paired_unavailable[0][1]


def test_an_entry_that_is_not_available_does_not_hide_a_bound_from_the_next():
    tasks = ids([task(60, setup_s=10)] * 3)
    bad_tasks = list(tasks)
    bad_tasks[1] = dict(bad_tasks[1], id=['b'])
    good = reference(tasks, cap=2.0)
    broken = reference(bad_tasks, cap=2.0)
    broken.ref = 'broken'
    result = run_model([make_run(tasks, cap=7.0)], caps=[2.0], references=[broken, good], startup_minutes=10.0)
    row = result.row(2.0)
    assert row.paired_ref == 'r1' and row.paired_h is not None and row.paired_h < 11.0
    assert [r for r, _ in row.paired_unavailable] == ['broken']


# The reweighted bound. Setup is 0 on both sides and the startups agree, so the bound is 6 h + 120 * max D_w / 3600.
# Candidate cap 2 min (ceiling 125 s), reference cap 2 min (ceiling 120 s) unless a test says otherwise.

def weighted(cand, ref, public=(1, 2), cap=2.0, ref_cap=2.0, **kwargs):
    ref = reference(ref, cap=ref_cap, public_resolved=public[0], public_tasks=public[1])
    return bound(cand, cap, ref, **kwargs)


def test_a_candidate_that_solves_more_gets_a_larger_reweighted_bound_than_plain():
    # Candidate a, b solved at 50 s and c unsolved at 150 s, cap 2 (ceiling 125); reference a solved at 50 s, b, c
    # unsolved at 150 s, cap 4 (ceiling 240); public share 1/2, q_cand = 2/3 so both weigh solved at 1/2.
    # Plain D(1) = (50 + 50 + 125) / 3 - 350 / 3 = -125 / 3 and falls from there: the bound is 6 - 120 * (125 / 3) / 3600.
    # Weighted D_w(1) = (25 + 62.5) - (25 + 75) = -12.5, also its maximum: 6 - 120 * 12.5 / 3600.
    cand = ids([task(50), task(50), task(150)], solved='ab')
    ref = ids([task(50), task(150), task(150)], solved='a')
    row = weighted(cand, ref, ref_cap=4.0)
    assert row.paired_plain_h == pytest.approx(6 - 120 * (125 / 3) / 3600, abs=1e-9)
    assert row.paired_reweighted_h == pytest.approx(6 - 120 * 12.5 / 3600, abs=1e-9)
    assert row.paired_h == row.paired_reweighted_h and row.paired_by == 'reweighted'
    assert (row.paired_share_ref, row.paired_share_cand) == (0.5, 0.5)


def test_the_plain_bound_is_reported_when_it_is_the_larger():
    # Candidate a solved at 100 s, b, c unsolved at 200 s (at the ceiling 125); reference a solved at 20 s, b, c at
    # 200 s (ceiling 120). Public share 1/6, q_cand = 1/3, so p_cand = 1/6.
    # Plain D(k) = (min(100k, 125) - min(20k, 120) + 10) / 3 peaks at k = 1.25 with 110 / 3.
    # Weighted D_w(k) = (min(100k, 125) - min(20k, 120)) / 6 + 25 / 6 peaks there with 125 / 6.
    cand = ids([task(100), task(200), task(200)], solved='a')
    ref = ids([task(20), task(200), task(200)], solved='a')
    row = weighted(cand, ref, public=(1, 6))
    assert row.paired_plain_h == pytest.approx(6 + 120 * (110 / 3) / 3600, abs=1e-9)
    assert row.paired_reweighted_h == pytest.approx(6 + 120 * (125 / 6) / 3600, abs=1e-9)
    assert row.paired_h == row.paired_plain_h and row.paired_by == 'plain'


def test_the_maximum_under_weights_is_at_the_kink_of_the_candidate():
    # The case above with a public share of 1/2: p_cand = min(1/2, 1/3) = 1/3.
    # D_w(k) = min(100k, 125) / 3 + 250 / 3 - min(20k, 120) / 2 - 60 is 23.33k + 23.33 up to k = 1.25, where it is
    # 52.5, and falls after: 6 + 120 * 52.5 / 3600 = 7.75. The plain bound is 6 + 120 * (110 / 3) / 3600.
    cand = ids([task(100), task(200), task(200)], solved='a')
    ref = ids([task(20), task(200), task(200)], solved='a')
    row = weighted(cand, ref)
    assert row.paired_reweighted_h == pytest.approx(7.75, abs=1e-9)
    assert row.paired_plain_h == pytest.approx(6 + 120 * (110 / 3) / 3600, abs=1e-9)
    assert row.paired_h == row.paired_reweighted_h


def test_the_candidate_share_is_the_smaller_of_the_public_share_and_its_dev_share():
    # Candidate a solved at 10 s, b, c unsolved at 200 s; reference a solved at 20 s, b, c at 200 s; public share
    # 1/2 and q_cand = 1/3, so p_cand = 1/3 (with 1/2 D_w(1) would be -2.5).
    # D_w(k) = min(10k, 125) / 3 + 250 / 3 - min(20k, 120) / 2 - 60 is 16.67 at k = 1 and falls to -16.67 at k = 6,
    # then rises to 5 in the limit. Plain D is 5 at most (the limit).
    cand = ids([task(10), task(200), task(200)], solved='a')
    ref = ids([task(20), task(200), task(200)], solved='a')
    row = weighted(cand, ref)
    assert (row.paired_share_ref, row.paired_share_cand) == (0.5, pytest.approx(1 / 3))
    assert row.paired_reweighted_h == pytest.approx(6 + 120 * (50 / 3) / 3600, abs=1e-9)
    assert row.paired_plain_h == pytest.approx(6 + 120 * 5 / 3600, abs=1e-9)


def test_the_candidate_share_is_the_public_share_when_that_is_the_smaller():
    cand = ids([task(10), task(10), task(200)], solved='ab')
    ref = ids([task(20), task(200), task(200)], solved='a')
    row = weighted(cand, ref, public=(1, 6))
    assert (row.paired_share_ref, row.paired_share_cand) == (pytest.approx(1 / 6), pytest.approx(1 / 6))


def test_a_run_with_no_solved_task_uses_the_mean_over_its_unsolved_ones():
    # Reference with every task unsolved against a public share of 1/2: m_ref(k) = (min(20k, 120) + 240) / 3.
    # Candidate a solved at 10 s, b, c unsolved at 200 s: m_cand(k) = min(10k, 125) / 3 + 250 / 3 (p_cand = 1/3).
    # D_w(k) is 3.33 - 3.33k to k = 6, then rises to 5 at k = 12.5 and stays: 6 + 120 * 5 / 3600.
    cand = ids([task(10), task(200), task(200)], solved='a')
    ref = ids([task(20), task(200), task(200)])
    row = weighted(cand, ref)
    assert row.paired_reweighted_h == pytest.approx(6 + 120 * 5 / 3600, abs=1e-9)
    assert row.paired_share_ref == 0.5


def test_the_maximum_under_weights_is_in_the_limit():
    # Both runs a solved at 40 s, b 100 s, c 400 s, unsolved b and c; candidate cap 3 (ceiling 185), reference cap 2
    # (120); public share 1/2, p_cand = 1/3. D_w is 33.3 at k = 1, 51 at k = 1.85, 43.3 at k = 3, then rises to 65
    # at k = 4.625 and stays there.
    tasks = [task(40), task(100), task(400)]
    row = weighted(ids(tasks, solved='a'), ids(tasks, solved='a'), cap=3.0)
    assert row.paired_reweighted_h == pytest.approx(6 + 120 * 65 / 3600, abs=1e-9)
    assert row.paired_plain_h == pytest.approx(6 + 120 * 65 / 3600, abs=1e-9)


def test_an_id_with_one_unresolved_observation_counts_as_unsolved():
    # Candidate a observed twice (solved, not solved), b solved at 10 s, c unsolved: R = {b}, q_cand = 1/3.
    # Reference a, c unsolved, b solved at 20 s; public share 1/2. D_w(1) = (10 / 3 + 250 / 3) - (10 + 60) = 16.67.
    # With a counted as solved q_cand would be 2/3, p_cand 1/2 and D_w(1) 26.25.
    cand = [dict(task(200), id='a', resolved=True), dict(task(200), id='a', resolved=False),
            dict(task(10), id='b', resolved=True), dict(task(200), id='c', resolved=False)]
    ref = ids([task(200), task(20), task(200)], solved='b')
    row = weighted(cand, ref)
    assert row.paired_share_cand == pytest.approx(1 / 3)
    assert row.paired_reweighted_h == pytest.approx(6 + 120 * (50 / 3) / 3600, abs=1e-9)


def test_an_id_with_one_unresolved_observation_in_the_reference_counts_as_unsolved():
    ref = [dict(task(20), id='a', resolved=True), dict(task(20), id='a', resolved=False),
           dict(task(200), id='b', resolved=False), dict(task(200), id='c', resolved=True)]
    cand = ids([task(20), task(200), task(200)], solved='ac')
    row = weighted(cand, ref)
    assert row.paired_share_cand == 0.5
    assert row.paired_reweighted_h is not None


@pytest.mark.parametrize('why, ref_kwargs, cand_solved, ref_solved, message', [
    ('no public_resolved', {'public_resolved': None}, '', '', 'public_resolved and public_tasks'),
    ('no public_tasks', {'public_tasks': None}, '', '', 'public_resolved and public_tasks'),
    ('candidate has no unsolved task', {}, 'abc', '', 'the candidate dev run has no unresolved task'),
    ('reference has no unsolved task', {}, '', 'abc', 'the reference dev run has no unresolved task'),
])
def test_a_reweighted_bound_that_cannot_be_formed_gives_no_bound(why, ref_kwargs, cand_solved, ref_solved, message):
    tasks = [task(60, setup_s=10)] * 3
    ref = reference(ids(tasks, solved=ref_solved), cap=2.0, **ref_kwargs)
    row = bound(ids(tasks, solved=cand_solved), 2.0, ref)
    assert row.paired_h is None and row.paired_plain_h is None and row.paired_reweighted_h is None
    [(_, text)] = row.paired_unavailable
    assert message in text


@pytest.mark.parametrize('side', ['candidate', 'reference'])
@pytest.mark.parametrize('value', ['missing', 1, 'yes', None])
def test_a_row_without_a_boolean_resolved_gives_no_bound(side, value):
    tasks = ids([task(60, setup_s=10)] * 3)
    broken = [dict(t) for t in tasks]
    if value == 'missing':
        del broken[1]['resolved']
    else:
        broken[1]['resolved'] = value
    cand, ref_tasks = (broken, tasks) if side == 'candidate' else (tasks, broken)
    row = bound(cand, 2.0, reference(ref_tasks, cap=2.0))
    assert row.paired_h is None
    [(_, text)] = row.paired_unavailable
    assert f'a {side} dev row' in text and 'boolean resolved' in text


@pytest.mark.parametrize('change, message', [
    ({'public_resolved': 7.0}, 'scored run r1: public_resolved is not an integer'),
    ({'public_resolved': '7'}, 'scored run r1: public_resolved is not an integer'),
    ({'public_tasks': True}, 'scored run r1: public_tasks is not an integer'),
    ({'public_resolved': 59, 'public_tasks': 58}, 'scored run r1: public_resolved 59 is above public_tasks 58'),
    ({'public_resolved': -1, 'public_tasks': 58}, 'scored run r1: public_resolved must not be negative'),
    ({'public_resolved': 0, 'public_tasks': 0}, 'scored run r1: public_tasks must be positive'),
])
def test_malformed_public_counts_refuse_the_gate_and_name_the_entry(change, message):
    with pytest.raises(timing.TimingError, match=message):
        timing.hidden_factor_floor([{**scored(), 'public_resolved': 7, 'public_tasks': 58, **change}])


def test_public_counts_at_the_edges_are_accepted():
    for resolved, tasks in ((0, 1), (58, 58)):
        timing.hidden_factor_floor([{**scored(), 'public_resolved': resolved, 'public_tasks': tasks}])


def test_the_verdict_and_the_cap_line_say_which_bound_set_the_figure_and_give_both():
    cand = ids([task(50), task(50), task(150)], solved='ab')
    ref = reference(ids([task(50), task(150), task(150)], solved='a'), cap=4.0, public_resolved=1, public_tasks=2)
    result = run_model([make_run(cand, cap=7.0)], caps=[2.0], hidden_factor=12.0, references=[ref],
                       startup_minutes=10.0)
    row = result.row(2.0)
    both = f'plain {row.paired_plain_h:.2f} h, reweighted {row.paired_reweighted_h:.2f} h'
    assert row.eligible_by == 'paired bound'
    assert f'eligible (paired bound against r1, reweighted sets it: {both})' in timing.format_table(result)
    assert f'{both}' in timing.format_cap(result, 2.0) and 'reweighted sets' in timing.format_cap(result, 2.0)


def test_a_failing_paired_bound_names_the_larger_figure_and_both():
    cand = ids([task(50), task(50), task(150)], solved='ab')
    ref = reference(ids([task(50), task(150), task(150)], solved='a'), cap=4.0, done='2026-11-11T11:30:00Z',
                    public_resolved=1, public_tasks=2)
    result = run_model([make_run(cand, cap=7.0)], caps=[2.0], hidden_factor=12.0, references=[ref],
                       startup_minutes=10.0)
    [problem] = timing.judge_cap(result, 2.0)
    assert 'paired bound 11.08 h against r1 is over 11 h (plain 10.11 h, reweighted 11.08 h; reweighted sets it)' in problem


# The cap-shift bound: T_ref + 120 * max(0, C - C_ref) / 60 hours against a scored run of the candidate's own config
# and call, turn and command limits.

CONFIG = 'c' * 64
# What a scored run of the candidate's own config and limits carries in its entry, and what project is given for the
# candidate.
ENTRY = {'config_sha256': CONFIG, **LIMITS}
SUBMISSION = {'config_sha256': CONFIG, 'limits': LIMITS}
NO_LIMITS = dict.fromkeys(timing.LIMIT_KEYS)


def shift_entry(done='2026-11-11T10:00:00Z', cap=4.0, config=CONFIG, **entry):
    """The entry of a scored run of the config `config` with LIMITS at cap 4 min: 00:00 to 10:00 is T_ref = 10 h with
    120 hidden tasks.

    It names no dev timing file, so it gives no paired bound. A key given as None is left out of the entry."""
    row = {**scored(done=done, task_s=1.0), 'cap_minutes': cap, 'config_sha256': config, **LIMITS, **entry}
    return {k: v for k, v in row.items() if v is not None}


def shift_reference(**kwargs):
    return timing.scored_reference(shift_entry(**kwargs), 1, None, None)


def test_a_reference_carries_the_config_hash_of_its_entry():
    assert shift_reference().config_sha256 == CONFIG
    assert shift_reference(config=None).config_sha256 is None


@pytest.mark.parametrize('value', ['C' * 64, 'c' * 63, 'c' * 65, 'g' * 64, 'c' * 64 + '\n', '', 12, ['c' * 64], None])
def test_a_malformed_config_hash_in_a_scored_run_is_refused_by_name(value):
    with pytest.raises(timing.TimingError, match='scored run r1: config_sha256'):
        timing.scored_reference(dict(scored(), config_sha256=value), 1, None, None)


def test_a_reference_carries_the_limits_of_its_entry():
    assert shift_reference().limits == LIMITS
    # All three or none: a scored run that names only some of its limits can match no submission.
    assert shift_reference(max_turns=None).limits is None
    assert shift_reference(**NO_LIMITS).limits is None


@pytest.mark.parametrize('key', timing.LIMIT_KEYS)
@pytest.mark.parametrize('value', ['40', True, None, 0, -1, float('nan'), [40]])
def test_a_malformed_limit_in_a_scored_run_is_refused_by_name(key, value):
    with pytest.raises(timing.TimingError, match=f'scored run r1: {key}'):
        timing.scored_reference({**scored(), **LIMITS, key: value}, 1, None, None)


def shift_row(cap, refs, config=CONFIG, **kwargs):
    """The row at `cap` of a candidate with the config hash `config` and LIMITS whose projection fails: with factor 3
    and 10 min of startup it is (600 + 120 * 3 * 110) / 3600 = 11.17 h at every cap of 2 min or more.

    config=None passes no hash to project, and limits=None no limits."""
    kwargs = {'hidden_factor': 3.0, 'startup_minutes': 10.0, 'limits': LIMITS, **kwargs}
    if config is not None:
        kwargs['config_sha256'] = config
    tasks = ids([task(100, setup_s=10)] * 3)
    return run_model([make_run(tasks, cap=7.0)], caps=[cap], references=refs, **kwargs).row(cap)


@pytest.mark.parametrize('cap, expected', [(4.5, 11.0), (4.0, 10.0), (3.5, 10.0)])
def test_the_cap_shift_bound_is_the_interval_plus_the_added_cap_time_of_every_hidden_task(cap, expected):
    # Half a minute more on 120 tasks is 1 h. A cap at or under the reference's adds nothing.
    row = shift_row(cap, [shift_reference()])
    assert (row.shift_h, row.shift_ref) == (expected, 'r1')


def test_the_cap_shift_bound_counts_the_hidden_tasks_the_projection_is_made_for():
    # 100 hidden tasks in the entry and in the run: 10 + 100 * 0.5 / 60.
    row = shift_row(4.5, [shift_reference(hidden_tasks=100)], hidden_tasks=100)
    assert row.shift_h == pytest.approx(10 + 100 * 0.5 / 60, abs=1e-12)


@pytest.mark.parametrize('why, ref_kwargs, row_kwargs', [
    ('the hashes differ', {'config': 'd' * 64}, {}),
    ('the hashes differ in the last character', {'config': 'c' * 63 + 'd'}, {}),
    ('the reference has no config hash', {'config': None}, {}),
    ('no config hash is passed to project', {}, {'config': None}),
    ('neither side has a config hash', {'config': None}, {'config': None}),
    ('the reference counts other hidden tasks', {'hidden_tasks': 100}, {}),
    ('the run asks for other hidden tasks', {}, {'hidden_tasks': 100}),
    ('the reference names no cap', {'cap': None}, {}),
    ('the reference names no limits', NO_LIMITS, {}),
    ('the reference names two of its three limits', {'max_turns': None}, {}),
    ('no limits are passed to project', {}, {'limits': None}),
    ('two of the three limits are passed to project', {}, {'limits': {'timeout_seconds': 120, 'max_tool_calls': 30}}),
    ('neither side names limits', NO_LIMITS, {'limits': None}),
])
def test_a_cap_shift_bound_that_does_not_exist_leaves_the_row_as_it_was(why, ref_kwargs, row_kwargs):
    # With 100 hidden tasks the candidate's projection passes (9.33 h), so that row stays eligible by it.
    row = shift_row(4.5, [shift_reference(**ref_kwargs)], **row_kwargs)
    assert row.shift_h is None and row.shift_ref is None and not row.shift_ok
    assert row.eligible_by == ('projection' if row_kwargs.get('hidden_tasks') else None)


@pytest.mark.parametrize('key', timing.LIMIT_KEYS)
@pytest.mark.parametrize('side', ['scored run', 'submission'])
@pytest.mark.parametrize('step', [1, -1])
def test_a_scored_run_with_another_call_turn_or_command_limit_gives_no_cap_shift_bound(key, side, step):
    # config_sha256 leaves eval_config.yaml out, so a folder that differs only in a limit has the scored run's hash,
    # and under one cap a higher limit lets its sessions run longer. The limits have to be equal: a lower one gives no
    # bound either.
    other = {key: LIMITS[key] + step}
    if side == 'scored run':
        row = shift_row(4.5, [shift_reference(**other)])
    else:
        row = shift_row(4.5, [shift_reference()], limits={**LIMITS, **other})
    assert row.shift_h is None and row.shift_ref is None and not row.eligible


def test_a_limit_that_both_sides_leave_out_does_not_count_as_equal():
    # scored_reference gives all three limits or none, so the reference is built by hand.
    two = {key: LIMITS[key] for key in timing.LIMIT_KEYS[:2]}
    row = shift_row(4.5, [dataclasses.replace(shift_reference(), limits=two)], limits=two)
    assert row.shift_h is None and not row.eligible


def test_limits_that_are_equal_as_numbers_give_a_cap_shift_bound():
    # eval_config.yaml is read as floats and the entry as JSON integers.
    row = shift_row(4.5, [shift_reference()], limits={key: float(value) for key, value in LIMITS.items()})
    assert (row.shift_h, row.shift_ref) == (11.0, 'r1')


def test_a_reference_without_a_usable_dev_run_still_gives_a_cap_shift_bound():
    entry = dict(scored(task_s=1.0), cap_minutes=4.0, dev_timing_meta='absent.json', **ENTRY)
    ref = timing.scored_reference(entry, 1, None, 'cannot read absent.json: No such file or directory')
    row = shift_row(4.5, [ref])
    assert row.paired_h is None and 'cannot read absent.json' in row.paired_unavailable[0][1]
    assert (row.shift_h, row.shift_ref) == (11.0, 'r1')


@pytest.mark.parametrize('cap, expected, ref', [(4.0, 10.0, 'low'), (4.25, 10.5, 'low'), (4.5, 10.6, 'high'),
                                                (5.0, 11.6, 'high')])
def test_the_scored_run_at_the_largest_cap_not_above_the_candidate_cap_gives_the_cap_shift_bound(cap, expected, ref):
    # 'low' took 10 h at cap 4 and 'high' 10.6 h at cap 4.5. Under 4.5 min 'low' is the run nearest under the cap and
    # adds the time from 4 min on; from 4.5 min on 'high' is and adds the time from 4.5 min on. 'other' took 8 h at
    # cap 4.5, but with another config.
    low = shift_reference(ref='low')
    high = shift_reference(ref='high', cap=4.5, done='2026-11-11T10:36:00Z')
    other = shift_reference(ref='other', cap=4.5, config='d' * 64, done='2026-11-11T08:00:00Z')
    for refs in ([low, high, other], [other, high, low]):
        row = shift_row(cap, refs)
        assert (row.shift_h, row.shift_ref) == (pytest.approx(expected, abs=1e-12), ref)


@pytest.mark.parametrize('done, hours', [('2026-11-11T12:06:00Z', 12.1), ('2026-11-11T12:18:00Z', 12.3),
                                         ('2026-11-11T12:27:00Z', 12.45)])
def test_a_slower_scored_run_at_the_candidate_cap_is_not_overruled_by_a_quicker_night_at_a_lower_cap(done, hours):
    # 'first' took 10 h at cap 4, which alone gives 11 h at cap 4.5 and passes. Then 'own' took longer at cap 4.5 than
    # the first night plus the whole shift, so the nights differ and the 11 h was the luckier one.
    first = shift_reference(ref='first')
    own = shift_reference(ref='own', cap=4.5, done=done)
    assert shift_row(4.5, [first]).eligible_by == 'cap-shift bound'
    for refs in ([first, own], [own, first]):
        row = shift_row(4.5, refs)
        assert (row.shift_h, row.shift_ref) == (pytest.approx(hours, abs=1e-12), 'own')
        assert not row.shift_ok and not row.eligible
        # A cap just above is sized from the run at 4.5 min too: 0.05 min more on 120 tasks is 0.1 h.
        above = shift_row(4.55, refs)
        assert (above.shift_h, above.shift_ref) == (pytest.approx(hours + 0.1, abs=1e-12), 'own')
        assert not above.eligible


def test_a_quicker_scored_run_above_the_candidate_cap_does_not_lower_the_figure():
    # 'low' took 10 h at cap 4 and 'high' 10.2 h at cap 5. At 4.5 min the run under the cap gives 10 + 1 = 11 h. The
    # 10.2 h of the run above would be the smaller figure; less its cap time above 4 min it says 8.2 h, under 10 h.
    low = shift_reference(ref='low')
    high = shift_reference(ref='high', cap=5.0, done='2026-11-11T10:12:00Z')
    for refs in ([low, high], [high, low]):
        row = shift_row(4.5, refs)
        assert (row.shift_h, row.shift_ref) == (11.0, 'low')


def test_a_candidate_cap_under_every_scored_cap_takes_the_run_at_the_smallest_scored_cap():
    # 'near' took 10 h at cap 4 and 'far' 9.5 h at cap 4.5. At 3.5 min no run is at or under the cap, so the nearest
    # above counts, and a cap under the scored one adds nothing.
    near = shift_reference(ref='near')
    far = shift_reference(ref='far', cap=4.5, done='2026-11-11T09:30:00Z')
    for refs in ([near, far], [far, near]):
        row = shift_row(3.5, refs)
        assert (row.shift_h, row.shift_ref) == (10.0, 'near')


@pytest.mark.parametrize('cap, expected, ref', [(3.0, 10.4, 'b'), (4.0, 10.4, 'b'), (4.25, 10.9, 'b'), (4.5, 10.4, 'b'),
                                                (5.0, 11.4, 'b')])
def test_the_slowest_night_over_the_runs_at_every_scored_cap_sets_the_figure(cap, expected, ref):
    # 'a' took 10 h and 'b' 10.4 h at cap 4, 'c' 10.2 h and 'd' 10.1 h at cap 4.5. Under 4.5 min the cap that counts is
    # 4, and 'c' less its half minute on 120 tasks says 9.2 h. From 4.5 min on it is 4.5, and 'b' took 10.4 h at a
    # lower cap, so its night was slower than that of 'c' at 4.5 min.
    runs = [shift_reference(ref='a'), shift_reference(ref='b', done='2026-11-11T10:24:00Z'),
            shift_reference(ref='c', cap=4.5, done='2026-11-11T10:12:00Z'),
            shift_reference(ref='d', cap=4.5, done='2026-11-11T10:06:00Z')]
    for refs in (runs, runs[::-1]):
        row = shift_row(cap, refs)
        assert (row.shift_h, row.shift_ref) == (pytest.approx(expected, abs=1e-12), ref)


@pytest.mark.parametrize('why, kwargs', [
    ('another config', {'config': 'd' * 64}),
    ('another call limit', {'max_tool_calls': 40}),
    ('another count of hidden tasks', {'hidden_tasks': 100}),
])
def test_a_scored_run_that_cannot_give_a_bound_does_not_set_the_cap_that_counts(why, kwargs):
    # 'mine' took 10 h at cap 4. 'theirs' took 11.6 h at cap 4.5, the candidate's cap, but it is not a run of this
    # config and these limits for these hidden tasks. So the run at cap 4 stays the nearest: 10 + 1 = 11 h. An entry
    # without a cap closes the route instead (test_an_incomplete_scored_entry_closes_the_cap_shift_route_at_every_cap).
    mine = shift_reference(ref='mine')
    theirs = shift_reference(ref='theirs', done='2026-11-11T11:36:00Z', **{'cap': 4.5, **kwargs})
    for refs in ([mine, theirs], [theirs, mine]):
        row = shift_row(4.5, refs)
        assert (row.shift_h, row.shift_ref) == (11.0, 'mine')


def test_among_scored_runs_at_one_cap_the_longest_interval_sets_the_cap_shift_bound():
    # 'quick' took 10 h and 'slow' 10.4 h, both at cap 4. One config at one cap differs only by the night, and the
    # shorter interval is the luckier night: at cap 4.5 the bound is 10.4 + 1 = 11.4 h, not 11 h.
    quick = shift_reference(ref='quick')
    slow = shift_reference(ref='slow', done='2026-11-11T10:24:00Z')
    for refs in ([quick, slow], [slow, quick]):
        row = shift_row(4.5, refs)
        assert (row.shift_h, row.shift_ref) == (pytest.approx(11.4, abs=1e-12), 'slow')
        assert row.eligible_by == 'cap-shift bound'
    # 'higher' took 10.6 h at cap 4.5. At cap 4.5 it took longer than either run at cap 4; at cap 4 it says no more
    # than 10.6 - 1 = 9.6 h, and 'slow' is the longer of the two runs there.
    higher = shift_reference(ref='higher', cap=4.5, done='2026-11-11T10:36:00Z')
    for refs in ([quick, slow, higher], [higher, slow, quick]):
        high, low = shift_row(4.5, refs), shift_row(4.0, refs)
        assert (high.shift_h, high.shift_ref) == (pytest.approx(10.6, abs=1e-12), 'higher')
        assert (low.shift_h, low.shift_ref) == (pytest.approx(10.4, abs=1e-12), 'slow')


def test_a_slow_night_at_the_cap_of_a_quick_one_refuses_the_cap_the_quick_one_would_pass():
    # 10 h and 11.1 h at cap 4: at cap 4.5 the 10 h night alone gives 11 h, the two together 12.1 h, over 12 h.
    quick = shift_reference(ref='quick')
    slow = shift_reference(ref='slow', done='2026-11-11T11:06:00Z')
    assert shift_row(4.5, [quick]).eligible_by == 'cap-shift bound'
    row = shift_row(4.5, [quick, slow])
    assert (row.shift_h, row.shift_ref) == (pytest.approx(12.1, abs=1e-12), 'slow')
    assert not row.shift_ok and not row.eligible


def test_a_longer_scored_run_at_the_cap_counts_only_with_the_config_and_limits_of_the_submission():
    # Both others took 11 h at cap 4, one with another config and one with another call limit.
    mine = shift_reference(ref='mine')
    config = shift_reference(ref='config', config='d' * 64, done='2026-11-11T11:00:00Z')
    calls = shift_reference(ref='calls', max_tool_calls=40, done='2026-11-11T11:00:00Z')
    row = shift_row(4.5, [config, mine, calls])
    assert (row.shift_h, row.shift_ref) == (11.0, 'mine')


@pytest.mark.parametrize('cap, expected, ref', [(3.5, 10.5, 'high'), (4.0, 10.5, 'high'), (4.2, 10.9, 'high'),
                                                (4.4, 11.3, 'high')])
def test_a_slower_run_above_the_cap_that_counts_raises_the_figure_under_its_own_cap(cap, expected, ref):
    # 'low' took 10 h at cap 4 and 'high' 11.3 h at cap 4.4. One night at a higher cap takes at most the added cap
    # time more, so 'high' says its night took at least 11.3 - 120 * 0.4 / 60 = 10.5 h at cap 4: slower than 'low'.
    low = shift_reference(ref='low')
    high = shift_reference(ref='high', cap=4.4, done='2026-11-11T11:18:00Z')
    for refs in ([low, high], [high, low]):
        row = shift_row(cap, refs)
        assert (row.shift_h, row.shift_ref) == (pytest.approx(expected, abs=1e-9), ref)


@pytest.mark.parametrize('cap, expected, eligible', [(4.4, 10.4, True), (4.5, 10.6, True), (5.25, 12.1, False)])
def test_a_slower_run_under_the_cap_that_counts_sets_the_figure_over_a_quicker_one_at_it(cap, expected, eligible):
    # 'low' took 10.4 h at cap 4 and 'high' 9 h at cap 4.4. A night at a higher cap takes no less time, so the night of
    # 'high' was the quicker one: from 4.4 min on the 10.4 h of 'low' counts with the cap time from 4.4 min on. 'high'
    # alone would give 10.7 h at 5.25 min and pass.
    low = shift_reference(ref='low', done='2026-11-11T10:24:00Z')
    high = shift_reference(ref='high', cap=4.4, done='2026-11-11T09:00:00Z')
    for refs in ([low, high], [high, low]):
        row = shift_row(cap, refs)
        assert (row.shift_h, row.shift_ref) == (pytest.approx(expected, abs=1e-9), 'low')
        assert row.eligible is eligible


def test_on_equal_figures_a_run_at_the_cap_that_counts_is_named_first_and_then_the_first_in_the_file():
    # 'low' took 10 h at cap 4 and 'high' 11 h at cap 4.5, which says 11 - 1 = 10 h at cap 4: the same night.
    low = shift_reference(ref='low')
    high = shift_reference(ref='high', cap=4.5, done='2026-11-11T11:00:00Z')
    for refs in ([low, high], [high, low]):
        row = shift_row(4.25, refs)
        assert (row.shift_h, row.shift_ref) == (10.5, 'low')
    # Two runs of 11 h at cap 4.5 next to a run of 9 h at cap 4: neither is at the cap that counts.
    quick = shift_reference(ref='quick', done='2026-11-11T09:00:00Z')
    one = shift_reference(ref='one', cap=4.5, done='2026-11-11T11:00:00Z')
    two = shift_reference(ref='two', cap=4.5, done='2026-11-11T11:00:00Z')
    assert shift_row(4.25, [quick, one, two]).shift_ref == 'one'
    assert shift_row(4.25, [two, one, quick]).shift_ref == 'two'


def test_a_candidate_just_under_a_scored_cap_counts_from_the_scored_cap_under_it():
    # 'low' took 10 h at cap 4 and 'high' 10.6 h at cap 4.5. At 4.49 min the cap that counts is 4: 10 + 120 * 0.49 / 60
    # = 10.98 h from 'low'. At 4.5 min it is 4.5, and 'high' gives 10.6 h.
    low = shift_reference(ref='low')
    high = shift_reference(ref='high', cap=4.5, done='2026-11-11T10:36:00Z')
    for refs in ([low, high], [high, low]):
        under, at = shift_row(4.49, refs), shift_row(4.5, refs)
        assert (under.shift_h, under.shift_ref) == (pytest.approx(10.98, abs=1e-9), 'low')
        assert (at.shift_h, at.shift_ref) == (pytest.approx(10.6, abs=1e-9), 'high')


@pytest.mark.parametrize('lacking', timing.SHIFT_KEYS)
def test_an_incomplete_scored_entry_closes_the_cap_shift_route_at_every_cap(lacking):
    # 'mine' alone gives 10 h at cap 4 and 11 h at cap 4.5. 'other' is a run of another config whose entry lacks a key
    # the route compares; any such entry could be the slower night, so no cap gets a figure.
    mine = shift_reference(ref='mine')
    other = shift_reference(ref='other', config='d' * 64, **{'cap' if lacking == 'cap_minutes' else lacking: None})
    for refs in ([mine, other], [other, mine]):
        for cap in (4.0, 4.5):
            row = shift_row(cap, refs)
            assert (row.shift_h, row.shift_ref, row.shift_closed) == (None, None, ['other'])
            assert not row.shift_ok and not row.eligible and row.eligible_by is None
    assert shift_row(4.5, [mine]).shift_closed == []


def test_a_closed_cap_shift_route_is_named_with_its_entries_in_the_texts_of_the_row():
    tasks = ids([task(100, setup_s=10)] * 3)
    refs = [shift_reference(ref='58288400'), shift_reference(ref='DRAW2', max_turns=None)]
    result = run_model([make_run(tasks, cap=7.0)], caps=[4.5], hidden_factor=3.0, references=refs,
                       startup_minutes=10.0, **SUBMISSION)
    closed = 'cap-shift route closed: scored entry DRAW2 lacks a key the route compares'
    assert timing.closed_route_warnings(result) == [closed]
    assert timing.format_cap(result, 4.5).endswith(f', paired bound not available, {closed}, not eligible')
    assert f'  failed: projection; {closed}\n' in timing.format_table(result)
    assert timing.judge_cap(result, 4.5) == [
        f'max_time_minutes 4.5 is not eligible under ADR-009 and ADR-011: failed projection; {closed}']
    two = refs + [shift_reference(ref='r3', config=None)]
    result = run_model([make_run(tasks, cap=7.0)], caps=[4.5], hidden_factor=3.0, references=two,
                       startup_minutes=10.0, **SUBMISSION)
    assert timing.closed_route_warnings(result) == [
        'cap-shift route closed: scored entries DRAW2, r3 lack keys the route compares']


def test_a_closed_cap_shift_route_leaves_the_projection_and_the_paired_bound_as_they_were():
    incomplete = shift_reference(ref='other', config=None)
    by_projection = shift_row(4.5, [shift_reference(), incomplete], hidden_factor=1.1)
    assert by_projection.shift_closed == ['other'] and by_projection.eligible_by == 'projection'
    # T_ref 6 h with the candidate's own tasks as the reference dev run: paired 6.17 h.
    tasks = ids([task(100, setup_s=10)] * 3)
    result = run_model([make_run(tasks, cap=7.0)], caps=[3.0], hidden_factor=3.0, startup_minutes=10.0,
                       references=[reference(tasks, cap=3.0, **ENTRY), incomplete], **SUBMISSION)
    row = result.row(3.0)
    assert row.shift_h is None and row.paired_ok and row.eligible_by == 'paired bound'
    assert timing.format_cap(result, 3.0).endswith(
        ', cap-shift route closed: scored entry other lacks a key the route compares, eligible by paired bound')


def test_the_cap_shift_route_is_not_closed_for_a_candidate_that_has_no_config_hash():
    # Without a config hash the route gives no figure anyway, so there is nothing to close and nothing to say.
    result = run_model([make_run(ids([task(100, setup_s=10)] * 3), cap=7.0)], caps=[4.5],
                       references=[shift_reference(config=None)])
    assert result.row(4.5).shift_closed == [] and timing.closed_route_warnings(result) == []


def test_scored_entries_that_carry_what_the_cap_shift_bound_compares_get_no_warning():
    assert timing.shift_warnings([]) == []
    assert timing.shift_warnings([shift_entry(), shift_entry(ref='r2', cap=4.5)]) == []


def test_a_scored_entry_is_warned_about_with_everything_it_lacks_in_one_order():
    lacking = ('config_sha256', 'cap_minutes', 'timeout_seconds', 'max_tool_calls', 'max_turns')
    assert timing.SHIFT_KEYS == lacking
    bare = {key: value for key, value in shift_entry().items() if key not in lacking}
    assert timing.shift_warnings([bare]) == [
        'entry r1 cannot count for the cap-shift figure (no config_sha256, cap_minutes, timeout_seconds, '
        'max_tool_calls, max_turns)']


@pytest.mark.parametrize('lacking', [('config_sha256',), ('cap_minutes',), ('timeout_seconds',), ('max_tool_calls',),
                                     ('max_turns',), ('config_sha256', 'max_turns'),
                                     ('config_sha256', *timing.LIMIT_KEYS)])
def test_a_slower_second_draw_counts_only_with_a_complete_entry_and_closes_the_route_when_it_cannot(lacking):
    # 'first' took 10 h and 'draw2' 11.3 h, both at cap 4: at cap 4.5 the longer one gives 12.3 h, over the limit. An
    # entry of 'draw2' that lacks a key the bound compares would leave the first night alone to pass with 11 h, the
    # luckier night, so it closes the route: no figure, and the row is not eligible. The entry is named with what it
    # lacks, and no other entry is.
    def row_at_4_5(entries):
        return shift_row(4.5, [timing.scored_reference(entry, k, None, None) for k, entry in enumerate(entries, 1)])

    first, draw2 = shift_entry(ref='first'), shift_entry(ref='draw2', done='2026-11-11T11:18:00Z')
    row = row_at_4_5([first, draw2])
    assert (row.shift_h, row.shift_ref) == (pytest.approx(12.3, abs=1e-12), 'draw2') and not row.eligible
    assert timing.shift_warnings([first, draw2]) == []
    short = {key: value for key, value in draw2.items() if key not in lacking}
    for entries in ([first, short], [short, first]):
        row = row_at_4_5(entries)
        assert (row.shift_h, row.shift_ref, row.shift_closed) == (None, None, ['draw2']) and not row.eligible
        assert timing.shift_warnings(entries) == [
            f'entry draw2 cannot count for the cap-shift figure (no {", ".join(lacking)})']


def dev_reference(dev_config=CONFIG, dev_budgets=LIMITS, **entry):
    """shift_reference with a dev timing file (run 'x') that records the config hash and the budgets given; None
    leaves the hash null, as tools/report.py writes it without a submission directory, and the budgets out."""
    run = dict(make_run(ids([task(100, setup_s=10)] * 3), label='x'), config_sha256=dev_config)
    if dev_budgets is None:
        del run['budgets']
    else:
        run['budgets'].update(dev_budgets)
    row = {**scored(task_s=1.0), 'cap_minutes': 4.0, 'dev_timing_meta': 'x.json', **ENTRY, **entry}
    return timing.scored_reference({k: v for k, v in row.items() if v is not None}, 1, run, None)


def test_an_entry_that_agrees_with_its_dev_timing_file_gives_a_cap_shift_bound():
    row = shift_row(4.5, [dev_reference()])
    assert (row.shift_h, row.shift_ref) == (11.0, 'r1')


def test_an_entry_with_another_config_hash_than_its_dev_timing_file_is_refused_by_name():
    # The bound rests on what the entry types. A copied entry that keeps the hash of the run it was copied from would
    # lend that config the interval of another. The two hashes differ only in the last character.
    other = 'c' * 63 + 'd'
    with pytest.raises(timing.TimingError) as exc:
        dev_reference(dev_config=other)
    assert str(exc.value) == (f"scored run r1: config_sha256 is {CONFIG}, but its dev timing file (run 'x') "
                              f'records {other}')


@pytest.mark.parametrize('key', timing.LIMIT_KEYS)
@pytest.mark.parametrize('step', [10, -10])
def test_an_entry_with_another_limit_than_its_dev_timing_file_is_refused_by_name(key, step):
    with pytest.raises(timing.TimingError) as exc:
        dev_reference(dev_budgets={key: LIMITS[key] + step})
    assert str(exc.value) == (f"scored run r1: {key} is {LIMITS[key]}, but its dev timing file (run 'x') "
                              f'records {LIMITS[key] + step}')


@pytest.mark.parametrize('why, kwargs', [
    ('the dev timing file records no config hash', {'dev_config': None}),
    ('the dev timing file records no budgets', {'dev_budgets': None}),
    ('the dev timing file records only the cap', {'dev_budgets': {}}),
])
def test_an_entry_is_compared_only_with_what_its_dev_timing_file_records(why, kwargs):
    row = shift_row(4.5, [dev_reference(**kwargs)])
    assert (row.shift_h, row.shift_ref) == (11.0, 'r1')


def test_an_entry_without_a_config_hash_or_limits_is_not_compared_with_its_dev_timing_file():
    ref = dev_reference(dev_config='d' * 64, dev_budgets={'max_tool_calls': 40}, config_sha256=None, **NO_LIMITS)
    assert ref.config_sha256 is None and ref.limits is None


def test_a_dev_timing_file_with_a_malformed_hash_or_limit_refuses_the_entry_without_a_traceback():
    with pytest.raises(timing.TimingError, match="scored run r1: config_sha256 .* records 12345"):
        dev_reference(dev_config=12345)
    with pytest.raises(timing.TimingError, match="scored run r1: max_turns is 60, .* records '60'"):
        dev_reference(dev_budgets={'max_turns': '60'})


def test_a_cap_above_the_measured_cap_gets_no_cap_shift_bound():
    # T_ref 3 h: at 7.5 min the bound would be 3 + 120 * 3.5 / 60 = 10 h, but the runs were taken at 7 min.
    row = shift_row(7.5, [shift_reference(done='2026-11-11T03:00:00Z')])
    assert not row.measurable and row.shift_h is None and not row.eligible
    # A bound alone would not do either: the row has to be measurable.
    assert not timing.Row(7.5, measurable=False, shift_h=10.0, shift_ref='r1').eligible


def test_a_cap_that_is_not_a_number_gets_no_cap_shift_bound():
    # Rows counted at full duration keep the table finite at such a cap, and max(0, nan) is 0, so the bound would be
    # the interval alone and the cap would pass.
    tasks = [dict(task(100, setup_s=10), agent_s_source='trace_upper_bound') for _ in range(3)]
    result = run_model([make_run(tasks)], caps=[float('nan')], references=[shift_reference()], **SUBMISSION)
    [row] = result.rows
    assert row.measurable and row.failed == ['worst case']
    assert row.shift_h is None and not row.eligible and result.chosen is None


def test_a_cap_that_fails_the_projection_and_the_paired_bound_is_eligible_by_the_cap_shift_bound():
    # The reference's dev run is the candidate's own tasks at cap 3 and T_ref is 11.25 h: the paired bound is
    # 11.25 + 120 * 5 / 3600 = 11.42 h for the overrun, over its 11 h. The cap-shift bound at the same cap adds
    # nothing: 11.25 h, under its 12 h.
    tasks = ids([task(100, setup_s=10)] * 3)
    ref = reference(tasks, cap=3.0, done='2026-11-11T11:15:00Z', **ENTRY)
    result = run_model([make_run(tasks, cap=7.0)], caps=[3.0], hidden_factor=3.0, references=[ref],
                       startup_minutes=10.0, **SUBMISSION)
    row = result.row(3.0)
    assert row.failed == ['projection']
    assert row.paired_h == pytest.approx(11.25 + 120 * 5 / 3600, abs=1e-9) and not row.paired_ok
    assert (row.shift_h, row.shift_ref, row.shift_ok) == (11.25, 'r1', True)
    assert row.eligible and row.eligible_by == 'cap-shift bound'
    assert result.chosen == 3.0 and timing.judge_cap(result, 3.0) == []


@pytest.mark.parametrize('done, eligible', [('2026-11-11T11:00:00Z', True), ('2026-11-11T11:00:36Z', False)])
def test_a_cap_shift_bound_of_exactly_the_limit_is_eligible(done, eligible):
    # T_ref 11 h at cap 4 and 1 h for the half minute more: exactly 12. The second case is 36 s (0.01 h) later.
    row = shift_row(4.5, [shift_reference(done=done)])
    assert row.shift_h == (12.0 if eligible else pytest.approx(12.01, abs=1e-12))
    assert row.failed == ['projection'] and row.paired_h is None
    assert row.shift_ok is eligible and row.eligible is eligible
    assert row.eligible_by == ('cap-shift bound' if eligible else None)


def test_a_cap_eligible_by_another_route_keeps_that_label_when_the_cap_shift_bound_is_fine():
    by_projection = shift_row(4.5, [shift_reference()], hidden_factor=1.1)
    assert by_projection.failed == [] and by_projection.shift_ok and by_projection.eligible_by == 'projection'
    # T_ref 6 h with the candidate's own tasks as the reference dev run: paired 6.17 h and cap-shift 6 h, both fine.
    tasks = ids([task(100, setup_s=10)] * 3)
    ref = reference(tasks, cap=3.0, **ENTRY)
    by_paired = bound(tasks, 3.0, ref, hidden_factor=3.0, **SUBMISSION)
    assert by_paired.failed == ['projection'] and by_paired.paired_ok and by_paired.shift_ok
    assert by_paired.eligible_by == 'paired bound'


def test_the_largest_cap_eligible_by_the_cap_shift_bound_is_chosen():
    # T_ref 10.5 h at cap 4: 10.5, 11.5 and 12.5 h at 4, 4.5 and 5 min, and every projection fails.
    tasks = ids([task(100, setup_s=10)] * 3)
    result = run_model([make_run(tasks, cap=7.0)], caps=[4.0, 4.5, 5.0], hidden_factor=3.0,
                       references=[shift_reference(done='2026-11-11T10:30:00Z')], startup_minutes=10.0, **SUBMISSION)
    assert [r.eligible_by for r in result.rows] == ['cap-shift bound', 'cap-shift bound', None]
    assert result.chosen == 4.5


def test_the_cap_line_the_verdict_and_the_failure_name_the_cap_shift_bound_and_its_reference():
    tasks = ids([task(100, setup_s=10)] * 3)
    result = run_model([make_run(tasks, cap=7.0)], caps=[4.5, 5.5], hidden_factor=3.0,
                       references=[shift_reference(ref='58288400')], startup_minutes=10.0, **SUBMISSION)
    assert timing.format_cap(result, 4.5).endswith(
        ', paired bound not available, cap-shift bound 11.00 h from 58288400, eligible by cap-shift bound')
    assert timing.format_cap(result, 5.5).endswith(
        ', paired bound not available, cap-shift bound 13.00 h from 58288400, not eligible')
    table = timing.format_table(result)
    assert '  eligible (cap-shift bound 11.00 h from 58288400)\n' in table
    assert '  failed: projection; cap-shift bound 13.00 h from 58288400 is over 12 h\n' in table
    assert timing.judge_cap(result, 4.5) == []
    assert timing.judge_cap(result, 5.5) == [
        'max_time_minutes 5.5 is not eligible under ADR-009 and ADR-011: failed projection; '
        'cap-shift bound 13.00 h from 58288400 is over 12 h']


def test_a_cap_that_fails_every_route_lists_the_paired_bound_and_then_the_cap_shift_bound():
    # T_ref 11.25 h at cap 2.5 with the candidate's own tasks as the reference dev run: paired
    # 11.25 + 120 * (185 - 150) / 3600 = 12.42 h, cap-shift 11.25 + 120 * 0.5 / 60 = 12.25 h.
    tasks = ids([task(100, setup_s=10)] * 3)
    ref = reference(tasks, cap=2.5, done='2026-11-11T11:15:00Z', **ENTRY)
    result = run_model([make_run(tasks, cap=7.0)], caps=[3.0], hidden_factor=3.0, references=[ref],
                       startup_minutes=10.0, **SUBMISSION)
    failure = ('failed projection; paired bound 12.42 h against r1 is over 11 h (plain 12.42 h, reweighted 12.42 h; '
               'plain sets it); cap-shift bound 12.25 h from r1 is over 12 h')
    assert timing.judge_cap(result, 3.0) == [f'max_time_minutes 3 is not eligible under ADR-009 and ADR-011: {failure}']
    assert failure.replace('failed projection', 'failed: projection') in timing.format_table(result)


def test_the_verdict_lists_every_rule_a_cap_passes():
    # T_ref 6 h with the candidate's own tasks as the reference dev run, and a projection that passes. The paired rule
    # holds commas of its own, so a semicolon sets the cap-shift rule off from its figures; after the projection alone
    # a comma does, as it does before the paired rule.
    tasks = ids([task(100, setup_s=10)] * 3)
    ref = reference(tasks, cap=3.0, **ENTRY)
    result = run_model([make_run(tasks, cap=7.0)], caps=[3.0], references=[ref], startup_minutes=10.0, **SUBMISSION)
    assert ('eligible (projection, paired bound against r1, plain sets it: plain 6.17 h, reweighted 6.17 h; '
            'cap-shift bound 6.00 h from r1)') in timing.format_table(result)
    assert timing.format_cap(result, 3.0).endswith('cap-shift bound 6.00 h from r1, eligible by projection')
    alone = run_model([make_run(tasks, cap=7.0)], caps=[3.0], references=[shift_reference()], startup_minutes=10.0,
                      **SUBMISSION)
    assert 'eligible (projection, cap-shift bound 10.00 h from r1)' in timing.format_table(alone)



# The all-at-cap bound: T_R + N * (C + 5 s - H_MIN * C_R) / 60 hours against each scored run of the reference config
# and limits, and the largest of these is the figure. H_MIN was measured on one config and its limits only, the family
# of these tests unless a test says otherwise.
FAMILY = '622b7d3cbb423c8a22944c0e2e11407456a337b6d8abeacf41aa4a7da47becbf'
FAMILY_LIMITS = {'timeout_seconds': 120, 'max_tool_calls': 40, 'max_turns': 60}
FAMILY_TEXT = 'config 622b7d3c with timeout_seconds 120, max_tool_calls 40, max_turns 60'


def family_reference(**kwargs):
    return shift_reference(**{'config': FAMILY, **FAMILY_LIMITS, **kwargs})


def at_cap(refs, cap=4.0, config=FAMILY, limits=FAMILY_LIMITS, hidden=120):
    return timing.all_at_cap(refs, config, limits, cap, hidden)


def all_at_cap_h(interval_h, cap, ref_cap, hidden=120):
    return interval_h + hidden * (cap + 5 / 60 - 0.838 * ref_cap) / 60


def test_the_constants_of_the_all_at_cap_route():
    assert (timing.H_MIN, timing.ALL_AT_CAP_LIMIT_H, timing.ALL_AT_CAP_ROUTE) == (0.838, 12.0, 'all-at-cap bound')
    # The config and limits of 58288400 and 58324823, the two scored runs H_MIN comes from.
    assert (timing.H_MIN_CONFIG_SHA256, timing.H_MIN_LIMITS) == (FAMILY, FAMILY_LIMITS)


def test_h_min_is_the_share_the_two_scored_runs_allow_cut_to_three_places():
    # The run at 4.4 min was last seen PENDING at 11:06:48 after 00:03:37, the run at 4.0 min first seen COMPLETE at
    # 10:26:35 after 00:03:38: the 0.4 min more cap added at least that difference of the 0.8 h of 120 x 0.4 min.
    pending = (datetime.fromisoformat('2026-11-14T11:06:48+00:00')
               - datetime.fromisoformat('2026-11-14T00:03:37+00:00')).total_seconds() / 3600
    complete = (datetime.fromisoformat('2026-11-13T10:26:35+00:00')
                - datetime.fromisoformat('2026-11-13T00:03:38+00:00')).total_seconds() / 3600
    share = (pending - complete) / (120 * 0.4 / 60)
    assert share == pytest.approx(0.838194, abs=1e-6)
    assert timing.H_MIN == math.floor(share * 1000) / 1000


@pytest.mark.parametrize('cap, ref_cap', [(4.0, 4.0), (4.5, 4.0), (3.5, 4.0), (4.0, 4.4)])
def test_the_all_at_cap_bound_is_the_interval_plus_the_candidate_ceiling_less_the_session_time_of_the_run(cap, ref_cap):
    # At cap 4 against 10 h at cap 4: 10 + 120 * (4 + 5 / 60 - 3.352) / 60 = 11.4627 h.
    route = at_cap([family_reference(cap=ref_cap)], cap=cap)
    expected = all_at_cap_h(10.0, cap, ref_cap)
    assert [(run.ref, run.cap_minutes, run.interval_h) for run in route.runs] == [('r1', ref_cap, 10.0)]
    assert route.runs[0].bound_h == pytest.approx(expected, abs=1e-12)
    assert (route.figure_h, route.ref) == (pytest.approx(expected, abs=1e-12), 'r1')
    assert route.eligible == (expected <= 12.0)
    assert all_at_cap_h(10.0, 4.0, 4.0) == pytest.approx(11.462667, abs=1e-6)


def test_the_all_at_cap_bound_counts_the_hidden_tasks_of_the_entry():
    route = at_cap([family_reference(hidden_tasks=100)], hidden=100)
    assert route.figure_h == pytest.approx(all_at_cap_h(10.0, 4.0, 4.0, hidden=100), abs=1e-12)


def test_the_largest_bound_over_the_matching_scored_runs_is_the_figure():
    # 10 h at 4 min gives 11.4627 h, 11 h at 4.4 min gives 11 + 2 * (4.0833 - 3.6872) = 11.7923 h; the slower wins in
    # either order, and every run is listed in the order of the file.
    low = family_reference(ref='low')
    high = family_reference(ref='high', cap=4.4, done='2026-11-11T11:00:00Z')
    for refs in ([low, high], [high, low]):
        route = at_cap(refs)
        assert [run.ref for run in route.runs] == [ref.ref for ref in refs]
        assert (route.figure_h, route.ref) == (pytest.approx(all_at_cap_h(11.0, 4.0, 4.4), abs=1e-12), 'high')
    # A run at a lower cap that took much longer sets it instead.
    slow_low = family_reference(ref='low', done='2026-11-11T10:30:00Z')
    route = at_cap([slow_low, family_reference(ref='high', cap=4.4, done='2026-11-11T10:20:00Z')])
    assert (route.figure_h, route.ref) == (pytest.approx(all_at_cap_h(10.5, 4.0, 4.0), abs=1e-12), 'low')


@pytest.mark.parametrize('why, ref_kwargs', [
    ('another config', {'config': 'd' * 64}),
    ('another call limit in the entry', {'max_tool_calls': 30}),
    ('another turn limit', {'max_turns': 100}),
    ('another command timeout', {'timeout_seconds': 300}),
    ('another number of hidden tasks', {'hidden_tasks': 100}),
])
def test_a_scored_run_that_does_not_match_gives_no_all_at_cap_bound(why, ref_kwargs):
    route = at_cap([family_reference(**ref_kwargs)])
    assert (route.runs, route.figure_h, route.ref, route.eligible, route.closed) == ([], None, None, False, [])
    assert route.measured


def test_a_run_that_does_not_match_is_left_out_and_the_others_still_count():
    route = at_cap([family_reference(ref='other', max_tool_calls=30, done='2026-11-11T11:50:00Z'), family_reference()])
    assert [run.ref for run in route.runs] == ['r1'] and route.ref == 'r1'


@pytest.mark.parametrize('why, config, limits', [
    ('another config', CONFIG, FAMILY_LIMITS),
    ('another call limit', FAMILY, {**FAMILY_LIMITS, 'max_tool_calls': 30}),
    ('another turn limit', FAMILY, {**FAMILY_LIMITS, 'max_turns': 100}),
    ('another command timeout', FAMILY, {**FAMILY_LIMITS, 'timeout_seconds': 300}),
    ('no limits', FAMILY, None),
])
def test_a_config_family_where_h_min_was_not_measured_gets_no_all_at_cap_bound(why, config, limits):
    # Even a scored run of the candidate's own config and limits gives no figure: its share at the cap is not known.
    entry = {'config': config, **(limits or FAMILY_LIMITS)}
    route = timing.all_at_cap([shift_reference(**entry)], config, limits, 4.0, 120)
    assert (route.measured, route.runs, route.figure_h, route.ref, route.eligible) == (False, [], None, None, False)


def test_the_all_at_cap_lines_and_problems_say_that_h_min_was_not_measured_for_the_family():
    route = timing.all_at_cap([shift_reference()], CONFIG, LIMITS, 4.5, 120)
    text = (f'the share of sessions at the cap, H_MIN, has not been measured for config {CONFIG[:8]} with '
            f'timeout_seconds 120, max_tool_calls 30, max_turns 60, only for {FAMILY_TEXT}')
    assert timing.format_all_at_cap(route) == [
        'all-at-cap bound at 4.5 min, H_MIN 0.838, 120 hidden tasks, limit 12 h:', text]
    assert timing.judge_all_at_cap(route) == [f'max_time_minutes 4.5 is not eligible by the all-at-cap bound: {text}']
    # An incomplete entry on file does not hide why.
    closed = timing.all_at_cap([shift_reference(), shift_reference(ref='r2', max_turns=None)], CONFIG, LIMITS, 4.5, 120)
    assert timing.judge_all_at_cap(closed) == timing.judge_all_at_cap(route)


@pytest.mark.parametrize('lacking', timing.SHIFT_KEYS)
def test_an_incomplete_scored_entry_closes_the_all_at_cap_route(lacking):
    # 'other' could be a run of the reference config that the file cannot tell, and the slower night.
    mine = family_reference(ref='mine')
    other = family_reference(ref='other', config='d' * 64, **{'cap' if lacking == 'cap_minutes' else lacking: None})
    for refs in ([mine, other], [other, mine]):
        route = at_cap(refs)
        assert (route.figure_h, route.ref, route.eligible, route.closed) == (None, None, False, ['other'])
    assert at_cap([mine]).closed == []


@pytest.mark.parametrize('done, eligible', [('2026-11-11T10:32:14Z', True), ('2026-11-11T10:32:15Z', False)])
def test_an_all_at_cap_figure_a_second_under_the_limit_is_eligible_and_a_second_over_is_not(done, eligible):
    # 10.5373 h (10:32:14.4) at cap 4 gives 10.5373 + 1.4627 = 12.0 h at 4 min, so a second either side decides.
    route = at_cap([family_reference(done=done)])
    assert route.eligible == eligible
    assert route.figure_h == pytest.approx(12.0, abs=1e-3)


@pytest.mark.parametrize('cap', [float('nan'), float('inf'), 0.0, -1.0])
def test_a_cap_that_is_not_a_positive_number_is_refused_by_the_all_at_cap_route(cap):
    with pytest.raises(timing.TimingError, match='max_time_minutes'):
        at_cap([family_reference()], cap=cap)


def test_the_all_at_cap_lines_and_problems_name_each_run_and_the_figure():
    refs = [family_reference(ref='58288400'), family_reference(ref='58324823', cap=4.4, done='2026-11-11T11:00:00Z')]
    route = at_cap(refs)
    assert timing.format_all_at_cap(route) == [
        'all-at-cap bound at 4 min, H_MIN 0.838, 120 hidden tasks, limit 12 h:',
        '  against 58288400 (cap 4 min, interval 10.0000 h): 11.46 h',
        '  against 58324823 (cap 4.4 min, interval 11.0000 h): 11.79 h',
        'all-at-cap figure 11.79 h from 58324823: eligible',
    ]
    assert timing.judge_all_at_cap(route) == []
    over = at_cap(refs, cap=4.2)
    assert timing.format_all_at_cap(over)[-1] == 'all-at-cap figure 12.19 h from 58324823: over 12 h'
    assert timing.judge_all_at_cap(over) == [
        'max_time_minutes 4.2 is not eligible by the all-at-cap bound: figure 12.19 h from 58324823 is over 12 h']


def test_the_all_at_cap_lines_and_problems_say_why_there_is_no_figure():
    none = at_cap([family_reference(config='d' * 64)])
    assert timing.format_all_at_cap(none)[-1] == (f'no scored run of config {FAMILY[:8]} with timeout_seconds 120, '
                                                  'max_tool_calls 40, max_turns 60 and 120 hidden tasks')
    assert timing.judge_all_at_cap(none) == [
        f'max_time_minutes 4 is not eligible by the all-at-cap bound: no scored run of config {FAMILY[:8]} with '
        'timeout_seconds 120, max_tool_calls 40, max_turns 60 and 120 hidden tasks']
    closed = at_cap([family_reference(), family_reference(ref='r2', max_turns=None)])
    text = 'all-at-cap route closed: scored entry r2 lacks a key the route compares'
    assert timing.format_all_at_cap(closed)[-1] == text
    assert timing.judge_all_at_cap(closed) == [f'max_time_minutes 4 is not eligible by the all-at-cap bound: {text}']
