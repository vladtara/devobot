import math
import statistics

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
    assert 'eligible; warning: hit share 0.10' in text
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
                    f'{row.worst_h:.2f} h (mean t {row.mean_t:.1f} s, sd t {row.sd_t:.1f} s)')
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
    # 3 h with 600 s startup over 120 tasks of 200 s is 0.43, under the 1.10 guess.
    floor = timing.hidden_factor_floor([scored(done='2026-11-11T03:00:00Z')])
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
