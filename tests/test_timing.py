import math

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
    assert row.worst_h == pytest.approx((600 + 120 * (420 + 20)) / 3600, abs=1e-9)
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
    assert row.worst_h == pytest.approx((1200 + 120 * (240 + 8 + 10)) / 3600)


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


def gate_run(label='run-a', n=40, sha='a' * 64, config='c' * 64, model=MODEL):
    run = make_run([task(100)] * n, label=label)
    run.update(model=model, submission_sha256=sha, config_sha256=config)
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
])
def test_gate_refusals(runs, message):
    with pytest.raises(timing.TimingError, match=message):
        timing.gate(runs, MODEL, 'c' * 64)


def test_gate_allows_a_small_run_on_request():
    assert timing.gate([gate_run(n=6), gate_run(label='run-b', n=6)], MODEL, 'c' * 64, allow_small_run=True) == []


def test_gate_warnings():
    warnings = timing.gate([gate_run()], MODEL, 'c' * 64)
    assert len(warnings) == 1 and 'only one run' in warnings[0]
    warnings = timing.gate([gate_run(), gate_run(label='run-b', sha=None, config=None)], MODEL, 'c' * 64)
    assert len(warnings) == 1 and 'run-b has no submission_sha256' in warnings[0]
    warnings = timing.gate([gate_run(), gate_run(label='run-b')], MODEL, 'd' * 64)
    assert len(warnings) == 1 and 'prompts or sampling' in warnings[0]
    assert 'cccccccc' in warnings[0] and 'dddddddd' in warnings[0]
