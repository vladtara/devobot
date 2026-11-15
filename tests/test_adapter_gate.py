import json

import pytest

import adapter_gate as ag
import devset_kernel as dk
import frontier
import train_render as tr


def table(tokens, shift=0.0):
    """A logprobs payload: each position has the chosen token and one rival."""
    return {'choices': [{'logprobs': {'content': [
        {'token': t, 'top_logprobs': [{'token': t, 'logprob': -0.1 - shift}, {'token': 'x', 'logprob': -2.5 + shift}]}
        for t in tokens]}}]}


def test_shift_is_the_largest_difference_over_shared_tokens():
    a, b = dk.logprob_table(table(['a', 'b'])), dk.logprob_table(table(['a', 'b'], shift=0.7))
    assert dk.logprob_shift(a, a) == 0.0
    assert dk.logprob_shift(a, b) == 0.7


def test_shift_stops_after_the_first_differing_choice():
    a = [('a', {'a': -0.1}), ('b', {'b': -0.1})]
    b = [('z', {'a': -0.3}), ('b', {'b': -9.0})]
    assert dk.logprob_shift(a, b) == 0.2


def test_log_facts_read_the_cache_size_with_separators():
    text = ('INFO GPU KV cache size: 46,080 tokens\nINFO Maximum concurrency for 32,768 tokens per request: 1.41x\n'
            "INFO Loaded new LoRA adapter: name 'probe', path '/x'\nINFO unrelated\n")
    facts = dk.server_log_facts(text)
    assert facts['kv_cache_tokens'] == 46080 and facts['max_concurrency'] == 1.41
    assert len(facts['lines']) == 3
    assert dk.server_log_facts('nothing')['kv_cache_tokens'] is None


def test_build_facts_read_files_without_importing(tmp_path):
    (tmp_path / 'model_executor' / 'models').mkdir(parents=True)
    (tmp_path / 'lora').mkdir()
    (tmp_path / 'model_executor' / 'models' / 'gemma4_mm.py').write_text('class X(SupportsLoRA): pass\n')
    (tmp_path / 'lora' / 'model_manager.py').write_text('for name in names: pass\n')
    facts = dk.vllm_build_facts(tmp_path)
    assert facts == {'mm_class_supports_lora': True, 'text_class_supports_lora': None,
                     'manager_skips_second_names': False}


def fake_server(effect: float, jitter: float = 0.0, slow: float = 1.0):
    """call(path, body) of a server with one adapter that shifts log probabilities by `effect`."""
    state = {'n': 0}

    def call(path, body):
        if path == '/models':
            return {'data': [{'id': 'base', 'parent': None, 'root': '/m'},
                             {'id': 'probe', 'parent': 'base', 'root': '/a'}]}, 0.01
        is_adapter = body['model'] == 'probe'
        if body.get('logprobs'):
            state['n'] += 1
            wobble = jitter * (state['n'] % 2) if is_adapter else 0.0
            return table(['a', 'b', 'c'], shift=(effect if is_adapter else 0.0) + wobble), 0.05
        if body.get('min_tokens'):
            return {'usage': {'completion_tokens': 400, 'prompt_tokens': 20}}, (400 / 34.0) * (slow if is_adapter else 1)
        return {'usage': {'completion_tokens': 1, 'prompt_tokens': 12000}}, 9.0 * (slow if is_adapter else 1)
    return call


def run(effect, jitter=0.0, slow=1.0, kv=46080, models=('probe',) * 4 + ('openai/probe',)):
    probe = dk.adapter_probe(fake_server(effect, jitter, slow), rounds=2)
    return ag.g0_rows(probe, {'kv_cache_tokens': kv}, list(models))


def test_probe_report_has_five_canary_rows_and_a_speed_summary():
    probe = dk.adapter_probe(fake_server(3.0, slow=1.2), rounds=2)
    assert probe['base'] == 'base' and probe['adapters'] == ['probe'] and len(probe['canary']) == 5
    assert probe['canary'][0]['adapters']['probe']['effect'] == 3.0
    assert round(probe['speed']['base']['decode_tps'] / probe['speed']['probe']['decode_tps'], 2) == 1.2


def test_g0_passes_an_applied_stable_fast_adapter():
    rows = run(effect=3.0, slow=1.1)
    assert ag.verdict(rows) == 'pass' and [r['reading'] for r in rows] == ['pass'] * 5


def test_g0_asks_for_alpha_64_only_when_nothing_moves():
    # Second amendment: the duplicate key names match no module on this build, so the detail names none.
    rows = run(effect=0.0)
    assert ag.verdict(rows) == 'rerun' and 'alpha 64' in rows[0]['detail'] and 'alias' not in rows[0]['detail']


def test_g0_asks_for_a_stronger_probe_between_the_two_thresholds():
    rows = run(effect=0.3)
    assert rows[0]['reading'] == 'rerun' and 'alpha 64' in rows[0]['detail'] and 'alias' not in rows[0]['detail']


def test_g0_flags_an_adapter_that_differs_from_itself():
    rows = run(effect=3.0, jitter=0.4)
    assert rows[1]['reading'] == 'rerun' and 'rank 8' in rows[1]['detail']


def test_g0_stops_on_speed_cache_and_routing():
    assert ag.verdict(run(effect=3.0, slow=1.4)) == 'stop'
    assert ag.verdict(run(effect=3.0, kv=19000)) == 'stop'
    assert ag.verdict(run(effect=3.0, models=('probe', '/kaggle/input/models/google/gemma-4/other/m/2'))) == 'stop'
    assert ag.verdict(run(effect=3.0, models=())) == 'stop'


def test_g0_asks_for_a_reading_by_hand_when_the_cache_line_is_missing():
    rows = run(effect=3.0, kv=None)
    assert rows[3]['reading'] == 'rerun' and 'by hand' in rows[3]['detail']


def test_g0_without_task_entries_skips_routing():
    probe = dk.adapter_probe(fake_server(3.0), rounds=2)
    rows = ag.g0_rows(probe, {'kv_cache_tokens': 46080}, None)
    assert [r['rule'] for r in rows] == ['effect', 'stable', 'speed', 'kv cache'] and ag.verdict(rows) == 'pass'


def test_g0_cli_reads_a_pulled_run(tmp_path, capsys):
    probe_dir = tmp_path / 'results' / 'probe'
    probe_dir.mkdir(parents=True)
    (probe_dir / 'adapter_probe.json').write_text(json.dumps(dk.adapter_probe(fake_server(3.0, slow=1.2), rounds=2)))
    (probe_dir / 'vllm_server_facts.json').write_text(json.dumps({'kv_cache_tokens': 30000}))
    (tmp_path / 'results' / 'llm_calls.json').write_text(json.dumps(
        [{'kind': 'agent', 'model': 'probe'}, {'kind': 'compaction', 'model': '/kaggle/input/models/m/2'}]))
    with pytest.raises(SystemExit) as stop:
        ag.main(['g0', str(tmp_path)])
    assert stop.value.code == 0 and 'G0: pass' in capsys.readouterr().out


def test_g0_notes_a_slowdown_inside_the_reported_range():
    rows = run(effect=3.0, slow=1.25)
    assert rows[2]['reading'] == 'pass' and 'sized with it' in rows[2]['detail']


def wide_table(first, candidates, shift=0.0):
    """One position whose top list holds the given candidates, the chosen token first."""
    return {'choices': [{'logprobs': {'content': [
        {'token': first, 'top_logprobs': [{'token': t, 'logprob': -0.1 * (i + 1) - shift}
                                          for i, t in enumerate(candidates)]}]}}]}


def probe_with_canary(base_payload, adapter_payload, prompts=5):
    """A probe report of the fake server whose canary rows compare the two given payloads."""
    probe = dk.adapter_probe(fake_server(3.0), rounds=2)
    base, adapter = dk.logprob_table(base_payload), dk.logprob_table(adapter_payload)
    probe['canary'] = [dk.canary_row(f'p{i}', [base, base], {'probe': [adapter, adapter]}) for i in range(prompts)]
    return probe


def test_canary_row_reports_the_first_token_and_the_shared_candidates():
    words = [f'w{i}' for i in range(20)]
    row = dk.canary_row('p', [dk.logprob_table(wide_table('w0', words))] * 2,
                        {'probe': [dk.logprob_table(wide_table('z', ['z', *words[:3], *'abcdefghijklmnop']))] * 2})
    assert row['noise_base'] == 0.0
    assert row['adapters']['probe'] == {'effect': 0.1, 'noise_adapter': 0.0, 'same_tokens': False,
                                        'same_first': False, 'shared_first': 3, 'listed_first': 20}


def test_g0_reads_prompts_that_share_few_candidates_as_a_probe_too_strong():
    # The shared tokens carry the same log probabilities, so the effect measure alone would read a no-op.
    words = [f'w{i}' for i in range(20)]
    probe = probe_with_canary(wide_table('w0', words), wide_table('w0', ['w0', 'w1', *'abcdefghijklmnopqr']))
    rows = ag.g0_rows(probe, {'kv_cache_tokens': 46080}, None)
    assert rows[0]['reading'] == 'rerun' and 'too strong' in rows[0]['detail'] and 'alpha 4' in rows[0]['detail']
    assert ag.canary_counts(probe['canary'], 'probe')['moved'] == 5 and ag.verdict(rows) == 'rerun'


def test_g0_counts_a_changed_first_token_as_moved():
    words = [f'w{i}' for i in range(20)]
    probe = probe_with_canary(wide_table('w0', words), wide_table('w1', words), prompts=5)
    probe['canary'][3:] = dk.adapter_probe(fake_server(3.0), rounds=2)['canary'][3:]
    rows = ag.g0_rows(probe, {'kv_cache_tokens': 46080}, None)
    assert ag.canary_counts(probe['canary'], 'probe')['moved'] == 3 and 'alpha 4' in rows[0]['detail']


def test_g0_speed_uses_the_base_on_a_server_without_an_adapter_when_entry_calls_are_read():
    probe = dk.adapter_probe(fake_server(3.0), rounds=2)
    slow = ag.g0_rows(probe, {'kv_cache_tokens': 46080}, ['probe'], entry={'concurrency': 3, 'tokens_per_s': 18.0})
    assert slow[2]['reading'] == 'stop' and '26.09' in slow[2]['detail']
    fast = ag.g0_rows(probe, {'kv_cache_tokens': 46080}, ['probe'], entry={'concurrency': 1, 'tokens_per_s': 33.0})
    assert fast[2]['reading'] == 'pass' and '33.71' in fast[2]['detail']


def test_g0_speed_without_entry_calls_says_it_compares_on_the_adapter_server_only():
    rows = run(effect=3.0)
    assert rows[2]['reading'] == 'pass' and 'adapter server only' in rows[2]['detail']


def test_entry_speed_is_tokens_over_seconds_of_the_agent_calls():
    calls = [{'kind': 'agent', 'completion_tokens': 300, 'latency_s': 10.0},
             {'kind': 'agent', 'completion_tokens': 100, 'latency_s': 10.0},
             {'kind': 'compaction', 'completion_tokens': 900, 'latency_s': 1.0},
             {'kind': 'agent', 'completion_tokens': None, 'latency_s': 3.0}]
    assert ag.entry_speed(calls, 3) == {'concurrency': 3, 'tokens_per_s': 20.0, 'calls': 2}
    assert ag.entry_speed([], 3)['tokens_per_s'] is None


def test_g0_cli_compares_the_entry_with_the_reference_and_writes_json(tmp_path, capsys):
    results = tmp_path / 'results'
    (results / 'probe').mkdir(parents=True)
    (results / 'probe' / 'adapter_probe.json').write_text(json.dumps(dk.adapter_probe(fake_server(3.0), rounds=2)))
    (results / 'probe' / 'vllm_server_facts.json').write_text(json.dumps({'kv_cache_tokens': 46080}))
    (results / 'llm_calls.json').write_text(json.dumps(
        [{'kind': 'agent', 'model': 'openai/probe', 'completion_tokens': 150, 'latency_s': 10.0}]))
    (results / 'run_meta.json').write_text(json.dumps({'label': 'on', 'run_cfg': {'concurrency': 3}}))
    with pytest.raises(SystemExit) as stop:
        ag.main(['g0', str(tmp_path), '--json', str(tmp_path / 'g0.json')])
    out = capsys.readouterr().out
    assert stop.value.code == 3 and 'G0: stop' in out
    saved = json.loads((tmp_path / 'g0.json').read_text())
    assert saved['verdict'] == 'stop' and len(saved['prompts']) == 5


def test_g0_cli_probe_only_skips_routing_and_reports_a_missing_probe(tmp_path, capsys):
    results = tmp_path / 'results'
    (results / 'probe').mkdir(parents=True)
    (results / 'llm_calls.json').write_text('[]')
    with pytest.raises(SystemExit) as stop:
        ag.main(['g0', str(tmp_path), '--probe-only'])
    # A start failure leaves no report; that is read by hand from the log, never the stop code.
    lines = capsys.readouterr().out.splitlines()
    assert stop.value.code == ag.EXIT_CODES['rerun'] and len(lines) == 1
    assert 'wrote no report' in lines[0] and 'by hand' in lines[0]
    (results / 'probe' / 'adapter_probe.json').write_text(json.dumps(dk.adapter_probe(fake_server(3.0), rounds=2)))
    with pytest.raises(SystemExit) as stop:
        ag.main(['g0', str(tmp_path), '--probe-only'])
    out = capsys.readouterr().out
    assert stop.value.code == 2 and 'routing' not in out and 'by hand' in out


def test_g0_with_no_adapter_served_asks_to_fix_the_format_once():
    probe = dk.adapter_probe(fake_server(3.0), rounds=2)
    probe['adapters'] = []
    rows = ag.g0_rows(probe, {'kv_cache_tokens': 46080}, ['probe'])
    assert ag.verdict(rows) == 'rerun' and 'row 2' in rows[0]['detail']


def test_the_noise_floor_keeps_an_exactly_repeating_base_from_deciding_alone():
    # The fake base repeats itself exactly, so without the floor every ratio would be infinite.
    assert 'silent no-op' in run(effect=0.06)[0]['detail']
    assert run(effect=3.0, jitter=0.1)[1]['reading'] == 'pass'


def probe_with_speed(base_decode, adapter_decode, base_prefill=9.0, adapter_prefill=9.0):
    probe = dk.adapter_probe(fake_server(3.0), rounds=2)
    probe['speed'] = {'base': {'decode_tps': base_decode, 'prefill_s': base_prefill},
                      'probe': {'decode_tps': adapter_decode, 'prefill_s': adapter_prefill}}
    return probe


def test_g0_speed_lets_the_entry_alone_decide_decode_when_it_is_read():
    # First amendment: the base on the adapter's server is no reference, so its 1.39 is shown, not applied.
    probe = probe_with_speed(46.0, 33.0)
    rows = ag.g0_rows(probe, {'kv_cache_tokens': 46080}, ['probe'], entry={'concurrency': 3, 'tokens_per_s': 25.0})
    assert rows[2]['reading'] == 'pass' and ag.verdict(rows) == 'pass'
    assert '1.04' in rows[2]['detail'] and '1.39' in rows[2]['detail'] and 'shown only' in rows[2]['detail']


def test_g0_speed_still_stops_on_prefill_on_the_adapter_server_when_the_entry_is_read():
    probe = probe_with_speed(33.0, 33.0, adapter_prefill=12.6)
    rows = ag.g0_rows(probe, {'kv_cache_tokens': 46080}, ['probe'], entry={'concurrency': 3, 'tokens_per_s': 25.0})
    assert rows[2]['reading'] == 'stop' and 'prefill on the adapter server 1.40' in rows[2]['detail']
    assert 'no prefill reference' in rows[2]['detail']


def test_g0_speed_without_entry_calls_stops_on_the_on_server_decode_ratio():
    probe = probe_with_speed(46.0, 33.0)
    rows = ag.g0_rows(probe, {'kv_cache_tokens': 46080}, None)
    assert rows[2]['reading'] == 'stop' and 'decode on the adapter server 1.39' in rows[2]['detail']
    assert 'adapter server only' in rows[2]['detail']


def write_probe_only_output(root, meta):
    results = root / 'results'
    (results / 'probe').mkdir(parents=True)
    (results / 'probe' / 'adapter_probe.json').write_text(json.dumps(dk.adapter_probe(fake_server(3.0), rounds=2)))
    (results / 'probe' / 'vllm_server_facts.json').write_text(json.dumps({'kv_cache_tokens': 46080}))
    (results / 'llm_calls.json').write_text('[]')
    (results / 'run_meta.json').write_text(json.dumps(meta))


def test_g0_cli_reads_a_probe_only_run_as_such_without_the_flag(tmp_path, capsys):
    # The kernel marks the run; a forgotten flag must not turn a rerun into a stop of the route.
    write_probe_only_output(tmp_path, {'label': 'on', 'probe_only': True, 'tasks': 0})
    with pytest.raises(SystemExit) as stop:
        ag.main(['g0', str(tmp_path)])
    out = capsys.readouterr().out
    assert stop.value.code == 0 and 'G0: pass' in out and 'routing' not in out and 'probe-only' in out


def test_g0_cli_refuses_the_flag_for_a_run_that_is_not_probe_only(tmp_path):
    write_probe_only_output(tmp_path, {'label': 'on', 'run_cfg': {'concurrency': 3}, 'tasks': 3})
    with pytest.raises(SystemExit) as stop:
        ag.main(['g0', str(tmp_path), '--probe-only'])
    assert stop.value.code not in ag.EXIT_CODES.values()
    assert 'not probe-only' in str(stop.value.code) and 'run_meta.json' in str(stop.value.code)


def g1_arm(verified, cost=2.0, share=1.0, kept=None, sessions=40, ran=None, skipped=0, failed=0, fallback=0,
           transient=0):
    """A summarized arm: verified task ids, the sessions that pass every filter of A1 (all verified by default),
    and the tasks it ran out of the 40 asked (all by default)."""
    ids = [f't{i}' for i in verified]
    return {'verified': ids, 'sessions': sessions, 'cost_usd': cost, 'reasoning_share': share,
            'kept': [{'task': t, 'repo': f'r/{t}'} for t in (ids if kept is None else kept)],
            'tasks_asked': 40, 'ran_tasks': [f't{i}' for i in (range(sessions) if ran is None else ran)],
            'skipped_sessions': skipped, 'failed_sessions': failed, 'transient_model_errors': transient,
            'calls': 10 * sessions, 'cost_fallback_calls': fallback}


def g1_summary(path, arms, **extra):
    path.write_text(json.dumps({'label': 'pilot', 'token_budget': 6000, 'arms': arms, **extra}))
    return path


def test_g1_passes_a_teacher_that_is_six_tasks_ahead_and_affordable():
    arms = {'gemma': g1_arm(range(12)), 'strong': g1_arm(range(4, 22)), 'peer': g1_arm(range(2, 16))}
    rows = {r['arm']: r for r in ag.g1_rows(arms, 'gemma', scale_budget=56, sound_tasks=690)}
    assert rows['strong']['margin'] == 10 - 4 and rows['strong']['reading'] == 'pass'
    assert rows['strong']['projected'] == int(min(56 / 0.05, 1380) * 18 / 40)
    assert rows['peer']['margin'] == 2 and rows['peer']['reading'] == 'stop'
    assert ag.g1_choice(list(rows.values())) == 'strong'


def test_g1_stops_without_thought_text_or_without_yield():
    arms = {'gemma': g1_arm(range(10)), 'mute': g1_arm(range(20), share=0.5), 'dear': g1_arm(range(20), cost=40.0)}
    rows = ag.g1_rows(arms, 'gemma', scale_budget=56, sound_tasks=690)
    assert [r['reading'] for r in rows] == ['stop', 'stop'] and ag.g1_choice(rows) is None
    assert 'thought' in rows[0]['detail'] and 'projected' in rows[1]['detail']


def test_g1_asks_six_tasks_of_two_teachers_and_five_of_one():
    one = ag.g1_rows({'gemma': g1_arm(range(10)), 'only': g1_arm(range(15))}, 'gemma', 56, 690)
    two = ag.g1_rows({'gemma': g1_arm(range(10)), 'a': g1_arm(range(15)), 'b': g1_arm(range(3))}, 'gemma', 56, 690)
    assert one[0]['margin'] == two[0]['margin'] == 5
    assert one[0]['reading'] == 'pass' and two[0]['reading'] == 'stop'


def test_g1_projects_only_the_sessions_that_pass_every_filter():
    kept = [f't{i}' for i in range(4, 12)]
    rows = ag.g1_rows({'gemma': g1_arm(range(12)), 'strong': g1_arm(range(4, 22), kept=kept)}, 'gemma', 56, 690)
    assert rows[0]['projected'] == int(min(56 / 0.05, 1380) * 8 / 40) and rows[0]['reading'] == 'stop'


def test_g1_stops_every_teacher_when_the_reference_lacks_thought_text():
    rows = ag.g1_rows({'gemma': g1_arm(range(4), share=0.6), 'strong': g1_arm(range(4, 22))}, 'gemma', 56, 690)
    assert rows[0]['reading'] == 'stop' and 'reference' in rows[0]['detail']


def test_g1_projection_holds_at_most_16_sessions_per_repository():
    arms = {'gemma': g1_arm(range(12)), 'strong': g1_arm(range(4, 22))}
    repos = {'big/repo': 100, **{f'small/r{i}': 1 for i in range(590)}}
    [row] = ag.g1_rows(arms, 'gemma', 56, 690, repo_tasks=repos)
    share, fill = 18 / 40, (56 / 0.05) / 1380
    assert row['projected'] == int(16 + 2 * 590 * fill * share)


def test_g1_cli_exit_codes_and_the_sound_list(tmp_path, capsys):
    path = g1_summary(tmp_path / 'summary.json', {'gemma': g1_arm(range(12)), 'strong': g1_arm(range(4, 22))})
    with pytest.raises(SystemExit) as stop:
        ag.main(['g1', str(path), '--ref', 'gemma', '--sound-tasks', '690'])
    out = capsys.readouterr().out
    assert stop.value.code == 0 and 'G1: strong' in out
    assert 'token budget B 6000' in out and 'scale budget 53 dollars' in out
    pool, sound = tmp_path / 'pool.jsonl', tmp_path / 'sound.txt'
    pool.write_text(''.join(json.dumps({'instance_id': f'p{i}', 'repo': f'o/r{i % 3}'}) + '\n' for i in range(30)))
    sound.write_text(''.join(f'p{i}\n' for i in range(30)))
    with pytest.raises(SystemExit) as stop:
        ag.main(['g1', str(path), '--ref', 'gemma', '--sound-list', str(sound), '--pool', str(pool)])
    out = capsys.readouterr().out
    assert stop.value.code == 3 and 'G1: stop' in out


def test_g1_pairs_the_margin_over_the_tasks_both_arms_ran():
    # The reviewer's probe: the budget cut the reference after 15 of 40 tasks; it verified 6 of them. The teacher
    # verified the same 6 and 12 tasks the reference never ran.
    arms = {'gemma': g1_arm(range(6), sessions=15),
            'strong': g1_arm([*range(6), *range(20, 32)])}
    [row] = ag.g1_rows(arms, 'gemma', 56, 690)
    assert row['paired'] == 15 and row['b'] == 0 and row['c'] == 0 and row['margin'] == 0
    assert row['reading'] == 'stop'


def test_g1_reads_an_even_run_as_before():
    arms = {'gemma': g1_arm(range(12)), 'strong': g1_arm(range(4, 22))}
    [row] = ag.g1_rows(arms, 'gemma', 56, 690)
    assert row['paired'] == 40 and row['margin'] == 6 and row['reading'] == 'pass'


def test_g1_leaves_a_failed_session_out_of_the_pair():
    # t0 ended in a model-call failure for the reference: it is no loss for it and no gain for the teacher.
    arms = {'gemma': g1_arm(range(1, 4), ran=range(1, 40), failed=1), 'strong': g1_arm(range(0, 10))}
    [row] = ag.g1_rows(arms, 'gemma', 56, 690)
    assert row['paired'] == 39 and row['b'] == 6 and row['c'] == 0


def test_g1_cli_gives_no_reading_when_an_arm_ran_too_few_tasks(tmp_path, capsys):
    path = g1_summary(tmp_path / 'summary.json', {'gemma': g1_arm(range(6), sessions=15, skipped=25),
                                                  'strong': g1_arm([*range(6), *range(20, 32)])})
    with pytest.raises(SystemExit) as stop:
        ag.main(['g1', str(path), '--ref', 'gemma', '--sound-tasks', '690'])
    out = capsys.readouterr().out
    assert stop.value.code == 1 and 'G1:' not in out
    assert 'gemma: asked 40, ran 15, skipped 25, failed 0' in out
    assert 'strong: asked 40, ran 40, skipped 0, failed 0' in out
    assert 'gemma ran 15 of 40 tasks' in out and 'gemma has 25 skipped sessions' in out


def test_g1_cli_gives_no_reading_for_a_skipped_session_or_too_few_tasks_after_failures(tmp_path, capsys):
    path = g1_summary(tmp_path / 'summary.json', {'gemma': g1_arm(range(12), skipped=1),
                                                  'strong': g1_arm(range(4, 22), ran=range(35), failed=5)})
    with pytest.raises(SystemExit) as stop:
        ag.main(['g1', str(path), '--ref', 'gemma', '--sound-tasks', '690'])
    out = capsys.readouterr().out
    assert stop.value.code == 1 and 'G1:' not in out
    assert 'gemma has 1 skipped sessions' in out and 'strong ran 35 of 40 tasks' in out
    # 36 of 40 is 90 percent and enough.
    g1_summary(path, {'gemma': g1_arm(range(12)), 'strong': g1_arm(range(4, 22), ran=range(36), failed=4)})
    with pytest.raises(SystemExit) as stop:
        ag.main(['g1', str(path), '--ref', 'gemma', '--sound-tasks', '690'])
    assert stop.value.code in (0, 3) and 'G1:' in capsys.readouterr().out


def test_g1_cli_gives_no_reading_when_a_tenth_of_an_arms_calls_are_priced_by_fallback(tmp_path, capsys):
    path = g1_summary(tmp_path / 'summary.json', {'gemma': g1_arm(range(12), fallback=41),
                                                  'strong': g1_arm(range(4, 22), fallback=40, transient=3)})
    with pytest.raises(SystemExit) as stop:
        ag.main(['g1', str(path), '--ref', 'gemma', '--sound-tasks', '690'])
    out = capsys.readouterr().out
    assert stop.value.code == 1 and 'G1:' not in out
    assert ('gemma: asked 40, ran 40, skipped 0, failed 0, transient model errors 0; 41 of 400 calls priced by '
            'fallback') in out
    assert ('strong: asked 40, ran 40, skipped 0, failed 0, transient model errors 3; 40 of 400 calls priced by '
            'fallback') in out
    assert 'gemma priced 41 of 400 calls by fallback' in out and 'strong priced' not in out


def test_g1_cli_needs_the_token_budget_of_the_summary(tmp_path, capsys):
    path = tmp_path / 'summary.json'
    path.write_text(json.dumps({'label': 'pilot', 'arms': {'gemma': g1_arm(range(12)),
                                                           'strong': g1_arm(range(4, 22))}}))
    with pytest.raises(SystemExit) as stop:
        ag.main(['g1', str(path), '--ref', 'gemma', '--sound-tasks', '690'])
    out = capsys.readouterr().out
    assert stop.value.code == 1 and 'G1:' not in out and 'token budget' in out


def test_g1_scale_budget_is_56_dollars_less_the_purchase_fee(capsys):
    assert ag.SCALE_BUDGET == 53.0
    with pytest.raises(SystemExit):
        ag.main(['g1', '--help'])
    help_text = ' '.join(capsys.readouterr().out.split())
    assert 'default 53' in help_text and '5.5 percent purchase fee' in help_text


def install_failed(arm: dict, tasks) -> dict:
    """The arm of a pilot whose install failed for these tasks: their sessions are install skips, not runs."""
    failed = [f't{i}' for i in tasks]
    return {**arm, 'ran_tasks': [t for t in arm['ran_tasks'] if t not in failed], 'install_skipped': len(failed),
            'install_failed_tasks': failed}


def test_g1_coverage_line_shows_the_sessions_skipped_for_a_failed_install(tmp_path, capsys):
    path = g1_summary(tmp_path / 'summary.json', {'gemma': install_failed(g1_arm(range(12)), [39]),
                                                  'strong': g1_arm(range(4, 22))})
    with pytest.raises(SystemExit):
        ag.main(['g1', str(path), '--ref', 'gemma', '--sound-tasks', '690'])
    out = capsys.readouterr().out
    assert 'calls priced by fallback; 1 sessions skipped for a failed install (1 tasks)' in out
    # A summary written before the install step reads as none skipped for it.
    assert 'calls priced by fallback; 0 sessions skipped for a failed install (0 tasks)' in out


def test_g1_reads_a_pilot_whose_install_failed_for_some_tasks(tmp_path, capsys):
    # The install is per task and shared by the arms, so both arms lose the same five of the 40 tasks.
    arms = {'gemma': install_failed(g1_arm(range(12)), range(35, 40)),
            'strong': install_failed(g1_arm(range(4, 22)), range(35, 40))}
    path = g1_summary(tmp_path / 'summary.json', arms)
    with pytest.raises(SystemExit) as stop:
        ag.main(['g1', str(path), '--ref', 'gemma', '--sound-tasks', '690'])
    out = capsys.readouterr().out
    assert stop.value.code == 0 and 'no G1 reading' not in out
    assert 'gemma: asked 40, ran 35, skipped 0' in out and '5 sessions skipped for a failed install (5 tasks)' in out


def test_g1_leaves_the_tasks_of_a_failed_install_out_of_the_pairing():
    # A task in the failed list is left out even where an arm's rows name it.
    arms = {'gemma': {**g1_arm(range(12)), 'install_failed_tasks': ['t0', 't1']},
            'strong': {**g1_arm(range(4, 22)), 'install_failed_tasks': ['t0', 't1']}}
    row = ag.g1_rows(arms, 'gemma', scale_budget=56, sound_tasks=690)[0]
    assert row['paired'] == 38 and (row['b'], row['c']) == (10, 2)


def test_g1_still_refuses_a_budget_skip_beside_a_failed_install(tmp_path, capsys):
    arms = {'gemma': install_failed(g1_arm(range(12), skipped=1), range(35, 40)),
            'strong': install_failed(g1_arm(range(4, 22)), range(35, 40))}
    path = g1_summary(tmp_path / 'summary.json', arms)
    with pytest.raises(SystemExit) as stop:
        ag.main(['g1', str(path), '--ref', 'gemma', '--sound-tasks', '690'])
    out = capsys.readouterr().out
    assert stop.value.code == 1 and 'gemma has 1 skipped sessions' in out


def test_g1_still_refuses_an_arm_that_ran_under_90_percent_of_the_tasks_whose_install_worked(tmp_path, capsys):
    arms = {'gemma': install_failed(g1_arm(range(12), ran=range(31)), range(35, 40)),
            'strong': install_failed(g1_arm(range(4, 22)), range(35, 40))}
    path = g1_summary(tmp_path / 'summary.json', arms)
    with pytest.raises(SystemExit) as stop:
        ag.main(['g1', str(path), '--ref', 'gemma', '--sound-tasks', '690'])
    out = capsys.readouterr().out
    assert stop.value.code == 1 and 'gemma ran 31 of 35 tasks whose install worked, below 90%' in out


@pytest.mark.parametrize('failed, code', [(range(40), 1), (range(29, 40), 1), (range(30, 40), 0)],
                         ids=['all failed', '29 of 40', '30 of 40'])
def test_g1_gives_no_reading_when_the_install_worked_for_under_75_percent_of_the_tasks(tmp_path, capsys, failed,
                                                                                         code):
    # The margins of the rule were set for 40 tasks; 30 is the floor at which they still mean something.
    arms = {'gemma': install_failed(g1_arm(range(12)), failed), 'strong': install_failed(g1_arm(range(4, 22)), failed)}
    path = g1_summary(tmp_path / 'summary.json', arms)
    with pytest.raises(SystemExit) as stop:
        ag.main(['g1', str(path), '--ref', 'gemma', '--sound-tasks', '690'])
    out = capsys.readouterr().out
    assert stop.value.code == code
    worked = 40 - len(failed)
    if code:
        assert 'G1:' not in out and f'the install worked for {worked} of 40 tasks asked, below 75%' in out
    else:
        assert 'no G1 reading' not in out and 'G1: strong' in out


BASE_FIRST = {5: -0.2, 6: -1.7, 7: -3.0, 8: -4.1}
TRAINED_SHIFT = {5: -0.6, 6: 0.4, 7: 0.2, 8: -0.3}


def moved_table(table: dict, shift: dict, wobble: float = 0.0) -> dict:
    return {t: round(lp + shift.get(t, 0.0) + wobble, 4) for t, lp in table.items()}


def test_shift_is_adapter_minus_base_over_the_tokens_both_list():
    assert ag.shift({5: -0.2, 6: -1.7}, {6: -1.0, 9: -0.5}) == {6: 0.7}
    # Tables read back from adapter_probe.json carry their token ids as strings.
    assert ag.shift({'5': -0.2, '6': -1.7}, {5: -0.5, 6: -1.7}) == {5: -0.3, 6: 0.0}


def test_agreement_passes_within_three_times_the_noise():
    peft = {5: -0.6, 6: 0.4}
    near = ag.agreement_row(peft, {5: -0.5, 6: 0.42}, noise=0.05)
    assert near['pass'] and near['shared'] == 2 and near['difference'] == 0.1 and near['limit'] == 0.15
    far = ag.agreement_row(peft, {5: -0.4, 6: 0.42}, noise=0.05)
    assert not far['pass'] and far['difference'] == 0.2
    assert ag.agreement_row(peft, {5: -0.4, 6: 0.42}, noise=0.07)['pass']


def test_agreement_fails_without_shared_candidates():
    row = ag.agreement_row({5: -0.6, 6: 0.4}, {9: -0.6, 10: 0.4}, noise=0.05)
    assert not row['pass'] and row['shared'] == 0 and row['difference'] is None


def trace_step(message=None, event=None, commands=(), completion=100, source='agent'):
    step = {'source': source, 'extra': {}}
    if source == 'agent':
        step.update(metrics={'prompt_tokens': 2000, 'completion_tokens': completion}, llm_call_count=1)
    if message is not None:
        step['message'] = message
    if event:
        step['extra']['event_type'] = event
    if commands:
        step['tool_calls'] = [{'function_name': 'run_command', 'arguments': {'command': c}} for c in commands]
    return step


def write_trace(run_dir, name, steps):
    traces = run_dir / 'results' / 'traces'
    traces.mkdir(parents=True, exist_ok=True)
    (traces / f'trace_{name}.json').write_text(json.dumps({'schema_version': 'ATIF-v1.7', 'steps': steps}))


def healthy_steps(count=4, completion=100):
    return [trace_step('You fix bugs.', 'system_instruction', source='system'),
            trace_step('Fix it.', 'task_prompt', source='user'),
            *(trace_step(f'Look at file {i}.', 'thinking', [f'cat f{i}.py'], completion) for i in range(count)),
            trace_step('Done.', 'final', completion=completion)]


def test_session_rows_count_plain_tool_calls_and_repeats(tmp_path):
    on, off = tmp_path / 'on', tmp_path / 'off'
    write_trace(on, 'a__b-1', [
        trace_step('You fix bugs.', 'system_instruction', source='system'),
        trace_step('Fix it.', 'task_prompt', source='user'),
        trace_step('Run the tests first.', 'thinking', ['pytest -q'], completion=300),
        *(trace_step(commands=['pytest -q']) for _ in range(11)),
        trace_step('<|tool_call>call:run_command{command:<|"|>ls<|"|>}<tool_call|>', 'text', completion=50)])
    write_trace(off, 'a__b-1', healthy_steps())
    on_row, off_row = ag.session_rows(on, off)
    assert on_row == {'entry': 'on', 'sessions': 1, 'calls': 13, 'thought_share': round(1 / 13, 4),
                      'plain_tool_calls': 1, 'repeats': 12, 'repeat_command': 'pytest -q',
                      'repeat_session': 'trace_a__b-1', 'tokens_per_call': round(1450 / 13, 2)}
    assert off_row == {'entry': 'off', 'sessions': 1, 'calls': 5, 'thought_share': 0.8, 'plain_tool_calls': 0,
                       'repeats': 1, 'repeat_command': 'cat f0.py', 'repeat_session': 'trace_a__b-1',
                       'tokens_per_call': 100.0}
    rows = {r['rule']: r for r in ag.behaviour_rows(on_row, off_row)}
    assert [rows[k]['ok'] for k in ('thought share', 'plain tool calls', 'repeats', 'tokens per call')] == [
        False, False, False, True]


CANARY_NAMES = ['probe0', 'probe1', 'probe2', 'probe3', 'first_request']
SERVED_SETTINGS = {'r': 16, 'lora_alpha': 16}


def peft_canary(shifts: list[dict], names=CANARY_NAMES, settings=SERVED_SETTINGS) -> list[dict]:
    """train_lora.py canary rows: the top ids and log-probabilities of the first position, adapter off and on, and
    the rank and alpha of the adapter it loaded."""
    rows = []
    for name, s in zip(names, shifts):
        adapter = moved_table(BASE_FIRST, s)
        rows.append({'name': name, 'tokens': 7, 'shift_max': 1.0, **settings,
                     'base': {'ids': list(BASE_FIRST), 'logprobs': list(BASE_FIRST.values())},
                     'adapter': {'ids': list(adapter), 'logprobs': list(adapter.values())}})
    return rows


def served_canary(shifts: list[dict], noise: float = 0.0) -> list[dict]:
    """canary_requests of the probe: the base twice (the second off by noise) and the adapter twice, per body."""
    rows = []
    for i, s in enumerate(shifts):
        rows.append({'body': i, 'model': 'base', 'prompt_tokens': 7,
                     'tables': [dict(BASE_FIRST), moved_table(BASE_FIRST, {}, noise)]})
        rows.append({'body': i, 'model': 'probe', 'prompt_tokens': 7,
                     'tables': [moved_table(BASE_FIRST, s)] * 2})
    return rows


def g3_inputs(tmp_path, served_shifts=None, heldout=(1.0, 0.9)):
    probe = dk.adapter_probe(fake_server(3.0), rounds=2)
    probe['canary_names'] = list(CANARY_NAMES)
    probe['canary_requests'] = served_canary(served_shifts or [TRAINED_SHIFT] * 5)
    probe['adapter_settings'] = {'probe': dict(SERVED_SETTINGS)}
    probe['tokenizer_sha256'] = tr.TOKENIZER_SHA256
    on, off = tmp_path / 'on', tmp_path / 'off'
    for run_dir in (on, off):
        write_trace(run_dir, 'a__b-1', healthy_steps())
    (on / 'results' / 'llm_calls.json').write_text(json.dumps([{'kind': 'agent', 'model': 'openai/probe'}] * 3))
    summary = {'heldout': {'base': heldout[0], 'adapter': heldout[1]}}
    return peft_canary([TRAINED_SHIFT] * 5), probe, summary, on, off


def test_g3_passes_a_trained_adapter_that_serves_as_peft_computes_it(tmp_path):
    rows = ag.g3_rows(*g3_inputs(tmp_path), retried=False)
    assert [r['rule'] for r in rows] == ['agreement', 'heldout', 'effect', 'stable', 'routing', 'thought share',
                                         'plain tool calls', 'repeats', 'tokens per call']
    assert ag.g3_verdict(rows) == 'pass' and all(r['reading'] == 'pass' for r in rows)


def test_g3_asks_for_one_retry_then_stops(tmp_path):
    # Two of five prompts move the other way on the server: 3 of 5 agree, below AGREE_MIN.
    flipped = {t: -v for t, v in TRAINED_SHIFT.items()}
    inputs = g3_inputs(tmp_path, served_shifts=[TRAINED_SHIFT] * 3 + [flipped] * 2)
    first = ag.g3_rows(*inputs, retried=False)
    assert first[0]['reading'] == 'retry' and '3 of 5' in first[0]['detail'] and ag.g3_verdict(first) == 'retry'
    again = ag.g3_rows(*inputs, retried=True)
    assert again[0]['reading'] == 'stop' and ag.g3_verdict(again) == 'stop'


def test_g3_stops_at_once_when_the_heldout_loss_did_not_fall(tmp_path):
    rows = ag.g3_rows(*g3_inputs(tmp_path, heldout=(1.0, 0.96)), retried=False)
    assert rows[1]['rule'] == 'heldout' and rows[1]['reading'] == 'stop' and ag.g3_verdict(rows) == 'stop'


def test_g3_fails_a_prompt_whose_served_prompt_has_another_token_count(tmp_path):
    peft, probe, summary, on, off = g3_inputs(tmp_path)
    for row in probe['canary_requests'][:4]:
        row['prompt_tokens'] = 8
    rows = ag.g3_rows(peft, probe, summary, on, off, retried=False)
    assert rows[0]['reading'] == 'retry' and '3 of 5' in rows[0]['detail'] and 'prompt tokens' in rows[0]['detail']


def write_g3_files(tmp_path, inputs) -> list[str]:
    peft, probe, summary, on, off = inputs
    (on / 'results' / 'probe').mkdir(parents=True, exist_ok=True)
    (on / 'results' / 'probe' / 'adapter_probe.json').write_text(json.dumps(probe))
    (tmp_path / 'peft.json').write_text(json.dumps(peft))
    (tmp_path / 'summary.json').write_text(json.dumps(summary))
    return ['g3', str(on), '--off', str(off), '--peft', str(tmp_path / 'peft.json'),
            '--training', str(tmp_path / 'summary.json')]


def g3_exit(argv) -> int:
    with pytest.raises(SystemExit) as stop:
        ag.main(argv)
    return stop.value.code


def test_g3_cli_gives_each_exit_code(tmp_path, capsys):
    argv = write_g3_files(tmp_path, g3_inputs(tmp_path))
    assert g3_exit(argv) == 0 and 'G3: pass' in capsys.readouterr().out
    flipped = {t: -v for t, v in TRAINED_SHIFT.items()}
    argv = write_g3_files(tmp_path, g3_inputs(tmp_path, served_shifts=[flipped] * 5))
    assert g3_exit(argv) == 2
    out = capsys.readouterr().out
    assert 'G3: retry' in out and 'half lora_alpha' in out
    # The PEFT side of the retry has to be measured again on the rescaled adapter, before the new session.
    steps = [out.index(step) for step in ('train_lora.py rescale', 'train_lora.py canary', 'new canary session',
                                          'g3 --retried')]
    assert steps == sorted(steps)
    assert g3_exit(argv + ['--retried']) == 3 and 'G3: stop' in capsys.readouterr().out


def test_g3_cli_refuses_a_probe_without_canary_requests(tmp_path):
    peft, probe, summary, on, off = g3_inputs(tmp_path)
    del probe['canary_requests']
    code = g3_exit(write_g3_files(tmp_path, (peft, probe, summary, on, off)))
    assert code not in ag.G3_EXIT_CODES.values() and 'canary_requests' in str(code)


def test_g3_refuses_a_retried_reading_with_the_peft_canary_of_the_old_alpha(tmp_path):
    flipped = {t: -v for t, v in TRAINED_SHIFT.items()}
    peft, probe, summary, on, off = g3_inputs(tmp_path, served_shifts=[flipped] * 5)
    probe['adapter_settings']['probe']['lora_alpha'] = 8
    code = g3_exit(write_g3_files(tmp_path, (peft, probe, summary, on, off)) + ['--retried'])
    assert code not in ag.G3_EXIT_CODES.values() and 'lora_alpha' in code and '16' in code and '8' in code


@pytest.mark.parametrize('side', ['peft', 'served'])
def test_g3_refuses_when_either_side_does_not_name_the_adapter_rank_and_alpha(tmp_path, side):
    peft, probe, summary, on, off = g3_inputs(tmp_path)
    if side == 'peft':
        for row in peft:
            del row['lora_alpha']
    else:
        del probe['adapter_settings']
    code = g3_exit(write_g3_files(tmp_path, (peft, probe, summary, on, off)))
    assert code not in ag.G3_EXIT_CODES.values() and 'lora_alpha' in code


NOT_A_CANARY = {
    '4 prompts': CANARY_NAMES[:4],
    '5 without the first request': ['probe0', 'probe1', 'probe2', 'probe3', 'probe4'],
    '6 prompts': [*CANARY_NAMES, 'probe4'],
}


@pytest.mark.parametrize('side', ['peft', 'served'])
@pytest.mark.parametrize('names', list(NOT_A_CANARY.values()), ids=list(NOT_A_CANARY))
def test_g3_refuses_a_canary_that_is_not_five_prompts_with_a_first_request(tmp_path, side, names):
    peft, probe, summary, on, off = g3_inputs(tmp_path)
    if side == 'peft':
        peft = peft_canary([TRAINED_SHIFT] * len(names), names)
    else:
        probe['canary_names'] = list(names)
        probe['canary_requests'] = served_canary([TRAINED_SHIFT] * len(names))
    code = g3_exit(write_g3_files(tmp_path, (peft, probe, summary, on, off)))
    assert code not in ag.G3_EXIT_CODES.values() and 'first_request' in code and '5 prompts' in code


@pytest.mark.parametrize('served', ['0' * 64, None])
def test_g3_refuses_a_served_tokenizer_other_than_the_one_the_prompts_were_encoded_with(tmp_path, served):
    peft, probe, summary, on, off = g3_inputs(tmp_path)
    probe['tokenizer_sha256'] = served
    code = g3_exit(write_g3_files(tmp_path, (peft, probe, summary, on, off)))
    assert code not in ag.G3_EXIT_CODES.values() and 'tokenizer' in code and tr.TOKENIZER_SHA256[:12] in code


def test_g3_stable_row_gives_its_own_advice(tmp_path):
    peft, probe, summary, on, off = g3_inputs(tmp_path)
    for prompt_row in probe['canary']:
        prompt_row['adapters']['probe']['noise_adapter'] = 5.0
    stable = next(r for r in ag.g3_rows(peft, probe, summary, on, off, retried=False) if r['rule'] == 'stable')
    assert stable['reading'] == 'retry' and '--rank 8' not in stable['detail'] and 'rerun' not in stable['detail']
    assert 'G0 row 6' in stable['detail'] and f'on {len(probe["canary"])} of {len(probe["canary"])}' in stable['detail']


def test_plain_tool_calls_are_the_served_call_form_not_any_word_call(tmp_path):
    messages = ['Let me recall: the test failed.', 'One function call: enough.', 'call:run_command{command:ls}',
                'Now <|tool_call>', 'call: maybe']
    write_trace(tmp_path, 'a__b-1', [trace_step(m, 'text') for m in messages])
    assert ag.trace_stats('on', tmp_path)['plain_tool_calls'] == 2


def arm_task(tid, agent_s, edit=None, resolved=None):
    """A replayable task 10 s longer than its agent time; resolved by default when it has a last source edit."""
    return frontier.Task(tid, edit is not None if resolved is None else resolved, agent_s, agent_s + 10.0,
                         [] if edit is None else [edit + 1.0], [], None if edit is None else frontier.Edit(edit, 1))


def arm(tasks, cap=8.0, calls=40):
    return frontier.Run('arm', tasks, 300.0, cap, calls, 60)


def same_arm(agent_s, edits=(100.0,) * 4):
    return arm([arm_task(f't{i}', agent_s, e) for i, e in enumerate(edits)])


def test_g4_reads_an_equally_fast_adapter_at_the_base_cap():
    draw = ag.equal_time(same_arm(200.0), same_arm(200.0), 4.0, 0.8, 500.0, 500.0)
    assert draw['c_b'] == 5.0 and draw['c_a'] == 5.0 and draw['startup_per_task_s'] == 0.0
    assert draw['b'] == draw['c'] == [] and draw['margin'] == 0 and draw['sign_p'] == 1.0


def test_g4_gives_a_slower_adapter_a_lower_cap():
    # Base mean 210 s at 4 min; the adapter's 260 s sessions fit 210 only when cut at 200 s, so at 3.30 min (198 s).
    draw = ag.equal_time(same_arm(200.0), same_arm(260.0), 4.0, 1.0, 0.0, 0.0)
    assert draw['base_mean_s'] == 210.0 and draw['c_a'] == pytest.approx(3.30)
    assert draw['adapter_mean_s'] == pytest.approx(208.0)


def test_g4_gives_an_adapter_with_a_longer_start_up_a_lower_cap():
    # 1,200 s more start-up is 10 s per task of 120: the adapter's sessions must fit 200 s, so 3.15 min (189 s).
    draw = ag.equal_time(same_arm(200.0), same_arm(200.0), 4.0, 1.0, 300.0, 1500.0)
    assert draw['startup_per_task_s'] == 10.0 and draw['c_a'] == pytest.approx(3.15)


def test_g4_reads_an_adapter_no_cap_can_save_as_unable_to_match():
    draw = ag.equal_time(same_arm(200.0), same_arm(200.0), 4.0, 1.0, 0.0, 120 * 300.0)
    assert draw['c_a'] is None and draw['margin'] is None and draw['b'] == draw['c'] == []
    assert draw['lowest_cap_tried'] == pytest.approx(1.0)
    assert ag.first_draw_row(draw['margin'], 30.0) == ag.STOP_FOR_GOOD
    assert ag.both_draws_row(draw['margin'], 9) == ag.NO_GAIN


def test_g4_counts_b_and_c_at_the_two_caps():
    base = arm([arm_task('t0', 200.0, 100.0), arm_task('t1', 200.0, 199.0), arm_task('t2', 200.0, resolved=False),
                arm_task('t3', 200.0, 150.0)])
    # The slower adapter is read at 3.30 min (198 s): its edit of t1 at 199 s is cut, t2 it resolves.
    adapter = arm([arm_task('t0', 260.0, 100.0), arm_task('t1', 260.0, 199.0), arm_task('t2', 260.0, 50.0),
                   arm_task('t3', 260.0, 150.0)])
    draw = ag.equal_time(base, adapter, 4.0, 1.0, 0.0, 0.0)
    assert draw['b'] == ['t2'] and draw['c'] == ['t1'] and draw['margin'] == 0
    assert draw['base_full'] == {'cap_min': 8.0, 'kept': 3} and draw['adapter_full'] == {'cap_min': 8.0, 'kept': 4}


@pytest.mark.parametrize('margin, quota, reading', [
    (4, None, ag.SECOND_DRAW), (3, None, ag.IF_QUOTA), (1, None, ag.IF_QUOTA), (3, 7.0, ag.SECOND_DRAW),
    (1, 6.9, ag.STOP), (0, None, ag.STOP_FOR_GOOD), (0, 30.0, ag.STOP_FOR_GOOD), (-2, None, ag.STOP_FOR_GOOD),
    (None, None, ag.STOP_FOR_GOOD)])
def test_g4_first_draw_table(margin, quota, reading):
    assert ag.first_draw_row(margin, quota) == reading


@pytest.mark.parametrize('margin', [4, 5])
@pytest.mark.parametrize('quota', [None, 0.0, 6.9])
def test_g4_first_draw_of_four_or_more_is_a_second_draw_whatever_the_quota(margin, quota):
    assert ag.first_draw_row(margin, quota) == ag.SECOND_DRAW


@pytest.mark.parametrize('first, second, reading', [
    (4, 3, ag.STEP), (5, 2, ag.STEP), (3, 3, ag.SMALL), (2, 1, ag.SMALL), (1, 1, ag.NO_GAIN), (2, 0, ag.NO_GAIN),
    (6, 1, ag.SMALL), (1, 6, ag.SMALL), (5, 1, ag.SMALL), (4, -1, ag.NO_GAIN), (7, 0, ag.NO_GAIN),
    (3, 0, ag.NO_GAIN), (10, 1, ag.SMALL), (None, 4, ag.NO_GAIN)],
    ids=['sum 7', 'sum 7 draw 2', 'sum 6', 'sum 3', 'sum 2', 'sum 2 draw 0', 'sum 7 a draw of 1',
         'sum 7 the first draw of 1', 'sum 6 a draw of 1', 'sum 3 a draw below 1', 'sum 7 a draw of 0',
         'sum 3 a draw of 0', 'sum 11 a draw of 1', 'cannot match'])
def test_g4_both_draws_table(first, second, reading):
    assert ag.both_draws_row(first, second) == reading


def test_sign_test_matches_the_notes():
    assert ag.sign_test(4, 1) == 0.375 and round(ag.sign_test(7, 1), 3) == 0.07
    assert ag.sign_test(0, 0) == 1.0 and ag.sign_test(3, 3) == 1.0 and ag.sign_test(1, 4) == 0.375


PATCH = 'diff --git a/pkg/mod.py b/pkg/mod.py\n--- a/pkg/mod.py\n+++ b/pkg/mod.py\n@@ -1,1 +1,1 @@\n-a\n+b\n'
UNKNOWN_TOOL = {'status': 'error', 'error_message': "Tool 'grep' not found. Available tools: run_command"}
MISSING_ARGUMENT = {'status': 'error', 'error_message': 'Invoking `edit_file()` failed as the following mandatory '
                                                        'input parameters are not present: filepath'}


def write_arm(root, name, tasks, cap=8.0, calls=40, startup=400.0, no_calls=(), turns=60):
    """A pulled run that tools/report.py and frontier.load_run both read. tasks: (id, agent_s, edit issue or None,
    resolved or None for 'has an edit') or dicts with those keys and optional patch (bool), errors (tool name and
    result of extra failed calls)."""
    out = root / name / 'output'
    results = out / 'results'
    (results / 'traces').mkdir(parents=True)
    (results / 'patches').mkdir()
    lines, per_task, rows = [], [], []
    budgets = {'timeout_seconds': 120, 'max_tool_calls': calls, 'max_time_minutes': cap, 'max_turns': turns}
    for k, t in enumerate(tasks):
        if not isinstance(t, dict):
            t = dict(zip(('id', 'agent_s', 'edit', 'resolved'), t))
        resolved = t['edit'] is not None if t.get('resolved') is None else t['resolved']
        steps = [{'step_id': 1, 'source': 'user', 'message': 'task',
                  'extra': {'event_type': 'task_prompt', 'timestamp': 1000.0}}]
        calls_made = [('read_file', {'filepath': 'pkg/mod.py'}, 1.0, {'status': 'ok'})]
        calls_made += [(tool, {}, 2.0 + i, e) for i, (tool, e) in enumerate(t.get('errors', ()))]
        if t['edit'] is not None:
            calls_made.append(('edit_file', {'filepath': 'pkg/mod.py', 'old_string': 'a', 'new_string': 'b'},
                               t['edit'], {'status': 'ok'}))
        for i, (tool, args, issue, result) in enumerate(calls_made, start=2):
            steps.append({'step_id': i, 'source': 'agent',
                          'tool_calls': [{'function_name': tool, 'arguments': args,
                                          'extra': {'timestamp': 1000.0 + issue}}],
                          'observation': {'content': json.dumps(result),
                                          'extra': {'tool_name': tool, 'timestamp': 1000.0 + issue + 0.5}}})
        (results / 'traces' / f'trace_{t["id"]}.json').write_text(json.dumps({'steps': steps}))
        patched = t.get('patch', True)
        if patched:
            (results / 'patches' / f'{t["id"]}.patch').write_text(PATCH)
        lines.append(json.dumps({'instance_id': t['id'], 'resolved': resolved, 'task_index': k,
                                 'agent_patch_size': len(PATCH) if patched else 0,
                                 'duration_seconds': t['agent_s'] + 10.0,
                                 'total_llm_calls': 0 if t['id'] in no_calls else 3, 'tool_calls': len(calls_made)}))
        per_task.append({'id': t['id'], 'agent_s': t['agent_s'], 'agent_error': None, 'patch_submitted': True})
        rows.append({'id': t['id'], 'resolved': resolved, 'agent_s': t['agent_s'], 'duration_s': t['agent_s'] + 10.0})
    (results / 'task_results.jsonl').write_text('\n'.join(lines) + '\n')
    (results / 'run_meta.json').write_text(json.dumps({
        'label': name, 'run_cfg': {'concurrency': 3, 'task_ids': [r['id'] for r in rows]}, 'vllm_startup_s': startup,
        'budgets': budgets, 'recording': {'agent_hook': True}, 'per_task': per_task}))
    (results / 'llm_calls.json').write_text(json.dumps([{'completion_tokens': 100, 'latency_s': 4.0}]))
    (out / 'report.json').write_text(json.dumps({'tasks': rows}))
    (out / 'timing_meta.json').write_text(json.dumps({'label': name, 'vllm_startup_s': startup, 'pre_vllm_s': 0.0,
                                                      'budgets': budgets}))
    return out


def plain_tasks(gained=0, lost=0, agent_s=200.0):
    """Ten tasks: t0 to t3 resolved by both arms, then GAINED tasks only this arm resolves and LOST tasks it fails."""
    tasks = [(f't{i}', agent_s, 100.0) for i in range(4)]
    tasks += [(f'g{i}', agent_s, 100.0 if i < gained else None) for i in range(4)]
    tasks += [(f'l{i}', agent_s, None if i < lost else 100.0) for i in range(2)]
    return tasks


def g4(tmp_path, base, adapter, *extra, cap='4.0', factor='1.0'):
    argv = ['g4', '--base', str(base), '--adapter', str(adapter), '--entered-cap-min', cap, '--stream-factor', factor,
            '--startup-base', '400', '--startup-adapter', '400', *extra]
    with pytest.raises(SystemExit) as stop:
        ag.main(argv)
    return stop.value.code


def test_g4_cli_reads_a_draw_and_writes_json(tmp_path, capsys):
    base = write_arm(tmp_path, 'base', plain_tasks())
    adapter = write_arm(tmp_path, 'adapter', plain_tasks(gained=4))
    dest = tmp_path / 'g4.json'
    assert g4(tmp_path, base, adapter, '--json', str(dest)) == ag.G4_EXIT_CODES[ag.SECOND_DRAW]
    out = capsys.readouterr().out
    assert 'C_b = 4 / 1 = 4.000 min' in out and 'C_a = 4.000 min' in out and 'b 4 ' in out and 'b - c = 4' in out
    assert 'Health: healthy' in out and 'first draw (E1): b - c 4: second draw' in out and 'G4: second draw' in out
    saved = json.loads(dest.read_text())
    assert saved['reading'] == ag.SECOND_DRAW and saved['draws'][0]['b'] == ['g0', 'g1', 'g2', 'g3']


def test_g4_cli_states_the_quota_condition_or_applies_it(tmp_path, capsys):
    base = write_arm(tmp_path, 'base', plain_tasks())
    adapter = write_arm(tmp_path, 'adapter', plain_tasks(gained=3, lost=1))
    assert g4(tmp_path, base, adapter) == ag.G4_EXIT_CODES[ag.IF_QUOTA]
    assert '7 quota-hours are free' in capsys.readouterr().out
    assert g4(tmp_path, base, adapter, '--free-quota-hours', '6.5') == ag.G4_EXIT_CODES[ag.STOP]
    assert g4(tmp_path, base, adapter, '--free-quota-hours', '7') == ag.G4_EXIT_CODES[ag.SECOND_DRAW]


def test_g4_cli_reads_both_draws(tmp_path, capsys):
    base = write_arm(tmp_path, 'base', plain_tasks())
    adapter = write_arm(tmp_path, 'adapter', plain_tasks(gained=4))
    second = write_arm(tmp_path, 'adapter2', plain_tasks(gained=3))
    code = g4(tmp_path, base, adapter, '--draw2-base', str(base), '--draw2-adapter', str(second),
              '--draw2-stream-factor', '1.0', '--draw2-startup-base', '400', '--draw2-startup-adapter', '400')
    out = capsys.readouterr().out
    assert code == ag.G4_EXIT_CODES[ag.STEP] and 'draw 2' in out and 'b - c 4 and 3, sum 7: step candidate' in out


def test_g4_cli_refuses_half_a_second_draw(tmp_path):
    base = write_arm(tmp_path, 'base', plain_tasks())
    code = g4(tmp_path, base, base, '--draw2-base', str(base))
    assert code not in ag.G4_EXIT_CODES.values() and '--draw2-adapter' in code


def refused(code, out, *words):
    return code == 1 and 'no G4 reading' in out and 'G4:' not in out and all(w in out for w in words)


def test_g4_cli_refuses_arms_with_other_task_ids(tmp_path, capsys):
    base = write_arm(tmp_path, 'base', plain_tasks())
    adapter = write_arm(tmp_path, 'adapter', plain_tasks()[:-1])
    assert refused(g4(tmp_path, base, adapter), capsys.readouterr().out, 'same task ids', 'only in the base l1')


def test_g4_cli_refuses_a_run_its_replay_does_not_reproduce(tmp_path, capsys):
    base = write_arm(tmp_path, 'base', plain_tasks())
    adapter = write_arm(tmp_path, 'adapter', [*plain_tasks()[:-1], ('l1', 200.0, None, True)])
    assert refused(g4(tmp_path, base, adapter), capsys.readouterr().out, 'self-check failed', 'l1')


def test_g4_cli_refuses_an_unhealthy_arm_and_prints_both_verdicts(tmp_path, capsys):
    base = write_arm(tmp_path, 'base', plain_tasks())
    adapter = write_arm(tmp_path, 'adapter', plain_tasks(), no_calls=('t0',))
    out_code = g4(tmp_path, base, adapter)
    out = capsys.readouterr().out
    assert refused(out_code, out, 'adapter adapter is not healthy', 'no_model_call: t0')
    assert 'Health: healthy' in out and 'Health: unhealthy' in out


def test_g4_cli_refuses_an_entered_cap_above_the_run_cap(tmp_path, capsys):
    base = write_arm(tmp_path, 'base', plain_tasks())
    adapter = write_arm(tmp_path, 'adapter', plain_tasks(), cap=6.0)
    out_code = g4(tmp_path, base, adapter, cap='4.0', factor='0.6')
    out = capsys.readouterr().out
    assert refused(out_code, out, 'adapter adapter: C_b = 6.667 min is above the cap it ran at, 6 min')
    assert 'base base: C_b' not in out
    assert g4(tmp_path, base, adapter, cap='4.0', factor='0.5') == 1
    assert 'base base: C_b = 8.000' not in capsys.readouterr().out
    assert g4(tmp_path, base, adapter, cap='4.0', factor='0.45') == 1
    assert 'base base: C_b = 8.889 min is above the cap it ran at, 8 min' in capsys.readouterr().out


@pytest.mark.parametrize('limits, words', [
    ({'calls': 60}, ('call limit', 'base 40', 'adapter 60')), ({'turns': 80}, ('turn cap', 'base 60', 'adapter 80'))])
def test_g4_cli_refuses_arms_run_at_other_call_limits_or_turn_caps(tmp_path, capsys, limits, words):
    base = write_arm(tmp_path, 'base', plain_tasks())
    adapter = write_arm(tmp_path, 'adapter', plain_tasks(gained=4), **limits)
    assert refused(g4(tmp_path, base, adapter), capsys.readouterr().out, *words)


def test_g4_reading_codes_are_not_the_usage_error_code(tmp_path):
    with pytest.raises(SystemExit) as stop:
        ag.main(['g4', '--base', str(tmp_path), '--no-such-flag'])
    assert stop.value.code == 2 and 2 not in ag.G4_EXIT_CODES.values()
    assert len(set(ag.G4_EXIT_CODES.values())) == len(ag.G4_EXIT_CODES) and 1 not in ag.G4_EXIT_CODES.values()


def report_task(tid, resolved=False, no_edit=False, agent_s=100.0, schema=0):
    return {'id': tid, 'resolved': resolved, 'no_edit': no_edit, 'agent_s': agent_s, 'unknown_tool_calls': schema,
            'tool_errors': {}}


def g4e_arms(b=3, c=0, empty=(0, 0), schema=(0, 0), seconds=(100.0, 100.0)):
    """Report tasks of two arms over 12 tasks with the given b, c, empty patches, rejected calls and seconds."""
    base, adapter = [], []
    for i in range(12):
        base.append(report_task(f't{i}', resolved=b <= i < b + c, no_edit=i < empty[0], agent_s=seconds[0],
                                schema=schema[0] if i == 11 else 0))
        adapter.append(report_task(f't{i}', resolved=i < b, no_edit=i < empty[1], agent_s=seconds[1],
                                   schema=schema[1] if i == 11 else 0))
    return base, adapter


def g4e_readings(**kw):
    return {r['rule']: r['reading'] for r in ag.g4e_rows(*g4e_arms(**kw))['rows']}


@pytest.mark.parametrize('kw, rule, reading', [
    ({'b': 3, 'c': 0}, 'margin', 'pass'), ({'b': 4, 'c': 2}, 'margin', 'fail'),
    ({'empty': (1, 3)}, 'empty patches', 'pass'), ({'empty': (1, 4)}, 'empty patches', 'fail'),
    ({'schema': (2, 3)}, 'schema-rejected calls', 'pass'), ({'schema': (2, 4)}, 'schema-rejected calls', 'fail'),
    ({'schema': (0, 0)}, 'schema-rejected calls', 'pass'), ({'schema': (0, 1)}, 'schema-rejected calls', 'fail'),
    ({'seconds': (100.0, 130.0)}, 'mean agent seconds', 'pass'),
    ({'seconds': (100.0, 130.5)}, 'mean agent seconds', 'fail'),
    # 132.08 / 101.6 is 1.3 exactly, 1.3000000000000005 in floating point.
    ({'seconds': (101.6, 132.08)}, 'mean agent seconds', 'pass')])
def test_g4e_conditions_at_their_boundaries(kw, rule, reading):
    assert g4e_readings(**kw)[rule] == reading


def test_g4e_refuses_a_counter_report_py_could_not_decide():
    base, adapter = g4e_arms()
    adapter[2]['no_edit'] = None
    with pytest.raises(ValueError, match='adapter t2'):
        ag.g4e_rows(base, adapter)


def test_schema_rejected_calls_are_unknown_tools_and_missing_arguments():
    task = {'unknown_tool_calls': 2, 'tool_errors': {'edit_file': {'missing argument': 3, 'ValueError: x': 4}}}
    assert ag.schema_rejected(task) == 5 and ag.schema_rejected({'unknown_tool_calls': None}) is None


def g4e(base, adapter, *extra):
    with pytest.raises(SystemExit) as stop:
        ag.main(['g4e', '--base', str(base), '--adapter', str(adapter), *extra])
    return stop.value.code


def test_g4e_cli_enters_and_counts_rejected_calls_from_the_traces(tmp_path, capsys):
    rejected = {'id': 't0', 'agent_s': 200.0, 'edit': 100.0, 'errors': [('grep', UNKNOWN_TOOL),
                                                                    ('edit_file', MISSING_ARGUMENT)]}
    base = write_arm(tmp_path, 'base', [rejected, *plain_tasks()[1:]])
    adapter = write_arm(tmp_path, 'adapter', [rejected, *plain_tasks(gained=3)[1:]])
    dest = tmp_path / 'g4e.json'
    assert g4e(base, adapter, '--json', str(dest)) == 0
    out = capsys.readouterr().out
    assert 'G4-E: enter' in out and 'adapter 2, base 2' in out and 'b: g0, g1, g2' in out
    assert json.loads(dest.read_text())['schema'] == {'base': 2, 'adapter': 2}


def test_g4e_cli_reads_out_and_refuses_like_g4(tmp_path, capsys):
    base = write_arm(tmp_path, 'base', plain_tasks())
    empty = [{'id': t, 'agent_s': s, 'edit': e, 'patch': False} if t.startswith('t') else (t, s, e)
             for t, s, e in plain_tasks(gained=3)]
    assert g4e(base, write_arm(tmp_path, 'empty', empty)) == 3 and 'G4-E: out' in capsys.readouterr().out
    assert g4e(base, write_arm(tmp_path, 'short', plain_tasks()[:-1])) == 1
    assert 'no G4-E reading' in capsys.readouterr().out
    assert g4e(base, write_arm(tmp_path, 'sick', plain_tasks(), no_calls=('t1',))) == 1
    assert 'not healthy' in capsys.readouterr().out
