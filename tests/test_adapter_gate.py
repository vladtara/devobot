import json

import pytest

import adapter_gate as ag
import devset_kernel as dk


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
