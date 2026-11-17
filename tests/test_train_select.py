import argparse
import hashlib
import json
from pathlib import Path

import pytest

import train_exclude as te
import train_render as tr
import train_select as ts
from train_helpers import char_tokenizer

TEMPLATE_PATH = Path(__file__).parent / 'fixtures' / 'train' / 'chat_template.hf-31b.jinja'
TEMPLATE = TEMPLATE_PATH.read_text()
PARAMS = {'extra_body': {'chat_template_kwargs': {'enable_thinking': True}}}
TOOLS = [{'type': 'function', 'function': {
             'name': 'run_command', 'description': 'Run a shell command.',
             'parameters': {'type': 'object', 'properties': {'command': {'type': 'string'}}, 'required': ['command']}}},
         {'type': 'function', 'function': {
             'name': 'read_file', 'description': 'Read a file.',
             'parameters': {'type': 'object', 'properties': {'filepath': {'type': 'string'},
                                                             'start_line': {'type': 'integer'},
                                                             'end_line': {'type': 'integer'}},
                            'required': ['filepath']}}}]
TOOLS_SHA = 'abc123'
SYSTEM = 'You fix bugs.'
BLOCKS = te.Blocks(repos=frozenset({'pallets/click'}), projects=frozenset({'click'}), commits=frozenset(),
                   pulls=frozenset(), gold=frozenset(), packages=frozenset({'rich'}))
CLEAN = [('Look first.', 'run_command', {'command': 'ls'}), ('Read it.', 'read_file', {'filepath': 'a.py'})]
LONG_THOUGHT = 'Think. ' * 128


@pytest.fixture(autouse=True)
def fake_blocks(monkeypatch):
    monkeypatch.setattr(te, 'load_blocks', lambda packages=frozenset(): BLOCKS)
    monkeypatch.setattr(te, 'read_packages', lambda: frozenset())


def session_calls(task, sample, steps, system=SYSTEM, params=PARAMS, pace=10.0):
    """Call rows of one session as the teacher kernel writes them: each request as a delta of the one before. A step
    (thought, name, args, text, result) also writes TEXT and gets RESULT (default 'ok') as its tool result; with name
    None it is a text answer. Call i ends PACE * (i + 1) seconds after the session's start."""
    history = [{'role': 'system', 'content': system}, {'role': 'user', 'content': f'Fix {task}.'}]
    rows, shared = [], 0
    for i, (thought, name, args, *said) in enumerate(steps):
        text = said[0] if said else ''
        result = said[1] if len(said) > 1 else 'ok'
        calls = [{'name': name, 'arguments': json.dumps(args)}] if name else []
        rows.append({'task': task, 'sample': sample, 'call': i, 'kind': 'agent', 'shared': shared,
                     'messages': history[shared:], 'tools_sha256': TOOLS_SHA, 'params': params,
                     'end_ts': 1000.0 + pace * (i + 1), 'latency_s': pace,
                     'response_record': {'reasoning': thought, 'content': text,
                                         'finish_reason': 'tool_calls' if name else 'stop', 'tool_calls': calls}})
        shared = len(history)
        message = {'role': 'assistant', 'reasoning_content': thought}
        if text:
            message['content'] = text
        if name:
            message['tool_calls'] = [{'type': 'function', 'id': f'c{i}',
                                      'function': {'name': name, 'arguments': json.dumps(args)}}]
        history = history + [message] + ([{'role': 'tool', 'tool_call_id': f'c{i}', 'content': result}] if name else [])
    return rows


def spec(task, repo=None, steps=CLEAN, resolved=True, sample=0, system=SYSTEM, params=PARAMS, pace=10.0):
    return {'task': task, 'repo': repo or task.replace('__', '/').rsplit('-', 1)[0], 'steps': steps,
            'resolved': resolved, 'sample': sample, 'system': system, 'params': params, 'pace': pace}


def write_run(tmp_path, sessions, arm_name='gemma', tools=TOOLS):
    """A pulled teacher run with one arm, the pool rows of its tasks and a character tokenizer."""
    out = tmp_path / 'run' / 'output'
    arm = out / arm_name
    (arm / 'tools').mkdir(parents=True)
    (arm / 'results' / 's0').mkdir(parents=True)
    (out / 'run_meta.json').write_text(json.dumps({'label': 'unit-run', 'run_cfg': {
        'label': 'unit-run', 'arms': [{'name': arm_name, 'model': 'router/teacher', 'provider': 'host/fp8'}]}}))
    (arm / 'tools' / f'{TOOLS_SHA}.json').write_text(json.dumps(tools))
    calls, rows, results, pool = [], [], [], {}
    for s in sessions:
        commit = hashlib.sha1(s['task'].encode()).hexdigest()
        calls += session_calls(s['task'], s['sample'], s['steps'], s['system'], s['params'], s['pace'])
        rows.append({'task': s['task'], 'sample': s['sample'], 'repo': s['repo'], 'base_commit': commit,
                     'resolved': s['resolved'], 'skipped': None, 'seconds': 30.0 + s['pace'] * len(s['steps'])})
        results.append({'instance_id': s['task'], 'repo': s['repo'], 'resolved': s['resolved']})
        pool[s['task']] = {'instance_id': s['task'], 'repo': s['repo'], 'base_commit': commit, 'license': 'MIT'}
    lines = lambda items: ''.join(json.dumps(i) + '\n' for i in items)  # noqa: E731
    (arm / 'calls.jsonl').write_text(lines(calls))
    (arm / 'sessions.jsonl').write_text(lines(rows))
    (arm / 'results' / 's0' / 'task_results.jsonl').write_text(lines(results))
    (tmp_path / 'pool.jsonl').write_text(lines(pool.values()))
    char_tokenizer(TEMPLATE + '�').save(str(tmp_path / 'tok.json'))


def build(tmp_path, *extra):
    return ts.main(['build', '--run', str(tmp_path / 'run'), '--arm', 'gemma', '--set', 'unit',
                    '--template', str(TEMPLATE_PATH), '--tokenizer', str(tmp_path / 'tok.json'),
                    '--budget-tokens', '2000', '--max-thought', '1000', '--pool', str(tmp_path / 'pool.jsonl'),
                    '--data-dir', str(tmp_path / 'data'), '--record-dir', str(tmp_path / 'record'), *extra])


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_each_filter_removes_its_session_and_is_counted(tmp_path, capsys):
    write_run(tmp_path, [
        spec('ok__clean-1'),
        spec('no__verdict-1', resolved=False),
        spec('net__work-1', steps=[('Install it.', 'run_command', {'command': 'pip install x'})]),
        spec('pallets__click-1'),
        spec('pkg__path-1', steps=[('Read rich.', 'read_file', {'filepath': '/workspace/rich/console.py'})]),
        spec('ctl__text-1', steps=[('Odd � bytes.', 'run_command', {'command': 'ls'})]),
        spec('long__thought-1', steps=[(LONG_THOUGHT * 2, 'run_command', {'command': 'ls'})]),
        spec('big__budget-1', steps=[(LONG_THOUGHT, 'run_command', {'command': f'ls {i}'}) for i in range(3)]),
    ])
    assert build(tmp_path) == 0
    record = json.loads((tmp_path / 'record' / 'unit.select.json').read_text())
    removed = {k: v for k, v in record['counts'].items() if v}
    assert removed == {'not-verified': 1, 'network': 1, 'repo': 1, 'package-path': 1, 'control-text': 1,
                       'thought': 1, 'budget': 1}
    assert list(record['counts']) == list(ts.REASONS)
    assert [r['instance_id'] for r in read_lines(tmp_path / 'data' / 'unit' / 'rows.jsonl')] == ['ok__clean-1']
    printed = capsys.readouterr().out
    assert 'not-verified 1' in printed and 'window 0' in printed and 'kept 1 sessions' in printed


def entry(i, task, repo, generated, calls=10):
    return {'id': f'run/gemma/{task}/s{i}', 'task': task, 'repo': repo,
            'facts': {'generated': generated, 'agent_calls': calls}}


def test_caps_keep_the_shortest_per_task_and_per_repository():
    one_task = [entry(i, 'a__one-1', 'a/one', generated) for i, generated in enumerate([50, 10, 40, 30, 10])]
    one_task[1]['facts']['agent_calls'] = 12
    one_repo = [entry(0, f'b__repo-{i}', 'B/Repo' if i % 2 else 'b/repo', 100 + (i * 7) % 20) for i in range(20)]
    kept = ts.apply_caps(one_task + one_repo, per_task=2, per_repo=16)
    # Equal generated parts: fewer calls first.
    assert [e['facts']['generated'] for e in kept if e['task'] == 'a__one-1'] == [10, 10]
    assert [e['id'] for e in kept if e['task'] == 'a__one-1'] == ['run/gemma/a__one-1/s4', 'run/gemma/a__one-1/s1']
    repo = [e for e in kept if e['repo'].lower() == 'b/repo']
    assert len(repo) == 16
    longest = max(e['facts']['generated'] for e in repo)
    assert all(e['facts']['generated'] >= longest for e in one_repo if e not in repo)


def test_heldout_takes_whole_repositories():
    sizes = [1, 2, 3, 5, 8, 13, 1, 1, 2, 4, 6, 9, 16, 3, 2]
    kept = [entry(j, f'o{i}__p{i}-{j}', f'O{i}/P{i}' if j % 2 else f'o{i}/p{i}', j)
            for i, size in enumerate(sizes) for j in range(size)]
    for seed in range(5):
        train, held = ts.split_heldout(kept, 0.2, seed)
        assert held and len(train) + len(held) == len(kept)
        assert not {e['repo'].lower() for e in train} & {e['repo'].lower() for e in held}
        assert abs(len(held) - 0.2 * len(kept)) <= max(sizes)
        assert ts.split_heldout(kept, 0.2, seed) == (train, held)
    assert ts.split_heldout(kept, 0.0, 0) == (kept, [])


def test_rows_file_passes_the_exclusion_check(tmp_path, monkeypatch, capsys):
    write_run(tmp_path, [spec('ok__clean-1'), spec('ok__other-2'), spec('pallets__click-1')])
    assert build(tmp_path) == 0
    rows = tmp_path / 'data' / 'unit' / 'rows.jsonl'
    assert {r['instance_id'] for r in read_lines(rows)} == {'ok__clean-1', 'ok__other-2'}
    assert all(set(r) == {'instance_id', 'repo', 'base_commit', 'license', 'paths'} for r in read_lines(rows))
    te.cmd_check(argparse.Namespace(rows=rows))
    assert ', 0 blocked' in capsys.readouterr().out
    # A filter that lets everything through: the check before writing still refuses the blocked repository.
    monkeypatch.setattr(ts, 'source_reason', lambda facts, row, blocks: None)
    write_run(tmp_path / 'again', [spec('ok__clean-1'), spec('pallets__click-1')])
    assert build(tmp_path / 'again') == 1
    assert 'pallets__click-1: repo' in capsys.readouterr().out
    assert not (tmp_path / 'again' / 'data').exists() and not (tmp_path / 'again' / 'record').exists()


def test_small_model_variant_refuses_another_frame(tmp_path, capsys):
    write_run(tmp_path, [spec('ok__clean-1')])
    first = read_lines(tmp_path / 'run' / 'output' / 'gemma' / 'calls.jsonl')[0]
    same = {'messages': first['messages'], 'tools': TOOLS, 'params': PARAMS}
    (tmp_path / 'same.json').write_text(json.dumps(same))
    assert build(tmp_path, '--entry-request', str(tmp_path / 'same.json')) == 0
    other = {**same, 'messages': [{'role': 'system', 'content': 'You fix small bugs.'}, *same['messages'][1:]]}
    (tmp_path / 'other.json').write_text(json.dumps(other))
    assert ts.same_frame(other, ts.load_sessions(tmp_path / 'run', 'gemma')[0])
    capsys.readouterr()
    assert build(tmp_path, '--set', 'other', '--entry-request', str(tmp_path / 'other.json')) == 1
    assert 'system text' in capsys.readouterr().out
    assert not (tmp_path / 'data' / 'other').exists()
    fewer = {**same, 'tools': TOOLS[:1]}
    assert any('read_file' in d for d in ts.same_frame(fewer, ts.load_sessions(tmp_path / 'run', 'gemma')[0]))


def window_texts(tmp_path, set_name, part='train'):
    tok = tr.load_tokenizer(str(tmp_path / 'tok.json'))
    return [''.join(tok.id_to_token(i) for i in row['input_ids'])
            for row in read_lines(tmp_path / 'data' / set_name / f'{part}.jsonl')]


def test_dropped_thoughts_remove_thought_text_from_every_window(tmp_path):
    thoughts = ['Look first.', 'Read it.', 'Check twice.']
    steps = [(t, 'run_command', {'command': f'ls {i}'}) for i, t in enumerate(thoughts)]
    write_run(tmp_path, [spec('ok__clean-1', steps=steps), spec('ok__other-2', steps=steps[:2])])
    assert build(tmp_path, '--set', 'kept') == 0
    assert all(any(t in text for text in window_texts(tmp_path, 'kept')) for t in thoughts)
    assert build(tmp_path, '--set', 'dropped', '--thoughts', 'drop') == 0
    texts = window_texts(tmp_path, 'dropped')
    assert len(texts) >= 2 and not any(t in text for text in texts for t in thoughts)


def test_broken_arguments_and_budget_cut_thoughts_are_dropped(tmp_path):
    rows = session_calls('ok__clean-1', 0, [('Read it.', 'read_file', {'filepath': 'a.py', 'end_line"': 9})])
    session = tr.from_teacher_calls(ts.kt.session_requests(rows), {TOOLS_SHA: TOOLS})
    with pytest.raises(tr.RenderError, match='end_line'):
        ts.check_arguments(session)
    facts = {'resolved': True, 'repo': 'ok/clean', 'base_commit': 'f' * 40, 'commands': [], 'paths': [],
             'render_error': None, 'control_text': False,
             'agent_calls': 3, 'longest_thought': 1020, 'generated': 1500, 'longest_window': 4000}
    row = {'instance_id': 'ok__clean-1', 'repo': 'ok/clean', 'base_commit': 'f' * 40, 'license': 'MIT'}
    limits = {'max_calls': 40, 'max_thought': 1024, 'budget_tokens': 2000, 'max_window': 32768}
    # A thought that ends at the thinking budget was cut there, so its closing marker was forced.
    assert ts.reject_reason(facts, row, BLOCKS, limits) == 'thought'
    assert ts.reject_reason({**facts, 'longest_thought': 900}, row, BLOCKS, limits) is None
    # With thoughts dropped no thought is trained, so its length does not count.
    assert ts.reject_reason({**facts, 'longest_thought': 5000}, row, BLOCKS, {**limits, 'max_thought': None}) is None
    assert ts.reject_reason({**facts, 'render_error': 'call 0: x'}, row, BLOCKS, limits) == 'irregular'


def rewrite(path, change):
    rows = change(read_lines(path))
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))


def blocked_in_windows(tmp_path, set_name, text):
    return any(text in t for part in ('train', 'heldout') for t in window_texts(tmp_path, set_name, part))


def unrecorded_run(tmp_path):
    """The kernel answered call 1 but could not record it: call 2's delta is taken against call 0's request."""
    steps = [('Look.', 'run_command', {'command': 'ls'}),
             ('Peek.', 'read_file', {'filepath': '/workspace/rich/core.py'}),
             ('Done.', 'run_command', {'command': 'ls -la'})]
    write_run(tmp_path, [spec('ok__clean-1'), spec('ok__hidden-2', steps=steps)])
    arm = tmp_path / 'run' / 'output' / 'gemma'

    def drop_middle(rows):
        clean = [r for r in rows if r['task'] == 'ok__clean-1']
        hidden = [r for r in rows if r['task'] == 'ok__hidden-2']
        full = ts.dk.rebuild_requests(hidden)
        delta = ts.dk.request_delta(full[0], full[2])
        return clean + [hidden[0], {**hidden[2], **delta}]

    rewrite(arm / 'calls.jsonl', drop_middle)
    (arm / 'unrecorded.jsonl').write_text(json.dumps({'task': 'ok__hidden-2', 'sample': 0, 'call': 1, 'dollars': 0.01,
                                                      'cost_source': 'router', 'error': 'OSError'}) + '\n')


@pytest.mark.parametrize('fences', ['both', 'history-only', 'unrecorded-only'])
def test_an_unrecorded_call_never_reaches_a_window(tmp_path, monkeypatch, fences):
    unrecorded_run(tmp_path)
    if fences == 'history-only':
        monkeypatch.setattr(ts, 'unrecorded_counts', lambda arm_dir: ts.Counter())
    if fences == 'unrecorded-only':
        monkeypatch.setattr(ts, 'history_tool_calls', lambda session: [])
    assert build(tmp_path, '--heldout-share', '0') == 0
    assert [r['instance_id'] for r in read_lines(tmp_path / 'data' / 'unit' / 'rows.jsonl')] == ['ok__clean-1']
    assert not blocked_in_windows(tmp_path, 'unit', 'rich/core.py')
    counts = json.loads((tmp_path / 'record' / 'unit.select.json').read_text())['counts']
    expected = 'irregular' if fences == 'unrecorded-only' else 'package-path'
    assert {k: v for k, v in counts.items() if v} == {expected: 1}


def test_without_both_fences_the_unrecorded_call_is_trained(tmp_path, monkeypatch):
    # Pins that the fixture reproduces the gap the two fences close.
    unrecorded_run(tmp_path)
    monkeypatch.setattr(ts, 'unrecorded_counts', lambda arm_dir: ts.Counter())
    monkeypatch.setattr(ts, 'history_tool_calls', lambda session: [])
    assert build(tmp_path, '--heldout-share', '0') == 0
    assert blocked_in_windows(tmp_path, 'unit', 'rich/core.py')


def test_a_session_that_disagrees_with_its_pool_row_is_dropped(tmp_path, capsys):
    write_run(tmp_path, [spec('ok__clean-1'), spec('ok__repo-2'), spec('ok__commit-3'), spec('ok__case-4')])

    def disagree(rows):
        for r in rows:
            if r['task'] == 'ok__repo-2':
                r['repo'] = 'tiangolo/fastapi'
            if r['task'] == 'ok__commit-3':
                r['base_commit'] = '0' * 40
            if r['task'] == 'ok__case-4':
                r['repo'] = r['repo'].upper()
        return rows

    rewrite(tmp_path / 'run' / 'output' / 'gemma' / 'sessions.jsonl', disagree)
    assert build(tmp_path, '--heldout-share', '0') == 0
    counts = json.loads((tmp_path / 'record' / 'unit.select.json').read_text())['counts']
    assert {k: v for k, v in counts.items() if v} == {'source-mismatch': 2}
    assert ts.REASONS.index('source-mismatch') == ts.REASONS.index('network') + 1
    assert ts.REASONS.index('source-mismatch') + 1 == ts.REASONS.index('no-repo')
    assert {r['instance_id'] for r in read_lines(tmp_path / 'data' / 'unit' / 'rows.jsonl')} == {'ok__clean-1',
                                                                                                'ok__case-4'}
    assert 'tiangolo/fastapi' not in (tmp_path / 'data' / 'unit' / 'train.jsonl').read_text()
    assert 'source-mismatch 2' in capsys.readouterr().out


def test_entry_request_refuses_another_thinking_mode(tmp_path, capsys):
    write_run(tmp_path, [spec('ok__clean-1')])
    first = read_lines(tmp_path / 'run' / 'output' / 'gemma' / 'calls.jsonl')[0]
    off = {'extra_body': {'chat_template_kwargs': {'enable_thinking': False}}}
    for name, params in (('on', PARAMS), ('off', off)):
        (tmp_path / f'{name}.json').write_text(json.dumps({'messages': first['messages'], 'tools': TOOLS,
                                                           'params': params}))
    capsys.readouterr()
    assert build(tmp_path, '--set', 'a', '--entry-request', str(tmp_path / 'on.json'), '--thoughts', 'drop') == 1
    printed = capsys.readouterr().out
    assert 'thinking on' in printed and '--thoughts drop' in printed and 'thinking off' in printed
    assert build(tmp_path, '--set', 'b', '--entry-request', str(tmp_path / 'off.json')) == 1
    printed = capsys.readouterr().out
    assert 'thinking off' in printed and '--thoughts keep' in printed and 'thinking on' in printed
    assert not (tmp_path / 'data').exists()
    assert build(tmp_path, '--set', 'c', '--entry-request', str(tmp_path / 'off.json'), '--thoughts', 'drop') == 0
    assert build(tmp_path, '--set', 'd', '--entry-request', str(tmp_path / 'on.json')) == 0


def test_a_session_read_twice_refuses_the_build(tmp_path, capsys):
    write_run(tmp_path, [spec('ok__clean-1')])
    assert build(tmp_path, '--run', str(tmp_path / 'run' / 'output'), '--arm', 'gemma') == 1
    assert 'unit-run/gemma/ok__clean-1/s0' in capsys.readouterr().out
    assert not (tmp_path / 'data').exists() and not (tmp_path / 'record').exists()


def test_a_session_with_no_agent_request_does_not_block_the_frame_check(tmp_path):
    write_run(tmp_path, [spec('ok__clean-1'), spec('ok__failed-2', steps=[], resolved=False)])
    first = read_lines(tmp_path / 'run' / 'output' / 'gemma' / 'calls.jsonl')[0]
    (tmp_path / 'same.json').write_text(json.dumps({'messages': first['messages'], 'tools': TOOLS, 'params': PARAMS}))
    assert build(tmp_path, '--entry-request', str(tmp_path / 'same.json')) == 0
    counts = json.loads((tmp_path / 'record' / 'unit.select.json').read_text())['counts']
    assert {k: v for k, v in counts.items() if v} == {'not-verified': 1}


def test_dropped_thoughts_are_not_read_for_control_text(tmp_path):
    write_run(tmp_path, [spec('ctl__text-1', steps=[('Odd � bytes.', 'run_command', {'command': 'ls'})]),
                         spec('ctl__said-2', steps=[('Fine.', 'run_command', {'command': 'ls �'})])])
    assert build(tmp_path, '--thoughts', 'drop', '--heldout-share', '0') == 0
    counts = json.loads((tmp_path / 'record' / 'unit.select.json').read_text())['counts']
    assert {k: v for k, v in counts.items() if v} == {'control-text': 1}
    assert [r['instance_id'] for r in read_lines(tmp_path / 'data' / 'unit' / 'rows.jsonl')] == ['ctl__text-1']


def test_a_template_error_counts_the_session_as_irregular(tmp_path):
    write_run(tmp_path, [spec('ok__clean-1'), spec('ok__boom-2')])
    template = tmp_path / 'raising.jinja'
    template.write_text("{%- if 'boom' in (messages | string) -%}{{- raise_exception('boom') -}}{%- endif -%}"
                        + TEMPLATE)
    assert build(tmp_path, '--template', str(template), '--heldout-share', '0') == 0
    counts = json.loads((tmp_path / 'record' / 'unit.select.json').read_text())['counts']
    assert {k: v for k, v in counts.items() if v} == {'irregular': 1}
    assert [r['instance_id'] for r in read_lines(tmp_path / 'data' / 'unit' / 'rows.jsonl')] == ['ok__clean-1']


def test_the_written_files_hold_whole_repositories(tmp_path):
    write_run(tmp_path, [spec(f'o{i}__p{i}-{j}', repo=f'O{i}/P{i}' if j % 2 else f'o{i}/p{i}')
                         for i in range(8) for j in range(1 + i % 3)])
    assert build(tmp_path, '--heldout-share', '0.3', '--per-task', '2', '--per-repo', '16') == 0
    windows = {part: read_lines(tmp_path / 'data' / 'unit' / f'{part}.jsonl') for part in ('train', 'heldout')}
    assert windows['train'] and windows['heldout']
    repos = {part: {w['repo'].lower() for w in rows} for part, rows in windows.items()}
    assert not repos['train'] & repos['heldout']
    sessions = {part: {w['session'] for w in rows} for part, rows in windows.items()}
    provenance = read_lines(tmp_path / 'record' / 'unit.provenance.jsonl')
    assert {p['set'] for p in provenance} == {'train', 'heldout'}
    for p in provenance:
        other = 'heldout' if p['set'] == 'train' else 'train'
        assert p['session'] in sessions[p['set']] and p['session'] not in sessions[other]


SAID = [('Look first.', 'run_command', {'command': 'ls'}, 'I list the files.'),
        ('Read it.', 'read_file', {'filepath': 'a.py'}, 'Now a.py.')]


def test_strip_keeps_a_session_with_text_beside_calls_and_counts_what_it_removed(tmp_path, capsys):
    write_run(tmp_path, [spec('ok__clean-1'), spec('ok__said-2', steps=SAID)])
    assert build(tmp_path, '--heldout-share', '0') == 0
    record = json.loads((tmp_path / 'record' / 'unit.select.json').read_text())
    assert record['beside_text'] == 'refuse' and {k: v for k, v in record['counts'].items() if v} == {'irregular': 1}
    capsys.readouterr()
    assert build(tmp_path, '--set', 'strip', '--heldout-share', '0', '--beside-text', 'strip') == 0
    record = json.loads((tmp_path / 'record' / 'strip.select.json').read_text())
    assert record['beside_text'] == 'strip' and not any(record['counts'].values())
    assert record['stripped'] == {'sessions': 1, 'answers': 2, 'characters': len('I list the files.Now a.py.')}
    provenance = read_lines(tmp_path / 'record' / 'strip.provenance.jsonl')
    assert {p['row_id']: p['stripped_answers'] for p in provenance} == {'ok__clean-1': 0, 'ok__said-2': 2}
    assert 'stripped 2 answers (26 characters) in 1 kept sessions' in capsys.readouterr().out
    assert not blocked_in_windows(tmp_path, 'strip', 'I list') and not blocked_in_windows(tmp_path, 'strip', 'Now a')
    # The windows are those of the same session recorded without the text.
    write_run(tmp_path / 'twin', [spec('ok__clean-1'), spec('ok__said-2')])
    assert build(tmp_path / 'twin', '--set', 'strip', '--heldout-share', '0') == 0
    assert ((tmp_path / 'data' / 'strip' / 'train.jsonl').read_text()
            == (tmp_path / 'twin' / 'data' / 'strip' / 'train.jsonl').read_text())


def test_control_markup_drops_a_session_only_in_text_that_is_trained(tmp_path):
    write_run(tmp_path, [
        spec('ctl__beside-1', steps=[('Look.', 'run_command', {'command': 'ls'}, 'Odd <|turn> text.'), CLEAN[1]]),
        spec('ctl__answer-2', steps=[CLEAN[0], ('', None, None, 'Done <|turn> now.')]),
        spec('ctl__args-3', steps=[('Look.', 'run_command', {'command': 'ls �'}, 'Listing.')]),
    ])
    assert build(tmp_path, '--beside-text', 'strip', '--heldout-share', '0') == 0
    counts = json.loads((tmp_path / 'record' / 'unit.select.json').read_text())['counts']
    # The text answer is refused by the render before the control-text filter reads it.
    assert {k: v for k, v in counts.items() if v} == {'irregular': 1, 'control-text': 1}
    assert [r['instance_id'] for r in read_lines(tmp_path / 'data' / 'unit' / 'rows.jsonl')] == ['ctl__beside-1']
    sessions = {s['task']: s for s in ts.load_sessions(tmp_path / 'run', 'gemma')}
    tok = tr.load_tokenizer(str(tmp_path / 'tok.json'))

    def control(task, beside):
        return ts.session_facts(sessions[task], None, tok, beside=beside)['control_text']

    assert control('ctl__beside-1', 'refuse') and not control('ctl__beside-1', 'strip')
    assert control('ctl__answer-2', 'strip') and control('ctl__args-3', 'strip')


# Self-distillation: the base model's own served sessions, per-call skip rules, session drops, order and caps.

SD_TOOLS = TOOLS + [
    {'type': 'function', 'function': {'name': 'edit_file', 'description': 'Edit a file.', 'parameters': {
        'type': 'object', 'properties': {'filepath': {'type': 'string'}, 'old_string': {'type': 'string'},
                                         'new_string': {'type': 'string'}, 'allow_multiple': {'type': 'boolean'}},
        'required': ['filepath', 'old_string', 'new_string']}}},
    {'type': 'function', 'function': {'name': 'write_file', 'description': 'Write a file.', 'parameters': {
        'type': 'object', 'properties': {'filepath': {'type': 'string'}, 'content': {'type': 'string'}},
        'required': ['filepath', 'content']}}},
    {'type': 'function', 'function': {'name': 'submit_patch', 'description': 'Submit.',
                                      'parameters': {'type': 'object', 'properties': {}}}}]
OK_EDIT = '{"status": "ok", "filepath": "pkg/a.py"}'
LOOK = ('Look.', 'run_command', {'command': 'ls'})
READ = ('Read.', 'read_file', {'filepath': 'pkg/a.py'})
EDIT = ('Fix.', 'edit_file', {'filepath': 'pkg/a.py', 'old_string': 'x = 1', 'new_string': 'x = 2'}, '', OK_EDIT)
TEST = ('Test.', 'run_command', {'command': 'cd /workspace && timeout 60 python -m pytest -q tests'})
SUBMIT = ('Submit.', 'submit_patch', {})
DONE = ('It all worked.', None, None, 'Fixed it.')
GOOD = [LOOK, READ, EDIT, TEST, SUBMIT, DONE]


def rejected(form):
    result = ('{"error": "Invoking `edit_file()` failed"}' if form == 'error'
              else '{"status": "error", "error_type": "ToolError", "error_message": "old_string not found"}')
    return ('Try.', 'edit_file', {'filepath': 'pkg/a.py', 'old_string': 'y', 'new_string': 'z'}, '', result)


def sd_session(steps, task='ok__clean-1', params=PARAMS):
    rows = session_calls(task, 0, steps, params=params)
    return {'id': f'run/served-g31base/{task}/s0', 'task': task, 'calls': ts.kt.session_requests(rows),
            'session': tr.from_teacher_calls(ts.kt.session_requests(rows), {TOOLS_SHA: SD_TOOLS})}


def test_each_call_rule_names_the_calls_it_skips():
    escaped = ('Fix.', 'edit_file', {'filepath': 'pkg/a.py', 'old_string': 'x = 1', 'new_string': 's = \\"q\\"'},
               '', OK_EDIT)
    malformed = ('Read.', 'read_file', {'filepath': 'a.py', 'end_line"': 9})
    markup = ('', None, None, '<|tool_call>call:submit_patch{}<tool_call|>')
    steps = [LOOK, malformed, READ, escaped, rejected('error'), EDIT, READ, TEST, SUBMIT, rejected('status'),
             SUBMIT, markup, DONE]
    assert ts.skip_calls(sd_session(steps)) == {
        1: 'malformed', 3: 'typed-escape', 4: 'rejected-edit', 6: 'after-last-edit', 9: 'rejected-edit',
        10: 'after-last-edit', 11: 'markup-answer', 12: 'text-answer'}


def test_the_last_source_edit_ignores_test_files_and_rejected_edits():
    test_edit = ('Pin.', 'edit_file', {'filepath': 'tests/test_a.py', 'old_string': 'a', 'new_string': 'b'}, '',
                 OK_EDIT)
    steps = [LOOK, EDIT, READ, test_edit, rejected('status'), TEST, LOOK, SUBMIT]
    assert ts.skip_calls(sd_session(steps)) == {2: 'after-last-edit', 3: 'after-last-edit', 4: 'rejected-edit',
                                                6: 'after-last-edit'}
    # Without a source edit nothing marks where the fix ends, so the rule keeps every call.
    assert ts.skip_calls(sd_session([LOOK, READ, TEST, SUBMIT])) == {}


def test_a_write_with_typed_escapes_is_skipped_and_one_without_is_kept():
    plain = ('Write.', 'write_file', {'filepath': 'pkg/b.py', 'content': 'x = "q"\n'}, '', OK_EDIT)
    typed = ('Write.', 'write_file', {'filepath': 'pkg/b.py', 'content': 'x = \\"q\\"\n'}, '', OK_EDIT)
    repaired = ('Fix.', 'edit_file', {'filepath': 'pkg/a.py', 'old_string': 'x = \\"q\\"', 'new_string': 'x = \\"r\\"'},
                '', OK_EDIT)
    assert ts.skip_calls(sd_session([plain, typed, repaired, SUBMIT])) == {1: 'typed-escape'}


def sd_entry(tmp_path, system=SYSTEM):
    first = read_lines(tmp_path / 'run' / 'output' / 'served-g31base' / 'calls.jsonl')[0]
    messages = [{'role': 'system', 'content': system}, *first['messages'][1:]]
    (tmp_path / 'entry.json').write_text(json.dumps({'messages': messages, 'tools': SD_TOOLS, 'params': PARAMS}))
    return tmp_path / 'entry.json'


def write_sd_run(tmp_path, sessions, val=('far__away-9', 'far/away')):
    write_run(tmp_path, sessions, arm_name='served-g31base', tools=SD_TOOLS)
    task, repo = val
    with (tmp_path / 'pool.jsonl').open('a') as f:
        f.write(json.dumps({'instance_id': task, 'repo': repo, 'base_commit': '0' * 40, 'license': 'MIT'}) + '\n')
    (tmp_path / 'val.txt').write_text(task + '\n')


def sd_build(tmp_path, *extra, entry=None):
    return ts.main(['build', '--served', str(tmp_path / 'run'), '--set', 'sd', '--self-distill',
                    '--template', str(TEMPLATE_PATH), '--tokenizer', str(tmp_path / 'tok.json'),
                    '--budget-tokens', '4000', '--max-thought', '1000', '--pool', str(tmp_path / 'pool.jsonl'),
                    '--entry-request', str(entry or sd_entry(tmp_path)), '--bench-val', str(tmp_path / 'val.txt'),
                    '--per-task', '2', '--per-repo', '4', '--heldout-share', '0',
                    '--data-dir', str(tmp_path / 'data'), '--record-dir', str(tmp_path / 'record'), *extra])


def sd_record(tmp_path, name='sd'):
    return json.loads((tmp_path / 'record' / f'{name}.select.json').read_text())


def test_a_session_ending_in_a_text_answer_is_kept_without_training_that_answer(tmp_path, capsys):
    write_sd_run(tmp_path, [spec('ok__clean-1', steps=GOOD)])
    # Round 1's rule refuses the session for the text answer's thought.
    assert ts.main(['build', '--served', str(tmp_path / 'run'), '--set', 'r1', '--template', str(TEMPLATE_PATH),
                    '--tokenizer', str(tmp_path / 'tok.json'), '--budget-tokens', '4000', '--max-thought', '1000',
                    '--pool', str(tmp_path / 'pool.jsonl'), '--heldout-share', '0',
                    '--data-dir', str(tmp_path / 'data'), '--record-dir', str(tmp_path / 'record')]) == 0
    assert sd_record(tmp_path, 'r1')['counts']['irregular'] == 1
    capsys.readouterr()
    assert sd_build(tmp_path) == 0
    record = sd_record(tmp_path)
    assert record['all']['sessions'] == 1 and not any(record['counts'].values())
    assert record['skipped'] == {'text-answer': {'sessions': 1, 'calls': 1}}
    (text,) = window_texts(tmp_path, 'sd')
    assert 'Submit.' in text and 'Fixed it.' not in text
    printed = capsys.readouterr().out
    assert any(line.split()[:3] == ['text-answer', '1', '1'] for line in printed.splitlines())


def test_the_three_session_drops(tmp_path):
    loop = 'Check the value.\n' + 'Wait, check again.\n' * 8
    own_budget = {'extra_body': {'chat_template_kwargs': {'enable_thinking': True}, 'thinking_token_budget': 600}}
    write_sd_run(tmp_path, [
        spec('ok__clean-1', steps=GOOD, params=own_budget),
        spec('ok__loop-2', steps=[(loop, 'run_command', {'command': 'ls'}), EDIT, SUBMIT], params=own_budget),
        spec('ok__twice-3', steps=[LOOK, rejected('error'), rejected('status'), EDIT, SUBMIT], params=own_budget),
        spec('ok__once-4', steps=[LOOK, rejected('error'), EDIT, SUBMIT], params=own_budget),
        spec('ok__cut-5', steps=[('Think. ' * 100, 'run_command', {'command': 'ls'}), EDIT, SUBMIT], params=own_budget),
    ])
    # The entry is sampled at the same budget; a session at another budget is dropped as 'sampling' first.
    entry = sd_entry(tmp_path)
    entry.write_text(json.dumps({**json.loads(entry.read_text()), 'params': own_budget}))
    assert sd_build(tmp_path, entry=entry) == 0
    counts = sd_record(tmp_path)['counts']
    assert {k: v for k, v in counts.items() if v} == {'looped': 1, 'rejected-edits': 1, 'thought': 1}
    assert {r['instance_id'] for r in read_lines(tmp_path / 'data' / 'sd' / 'rows.jsonl')} == {'ok__clean-1',
                                                                                            'ok__once-4'}


def test_a_thought_cut_at_its_own_budget_is_judged_by_that_budget():
    own = {'extra_body': {'chat_template_kwargs': {'enable_thinking': True}, 'thinking_token_budget': 600}}
    tok = char_tokenizer(TEMPLATE)
    step = [('Think. ' * 100, 'run_command', {'command': 'ls'})]

    def facts(params):
        session = {**sd_session(step, params=params), 'resolved': True, 'repo': 'a/b', 'base_commit': None}
        return ts.session_facts(session, None, tok, max_thought=1000)

    assert facts(own)['cut_thoughts'] == 1 and facts(PARAMS)['cut_thoughts'] == 0


def test_own_ending_first_then_fastest_and_caps_by_project():
    def e(i, task, repo, submitted, seconds):
        return {'id': f'r/{task}/s{i}', 'task': task, 'repo': repo,
                'facts': {'generated': 1, 'agent_calls': 1, 'submitted': submitted, 'agent_seconds': seconds}}

    kept = [e(0, 'a__t-1', 'a/t', False, 50), e(1, 'a__t-1', 'a/t', True, 200), e(2, 'a__t-1', 'a/t', True, 120),
            e(3, 'a__t-1', 'a/t', True, 90)]
    out = ts.apply_caps(kept, 2, 4, key=ts.sd_order, project=ts.project_of)
    assert [x['id'] for x in out] == ['r/a__t-1/s3', 'r/a__t-1/s2']
    merged = [e(i, f'p__fs-{i}', 'jmcgeheeiv/pyfakefs' if i % 2 else 'pytest-dev/pyfakefs', True, i) for i in range(6)]
    assert len(ts.apply_caps(merged, 2, 4, key=ts.sd_order, project=ts.project_of)) == 4
    assert len(ts.apply_caps(merged, 2, 4)) == 6


def test_heldout_keeps_a_renamed_project_whole():
    def e(i, repo):
        return {'id': f'r/{i}', 'task': f't-{i}', 'repo': repo, 'facts': {}}
    kept = [e(i, 'jmcgeheeiv/pyfakefs' if i % 2 else 'pytest-dev/pyfakefs') for i in range(4)]
    kept += [e(10 + i, f'o{i}/p{i}') for i in range(12)]
    for seed in range(20):
        train, held = ts.split_heldout(kept, 0.3, seed, project=ts.project_of)
        projects = lambda part: {ts.project_of(x['repo']) for x in part}  # noqa: E731
        assert not projects(train) & projects(held)


def test_a_bench_val_project_refuses_the_build(tmp_path, capsys):
    write_sd_run(tmp_path, [spec('ok__clean-1', steps=GOOD), spec('jmcgeheeiv__pyfakefs-7', steps=GOOD,
                                                                   resolved=False)],
                 val=('pytest-dev__pyfakefs-9', 'pytest-dev/pyfakefs'))
    assert sd_build(tmp_path) == 1
    assert 'jmcgeheeiv__pyfakefs-7' in capsys.readouterr().out
    assert not (tmp_path / 'data').exists() and not (tmp_path / 'record').exists()


def test_self_distill_needs_an_entry_request_and_drops_another_frame(tmp_path, capsys):
    issue = '\n# Issue\n\n'
    tail = '\n\n\n\nYou are an agent. Your internal name is "coder".'
    write_sd_run(tmp_path, [spec('ok__clean-1', steps=GOOD, system=f'You fix bugs.{issue}First bug.{tail}'),
                            spec('ok__other-2', steps=GOOD, system=f'You fix bugs.{issue}Second bug.{tail}'),
                            spec('ok__edit-3', steps=GOOD, system=f'You fix bugs fast.{issue}Third bug.{tail}'),
                            spec('ok__tail-4', steps=GOOD, system=f'You fix bugs.{issue}Fourth bug.\n\nBe brief.')])
    entry = sd_entry(tmp_path, system=f'You fix bugs.{issue}Another bug.{tail}')
    with pytest.raises(SystemExit, match='--entry-request'):
        ts.main(['build', '--served', str(tmp_path / 'run'), '--set', 'x', '--self-distill', '--template',
                 str(TEMPLATE_PATH), '--tokenizer', str(tmp_path / 'tok.json'), '--budget-tokens', '4000'])
    assert sd_build(tmp_path, entry=entry) == 0
    assert {k: v for k, v in sd_record(tmp_path)['counts'].items() if v} == {'frame': 2}
    assert {r['instance_id'] for r in read_lines(tmp_path / 'data' / 'sd' / 'rows.jsonl')} == {'ok__clean-1',
                                                                                            'ok__other-2'}


def test_the_served_option_finds_the_served_arm(tmp_path):
    write_sd_run(tmp_path, [spec('ok__clean-1', steps=GOOD)])
    assert ts.served_arm(tmp_path / 'run') == 'served-g31base'
    write_run(tmp_path / 'hosted', [spec('ok__clean-1')])
    with pytest.raises(SystemExit, match='no served arm'):
        ts.served_arm(tmp_path / 'hosted' / 'run')


SAMPLED = {'temperature': 0.2, 'top_p': 0.95, 'top_k': 64.0, 'max_completion_tokens': 5120,
           'extra_body': {'chat_template_kwargs': {'enable_thinking': True}, 'thinking_token_budget': 2048,
                          'top_k': 64.0}}


def test_a_session_sampled_under_other_settings_is_dropped_and_counted(tmp_path, capsys):
    other = lambda **change: {**SAMPLED, **change}  # noqa: E731
    budget = {**SAMPLED, 'extra_body': {**SAMPLED['extra_body'], 'thinking_token_budget': 1024}}
    write_sd_run(tmp_path, [spec('ok__same-1', steps=GOOD, params=SAMPLED),
                            spec('ok__hot-2', steps=GOOD, params=other(temperature=0.6)),
                            spec('ok__budget-3', steps=GOOD, params=budget),
                            spec('ok__long-4', steps=GOOD, params=other(max_completion_tokens=8192)),
                            spec('ok__lost-5', steps=GOOD, params=other(temperature=0.6), resolved=False)])
    entry = sd_entry(tmp_path)
    request = json.loads(entry.read_text())
    entry.write_text(json.dumps({**request, 'params': SAMPLED}))
    assert sd_build(tmp_path, entry=entry) == 0
    # Only resolved sessions are read for their frame, as for the system text.
    assert {k: v for k, v in sd_record(tmp_path)['counts'].items() if v} == {'sampling': 3, 'not-verified': 1}
    assert [r['instance_id'] for r in read_lines(tmp_path / 'data' / 'sd' / 'rows.jsonl')] == ['ok__same-1']
    session = {**sd_session(GOOD, params=budget)}
    assert ts.sampling_differences({'params': SAMPLED}, session) == [
        'extra_body.thinking_token_budget 1024 where the entry sends 2048']
    assert ts.sampling_differences({'params': SAMPLED}, sd_session(GOOD, params={**SAMPLED, 'top_k': 64})) == []


def test_targets_are_for_self_distill_only(tmp_path):
    write_run(tmp_path, [spec('ok__clean-1')])
    with pytest.raises(SystemExit, match='--targets'):
        build(tmp_path, '--targets', 'actions')


def pair_rows(tmp_path, name):
    return read_lines(tmp_path / 'data' / 'sd' / name)


def test_both_targets_write_the_same_windows_with_the_thoughts_unlabelled_in_b(tmp_path, capsys):
    write_sd_run(tmp_path, [spec('ok__clean-1', steps=GOOD), spec('ok__other-2', steps=[LOOK, EDIT, TEST, SUBMIT])])
    decoding_tokenizer(tmp_path)
    assert sd_build(tmp_path, '--targets', 'both') == 0
    a, b = pair_rows(tmp_path, 'train.jsonl'), pair_rows(tmp_path, 'train_b.jsonl')
    assert [(r['session'], r['window'], r['input_ids']) for r in a] == [(r['session'], r['window'], r['input_ids'])
                                                                        for r in b]
    assert 0 < sum(r['labelled'] for r in b) < sum(r['labelled'] for r in a)
    assert pair_rows(tmp_path, 'heldout_b.jsonl') == [] and pair_rows(tmp_path, 'heldout.jsonl') == []
    printed = capsys.readouterr().out
    assert 'pair train: 2 rows side by side' in printed and 'pair: PASS' in printed
    record = sd_record(tmp_path)
    assert record['targets'] == 'both' and record['pair']['train']['problems'] == []
    assert record['pair']['train']['b_thought'] == 0 and record['pair']['train']['b_edits'] == 2
    # A set built alone with full targets is the A file of the pair, byte for byte.
    first = (tmp_path / 'data' / 'sd' / 'train.jsonl').read_bytes()
    assert ts.main(['build', '--served', str(tmp_path / 'run'), '--set', 'full', '--self-distill',
                    '--template', str(TEMPLATE_PATH), '--tokenizer', str(tmp_path / 'tok.json'),
                    '--budget-tokens', '4000', '--max-thought', '1000', '--pool', str(tmp_path / 'pool.jsonl'),
                    '--entry-request', str(tmp_path / 'entry.json'), '--bench-val', str(tmp_path / 'val.txt'),
                    '--per-task', '2', '--per-repo', '4', '--heldout-share', '0',
                    '--data-dir', str(tmp_path / 'data'), '--record-dir', str(tmp_path / 'record')]) == 0
    assert (tmp_path / 'data' / 'full' / 'train.jsonl').read_bytes() == first


def decoding_tokenizer(tmp_path):
    """The run's character tokenizer, saved again with a decoder that joins its pieces as the served one does."""
    from tokenizers import decoders
    tok = tr.load_tokenizer(str(tmp_path / 'tok.json'))
    tok.decoder = decoders.Fuse()
    tok.save(str(tmp_path / 'tok.json'))
    return tok


def test_the_pair_check_names_each_kind_of_difference(tmp_path):
    write_sd_run(tmp_path, [spec('ok__clean-1', steps=GOOD)])
    tok = decoding_tokenizer(tmp_path)
    assert sd_build(tmp_path, '--targets', 'both') == 0
    a, b = pair_rows(tmp_path, 'train.jsonl'), pair_rows(tmp_path, 'train_b.jsonl')
    clean = ts.pair_check(a, b, tok)
    assert clean['problems'] == [] and clean['a_edits'] == clean['b_edits'] == 1
    assert clean['a_labelled'] - clean['b_labelled'] == clean['a_thought'] > 0 and clean['b_thought'] == 0
    assert ts.pair_check(a, b[:-1] if len(b) > 1 else [], tok)['problems'][0].startswith('A has')
    moved = [{**b[0], 'input_ids': b[0]['input_ids'][:-1] + [b[0]['input_ids'][0]]}] + b[1:]
    assert 'input ids differ' in ts.pair_check(a, moved, tok)['problems'][0]
    # B's labels widened back to A's: the thoughts are labelled again.
    assert any('thought' in p for p in ts.pair_check(a, a, tok)['problems'])
    # The edit call left out of B's labels.
    ids = a[0]['input_ids']
    call_open, call_close = tok.token_to_id('<|tool_call>'), tok.token_to_id('<tool_call|>')
    regions = ts.marker_regions(ids, call_open, call_close)
    edit = next(r for r in regions if 'edit_file' in tok.decode(ids[r[0]:r[1]]))
    narrowed = [[s, e] for s, e in b[0]['spans'] if e <= edit[0] or s >= edit[1]]
    problems = ts.pair_check(a, [{**b[0], 'spans': narrowed}] + b[1:], tok)['problems']
    assert any('source edit' in p for p in problems)


def test_the_pair_command_reads_two_written_files(tmp_path, capsys):
    write_sd_run(tmp_path, [spec('ok__clean-1', steps=GOOD)])
    decoding_tokenizer(tmp_path)
    assert sd_build(tmp_path, '--targets', 'both') == 0
    data = tmp_path / 'data' / 'sd'
    argv = ['pair', '--a', str(data / 'train.jsonl'), '--b', str(data / 'train_b.jsonl'), '--tokenizer',
            str(tmp_path / 'tok.json')]
    capsys.readouterr()
    assert ts.main(argv) == 0
    assert 'pair: PASS' in capsys.readouterr().out
    assert ts.main(['pair', '--a', str(data / 'train.jsonl'), '--b', str(data / 'train.jsonl'), '--tokenizer',
                    str(tmp_path / 'tok.json')]) == 1
    assert 'pair: FAIL' in capsys.readouterr().out
