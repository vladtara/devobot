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


def session_calls(task, sample, steps, system=SYSTEM):
    """Call rows of one session as the teacher kernel writes them: each request as a delta of the one before. A step
    (thought, name, args, text) also writes TEXT; with name None it is a text answer."""
    history = [{'role': 'system', 'content': system}, {'role': 'user', 'content': f'Fix {task}.'}]
    rows, shared = [], 0
    for i, (thought, name, args, *said) in enumerate(steps):
        text = said[0] if said else ''
        calls = [{'name': name, 'arguments': json.dumps(args)}] if name else []
        rows.append({'task': task, 'sample': sample, 'call': i, 'kind': 'agent', 'shared': shared,
                     'messages': history[shared:], 'tools_sha256': TOOLS_SHA, 'params': PARAMS,
                     'response_record': {'reasoning': thought, 'content': text,
                                         'finish_reason': 'tool_calls' if name else 'stop', 'tool_calls': calls}})
        shared = len(history)
        message = {'role': 'assistant', 'reasoning_content': thought}
        if text:
            message['content'] = text
        if name:
            message['tool_calls'] = [{'type': 'function', 'id': f'c{i}',
                                      'function': {'name': name, 'arguments': json.dumps(args)}}]
        history = history + [message] + ([{'role': 'tool', 'tool_call_id': f'c{i}', 'content': 'ok'}] if name else [])
    return rows


def spec(task, repo=None, steps=CLEAN, resolved=True, sample=0, system=SYSTEM):
    return {'task': task, 'repo': repo or task.replace('__', '/').rsplit('-', 1)[0], 'steps': steps,
            'resolved': resolved, 'sample': sample, 'system': system}


def write_run(tmp_path, sessions):
    """A pulled teacher run with one arm, the pool rows of its tasks and a character tokenizer."""
    out = tmp_path / 'run' / 'output'
    arm = out / 'gemma'
    (arm / 'tools').mkdir(parents=True)
    (arm / 'results' / 's0').mkdir(parents=True)
    (out / 'run_meta.json').write_text(json.dumps({'label': 'unit-run', 'run_cfg': {
        'label': 'unit-run', 'arms': [{'name': 'gemma', 'model': 'router/teacher', 'provider': 'host/fp8'}]}}))
    (arm / 'tools' / f'{TOOLS_SHA}.json').write_text(json.dumps(TOOLS))
    calls, rows, results, pool = [], [], [], {}
    for s in sessions:
        commit = hashlib.sha1(s['task'].encode()).hexdigest()
        calls += session_calls(s['task'], s['sample'], s['steps'], s['system'])
        rows.append({'task': s['task'], 'sample': s['sample'], 'repo': s['repo'], 'base_commit': commit,
                     'resolved': s['resolved'], 'skipped': None})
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
