import json
from pathlib import Path

import pytest

import train_render as tr
from train_helpers import char_tokenizer

TEMPLATE = (Path(__file__).parent / 'fixtures' / 'train' / 'chat_template.hf-31b.jinja').read_text()
SERVED = (Path(__file__).parents[1] / 'data' / 'train' / 'templates' / 'gemma-4-31b-it-qat-w4a16-ct.jinja').read_text()
SAVED = sorted(f for f in (Path(__file__).parents[1] / 'results' / 'kaggle').glob('*/output/requests/request_*.json')
               if 'hold' not in str(f) and tr.SAVED_REQUEST.fullmatch(f.name))
PARAMS = {'extra_body': {'chat_template_kwargs': {'enable_thinking': True}}}
TOOLS = [{'type': 'function', 'function': {
    'name': 'run_command', 'description': 'Run a shell command.',
    'parameters': {'type': 'object', 'properties': {'command': {'type': 'string'}}, 'required': ['command']}}}]
SYSTEM = {'role': 'system', 'content': 'You fix bugs.'}
USER = {'role': 'user', 'content': 'Fix the parser.\r\nIt fails on empty input.'}


def call(i, command):
    return {'type': 'function', 'id': f'c{i}',
            'function': {'name': 'run_command', 'arguments': json.dumps({'command': command})}}


def step(i, thought, command, text=''):
    return {'role': 'assistant', 'content': text, 'reasoning_content': thought, 'tool_calls': [call(i, command)]}


def result(i, text):
    return {'role': 'tool', 'tool_call_id': f'c{i}', 'content': text}


def session(note_at=None, said=None, heard=None):
    """Three tool steps; with NOTE_AT a harness user message comes before that call. SAID[i] is text beside call i,
    in its answer and in the later histories; HEARD[i] puts it in the later histories only."""
    said = said or {}
    heard = said if heard is None else heard
    history = [SYSTEM, USER]
    requests, responses = [], []
    for i, (thought, command, out) in enumerate([('Look first.', 'ls', 'a.py'), ('Read it.', 'cat a.py', 'x = 1'),
                                                 ('Patch it.', 'sed -i s/1/2/ a.py', 'ok')]):
        if note_at == i:
            history = history + [{'role': 'user', 'content': 'Your previous response was cut off.'}]
        requests.append({'messages': list(history), 'tools': TOOLS, 'params': PARAMS})
        responses.append({'message': step(i, thought, command, said.get(i, ''))})
        history = history + [step(i, thought, command, heard.get(i, '')), result(i, out)]
    return tr.Session(requests, responses, ['agent'] * 3)


def test_served_messages_parse_arguments_and_wrap_text():
    messages = [{'role': 'assistant', 'content': None, 'tool_calls': [call(0, 'ls')]},
                {'role': 'assistant', 'content': 'x', 'tool_calls': []}]
    out = tr.served_messages(messages)
    assert out[0]['content'] == [] and out[0]['tool_calls'][0]['function']['arguments'] == {'command': 'ls'}
    assert out[1]['content'] == [{'type': 'text', 'text': 'x'}] and 'tool_calls' not in out[1]
    assert isinstance(messages[0]['tool_calls'][0]['function']['arguments'], str)


def test_check_reads_the_render_as_bytes(tmp_path):
    saved = {'messages': [SYSTEM, USER], 'tools': TOOLS, 'params': PARAMS}
    text = tr.render(saved['messages'], TOOLS, TEMPLATE, True)
    assert '\r\n' in text
    (tmp_path / 'r.rendered.txt').write_bytes(f'# 10 tokens\n{text}'.encode())
    assert tr.check_request(saved, tmp_path / 'r.rendered.txt', TEMPLATE)['equal']
    (tmp_path / 'r.rendered.txt').write_bytes(f'# 10 tokens\n{text}<|channel>thought\n'.encode())
    row = tr.check_request(saved, tmp_path / 'r.rendered.txt', TEMPLATE)
    assert not row['equal'] and row['first_difference'] == len(text)


def test_one_window_with_a_span_per_call_that_ends_at_a_stop():
    (window,) = tr.windows(session(), TEMPLATE)
    assert window['calls'] == [0, 1, 2] and len(window['spans']) == 3
    texts = [window['text'][a:b] for a, b in window['spans']]
    assert texts[0].startswith('<|channel>thought\nLook first.') and all(t.endswith('<|tool_response>') for t in texts)
    assert all('response:' not in t and '<|turn>' not in t for t in texts)
    assert '<|tool_call>call:run_command{command:<|"|>cat a.py<|"|>}<tool_call|>' in texts[1]


def test_every_prompt_is_a_prefix_of_the_window():
    s = session()
    (window,) = tr.windows(s, TEMPLATE)
    for (start, _), request in zip(window['spans'], s.requests):
        prompt = tr.render(request['messages'], TOOLS, TEMPLATE, True)
        assert window['text'].startswith(prompt) and len(prompt) == start


def test_a_harness_message_mid_session_starts_a_new_window():
    first, second = tr.windows(session(note_at=2), TEMPLATE)
    assert first['calls'] == [0, 1] and second['calls'] == [2]
    assert second['text'][:second['spans'][0][0]].count('<|channel>thought') == 0


def test_compactions_and_cut_answers_are_not_trained():
    s = session()
    s.kinds[1] = 'compaction'
    s.responses[2]['finish_reason'] = 'length'
    assert [w['calls'] for w in tr.windows(s, TEMPLATE)] == [[0]]


def test_dropped_thoughts_leave_no_thought_text():
    for window in tr.windows(session(), TEMPLATE, thoughts='drop'):
        assert '<|think|>' not in window['text'] and 'Look first.' not in window['text']
        assert not any('<|channel>' in window['text'][a:b] for a, b in window['spans'])


def served_prompt(request, template, thoughts):
    messages = request['messages']
    if thoughts == 'drop':
        messages = [{k: v for k, v in m.items() if k not in ('reasoning', 'reasoning_content')} for m in messages]
    thinking = tr.thinking_of(request.get('params')) and thoughts == 'keep'
    return tr.render(messages, request.get('tools'), template, thinking)


def assert_spans_follow_served_prompts(s, found, template, thoughts):
    for window in found:
        assert window['text'].startswith(served_prompt(s.requests[window['calls'][0]], template, thoughts))
        for k, (start, _) in zip(window['calls'], window['spans']):
            assert window['text'][:start].endswith(served_prompt(s.requests[k], template, thoughts)), k


def test_with_thinking_off_a_call_after_a_user_message_closes_its_window():
    s = session(note_at=2)
    found = tr.windows(s, SERVED, thoughts='drop')
    assert [w['calls'] for w in found] == [[0], [1, 2]]
    assert_spans_follow_served_prompts(s, found, SERVED, 'drop')
    (start, end), text = found[0]['spans'][0], found[0]['text']
    assert text[:start].endswith('<|turn>model\n<|channel>thought\n<channel|>')
    assert text[start:end].startswith('<|tool_call>call:run_command') and end == len(text)
    assert [w['calls'] for w in tr.windows(session(note_at=1), SERVED, thoughts='drop')] == [[0], [1], [2]]


def windows_past_text_answers(s, template, thoughts):
    """Windows with each call that raises TextAnswerError left untrained, so the rest of the session is checked."""
    while True:
        try:
            return tr.windows(s, template, thoughts)
        except tr.TextAnswerError as e:
            s.kinds[e.call] = 'not trained'


def test_served_prompts_lead_every_span_of_the_saved_requests_with_thinking_off():
    if not SAVED:
        pytest.skip('no saved requests under results/kaggle')
    prefilled = 0
    for f in SAVED:
        saved = json.loads(f.read_text())
        if len(saved['messages']) < 12:
            continue
        s = tr.from_saved_request(saved)
        try:
            found = windows_past_text_answers(s, SERVED, 'drop')
        except tr.RenderError as e:
            assert 'text beside a tool call' in str(e), f
            continue
        assert [k for w in found for k in w['calls']] == [k for k, kind in enumerate(s.kinds) if kind == 'agent'], f
        assert_spans_follow_served_prompts(s, found, SERVED, 'drop')
        prefilled += sum(served_prompt(s.requests[k], SERVED, 'drop').endswith(tr.PREFILLS[0])
                         for w in found for k in w['calls'])
    # 44 on 2026-11-14, the count of the T1 review; the run folders only grow.
    assert prefilled >= 44


def text_answer_session(content, reasoning=None):
    s = session()
    s.responses[2]['message'] = {'role': 'assistant', 'content': content}
    if reasoning:
        s.responses[2]['message']['reasoning_content'] = reasoning
    return s


def test_a_text_answer_whose_thought_the_served_template_drops_is_raised():
    s = text_answer_session('Done.', 'All three steps worked.')
    with pytest.raises(tr.TextAnswerError, match='call 2: ') as caught:
        tr.windows(s, SERVED)
    assert caught.value.call == 2
    assert tr.windows(s, SERVED, thoughts='drop')[-1]['calls'][-1] == 2
    assert tr.windows(text_answer_session('Done.'), SERVED)[-1]['text'].endswith('Done.<turn|>')


def test_a_text_answer_with_call_markup_is_raised():
    s = text_answer_session('<|tool_call>call,run_command{command:<|"|>ls<|"|>}<tool_call|>')
    for thoughts in ('keep', 'drop'):
        with pytest.raises(tr.TextAnswerError, match="call 2: .*'<\\|tool_call>'"):
            tr.windows(s, SERVED, thoughts)


def test_the_malformed_call_of_smoke3_is_raised_not_trained():
    f = Path(__file__).parents[1] / 'results/kaggle/31b-v3cap40-fresh-smoke3/output/requests/request_0034.json'
    if not f.exists():
        pytest.skip(f'{f} not pulled')
    for thoughts in ('keep', 'drop'):
        with pytest.raises(tr.TextAnswerError) as caught:
            tr.windows(tr.from_saved_request(json.loads(f.read_text())), SERVED, thoughts)
        assert caught.value.call == 3


def test_on_the_served_template_a_span_after_a_tool_result_opens_the_thought():
    (window,) = tr.windows(session(), SERVED)
    texts = [window['text'][a:b] for a, b in window['spans']]
    assert texts[1].startswith('<|channel>thought\nRead it.') and texts[2].startswith('<|channel>thought\nPatch it.')
    assert all(window['text'][:a].endswith('<tool_response|>') for a, _ in window['spans'][1:])


def test_labels_cover_the_spans_and_spare_the_template_newline():
    (window,) = tr.windows(session(), TEMPLATE)
    tok = char_tokenizer(TEMPLATE)
    ids, labels = tr.token_labels(tok, window['text'], window['spans'], template_newline='context')
    pieces = tok.encode(window['text'], add_special_tokens=False).tokens
    labelled = ''.join(p for p, keep in zip(pieces, labels) if keep)
    assert labelled.count('<channel|>') == 3 and '\n<channel|>' not in labelled
    _, all_labels = tr.token_labels(tok, window['text'], window['spans'], template_newline='train')
    assert sum(all_labels) == sum(labels) + 3
    assert len(ids) == len(labels) and not labels[0]


def test_text_beside_a_tool_call_is_an_irregular_step():
    s = session()
    s.responses[1]['message'] = {**s.responses[1]['message'], 'content': 'I will read it.'}
    with pytest.raises(tr.RenderError, match='text beside a tool call'):
        tr.windows(s, TEMPLATE)
    with pytest.raises(tr.RenderError, match='call 1: text beside a tool call'):
        tr.windows(session(said={1: 'I will read it.'}), SERVED, 'drop', beside='refuse')


@pytest.mark.parametrize('template', [TEMPLATE, SERVED], ids=['fixture', 'served'])
@pytest.mark.parametrize('thoughts', ['keep', 'drop'])
def test_strip_trains_text_beside_calls_as_if_never_written(template, thoughts):
    clean = tr.windows(session(), template, thoughts)
    said = session(said={0: 'First I look.', 1: 'Now I read it.\n', 2: ' Then <|channel>I patch.'})
    assert tr.windows(said, template, thoughts, beside='strip') == clean
    # The calls share windows as without the text; with thinking off the first call's prefill closes its window.
    assert [w['calls'] for w in clean] == ([[0, 1, 2]] if thoughts == 'keep' else [[0], [1, 2]])
    assert not any(t in clean[0]['text'] for t in ('First I look', 'Now I read', 'I patch.'))
    noted = session(note_at=2, said={0: 'First I look.', 2: 'Then I patch.'})
    assert tr.windows(noted, template, thoughts, beside='strip') == tr.windows(session(note_at=2), template, thoughts)


@pytest.mark.parametrize('template', [TEMPLATE, SERVED], ids=['fixture', 'served'])
def test_strip_removes_text_that_only_the_history_repeats(template):
    heard = session(heard={0: 'First I look.', 1: 'Now I read it.'})
    assert 'First I look.' in tr.render(heard.requests[2]['messages'], TOOLS, template, True)
    for thoughts in ('keep', 'drop'):
        assert tr.windows(heard, template, thoughts, beside='strip') == tr.windows(session(), template, thoughts)


def test_the_template_renders_an_absent_none_or_blank_text_beside_a_call_alike():
    # Strip may leave any of these forms; the render of the stripped session must be the clean one.
    history = session().requests[2]['messages']
    for template in (TEMPLATE, SERVED):
        renders = set()
        for form in ('absent', None, '', ' \n'):
            messages = [dict(m) for m in history]
            for m in messages:
                if m['role'] == 'assistant':
                    if form == 'absent':
                        m.pop('content')
                    else:
                        m['content'] = form
            renders.add(tr.render(messages, TOOLS, template, True))
        assert len(renders) == 1


def test_strip_keeps_the_text_of_a_text_answer():
    s = text_answer_session('Done.')
    assert tr.windows(s, SERVED, beside='strip')[-1]['text'].endswith('Done.<turn|>')
    assert tr.windows(s, SERVED, beside='strip') == tr.windows(s, SERVED)
    with pytest.raises(tr.TextAnswerError, match="call 2: .*'<turn\\|>'"):
        tr.windows(text_answer_session('Done.<turn|>'), SERVED, beside='strip')


def test_blank_text_beside_a_call_renders_as_before_in_both_modes():
    blank = session(said={0: '  ', 1: '\n\n'})
    for template in (TEMPLATE, SERVED):
        for thoughts in ('keep', 'drop'):
            clean = tr.windows(session(), template, thoughts)
            assert tr.windows(blank, template, thoughts) == clean
            assert tr.windows(blank, template, thoughts, beside='strip') == clean


def test_an_unknown_beside_mode_is_refused():
    with pytest.raises(ValueError, match='beside must be refuse or strip'):
        tr.windows(session(), TEMPLATE, beside='keep')


@pytest.mark.parametrize('template', [TEMPLATE, SERVED], ids=['fixture', 'served'])
def test_an_empty_skip_set_changes_nothing(template):
    def outcome(s, thoughts, **skip):
        try:
            return tr.windows(s, template, thoughts, **skip)
        except tr.RenderError as e:
            return repr(e)

    for s in (session(), session(note_at=2), text_answer_session('Done.'), text_answer_session('Done.', 'Why.')):
        for thoughts in ('keep', 'drop'):
            assert outcome(s, thoughts, skip=set()) == outcome(s, thoughts)


def test_a_skipped_call_stays_in_the_window_as_context_without_a_span():
    (whole,) = tr.windows(session(), SERVED)
    (window,) = tr.windows(session(), SERVED, skip={1})
    assert window['text'] == whole['text'] and window['calls'] == [0, 2]
    assert window['spans'] == [whole['spans'][0], whole['spans'][2]]
    # A skipped call after the last span would be context that nothing reads.
    (window,) = tr.windows(session(), SERVED, skip={2})
    assert window['text'] == whole['text'][:whole['spans'][1][1]] and window['calls'] == [0, 1]


def test_a_window_of_skipped_calls_only_is_left_out():
    found = tr.windows(session(note_at=2), SERVED, skip={2})
    assert [w['calls'] for w in found] == [[0, 1]]
    assert tr.windows(session(), SERVED, skip={0, 1, 2}) == []


def test_the_text_answer_checks_apply_to_trained_calls_only():
    thought = text_answer_session('Done.', 'All three steps worked.')
    markup = text_answer_session('<|tool_call>call,run_command{command:<|"|>ls<|"|>}<tool_call|>')
    for s in (thought, markup):
        found = tr.windows(s, SERVED, skip={2})
        assert [w['calls'] for w in found] == [[0, 1]]
    with pytest.raises(tr.RenderError, match='call 1: text beside a tool call'):
        tr.windows(session(said={1: 'I will read it.'}), SERVED, skip={2})
    found = tr.windows(session(said={1: 'I will read it.'}), SERVED, skip={1})
    assert [k for w in found for k in w['calls']] == [0, 2]


@pytest.mark.parametrize('template', [TEMPLATE, SERVED], ids=['fixture', 'served'])
def test_actions_targets_leave_the_thought_and_its_markers_as_context(template):
    (full,) = tr.windows(session(), template)
    (actions,) = tr.windows(session(), template, targets='actions')
    assert actions['text'] == full['text'] and actions['calls'] == full['calls'] == [0, 1, 2]
    texts = [actions['text'][a:b] for a, b in actions['spans']]
    assert all(t.startswith('<|tool_call>call:run_command{') and t.endswith('<|tool_response>') for t in texts)
    assert not any('<|channel>' in t or '<channel|>' in t or 'Look first.' in t for t in texts)
    # The same end, and each start just after the close of that call's thought; the fixture template opens the
    # thought in the generation prompt, the served one in the answer.
    for (a, b), (c, d) in zip(full['spans'], actions['spans']):
        assert b == d and actions['text'][a:c].endswith('<channel|>') and '<|tool_call>' not in actions['text'][a:c]
        assert template == TEMPLATE or actions['text'][a:c].startswith('<|channel>thought\n')


def test_actions_targets_keep_a_call_without_a_thought_as_it_is():
    s = session()
    s.responses[1]['message'] = {k: v for k, v in s.responses[1]['message'].items() if k != 'reasoning_content'}
    full = tr.windows(s, SERVED)
    actions = tr.windows(s, SERVED, targets='actions')

    def span_of(found, k):
        return next(w['spans'][w['calls'].index(k)] for w in found if k in w['calls'])

    assert span_of(actions, 1) == span_of(full, 1)
    assert [w['text'] for w in actions] == [w['text'] for w in full]


def test_actions_targets_give_no_span_to_an_answer_that_is_a_thought_only():
    # The served template drops the thought of a text answer, so windows refuses such a call before this rule; the
    # rule still holds for any template that renders one.
    prompt = '<|turn>model\n'
    assert tr.action_start(prompt + '<|channel>thought\nDone.\n<channel|><turn|>', len(prompt)) is None
    assert tr.action_start(prompt + '<|channel>thought\nDone.\n<channel|>\n<turn|>', len(prompt)) is None
    text = prompt + '<|channel>thought\nGo.\n<channel|>\n<|tool_call>call:x{}<tool_call|><|tool_response>'
    assert text[tr.action_start(text, len(prompt)):].startswith('<|tool_call>')
    assert tr.action_start(prompt + 'Done.<turn|>', len(prompt)) == len(prompt)


def test_full_targets_are_the_default_and_an_unknown_mode_is_refused():
    assert tr.windows(session(), SERVED, targets='full') == tr.windows(session(), SERVED)
    with pytest.raises(ValueError, match='targets must be full or actions'):
        tr.windows(session(), SERVED, targets='calls')


def test_actions_labels_hold_no_thought_token():
    (window,) = tr.windows(session(), SERVED, targets='actions')
    tok = char_tokenizer(SERVED)
    _, labels = tr.token_labels(tok, window['text'], window['spans'])
    pieces = tok.encode(window['text'], add_special_tokens=False).tokens
    labelled = ''.join(p for p, keep in zip(pieces, labels) if keep)
    assert labelled.count('<|tool_call>') == 3 and '<|channel>' not in labelled and '<channel|>' not in labelled
    assert 'Read it.' not in labelled and 'thought' not in labelled


def test_window_record_turns_labels_into_token_ranges():
    assert tr.token_spans([False, True, True, False, True]) == [[1, 3], [4, 5]]
    (window,) = tr.windows(session(), TEMPLATE)
    tok = char_tokenizer(TEMPLATE)
    row = tr.window_record(window, tok, session='s1', repo='a/b')
    assert row['tokens'] == len(row['input_ids']) and row['session'] == 's1'
    # The context newline before <channel|> splits each call's span in two.
    assert row['labelled'] == sum(b - a for a, b in row['spans']) and len(row['spans']) == 6
    pieces = tok.encode(window['text'], add_special_tokens=False).tokens
    assert ''.join(pieces[slice(*row['spans'][2])]).endswith('Read it.')
    assert ''.join(pieces[slice(*row['spans'][3])]).startswith('<channel|><|tool_call>')


def test_teacher_calls_become_one_chained_session():
    s = session()
    rows = [{'kind': 'agent', 'messages': r['messages'], 'params': PARAMS, 'tools_sha256': 'abc',
             'response_record': {'reasoning': m['message']['reasoning_content'], 'content': '',
                                 'tool_calls': [{'name': 'run_command',
                                                 'arguments': m['message']['tool_calls'][0]['function']['arguments']}],
                                 'finish_reason': 'tool_calls'}}
            for r, m in zip(s.requests[:2], s.responses[:2])]
    rebuilt = tr.from_teacher_calls(rows, {'abc': TOOLS})
    assert rebuilt.kinds == ['agent', 'agent'] and rebuilt.requests[1]['tools'] == TOOLS
    assert rebuilt.responses[0]['message']['tool_calls'][0]['id'] == 'c0'
    assert tr.windows(rebuilt, TEMPLATE) == [{**w, 'calls': [0, 1], 'spans': w['spans'][:2],
                                              'text': w['text'][:w['spans'][1][1]]} for w in tr.windows(s, TEMPLATE)]


def test_chains_writes_one_record_per_window_with_its_source(tmp_path):
    s = session()
    history = s.requests[-1]['messages'] + [s.responses[-1]['message'], result(2, 'ok')]
    (tmp_path / 'request_0000.json').write_text(json.dumps({'messages': history, 'tools': TOOLS, 'params': PARAMS}))
    char_tokenizer(TEMPLATE).save(str(tmp_path / 'tok.json'))
    fixture = Path(__file__).parent / 'fixtures' / 'train' / 'chat_template.hf-31b.jinja'
    assert tr.main(['chains', str(tmp_path), '--template', str(fixture), '--tokenizer', str(tmp_path / 'tok.json'),
                    '--min-messages', '1', '--out', str(tmp_path / 'w.jsonl')]) == 0
    (row,) = [json.loads(line) for line in (tmp_path / 'w.jsonl').read_text().splitlines()]
    assert row['window'] == 0 and row['source'].endswith('request_0000.json') and len(row['spans']) == 6


def test_canary_prompts_render_the_probe_prompts_with_thinking_off():
    first = {'messages': [SYSTEM, USER], 'tools': TOOLS, 'params': PARAMS}
    rows = tr.canary_prompts(TEMPLATE, char_tokenizer(TEMPLATE), first)
    assert [r['name'] for r in rows] == ['probe0', 'probe1', 'probe2', 'probe3', 'first_request']
    assert rows[0]['body']['chat_template_kwargs'] == {'enable_thinking': False}
    assert rows[4]['body']['chat_template_kwargs'] == {'enable_thinking': True} and rows[4]['body']['tools'] == TOOLS


def test_raw_turn_round_trip():
    text = '<|tool_call>call:run_command{command:<|"|>head -n 20 setup.py<|"|>}<tool_call|>'
    turn = tr.parse_raw_turn(text)
    assert turn['tool_calls'] == [{'name': 'run_command', 'arguments': '{"command": "head -n 20 setup.py"}'}]
    check = tr.raw_turn_check({'text': text}, [SYSTEM, USER], TOOLS, TEMPLATE, thinking=False)
    assert check['equal'], check


def test_the_served_tokenizer_keeps_every_marker_whole():
    if not tr.TOKENIZER_PATH.exists():
        pytest.skip(f'{tr.TOKENIZER_PATH} not downloaded')
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tr.TOKENIZER_PATH))
    ids = {'<bos>': 2, '<|tool_call>': 48, '<tool_call|>': 49, '<|tool_response>': 50, '<tool_response|>': 51,
           '<|channel>': 100, '<channel|>': 101, '<|turn>': 105, '<turn|>': 106}
    assert {s: tok.token_to_id(s) for s in ids} == ids
    assert tok.encode('<bos><|turn>user\nhi<turn|>\n', add_special_tokens=False).ids == [2, 105, 2364, 107, 2202, 106, 107]


def test_saved_requests_leave_out_the_kernel_token_id_files(tmp_path):
    for name in ('request_0001.json', 'request_0001.tokens.json', 'request_0001.rendered.txt', 'request_0012.json'):
        (tmp_path / name).write_text('{}')
    assert [f.name for f in tr.saved_requests([str(tmp_path)])] == ['request_0001.json', 'request_0012.json']


def test_rawturn_skips_the_turns_the_kernel_could_not_get(tmp_path, monkeypatch, capsys):
    checked = []
    monkeypatch.setattr(tr, 'raw_turn_check', lambda turn, *rest: checked.append(turn['text']) or {'equal': True})
    turns = [{'model': 'm', 'thinking': False, 'text': 'one'},
             {'model': 'm', 'thinking': True, 'error': 'OSError: 400'}]
    path = tmp_path / 'raw_turn.json'
    path.write_text(json.dumps(turns))
    (tmp_path / 't.jinja').write_text('')
    assert tr.main(['rawturn', str(path), '--template', str(tmp_path / 't.jinja')]) == 0
    out = capsys.readouterr().out
    assert checked == ['one'] and 'turn 0: equal' in out and 'turn 1: skipped, the kernel recorded OSError: 400' in out
