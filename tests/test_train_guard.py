import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'tools' / 'rent'))
import train_guard as tg  # noqa: E402
import train_render as tr  # noqa: E402
import train_select as ts  # noqa: E402

TOOLS = {'run_command': ['command'], 'read_file': ['filepath', 'start_line', 'end_line'],
         'edit_file': ['filepath', 'old_string', 'new_string', 'allow_multiple'], 'submit_patch': []}
LS = '<|tool_call>call:run_command{command:<|"|>ls<|"|>}<tool_call|><|tool_response>'
EDIT = ('<|tool_call>call:edit_file{filepath:<|"|>pkg/a.py<|"|>,old_string:<|"|>x<|"|>,new_string:<|"|>y<|"|>}'
        '<tool_call|><|tool_response>')


def sample(arm, i, kind='call1', thought=100, answer=LS, cut=False, loop=False, stopped=True):
    text = 'Line.\n' * 3 + ('again\n' * 6 if loop else 'more\nand more\nstill\n')
    return {'arm': arm, 'prompt': f'p{i}', 'kind': kind, 'sample': 0, 'thought_tokens': thought, 'cut': cut,
            'stopped': stopped, 'text': f'<|channel>thought\n{text}<channel|>{answer}', 'tools': TOOLS}


def arm_rows(arm, n=100, **change):
    """N samples: 40 at call1, 30 each at call5 and call10; at call5 and call10 a third of them edit."""
    rows = []
    for i in range(n):
        kind = 'call1' if i < 40 else 'call5' if i < 70 else 'call10'
        answer = EDIT if kind != 'call1' and i % 3 == 0 else LS
        rows.append(sample(arm, i, kind, thought=100 + i, answer=answer))
    for key, (count, value) in change.items():
        for row in rows[:count]:
            row[key] = value
    return rows


def verdicts(rows):
    return {v['arm']: v for v in tg.judge(rows)['arms']}


def test_an_adapter_like_the_base_is_no_effect():
    v = verdicts(arm_rows('base') + arm_rows('alpha16') + arm_rows('alpha8'))
    assert v['alpha16']['verdict'] == 'no-effect' and v['alpha8']['verdict'] == 'no-effect'
    assert tg.judge(arm_rows('base') + arm_rows('alpha16'))['pass'] == []


@pytest.mark.parametrize('change, line', [
    ({'cut': (3, True)}, 'cut'),
    ({'text': (3, '<|channel>thought\n' + 'go\n' * 3 + 'same line\n' * 6 + '<channel|>' + LS)}, 'looped'),
    ({'stopped': (6, False)}, 'valid'),
])
def test_each_kill_line_fires_just_past_its_margin(change, line):
    v = verdicts(arm_rows('base') + arm_rows('alpha16', **change))
    assert v['alpha16']['verdict'] == 'kill' and v['alpha16']['kill'][0].startswith(line)
    count, value = next(iter(change.values()))
    smaller = {k: (count - 1, value) for k, (_, value) in change.items()}
    if line == 'valid':
        smaller = {k: (5, value) for k in change}
    assert not verdicts(arm_rows('base') + arm_rows('alpha16', **smaller))['alpha16']['kill']


def test_the_median_thought_must_stay_within_half_and_one_and_a_half_times_the_base():
    base = arm_rows('base')
    short = [{**r, 'thought_tokens': r['thought_tokens'] * 0.45} for r in arm_rows('alpha16')]
    long = [{**r, 'thought_tokens': r['thought_tokens'] * 1.6} for r in arm_rows('alpha8')]
    v = verdicts(base + short + long)
    assert v['alpha16']['kill'] == [v['alpha16']['kill'][0]] and v['alpha16']['kill'][0].startswith('median')
    assert v['alpha8']['kill'][0].startswith('median')


def test_an_effect_is_more_edits_at_calls_5_and_10_or_shorter_thoughts():
    base = arm_rows('base')
    edits = arm_rows('alpha16')
    late = [r for r in edits if r['kind'] != 'call1' and r['text'].endswith(LS)]
    for r in late[:6]:
        r['text'] = r['text'][:-len(LS)] + EDIT
    shorter = [{**r, 'thought_tokens': r['thought_tokens'] * 0.84} for r in arm_rows('alpha8')]
    v = verdicts(base + edits + shorter)
    assert v['alpha16']['verdict'] == 'pass' and v['alpha8']['verdict'] == 'pass'
    nearly = [{**r, 'thought_tokens': r['thought_tokens'] * 0.86} for r in arm_rows('alpha8')]
    assert verdicts(base + nearly)['alpha8']['verdict'] == 'no-effect'


def test_a_call_is_valid_only_with_a_declared_name_declared_arguments_and_a_stop():
    assert tg.valid_call(LS, TOOLS, stopped=True)
    assert not tg.valid_call(LS, TOOLS, stopped=False)
    assert not tg.valid_call(LS.replace('run_command', 'shell'), TOOLS, stopped=True)
    assert not tg.valid_call(LS.replace('command:', 'cmd:'), TOOLS, stopped=True)
    assert not tg.valid_call('<|tool_call>call:read_file{filepath:<|"|>a.py<|"|>,end_line:9x}<tool_call|>', TOOLS,
                             stopped=True)
    assert not tg.valid_call('All done.<turn|>', TOOLS, stopped=True)
    assert tg.source_edit(EDIT) and not tg.source_edit(EDIT.replace('pkg/a.py', 'tests/test_a.py'))


def test_the_parsers_match_the_renderer_and_the_selection():
    assert (tg.THOUGHT.pattern, tg.CALL.pattern, tg.ARG.pattern) == (tr.THOUGHT.pattern, tr.CALL.pattern,
                                                                      tr.ARG.pattern)
    for text in ('a\n' * 3 + 'b\n' * 6, 'one\ntwo\n', 'x\n' * 20, '\n'.join(str(i) for i in range(12))):
        assert tg.looped(text) == ts.looped(text)


def test_judge_reads_the_samples_file_and_exits_by_the_verdict(tmp_path, capsys):
    path = tmp_path / 'samples.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in arm_rows('base') + arm_rows('alpha16', cut=(3, True))))
    assert tg.main(['judge', str(path)]) == 1
    out = capsys.readouterr().out
    assert 'alpha16 kill' in out and 'guard: stop' in out
    rows = arm_rows('base') + [{**r, 'thought_tokens': r['thought_tokens'] * 0.8} for r in arm_rows('alpha8')]
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    assert tg.main(['judge', str(path)]) == 0
    assert 'guard: pass alpha8' in capsys.readouterr().out


def test_judge_refuses_samples_without_a_base_arm(tmp_path):
    path = tmp_path / 'samples.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in arm_rows('alpha16')))
    with pytest.raises(SystemExit, match='base'):
        tg.main(['judge', str(path)])


def test_the_prompts_are_calls_1_5_10_of_held_out_projects_and_every_cut_or_looped_call():
    picks = tg.prompt_picks(agent_calls=12, cut={7}, looped={2})
    assert picks == {0: 'call1', 4: 'call5', 9: 'call10', 7: 'cut', 2: 'looped'}
    assert tg.prompt_picks(agent_calls=3, cut=set(), looped=set()) == {0: 'call1'}
    assert tg.prompt_picks(agent_calls=12, cut={4}, looped=set(), held_out=False) == {4: 'cut'}


def test_a_sequence_is_cut_at_its_stop_and_its_thought_counted():
    decode = lambda ids: ' '.join(map(str, ids))  # noqa: E731
    row = tg.sample_rows([tg.CHANNEL_OPEN, 7, 8, tg.CHANNEL_CLOSE, 9, tg.TOOL_RESPONSE, 0, 0], decode)
    assert row == {'thought_tokens': 2, 'cut': False, 'stopped': True, 'text': '100 7 8 101 9 50', 'generated': 6}
    long = [tg.CHANNEL_OPEN] + [7] * tg.THOUGHT_BUDGET + [tg.CHANNEL_CLOSE, 9]
    row = tg.sample_rows(long, decode)
    assert row['cut'] and not row['stopped'] and row['thought_tokens'] == tg.THOUGHT_BUDGET
    assert tg.sample_rows([9, tg.TURN_END], decode)['thought_tokens'] == 0


def test_the_budget_processor_closes_an_open_thought_only():
    torch = pytest.importorskip('torch')
    processor = tg.budget_processor(prompt_length=2, budget=3)
    ids = torch.tensor([[5, 5, tg.CHANNEL_OPEN, 7, 7], [5, 5, tg.CHANNEL_OPEN, tg.CHANNEL_CLOSE, 7],
                        [5, 5, 7, 7, 7]])
    scores = processor(ids, torch.zeros(3, 200))
    assert scores[0].argmax().item() == tg.CHANNEL_CLOSE and scores[0, 7].item() == -torch.inf
    assert scores[1].eq(0).all() and scores[2].eq(0).all()
    early = tg.budget_processor(prompt_length=2, budget=4)(ids, torch.zeros(3, 200))
    assert early.eq(0).all()


def test_set_alpha_rescales_every_lora_layer():
    class Layer:
        def __init__(self):
            self.scaling = {'default': 1.0}

    class Model:
        layers = [Layer(), Layer()]

        def modules(self):
            return [self, *self.layers]

    model = Model()
    tg.set_alpha(model, 8, 16)
    assert [m.scaling['default'] for m in model.layers] == [0.5, 0.5]


def test_prompts_are_written_for_held_out_projects_and_cut_calls(tmp_path, capsys):
    import test_train_select as tts

    own = {'extra_body': {'chat_template_kwargs': {'enable_thinking': True}, 'thinking_token_budget': 600}}
    steps = [tts.LOOK, tts.READ] * 3
    tts.write_sd_run(tmp_path, [tts.spec('ok__held-1', steps=steps, resolved=False),
                                tts.spec('ok__train-2', steps=steps),
                                tts.spec('ok__cut-3', steps=[('Think. ' * 100, 'run_command', {'command': 'ls'})],
                                         params=own)])
    (tmp_path / 'p.jsonl').write_text(json.dumps({'set': 'heldout', 'repo': 'ok/held'}) + '\n'
                                      + json.dumps({'set': 'train', 'repo': 'ok/train'}) + '\n')
    assert tg.main(['prompts', '--served', str(tmp_path / 'run'), '--provenance', str(tmp_path / 'p.jsonl'),
                    '--template', str(tts.TEMPLATE_PATH), '--tokenizer', str(tmp_path / 'tok.json'),
                    '--out', str(tmp_path / 'g.jsonl'), '--pool', str(tmp_path / 'pool.jsonl'),
                    '--bench-val', str(tmp_path / 'val.txt')]) == 0
    rows = [json.loads(line) for line in (tmp_path / 'g.jsonl').read_text().splitlines()]
    assert [(r['name'].split('/')[-2], r['kind']) for r in rows] == [('ok__held-1', 'call1'), ('ok__held-1', 'call5'),
                                                                    ('ok__cut-3', 'cut')]
    assert rows[0]['tools']['read_file'] == ['end_line', 'filepath', 'start_line'] and rows[0]['input_ids']
    assert rows[0]['tokenizer_sha256'] == hashlib.sha256((tmp_path / 'tok.json').read_bytes()).hexdigest()
