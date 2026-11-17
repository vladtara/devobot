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
    # Only a kill stops an adapter; no effect is reported and the serving check decides.
    assert tg.judge(arm_rows('base') + arm_rows('alpha16'))['pass'] == ['alpha16']
    assert tg.judge(arm_rows('base') + arm_rows('alpha16', cut=(5, True)))['pass'] == []


@pytest.mark.parametrize('key, value, line', [
    ('cut', True, 'cut'),
    ('text', '<|channel>thought\n' + 'go\n' * 3 + 'same line\n' * 6 + '<channel|>' + LS, 'looped'),
    ('stopped', False, 'valid'),
])
def test_each_kill_line_fires_only_past_its_margin_and_its_count_test(key, value, line):
    # Against a base with none in 100: 4 is past the 2-point margin but Fisher p 0.06; 5 gives p 0.03. The valid
    # line's margin of 5 points binds first: 5 does not kill, 6 does.
    kills, spares = (6, 5) if line == 'valid' else (5, 4)
    v = verdicts(arm_rows('base') + arm_rows('alpha16', **{key: (kills, value)}))
    assert v['alpha16']['verdict'] == 'kill' and v['alpha16']['kill'][0].startswith(line)
    assert not verdicts(arm_rows('base') + arm_rows('alpha16', **{key: (spares, value)}))['alpha16']['kill']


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
    path.write_text(''.join(json.dumps(r) + '\n' for r in arm_rows('base') + arm_rows('alpha16', cut=(5, True))))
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
    # Cut is read at the entry's budget of 2,048 for every call: a thought cut at a variant's 600 is not one.
    tts.write_sd_run(tmp_path, [tts.spec('ok__held-1', steps=steps, resolved=False),
                                tts.spec('ok__train-2', steps=steps),
                                tts.spec('ok__cut-3', steps=[('Think. ' * 300, 'run_command', {'command': 'ls'})]),
                                tts.spec('ok__short-4', steps=[('Think. ' * 100, 'run_command', {'command': 'ls'})],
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


def measured(samples=100, **counts):
    """A judged arm from counts out of SAMPLES; every sample valid unless VALID is given."""
    values = {'cut': 0, 'looped': 0, 'valid': samples, **{k: v for k, v in counts.items() if not k.endswith('thought')}}
    return {'samples': samples, **{f'{k}_count': n for k, n in values.items()},
            **{k: n / samples for k, n in values.items()}, 'median_thought': counts.get('median_thought', 100),
            'mean_thought': 100.0, 'late_edit': 0.0}


@pytest.mark.parametrize('arm, base', [
    (measured(1000, cut=145), measured(1000, cut=125)),
    (measured(1000, looped=70), measured(1000, looped=50)),
    (measured(1000, valid=850), measured(1000, valid=900)),
    (measured(60, valid=9), measured(60, valid=12)),
    (measured(median_thought=150), measured(median_thought=100)),
    (measured(median_thought=0.5 * 47), measured(median_thought=47)),
])
def test_a_kill_line_reached_exactly_does_not_kill(arm, base):
    # plan.md says "more than" for every line, so the exact boundary passes whatever the float arithmetic gives,
    # even where the count test alone would kill (p below 0.05 at 1,000 samples).
    assert tg.verdict(arm, base)['kill'] == []


def test_a_kill_line_passed_with_a_count_chance_does_not_explain_kills():
    assert tg.verdict(measured(cut=5), measured(cut=0))['kill']
    assert tg.verdict(measured(60, valid=55), measured(60, valid=60))['kill']
    assert not tg.verdict(measured(60, valid=56), measured(60, valid=60))['kill']
    assert tg.verdict(measured(median_thought=151), measured(median_thought=100))['kill']


@pytest.mark.parametrize('arm, base', [
    (measured(cut=15), measured(cut=12)),
    (measured(90, cut=14), measured(90, cut=11)),
    (measured(looped=4), measured(looped=1)),
    (measured(60, valid=48), measured(60, valid=52)),
])
def test_a_few_samples_past_a_margin_do_not_kill(arm, base):
    # The margins alone killed these: two or three samples of 60 to 100 past the line, which chance gives an
    # adapter that behaves as the base in about a third of guard runs (ab-review.md R1).
    assert tg.verdict(arm, base)['kill'] == []


def test_fisher_more_is_the_hypergeometric_tail():
    assert tg.fisher_more(0, 10, 0, 10) == 1.0
    assert tg.fisher_more(3, 100, 0, 100) == pytest.approx(100 * 99 * 98 / (200 * 199 * 198))
    assert tg.fisher_more(5, 5, 0, 5) == pytest.approx(1 / 252)
    assert tg.fisher_more(0, 5, 5, 5) == 1.0


def guard_draw(rng, extra_cut=0.0):
    """One arm's counts on a guard-like prompt file: 15 ordinary prompts and 30 cut or looped ones, 2 samples each."""
    rates = [0.012] * 30 + [0.3] * 60
    cut = sum(rng.random() < p + extra_cut for p in rates)
    looped = sum(rng.random() < 0.03 for _ in rates)
    valid = sum(rng.random() < 0.9 for _ in rates)
    return measured(len(rates), cut=cut, looped=looped, valid=valid)


def test_an_adapter_that_behaves_as_the_base_is_seldom_killed_and_a_round_1_fault_often():
    import random

    rng = random.Random(1117)
    trials = 1500
    kills = [tg.verdict(guard_draw(rng), guard_draw(rng))['kill'] for _ in range(trials)]
    fault = sum(bool(tg.verdict(guard_draw(rng, 0.14), guard_draw(rng))['kill']) for _ in range(trials)) / trials
    # The margins alone killed in about 0.4 of these runs; with the count test each line stays under its 0.05 and
    # the three together under 0.1, while a fault of 14 more points cut is still killed more often than not.
    assert sum(any(k.startswith('cut') for k in kill) for kill in kills) / trials < 0.05
    assert sum(bool(kill) for kill in kills) / trials < 0.1 and fault > 0.5


def test_the_cut_and_looped_prompts_are_capped_by_a_seeded_order():
    rows = [{'name': f's{i}#3', 'kind': 'cut'} for i in range(40)] + [{'name': f's{i}#1', 'kind': 'looped'}
                                                                        for i in range(5)]
    rows += [{'name': f's{i}#0', 'kind': 'call1'} for i in range(12)]
    kept = tg.cap_prompts(rows, 30)
    assert len([r for r in kept if r['kind'] in ('cut', 'looped')]) == 30
    assert [r for r in kept if r['kind'] == 'call1'] == rows[-12:]
    # The kept set does not depend on the order the sessions were read in, and the file keeps that order.
    assert {r['name'] for r in kept} == {r['name'] for r in tg.cap_prompts(list(reversed(rows)), 30)}
    assert kept == [r for r in rows if r in kept]
    assert tg.cap_prompts(rows[:10], 30) == rows[:10]


def test_ordinary_and_cut_batches_take_turns_and_each_is_by_length():
    prompts = [{'kind': 'cut', 'input_ids': [1] * 5}, {'kind': 'call1', 'input_ids': [1] * 9},
               {'kind': 'call5', 'input_ids': [1] * 2}, {'kind': 'looped', 'input_ids': [1] * 1},
               {'kind': 'call10', 'input_ids': [1] * 4}]
    assert tg.batch_order(prompts, 2) == [[2, 4], [3, 0], [1]]
    assert tg.batch_order(prompts, 1) == [[2], [3], [4], [0], [1]]


def smoke_row(arm, prompt, sample, text='<|channel>thought\nGo.<channel|>' + LS, generated=20):
    return {'arm': arm, 'prompt': prompt, 'sample': sample, 'text': text, 'generated': generated}


def test_the_smoke_check_wants_every_sample_and_an_adapter_that_changes_the_answers():
    base = [smoke_row('base', p, j) for p in ('long', 'short') for j in range(2)]
    other = [smoke_row('alpha16', p, j, text=LS) for p in ('long', 'short') for j in range(2)]
    assert tg.smoke_problems(base + other, ['base', 'alpha16'], ['long', 'short'], 2) == []
    same = [{**r, 'arm': 'alpha16'} for r in base]
    assert 'alpha16 answers every sample as the base does' in tg.smoke_problems(base + same, ['base', 'alpha16'],
                                                                              ['long', 'short'], 2)[0]
    missing = tg.smoke_problems(base + other[:3], ['base', 'alpha16'], ['long', 'short'], 2)
    assert missing == ['alpha16: 3 samples, expected 4']
    empty = tg.smoke_problems(base + [{**r, 'generated': 0} for r in other], ['base', 'alpha16'], ['long', 'short'],
                              2)
    assert empty == ['alpha16: 4 samples generated no token']


def test_the_smoke_prompts_are_the_longest_and_the_shortest():
    prompts = [{'name': n, 'input_ids': [1] * k} for n, k in (('a', 5), ('b', 9), ('c', 2), ('d', 7))]
    assert [prompts[i]['name'] for i in tg.smoke_picks(prompts)] == ['b', 'c']


def test_the_guard_samples_the_base_and_full_strength_by_default():
    parsed = tg.parse_args(['run', '--model', 'm', '--adapter', 'a', '--prompts', 'p', '--out', 'o'])
    assert parsed.alphas == '16' and parsed.time_limit_minutes == tg.TIME_LIMIT_MINUTES
    parsed = tg.parse_args(['smoke', '--model', 'm', '--adapter', 'a', '--prompts', 'p', '--out', 'o'])
    assert parsed.alphas == '16' and parsed.samples == 2


def test_judge_goes_on_with_an_arm_that_shows_no_effect_and_stops_on_a_kill(tmp_path, capsys):
    path = tmp_path / 'samples.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in arm_rows('base') + arm_rows('alpha16')))
    assert tg.main(['judge', str(path)]) == 0
    assert 'guard: pass alpha16 (no-effect)' in capsys.readouterr().out
    rows = arm_rows('base') + [{**r, 'thought_tokens': r['thought_tokens'] * 0.8} for r in arm_rows('alpha16')]
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    assert tg.main(['judge', str(path)]) == 0
    assert 'guard: pass alpha16 (effect)' in capsys.readouterr().out


@pytest.mark.parametrize('run', ['results/kaggle/v3-cap39/run', 'results/teacher/fresh-3'])
def test_prompts_refuse_a_competition_or_fresh_run(tmp_path, run):
    import rent_gpu

    assert tg.REFUSED_SOURCES == rent_gpu.REFUSED_SOURCES
    with pytest.raises(SystemExit, match='competition or fresh'):
        tg.main(['prompts', '--served', str(tmp_path / run), '--provenance', 'p', '--template', 't', '--tokenizer',
                 'k', '--out', str(tmp_path / 'g.jsonl')])
    assert not (tmp_path / 'g.jsonl').exists()
