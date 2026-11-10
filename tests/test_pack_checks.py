import json
import shutil
from pathlib import Path

import pytest

import report

ROOT = Path(__file__).resolve().parent.parent
MODEL = 'gemma-4-31b-it-qat-w4a16-ct'


@pytest.fixture(scope='module')
def pack():
    import pack as module
    return module


@pytest.fixture
def sub(tmp_path):
    dest = tmp_path / 'submission'
    shutil.copytree(ROOT / 'submission', dest)
    return dest


def run_check(pack, submission):
    return pack.check(submission, 120, 45.0, 20.0)


def append_prompt(submission, text):
    prompt = submission / 'prompts' / 'system.md'
    prompt.write_text(prompt.read_text() + '\n' + text + '\n')


@pytest.mark.parametrize('name', ['submission', 'submission-e4b'])
def test_shipped_submissions_have_no_problems(pack, name):
    assert run_check(pack, ROOT / name) == []


def test_unknown_placeholder_is_rejected(pack, sub):
    append_prompt(sub, 'Use {foo} here.')
    problems = run_check(pack, sub)
    assert any('{foo}' in p and 'not set by the harness' in p for p in problems)


def test_required_hints_placeholder_is_rejected(pack, sub):
    append_prompt(sub, 'Hints: {hints}')
    problems = run_check(pack, sub)
    assert any('{hints}' in p and 'not set by the harness' in p for p in problems)


def test_array_tool_is_rejected(pack, sub):
    agent = sub / 'agent.yaml'
    agent.write_text(agent.read_text().replace('  - run_command\n', '  - run_command\n  - get_code_subgraph\n'))
    problems = run_check(pack, sub)
    assert any('get_code_subgraph' in p and 'array argument' in p for p in problems)


@pytest.mark.parametrize('name', ['LICENSE', 'notes.sh'])
def test_file_without_allowed_extension_is_rejected(pack, sub, name):
    (sub / name).write_text('x\n')
    problems = run_check(pack, sub)
    assert any('without an allowed extension' in p and name in p for p in problems)


def test_known_placeholders_are_accepted(pack, sub):
    append_prompt(sub, 'Task: {problem_description}\nHints: {hints?}')
    assert run_check(pack, sub) == []


def test_json_literal_in_prompt_is_accepted(pack, sub):
    append_prompt(sub, 'Example call: {"a": 1}')
    assert run_check(pack, sub) == []


def write_timing_meta(path: Path, submission: Path, label='dev40-a', n=40, cap=4.5, model=MODEL, cut=0) -> Path:
    """A timing_meta.json as tools/report.py writes it for a run of `submission`; `cut` tasks end at the cap."""
    full, config = report.submission_hashes(submission)
    tasks = [{'id': f't{k}', 'agent_s': 100.0 + 3 * k, 'duration_s': 110.0 + 3 * k, 'agent_s_source': 'harness'}
             for k in range(n - cut)]
    tasks += [{'id': f'c{k}', 'agent_s': cap * 60, 'duration_s': cap * 60 + 10, 'agent_s_source': 'harness'}
              for k in range(cut)]
    path.write_text(json.dumps({
        'label': label, 'model': model, 'vllm_startup_s': 400.0, 'pre_vllm_s': 100.0,
        'run_cfg': {'label': label, 'concurrency': 1}, 'budgets': {'max_time_minutes': cap}, 'per_task': tasks,
        'submission_sha256': full, 'config_sha256': config}))
    return path


def test_timing_wiring(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    full, config = report.submission_hashes(sub)
    pack.main([str(sub), '--no-zip', '--timing', str(meta)])
    out = capsys.readouterr().out
    assert (f'run dev40-a: 40 tasks, model {MODEL}, cap 4.5 min (budgets), startup 500.0 s '
            f'(vllm_startup_s + pre_vllm_s), agent_s harness 40, submission {full[:8]}') in out
    assert f'packing submission: submission {full[:8]}, config {config[:8]}' in out
    assert 'chosen cap: 4.5 min' in out and 'warning: only one run given' in out
    assert 'submission cap 4.5 min: projection' in out
    assert 'PROBLEM' not in out and 'worst case runtime' not in out


def test_timing_prints_the_submission_cap_when_it_is_not_a_candidate(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    pack.main([str(sub), '--no-zip', '--timing', str(meta), '--caps', '4'])
    out = capsys.readouterr().out
    assert '\n     4 ' in out and '\n   4.5 ' not in out
    assert 'submission cap 4.5 min: projection' in out


def test_timing_hit_share_is_a_warning(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub, cut=8)
    pack.main([str(sub), '--no-zip', '--timing', str(meta)])
    out = capsys.readouterr().out
    assert 'warning: max_time_minutes 4.5: hit share 0.20: the cap binds for 8 of 40 dev tasks' in out
    assert 'PROBLEM' not in out


def test_timing_problem_when_the_cap_is_not_measurable(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub, cap=4.0)
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--no-zip', '--timing', str(meta), '--caps', '4'])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert 'submission cap 4.5 min: not measurable' in out
    assert 'PROBLEM: max_time_minutes 4.5 is not measurable' in out


@pytest.mark.parametrize('setup, message', [
    (lambda tmp, sub: [str(tmp / 'absent.json')], 'cannot read'),
    (lambda tmp, sub: [str(tmp / 'bad.json')], 'not valid JSON'),
    (lambda tmp, sub: [str(tmp / 'list.json')], 'does not hold a JSON object'),
    (lambda tmp, sub: [str(tmp / 'a.json'), '--caps', '4.5,six'], '--caps takes minutes'),
    (lambda tmp, sub: [str(tmp / 'a.json'), '--caps', ','], '--caps names no candidate'),
    (lambda tmp, sub: [str(tmp / 'a.json'), str(tmp / 'a.json')], 'dev40-a is given more than once'),
    (lambda tmp, sub: [str(tmp / 'small.json')], 'fewer than 40'),
    (lambda tmp, sub: [str(tmp / 'a.json'), str(tmp / 'other.json')], 'different submissions'),
    (lambda tmp, sub: [str(tmp / 'e4b.json')], 'gemma-4-e4b'),
    (lambda tmp, sub: [str(tmp / 'no-tasks.json')], 'per_task'),
])
def test_timing_refusals_exit_through_the_timing_message(pack, sub, tmp_path, capsys, setup, message):
    (tmp_path / 'bad.json').write_text('{"label": ')
    (tmp_path / 'list.json').write_text('[]')
    write_timing_meta(tmp_path / 'a.json', sub)
    write_timing_meta(tmp_path / 'small.json', sub, label='smoke6', n=6)
    write_timing_meta(tmp_path / 'e4b.json', sub, label='e4b', model='gemma-4-e4b-it-qat-w4a16-ct')
    other = tmp_path / 'other'
    shutil.copytree(sub, other)
    append_prompt(other, 'Be brief.')
    write_timing_meta(tmp_path / 'other.json', other, label='dev40-b')
    meta = json.loads((tmp_path / 'a.json').read_text())
    del meta['per_task']
    (tmp_path / 'no-tasks.json').write_text(json.dumps(meta))
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--no-zip', '--timing', *setup(tmp_path, sub)])
    assert str(exc.value.code).startswith('timing: ') and message in str(exc.value.code)
    assert 'compiled root agent' not in capsys.readouterr().out


def test_ignored_flags_are_noted(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    pack.main([str(sub), '--no-zip', '--timing', str(meta), '--setup-seconds', '30', '--measured-cap-minutes', '4'])
    out = capsys.readouterr().out
    assert 'note: --setup-seconds is ignored with --timing' in out
    assert 'note: --measured-cap-minutes is ignored: every run records the cap it was taken at' in out
    pack.main([str(sub), '--no-zip', '--measured-cap-minutes', '4'])
    assert 'note: --measured-cap-minutes is ignored without --timing' in capsys.readouterr().out
