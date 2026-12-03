import hashlib
import json
import re
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import yaml

import report
import timing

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


def write_timing_meta(path: Path, submission: Path, label='dev40-a', n=40, cap=4.5, model=MODEL, cut=0,
                      limits: dict | None = None, source='harness') -> Path:
    """A timing_meta.json as tools/report.py writes it for a run of `submission`; `cut` tasks end at the cap."""
    full, config = report.submission_hashes(submission)
    section = yaml.safe_load((submission / 'eval_config.yaml').read_text())['evaluation']
    budgets = {k: section[k] for k in ('timeout_seconds', 'max_tool_calls', 'max_turns')}
    budgets.update(limits or {}, max_time_minutes=cap)
    tasks = [{'id': f't{k}', 'agent_s': 100.0 + 3 * k, 'duration_s': 110.0 + 3 * k, 'agent_s_source': source,
              'resolved': k % 2 == 0} for k in range(n - cut)]
    tasks += [{'id': f'c{k}', 'agent_s': cap * 60, 'duration_s': cap * 60 + 10, 'agent_s_source': 'harness',
               'resolved': False} for k in range(cut)]
    path.write_text(json.dumps({
        'label': label, 'model': model, 'vllm_startup_s': 400.0, 'pre_vllm_s': 100.0,
        'run_cfg': {'label': label, 'concurrency': 1}, 'budgets': budgets, 'health': {'verdict': 'healthy', 'reasons': [], 'checks': {}}, 'per_task': tasks,
        'submission_sha256': full, 'config_sha256': config}))
    return path


SCORED = {'ref': 'r1', 'config': 'c', 'sent_utc': '2026-11-11T00:00:00Z', 'scored_by_utc': '2026-11-11T10:00:00Z',
          'dev_mean_task_s': 200.0, 'dev_run': 'x', 'cap_minutes': 4.5, 'startup_s': 600.0, 'hidden_tasks': 120,
          'note': ''}


def scored_file(tmp_path: Path, entries: list | None = None) -> Path:
    """Scored runs for a test; the default is none, which leaves the floor at the old 1.10."""
    path = tmp_path / 'scored.json'
    path.write_text(json.dumps([] if entries is None else entries))
    return path


def scored_args(tmp_path: Path) -> list[str]:
    return ['--scored-runs', str(scored_file(tmp_path))]


def test_timing_wiring(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    full, config = report.submission_hashes(sub)
    pack.main([str(sub), '--no-zip', *scored_args(tmp_path), '--timing', str(meta)])
    out = capsys.readouterr().out
    assert (f'run dev40-a: 40 tasks, model {MODEL}, cap 4.5 min (budgets), startup 500.0 s '
            f'(vllm_startup_s + pre_vllm_s), agent_s harness 40, submission {full[:8]}') in out
    assert f'packing submission: submission {full[:8]}, config {config[:8]}' in out
    assert 'chosen cap: 4.5 min' in out and 'warning: only one run given' in out
    assert 'submission cap 4.5 min: projection' in out
    assert 'PROBLEM' not in out and 'worst case runtime' not in out


def test_timing_prints_the_submission_cap_when_it_is_not_a_candidate(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    pack.main([str(sub), '--no-zip', *scored_args(tmp_path), '--timing', str(meta), '--caps', '4'])
    out = capsys.readouterr().out
    assert '\n     4 ' in out and '\n   4.5 ' not in out
    assert 'submission cap 4.5 min: projection' in out


def test_timing_hit_share_is_a_warning(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub, cut=8)
    pack.main([str(sub), '--no-zip', *scored_args(tmp_path), '--timing', str(meta)])
    out = capsys.readouterr().out
    assert 'warning: max_time_minutes 4.5: hit share 0.20: the cap binds for 8 of 40 dev tasks' in out
    assert 'PROBLEM' not in out


def test_timing_problem_when_the_cap_is_not_measurable(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub, cap=4.0)
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--no-zip', *scored_args(tmp_path), '--timing', str(meta), '--caps', '4'])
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
    (lambda tmp, sub: [str(tmp / 'calls.json')], 'max_tool_calls was 40'),
    (lambda tmp, sub: [str(tmp / 'config.json')], 'measured config'),
    (lambda tmp, sub: [str(tmp / 'no-budgets.json'), '--measured-cap-minutes', '4.5'], 'records no budgets'),
    (lambda tmp, sub: [str(tmp / 'no-health.json')], 'records no health verdict'),
    (lambda tmp, sub: [str(tmp / 'unhealthy.json')], 'llm errors 3'),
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
    write_timing_meta(tmp_path / 'calls.json', sub, limits={'max_tool_calls': 40})
    meta = json.loads((tmp_path / 'a.json').read_text())
    (tmp_path / 'config.json').write_text(json.dumps({**meta, 'config_sha256': 'f' * 64}))
    (tmp_path / 'no-budgets.json').write_text(json.dumps({k: v for k, v in meta.items() if k != 'budgets'}))
    (tmp_path / 'no-health.json').write_text(json.dumps({k: v for k, v in meta.items() if k != 'health'}))
    (tmp_path / 'unhealthy.json').write_text(json.dumps(
        {**meta, 'health': {'verdict': 'unhealthy', 'reasons': ['llm errors 3'], 'checks': {}}}))
    del meta['per_task']
    (tmp_path / 'no-tasks.json').write_text(json.dumps(meta))
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--no-zip', *scored_args(tmp_path), '--timing', *setup(tmp_path, sub)])
    assert str(exc.value.code).startswith('timing: ') and message in str(exc.value.code)
    assert 'compiled root agent' not in capsys.readouterr().out


def test_ignored_flags_are_noted(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    pack.main([str(sub), '--no-zip', *scored_args(tmp_path), '--timing', str(meta), '--setup-seconds', '30',
               '--measured-cap-minutes', '4'])
    out = capsys.readouterr().out
    assert 'note: --setup-seconds is ignored with --timing' in out
    assert 'note: --measured-cap-minutes is ignored: every run records the cap it was taken at' in out
    pack.main([str(sub), '--no-zip', '--measured-cap-minutes', '4'])
    assert 'note: --measured-cap-minutes is ignored without --timing' in capsys.readouterr().out


def test_the_hidden_factor_defaults_to_the_floor_and_the_floor_run_is_printed(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    # (36000 - 600) / (120 * 200) = 1.475, so the floor is 1.48.
    scored = scored_file(tmp_path, [SCORED])
    pack.main([str(sub), '--no-zip', '--scored-runs', str(scored), '--timing', str(meta)])
    out = capsys.readouterr().out
    assert 'hidden factor 1.48,' in out
    assert 'hidden factor floor 1.48 is set by scored run r1 (implied 1.475, an upper bound)' in out


def test_the_printed_floor_line_says_when_no_scored_run_sets_it(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    pack.main([str(sub), '--no-zip', *scored_args(tmp_path), '--timing', str(meta)])
    out = capsys.readouterr().out
    assert 'hidden factor 1.1,' in out
    assert 'hidden factor floor 1.10: no scored run implies more' in out


def test_a_hidden_factor_below_the_floor_names_the_scored_run(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    scored = scored_file(tmp_path, [SCORED])
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--no-zip', '--scored-runs', str(scored), '--timing', str(meta),
                   '--hidden-factor', '1.4'])
    message = str(exc.value.code)
    assert message.startswith('timing: ') and 'hidden factor 1.4 is below the 1.48 floor' in message
    assert 'scored run r1' in message
    assert 'compiled root agent' not in capsys.readouterr().out
    pack.main([str(sub), '--no-zip', '--scored-runs', str(scored), '--timing', str(meta), '--hidden-factor', '1.48'])
    assert 'hidden factor 1.48,' in capsys.readouterr().out


@pytest.mark.parametrize('value', ['nan', 'inf'])
def test_a_hidden_factor_that_is_not_finite_is_an_argument_error(pack, sub, tmp_path, capsys, value):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--no-zip', *scored_args(tmp_path), '--timing', str(meta),
                   '--hidden-factor', value])
    assert exc.value.code == 2 and 'finite' in capsys.readouterr().err


def test_a_dev_row_with_a_nan_duration_refuses_the_gate(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    run = json.loads(meta.read_text())
    run['per_task'][3]['duration_s'] = float('nan')
    meta.write_text(json.dumps(run))
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--no-zip', *scored_args(tmp_path), '--timing', str(meta)])
    message = str(exc.value.code)
    assert message.startswith('timing: ') and 'task t3' in message and 'duration_s' in message
    assert 'chosen cap' not in capsys.readouterr().out


def test_the_default_scored_runs_file_is_recorded_as_the_default(pack, sub, tmp_path, monkeypatch):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    default = scored_file(tmp_path)
    monkeypatch.setattr(pack, 'SCORED_RUNS', default)
    out = tmp_path / 'submission.zip'
    pack.main([str(sub), '--out', str(out), '--timing', str(meta)])
    record = json.loads((tmp_path / 'submission.gate.json').read_text())
    assert record['scored_runs_default'] is True and record['scored_runs_path'] == str(default)
    assert not any('not the default' in w for w in record['warnings'])


def test_a_non_default_scored_runs_file_is_warned_about_on_screen(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    pack.main([str(sub), '--no-zip', *scored_args(tmp_path), '--timing', str(meta)])
    out = capsys.readouterr().out
    assert f'warning: scored runs file {tmp_path / "scored.json"} is not the default data/scored_runs.json' in out


def test_a_missing_default_scored_runs_file_is_refused(pack, sub, tmp_path, capsys, monkeypatch):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    monkeypatch.setattr(pack, 'SCORED_RUNS', tmp_path / 'absent.json')
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--no-zip', '--timing', str(meta)])
    assert str(exc.value.code).startswith('timing: ') and 'cannot read' in str(exc.value.code)
    assert 'absent.json' in str(exc.value.code)


def test_a_malformed_scored_runs_file_is_refused(pack, sub, tmp_path):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    bad = tmp_path / 'bad.json'
    bad.write_text('{"ref": "r1"}')
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--no-zip', '--scored-runs', str(bad), '--timing', str(meta)])
    assert 'is not a list' in str(exc.value.code)
    bad.write_text('[')
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--no-zip', '--scored-runs', str(bad), '--timing', str(meta)])
    assert 'not valid JSON' in str(exc.value.code)


def test_the_real_scored_runs_file_parses_and_gives_a_floor_of_at_least_1_44(pack):
    floor = timing.hidden_factor_floor(pack.load_scored_runs(pack.SCORED_RUNS))
    assert floor.value >= 1.44 and floor.ref == '58218140'


GATE_KEYS = {'zip_sha256', 'submission', 'submission_sha256', 'config_sha256', 'max_time_minutes', 'projection_h',
             'worst_case_h', 'hidden_factor', 'hidden_tasks', 'measured_cap_minutes', 'uncertain_rows', 'runs',
             'hidden_factor_floor', 'hidden_factor_source', 'scored_runs_path', 'scored_runs_sha256',
             'scored_runs_default', 'warnings', 'created', 'verdict', 'paired_bound_h', 'paired_reference', 'eligible_by', 'paired_reference_dev_timing',
             'paired_reference_dev_timing_sha256', 'paired_bound_plain_h', 'paired_bound_reweighted_h',
             'paired_resolved_share_ref', 'paired_resolved_share_cand', 'cap_shift_bound_h', 'cap_shift_reference'}


def test_gate_record_is_written_next_to_the_zip(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub, cut=8, source='trace_upper_bound')
    out = tmp_path / 'out' / 'submission.zip'
    pack.main([str(sub), '--out', str(out), *scored_args(tmp_path), '--timing', str(meta)])
    record_path = out.parent / 'submission.gate.json'
    record = json.loads(record_path.read_text(encoding='utf-8'))
    full, config = report.submission_hashes(sub)
    assert set(record) == GATE_KEYS
    assert record['zip_sha256'] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert (record['submission'], record['submission_sha256'], record['config_sha256']) == ('submission', full, config)
    assert record['verdict'] == 'pass' and record['max_time_minutes'] == 4.5 and record['measured_cap_minutes'] == 4.5
    assert record['hidden_tasks'] == 120 and record['hidden_factor'] == 1.1 and record['uncertain_rows'] == 32
    assert record['hidden_factor_floor'] == 1.1 and record['hidden_factor_source'] is None
    assert (record['paired_bound_h'], record['paired_reference'], record['eligible_by']) == (None, None, 'projection')
    assert record['paired_reference_dev_timing'] is None and record['paired_reference_dev_timing_sha256'] is None
    assert [record[k] for k in ('paired_bound_plain_h', 'paired_bound_reweighted_h', 'paired_resolved_share_ref',
                                'paired_resolved_share_cand')] == [None] * 4
    scored_path = tmp_path / 'scored.json'
    assert record['scored_runs_path'] == str(scored_path) and record['scored_runs_default'] is False
    assert record['scored_runs_sha256'] == hashlib.sha256(scored_path.read_bytes()).hexdigest()
    assert any('not the default' in w and str(scored_path) in w and 'floor and the paired reference' in w
               for w in record['warnings'])
    assert record['runs'] == [{'label': 'dev40-a', 'tasks': 40, 'submission_sha256': full}]
    assert any('hit share 1.00' in w for w in record['warnings'])
    assert any('only one run' in w for w in record['warnings'])
    assert isinstance(record['projection_h'], float) and isinstance(record['worst_case_h'], float)
    assert re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ', record['created'])
    assert record_path.read_text(encoding='utf-8').startswith('{\n  "')
    assert f'gate record written to {record_path}' in capsys.readouterr().out


def test_zip_without_timing_gets_no_record_and_loses_a_stale_one(pack, sub, tmp_path):
    out = tmp_path / 'submission.zip'
    stale = tmp_path / 'submission.gate.json'
    stale.write_text('{}')
    pack.main([str(sub), '--out', str(out)])
    assert out.exists() and not stale.exists()


def test_no_record_with_no_zip(pack, sub, tmp_path):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    pack.main([str(sub), '--no-zip', '--out', str(tmp_path / 'submission.zip'), *scored_args(tmp_path),
               '--timing', str(meta)])
    assert not (tmp_path / 'submission.gate.json').exists()


def test_no_record_when_a_check_fails(pack, sub, tmp_path):
    meta = write_timing_meta(tmp_path / 'a.json', sub, cap=4.0)
    out = tmp_path / 'submission.zip'
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--out', str(out), *scored_args(tmp_path), '--timing', str(meta), '--caps', '4'])
    assert exc.value.code == 1
    assert not out.exists() and not (tmp_path / 'submission.gate.json').exists()
    append_prompt(sub, 'Use {foo} here.')
    meta = write_timing_meta(tmp_path / 'b.json', sub)
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--out', str(out), *scored_args(tmp_path), '--timing', str(meta)])
    assert exc.value.code == 1
    assert not out.exists() and not (tmp_path / 'submission.gate.json').exists()


def test_record_holds_the_warnings_that_check_prints(pack, sub, tmp_path, capsys):
    append_prompt(sub, 'Hint: {foo?}')
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    out = tmp_path / 'submission.zip'
    pack.main([str(sub), '--out', str(out), *scored_args(tmp_path), '--timing', str(meta)])
    printed = [line.removeprefix('warning: ') for line in capsys.readouterr().out.splitlines()
               if line.startswith('warning: ')]
    record = json.loads((tmp_path / 'submission.gate.json').read_text())
    assert any("optional placeholder '{foo?}'" in w for w in record['warnings'])
    assert sorted(record['warnings']) == sorted(printed)


def test_submission_changed_while_packing_is_refused(pack, sub, tmp_path, capsys, monkeypatch):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    out = tmp_path / 'submission.zip'
    zip_submission = pack.zip_submission

    def edit_then_zip(submission, target):
        append_prompt(submission, 'Added after the gate.')
        zip_submission(submission, target)

    monkeypatch.setattr(pack, 'zip_submission', edit_then_zip)
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--out', str(out), *scored_args(tmp_path), '--timing', str(meta)])
    assert exc.value.code == 1
    assert 'PROBLEM: the submission changed while packing' in capsys.readouterr().out
    assert not out.exists() and not (tmp_path / 'submission.gate.json').exists()


def test_gate_record_is_written_through_a_temporary_file(pack, sub, tmp_path, monkeypatch):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    out = tmp_path / 'out' / 'submission.zip'
    replaced = []
    real_replace = pack.os.replace
    monkeypatch.setattr(pack.os, 'replace', lambda src, dst: (replaced.append((Path(src), Path(dst))),
                                                              real_replace(src, dst)))
    pack.main([str(sub), '--out', str(out), *scored_args(tmp_path), '--timing', str(meta)])
    assert len(replaced) == 1 and replaced[0][1] == out.parent / 'submission.gate.json'
    assert replaced[0][0].parent == out.parent and not replaced[0][0].exists()
    assert sorted(p.name for p in out.parent.iterdir()) == ['submission.gate.json', 'submission.zip']


def test_gate_record_names_the_scored_run_that_sets_the_floor(pack, sub, tmp_path):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    out = tmp_path / 'submission.zip'
    pack.main([str(sub), '--out', str(out), '--scored-runs', str(scored_file(tmp_path, [SCORED])),
               '--timing', str(meta)])
    record = json.loads((tmp_path / 'submission.gate.json').read_text())
    assert record['hidden_factor'] == 1.48 and record['hidden_factor_floor'] == 1.48
    assert record['hidden_factor_source'] == 'r1'


def paired_scored(tmp_path: Path, sub: Path, done='2026-11-11T10:00:00Z', key=True, pin=None) -> Path:
    """A scored run whose dev run has the candidate's own tasks, so D(k) is the 5 s overrun and bound = T_ref + 120 * 5 / 3600.

    pin is None for an entry that does not pin its file, True for the file's own hash, or a hash to pin."""
    entry = dict(SCORED, scored_by_utc=done, dev_run='ref-dev', startup_s=500.0, public_resolved=1, public_tasks=2)
    if key:
        path = write_timing_meta(tmp_path / 'ref.json', sub, label='ref-dev')
        entry['dev_timing_meta'] = str(path)
        if pin is not None:
            entry['dev_timing_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest() if pin is True else pin
    return scored_file(tmp_path, [entry])


def test_a_cap_that_fails_the_projection_packs_by_the_paired_bound(pack, sub, tmp_path, capsys):
    # Factor 2.5 puts the projection near 14 h; the bound is T_ref = 10 h plus 120 * 5 / 3600 for the overrun.
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    scored = paired_scored(tmp_path, sub)
    out = tmp_path / 'out' / 'submission.zip'
    pack.main([str(sub), '--out', str(out), '--scored-runs', str(scored), '--timing', str(meta),
               '--hidden-factor', '2.5'])
    text = capsys.readouterr().out
    both = 'plain 10.17 h, reweighted 10.17 h'
    assert f'eligible (paired bound against r1, plain sets it: {both})' in text and 'PROBLEM' not in text
    assert f'paired bound 10.17 h against r1 ({both}; plain sets it), eligible by paired bound' in text
    record = json.loads((out.parent / 'submission.gate.json').read_text(encoding='utf-8'))
    assert record['paired_bound_h'] == pytest.approx(10 + 120 * 5 / 3600, abs=1e-9)
    # The reference is the candidate's own tasks, so both bounds are the overrun, and half the tasks are solved.
    assert record['paired_bound_plain_h'] == pytest.approx(10 + 120 * 5 / 3600, abs=1e-9)
    assert record['paired_bound_reweighted_h'] == pytest.approx(10 + 120 * 5 / 3600, abs=1e-9)
    assert (record['paired_resolved_share_ref'], record['paired_resolved_share_cand']) == (0.5, 0.5)
    assert (record['paired_reference'], record['eligible_by']) == ('r1', 'paired bound')
    ref_file = tmp_path / 'ref.json'
    assert record['paired_reference_dev_timing'] == str(ref_file)
    assert record['paired_reference_dev_timing_sha256'] == hashlib.sha256(ref_file.read_bytes()).hexdigest()


def test_a_cap_that_passes_the_projection_keeps_its_figures_when_a_bound_exists(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    out = tmp_path / 'out' / 'submission.zip'
    pack.main([str(sub), '--out', str(out), '--scored-runs', str(paired_scored(tmp_path, sub)), '--timing', str(meta)])
    record = json.loads((out.parent / 'submission.gate.json').read_text(encoding='utf-8'))
    assert record['paired_bound_h'] == pytest.approx(10 + 120 * 5 / 3600, abs=1e-9)
    assert (record['paired_reference'], record['eligible_by']) == ('r1', 'projection')
    assert 'eligible by projection' in capsys.readouterr().out


def test_a_cap_that_fails_both_rules_is_refused_with_both_reasons(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    scored = paired_scored(tmp_path, sub, done='2026-11-11T11:30:00Z')
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--no-zip', '--scored-runs', str(scored), '--timing', str(meta), '--hidden-factor', '2.5'])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert 'PROBLEM: max_time_minutes 4.5 is not eligible' in out
    assert 'failed projection' in out and 'paired bound 11.67 h against r1 is over 11 h' in out


def test_a_scored_run_without_a_dev_timing_file_gives_no_bound(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    pack.main([str(sub), '--no-zip', '--scored-runs', str(paired_scored(tmp_path, sub, key=False)), '--timing', str(meta)])
    out = capsys.readouterr().out
    assert 'paired bound against r1 not available at 4.5 min: the scored run names no dev_timing_meta' in out


def test_a_dev_timing_file_that_is_missing_gives_no_bound_and_no_error(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    entry = dict(SCORED, dev_timing_meta=str(tmp_path / 'absent.json'))
    pack.main([str(sub), '--no-zip', '--scored-runs', str(scored_file(tmp_path, [entry])), '--timing', str(meta)])
    out = capsys.readouterr().out
    assert 'not available at 4.5 min: cannot read' in out and 'absent.json' in out and 'PROBLEM' not in out


def test_a_relative_dev_timing_path_is_read_from_the_repository_root(pack):
    entry = dict(SCORED, dev_timing_meta='no/such/dir/timing_meta.json')
    refs = pack.load_references([entry])
    assert refs[0].unavailable.startswith('cannot read ' + str(ROOT / 'no/such/dir/timing_meta.json'))


def real_scored_run(pack, ref='58218140'):
    return next(e for e in pack.load_scored_runs(pack.SCORED_RUNS) if e['ref'] == ref)


def test_the_real_scored_run_names_a_dev_timing_file(pack):
    assert real_scored_run(pack)['dev_timing_meta'] == 'results/kaggle/31b-v0-base1/output/timing_meta.json'


def test_a_dev_timing_file_of_another_run_gives_no_bound(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    entry = dict(SCORED, dev_run='ref-dev', dev_timing_meta=str(write_timing_meta(tmp_path / 'ref.json', sub,
                                                                                   label='other-run')))
    pack.main([str(sub), '--no-zip', '--scored-runs', str(scored_file(tmp_path, [entry])), '--timing', str(meta)])
    out = capsys.readouterr().out
    assert "is run 'other-run', but the scored run names dev_run 'ref-dev'" in out


def test_a_malformed_dev_timing_file_gives_no_bound_and_no_traceback(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    ref_path = write_timing_meta(tmp_path / 'ref.json', sub, label='ref-dev')
    ref = json.loads(ref_path.read_text())
    del ref['per_task'][3]['agent_s']
    ref_path.write_text(json.dumps(ref))
    entry = dict(SCORED, dev_run='ref-dev', dev_timing_meta=str(ref_path), public_resolved=1, public_tasks=2)
    pack.main([str(sub), '--no-zip', '--scored-runs', str(scored_file(tmp_path, [entry])), '--timing', str(meta)])
    assert 'not available at 4.5 min: the reference dev run is not well formed' in capsys.readouterr().out


def test_an_entry_that_does_not_pin_its_dev_timing_file_warns_in_the_output_and_the_record(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    out = tmp_path / 'out' / 'submission.zip'
    pack.main([str(sub), '--out', str(out), '--scored-runs', str(paired_scored(tmp_path, sub)), '--timing', str(meta)])
    text = capsys.readouterr().out
    warning = 'entry r1 does not pin its dev timing file (no dev_timing_sha256)'
    assert f'warning: {warning}' in text and 'paired bound 10.17 h against r1' in text
    record = json.loads((out.parent / 'submission.gate.json').read_text(encoding='utf-8'))
    assert warning in record['warnings'] and record['paired_bound_h'] is not None


def test_a_pinned_dev_timing_file_gives_a_bound_and_no_pin_warning(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    pack.main([str(sub), '--no-zip', '--scored-runs', str(paired_scored(tmp_path, sub, pin=True)),
               '--timing', str(meta)])
    text = capsys.readouterr().out
    assert 'does not pin' not in text and 'not available' not in text and 'paired bound 10.17 h' in text


def test_a_dev_timing_file_that_differs_from_its_pin_gives_no_bound(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    actual = hashlib.sha256((write_timing_meta(tmp_path / 'ref.json', sub, label='ref-dev')).read_bytes()).hexdigest()
    pack.main([str(sub), '--no-zip', '--scored-runs', str(paired_scored(tmp_path, sub, pin='f' * 64)),
               '--timing', str(meta)])
    text = capsys.readouterr().out
    assert f'sha256 {actual[:12]}, but the entry pins {"f" * 12}' in text and 'paired bound 10.17 h' not in text


def test_the_real_scored_run_pins_its_dev_timing_file(pack):
    entry = real_scored_run(pack)
    # results/ is not in git, so a fresh checkout has the entry but not the file it pins.
    if not (ROOT / entry['dev_timing_meta']).exists():
        pytest.skip('the dev timing file is not in this checkout')
    [ref] = pack.load_references([entry])
    assert ref.pinned_sha256 == ref.dev_timing_sha256 and ref.unavailable is None


def test_an_entry_whose_scorer_would_have_beaten_our_kernel_refuses_the_gate(pack, sub, tmp_path, capsys):
    # 00:00 to 01:00 against a dev time of 6.83 h: the factor is under 1.0, so the times are mistyped.
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    entry = dict(SCORED, scored_by_utc='2026-11-11T01:00:00Z')
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--no-zip', '--scored-runs', str(scored_file(tmp_path, [entry])), '--timing', str(meta)])
    captured = capsys.readouterr()
    assert exc.value.code not in (0, None)
    message = str(exc.value.code)
    assert message.startswith('timing: ') and 'scored run r1' in message and '1.00 h' in message
    assert '6.83 h' in message and 'sent_utc and scored_by_utc' in message
    assert captured.out == '' and 'Traceback' not in captured.err


def test_the_real_scored_run_records_its_public_result(pack):
    entry = real_scored_run(pack)
    assert (entry['public_resolved'], entry['public_tasks']) == (7, 58)


def test_an_entry_with_a_malformed_public_result_refuses_the_gate_and_names_the_entry(pack, sub, tmp_path):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    entry = dict(SCORED, public_resolved=59, public_tasks=58)
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--no-zip', '--scored-runs', str(scored_file(tmp_path, [entry])), '--timing', str(meta)])
    assert 'scored run r1: public_resolved 59 is above public_tasks 58' in str(exc.value.code)


def test_an_entry_without_a_public_result_gives_no_bound(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    entry = dict(json.loads(paired_scored(tmp_path, sub).read_text())[0])
    del entry['public_tasks']
    pack.main([str(sub), '--no-zip', '--scored-runs', str(scored_file(tmp_path, [entry])), '--timing', str(meta)])
    assert 'not available at 4.5 min: the scored run names no public_resolved and public_tasks' in capsys.readouterr().out


def limits_of(submission: Path) -> dict:
    section = yaml.safe_load((submission / 'eval_config.yaml').read_text())['evaluation']
    return {key: section[key] for key in timing.LIMIT_KEYS}


def set_budget(submission: Path, **budgets) -> None:
    """Change keys of eval_config.yaml, which leaves the submission's config hash as it is."""
    path = submission / 'eval_config.yaml'
    config = yaml.safe_load(path.read_text())
    config['evaluation'].update(budgets)
    path.write_text(yaml.safe_dump(config))


def shift_scored(tmp_path: Path, sub: Path, done='2026-11-11T10:00:00Z', config=None, **entry) -> Path:
    """A scored run of the submission's own config and limits at cap 4 min that names no dev timing file: no paired
    bound, and a cap-shift bound of T_ref + 120 * 0.5 / 60 = T_ref + 1 h for the submission's 4.5 min. config replaces
    the hash and a key in entry that key; a key given as None is left out."""
    row = {**SCORED, 'scored_by_utc': done, 'cap_minutes': 4.0,
           'config_sha256': report.submission_hashes(sub)[1] if config is None else config, **limits_of(sub), **entry}
    return scored_file(tmp_path, [{key: value for key, value in row.items() if value is not None}])


def test_a_cap_that_fails_the_projection_packs_by_the_cap_shift_bound(pack, sub, tmp_path, capsys):
    # Factor 2.5 puts the projection near 14 h and no paired bound exists; T_ref 10 h plus 1 h is 11 h.
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    out = tmp_path / 'out' / 'submission.zip'
    pack.main([str(sub), '--out', str(out), '--scored-runs', str(shift_scored(tmp_path, sub)), '--timing', str(meta),
               '--hidden-factor', '2.5'])
    text = capsys.readouterr().out
    assert 'PROBLEM' not in text and 'eligible (cap-shift bound 11.00 h from r1)' in text
    assert 'paired bound not available, cap-shift bound 11.00 h from r1, eligible by cap-shift bound' in text
    record = json.loads((out.parent / 'submission.gate.json').read_text(encoding='utf-8'))
    assert (record['cap_shift_bound_h'], record['cap_shift_reference']) == (11.0, 'r1')
    assert (record['paired_bound_h'], record['paired_reference']) == (None, None)
    assert record['eligible_by'] == 'cap-shift bound'
    assert any('not the default' in w and 'and the cap-shift one, may not be the repository' in w
               for w in record['warnings'])


def test_a_cap_shift_bound_over_its_limit_is_refused_with_its_figure(pack, sub, tmp_path, capsys):
    # 36 s more than 11 h: 12.01 h.
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    scored = shift_scored(tmp_path, sub, done='2026-11-11T11:00:36Z')
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--no-zip', '--scored-runs', str(scored), '--timing', str(meta), '--hidden-factor', '2.5'])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert ('PROBLEM: max_time_minutes 4.5 is not eligible under ADR-009 and ADR-011: failed projection; '
            'cap-shift bound 12.01 h from r1 is over 12 h') in out


def test_a_scored_run_of_another_config_gives_no_cap_shift_bound(pack, sub, tmp_path, capsys):
    # The entry carries the hash of the whole submission, which is not the config hash: it counts eval_config.yaml.
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    scored = shift_scored(tmp_path, sub, config=report.submission_hashes(sub)[0])
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--no-zip', '--scored-runs', str(scored), '--timing', str(meta), '--hidden-factor', '2.5'])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert 'PROBLEM: max_time_minutes 4.5 is not eligible' in out and 'cap-shift bound' not in out


def test_gate_record_has_no_cap_shift_bound_without_a_scored_run_of_the_config(pack, sub, tmp_path):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    out = tmp_path / 'submission.zip'
    pack.main([str(sub), '--out', str(out), '--scored-runs', str(scored_file(tmp_path, [SCORED])),
               '--timing', str(meta)])
    record = json.loads((tmp_path / 'submission.gate.json').read_text())
    assert (record['cap_shift_bound_h'], record['cap_shift_reference']) == (None, None)


def test_an_entry_with_a_malformed_config_hash_refuses_the_gate_and_names_the_entry(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--no-zip', '--scored-runs', str(shift_scored(tmp_path, sub, config='C' * 64)),
                   '--timing', str(meta)])
    assert str(exc.value.code).startswith('timing: scored run r1: config_sha256 is not 64 lowercase hex characters')
    assert 'chosen cap' not in capsys.readouterr().out


def assert_refused_without_a_cap_shift_bound(pack, sub: Path, scored: Path, meta: Path, capsys) -> None:
    """The pack fails its 4.5 min and no line of the output names a cap-shift bound. Factor 2.5 fails the projection."""
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--no-zip', '--scored-runs', str(scored), '--timing', str(meta), '--hidden-factor', '2.5'])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert 'PROBLEM: max_time_minutes 4.5 is not eligible' in out and 'cap-shift bound' not in out


@pytest.mark.parametrize('key, value', [('timeout_seconds', 300), ('max_tool_calls', 60), ('max_turns', 100)])
def test_a_submission_with_a_higher_limit_than_the_scored_run_of_its_config_gets_no_cap_shift_bound(pack, sub, tmp_path,
                                                                                                    capsys, key, value):
    # The scored run is of the submission as it was. Raising a limit afterwards leaves the config hash as it is, and
    # the dev run is taken with the raised limit, as the gate asks. Under one cap such sessions can run longer.
    scored = shift_scored(tmp_path, sub)
    config = report.submission_hashes(sub)[1]
    set_budget(sub, **{key: value})
    assert report.submission_hashes(sub)[1] == config and limits_of(sub)[key] == value
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    assert_refused_without_a_cap_shift_bound(pack, sub, scored, meta, capsys)


@pytest.mark.parametrize('key', timing.LIMIT_KEYS)
@pytest.mark.parametrize('step', [10, -10])
def test_a_scored_run_with_another_limit_gives_no_cap_shift_bound(pack, sub, tmp_path, capsys, key, step):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    scored = shift_scored(tmp_path, sub, **{key: limits_of(sub)[key] + step})
    assert_refused_without_a_cap_shift_bound(pack, sub, scored, meta, capsys)


def test_a_scored_run_that_names_no_limits_gives_no_cap_shift_bound(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    scored = shift_scored(tmp_path, sub, **dict.fromkeys(timing.LIMIT_KEYS))
    assert_refused_without_a_cap_shift_bound(pack, sub, scored, meta, capsys)


def test_an_entry_with_a_malformed_limit_refuses_the_gate_and_names_the_entry(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--no-zip', '--scored-runs', str(shift_scored(tmp_path, sub, max_tool_calls='30')),
                   '--timing', str(meta)])
    assert str(exc.value.code) == "timing: scored run r1: max_tool_calls is not a number: '30'"
    assert 'chosen cap' not in capsys.readouterr().out


def test_an_entry_that_contradicts_its_dev_timing_file_refuses_the_gate_by_name(pack, sub, tmp_path, capsys):
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    other = tmp_path / 'other'
    shutil.copytree(sub, other)
    append_prompt(other, 'Be brief.')
    ours, theirs = report.submission_hashes(sub)[1], report.submission_hashes(other)[1]
    for dev, message in [
        (write_timing_meta(tmp_path / 'config.json', other, label='ref-dev'),
         f"config_sha256 is {ours}, but its dev timing file (run 'ref-dev') records {theirs}"),
        (write_timing_meta(tmp_path / 'calls.json', sub, label='ref-dev', limits={'max_tool_calls': 40}),
         "max_tool_calls is 30, but its dev timing file (run 'ref-dev') records 40"),
    ]:
        scored = shift_scored(tmp_path, sub, dev_run='ref-dev', dev_timing_meta=str(dev))
        with pytest.raises(SystemExit) as exc:
            pack.main([str(sub), '--no-zip', '--scored-runs', str(scored), '--timing', str(meta)])
        assert str(exc.value.code) == f'timing: scored run r1: {message}'
        assert 'chosen cap' not in capsys.readouterr().out


@pytest.mark.parametrize('lacking', [(), ('config_sha256',), ('cap_minutes',), ('max_turns',),
                                     ('config_sha256', *timing.LIMIT_KEYS)])
def test_pack_names_a_scored_entry_that_cannot_count_for_the_cap_shift_bound(pack, sub, tmp_path, capsys, lacking):
    # The submission passes by its projection either way. A complete entry gives it a bound of 10 + 1 = 11 h and no
    # warning. An entry that lacks a key the bound compares gives none, and the output and the gate record name it
    # with what it lacks.
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    out = tmp_path / 'out' / 'submission.zip'
    scored = shift_scored(tmp_path, sub, **dict.fromkeys(lacking))
    pack.main([str(sub), '--out', str(out), '--scored-runs', str(scored), '--timing', str(meta)])
    expected = [f'entry r1 cannot count for the cap-shift figure (no {", ".join(lacking)})'] if lacking else []
    text = capsys.readouterr().out
    assert [line for line in text.splitlines() if 'cannot count' in line] == [f'warning: {w}' for w in expected]
    record = json.loads((out.parent / 'submission.gate.json').read_text(encoding='utf-8'))
    assert [w for w in record['warnings'] if 'cannot count' in w] == expected
    assert (record['cap_shift_bound_h'], record['cap_shift_reference']) == ((None, None) if lacking else (11.0, 'r1'))
    assert record['eligible_by'] == 'projection'


def real_scored_runs_with_a_config_hash(pack) -> list[dict]:
    return [entry for entry in pack.load_scored_runs(pack.SCORED_RUNS) if 'config_sha256' in entry]


def test_every_real_scored_run_carries_what_the_cap_shift_bound_compares(pack):
    # The longest interval at the cap that counts gives the figure, so an entry without its config hash, its cap or a
    # limit may leave the slower night out. Every scored run has a zip to read them from.
    entries = pack.load_scored_runs(pack.SCORED_RUNS)
    assert {'58218140', '58288400'} <= {entry['ref'] for entry in entries}
    assert [(entry['ref'], key) for entry in entries for key in timing.SHIFT_KEYS if key not in entry] == []
    assert timing.shift_warnings(entries) == []


def test_every_real_scored_run_gives_a_reference(pack):
    # An entry the code refuses stops every pack with --timing: a malformed value, or a config hash or limit that its
    # dev timing file contradicts. A dev timing file that is not in the checkout is only a reason for no paired bound.
    entries = pack.load_scored_runs(pack.SCORED_RUNS)
    assert [reference.ref for reference in pack.load_references(entries)] == [entry['ref'] for entry in entries]


def test_every_real_scored_run_with_a_config_hash_agrees_with_its_dev_run(pack):
    on_file = [entry for entry in real_scored_runs_with_a_config_hash(pack)
               if entry.get('dev_timing_meta') is not None and (ROOT / entry['dev_timing_meta']).exists()]
    if not on_file:
        pytest.skip('no dev timing file of these entries is in this checkout')
    for entry in on_file:
        run, _ = pack.read_run(ROOT / entry['dev_timing_meta'])
        typed = {key: entry.get(key) for key in ('config_sha256', *timing.LIMIT_KEYS)}
        recorded = {'config_sha256': run['config_sha256'], **{key: run['budgets'][key] for key in timing.LIMIT_KEYS}}
        assert (entry['ref'], typed) == (entry['ref'], recorded)


@pytest.mark.parametrize('ref, cap, limits', [('58218140', 4.5, (120, 30, 60)), ('58288400', 4.0, (120, 40, 60))])
def test_the_real_scored_runs_carry_the_cap_and_the_limits_of_the_zips_that_were_sent(pack, ref, cap, limits):
    # Read on 2026-11-13 from eval_config.yaml inside results/submissions/2026-11-10-31b-v0/submission.zip and
    # results/candidates/31b-v3-cap40/submission.zip, whose files give the config hashes of the two entries.
    entry = real_scored_run(pack, ref)
    assert (entry['cap_minutes'], *(entry[key] for key in timing.LIMIT_KEYS)) == (cap, *limits)


def keep_the_scored_runs_of_2026_11_13(pack, monkeypatch, *further: dict) -> None:
    """A later scored run of the v3 config would give bounds of its own, so only the two runs on file that day count,
    and after them the entries a test holds in memory. The file read stays the default one."""
    load = pack.load_scored_runs
    monkeypatch.setattr(pack, 'load_scored_runs',
                        lambda path: [e for e in load(path) if e['ref'] in ('58218140', '58288400')] + list(further))


def keep_the_scored_runs_of_2026_11_14(pack, monkeypatch) -> None:
    """The three runs on file that day. The run of 2026-11-15 at 4.7 min moves the cap that counts for caps above it,
    so the 12 h boundary this test pins is no longer the one the live file gives."""
    load = pack.load_scored_runs
    refs = ('58218140', '58288400', '58324823')
    monkeypatch.setattr(pack, 'load_scored_runs', lambda path: [e for e in load(path) if e['ref'] in refs])


def further_v3_run(pack, ref: str, cap: float, hours: float, without: tuple[str, ...] = ()) -> dict:
    """One more scored run of the v3 config and limits: the entry of 58288400 with another ref, cap and interval, less
    the keys in `without`."""
    entry = dict(real_scored_run(pack, '58288400'), ref=ref, cap_minutes=cap)
    entry['scored_by_utc'] = (datetime.fromisoformat(entry['sent_utc']) + timedelta(hours=hours)).isoformat()
    return {key: value for key, value in entry.items() if key not in without}


def v3_at(tmp_path: Path, minutes: float) -> Path:
    """A copy of the scored v3 folder with another cap, which leaves its config hash and its limits as they are."""
    sub = tmp_path / 'v3'
    shutil.copytree(ROOT / 'candidates' / 'v3-cap40', sub)
    set_budget(sub, max_time_minutes=minutes)
    return sub


def collect_measured(pack, monkeypatch) -> list:
    """What pack.measure returns during the test, so the rows behind the printed table can be read."""
    measure, measured = pack.measure, []
    monkeypatch.setattr(pack, 'measure', lambda *args: measured.append(measure(*args)) or measured[-1])
    return measured


def shift_figures(result: timing.Result) -> list[tuple]:
    return [(row.cap, row.shift_ref, row.shift_h, row.eligible_by) for row in result.rows]


def test_regression_on_the_real_v3_run_a_copy_with_higher_limits_gets_no_cap_shift_bound(pack, tmp_path, capsys,
                                                                                         monkeypatch):
    timing_meta = ROOT / 'results/kaggle/31b-v3-dev40/output/timing_meta.json'
    if not timing_meta.exists():
        pytest.skip('the dev timing file is not in this checkout')
    keep_the_scored_runs_of_2026_11_13(pack, monkeypatch)
    # The demonstration of the review: the scored folder with 60 calls, 100 turns, a 300 s command timeout and a
    # 4.5-minute cap, and the v3 dev file with those limits in its budgets as a stand-in for the dev run it would need.
    higher = {'timeout_seconds': 300, 'max_tool_calls': 60, 'max_turns': 100}
    sub = tmp_path / 'v3-higher'
    shutil.copytree(ROOT / 'candidates' / 'v3-cap40', sub)
    set_budget(sub, max_time_minutes=4.5, **higher)
    run = json.loads(timing_meta.read_text(encoding='utf-8'))
    run['budgets'].update(higher)
    meta = tmp_path / 'dev.json'
    meta.write_text(json.dumps(run))
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--no-zip', '--timing', str(meta), '--caps', '4,4.5,5'])
    out = capsys.readouterr().out
    assert exc.value.code == 1 and 'PROBLEM: max_time_minutes 4.5 is not eligible' in out
    assert 'cap-shift bound' not in out and 'not the default' not in out


def test_regression_on_the_real_v3_run_the_cap_shift_bound_makes_4_5_min_eligible(pack, capsys, monkeypatch):
    timing_meta = ROOT / 'results/kaggle/31b-v3-dev40/output/timing_meta.json'
    if not timing_meta.exists():
        pytest.skip('the dev timing file is not in this checkout')
    keep_the_scored_runs_of_2026_11_13(pack, monkeypatch)
    measured = collect_measured(pack, monkeypatch)
    pack.main([str(ROOT / 'candidates' / 'v3-cap40'), '--no-zip', '--timing', str(timing_meta), '--caps', '4,4.5,5'])
    [(result, _, _)] = measured
    low, mid, high = result.rows
    assert (low.cap, mid.cap, high.cap) == (4.0, 4.5, 5.0)
    assert mid.shift_h == pytest.approx(11.3825, abs=1e-3) and mid.shift_ref == '58288400'
    assert mid.failed == ['projection'] and not mid.paired_ok and mid.eligible_by == 'cap-shift bound'
    assert high.shift_h == pytest.approx(12.3825, abs=1e-3) and high.shift_ref == '58288400'
    assert not high.shift_ok and not high.eligible
    assert low.eligible_by == 'paired bound' and low.paired_ref == '58288400'
    assert result.chosen == 4.5
    out = capsys.readouterr().out
    assert 'eligible (cap-shift bound 11.38 h from 58288400)' in out
    assert 'cap-shift bound 12.38 h from 58288400 is over 12 h' in out and 'not the default' not in out


V3_TIMING = ROOT / 'results/kaggle/31b-v3-dev40/output/timing_meta.json'
# The scored interval of 58288400 is 37377 s.
V3_NIGHT_H = 10.3825


def hours(value: float):
    return pytest.approx(value, abs=1e-6)


def test_regression_on_the_real_v3_run_its_one_scored_run_gives_the_figure_at_every_cap(pack, capsys, monkeypatch):
    if not V3_TIMING.exists():
        pytest.skip('the dev timing file is not in this checkout')
    # One scored run has the v3 config and limits, at 4 min. Under 4 min it is the nearest above and adds nothing; from
    # 4 min on every tenth of a minute adds 0.2 h on 120 tasks.
    keep_the_scored_runs_of_2026_11_13(pack, monkeypatch)
    measured = collect_measured(pack, monkeypatch)
    pack.main([str(ROOT / 'candidates' / 'v3-cap40'), '--no-zip', '--timing', str(V3_TIMING),
               '--caps', '3.75,4,4.4,4.5,5'])
    [(result, _, _)] = measured
    assert shift_figures(result) == [(3.75, '58288400', hours(V3_NIGHT_H), 'projection'),
                                     (4.0, '58288400', hours(V3_NIGHT_H), 'paired bound'),
                                     (4.4, '58288400', hours(V3_NIGHT_H + 0.8), 'cap-shift bound'),
                                     (4.5, '58288400', hours(V3_NIGHT_H + 1.0), 'cap-shift bound'),
                                     (5.0, '58288400', hours(V3_NIGHT_H + 2.0), None)]
    assert result.chosen == 4.5 and 'cannot count' not in capsys.readouterr().out


@pytest.mark.parametrize('slower', [12.1, 12.3, 12.45])
def test_regression_on_the_real_v3_run_a_slower_scored_run_at_4_5_min_sets_the_figure_there(pack, tmp_path, capsys,
                                                                                            monkeypatch, slower):
    if not V3_TIMING.exists():
        pytest.skip('the dev timing file is not in this checkout')
    # The demonstration of the re-review: next to the two entries of the default file, one more scored run of the v3
    # config and limits at 4.5 min that took longer than the 11.3825 h the run at 4 min gives for that cap. The folder
    # is the scored one with the cap at 4.5 min. Under 4.5 min the cap that counts is 4, and less its half minute on
    # 120 tasks NIGHT2 says slower - 1 h there, more than the 10.3825 h of 58288400: it sets the figure there too.
    keep_the_scored_runs_of_2026_11_13(pack, monkeypatch, further_v3_run(pack, 'NIGHT2', 4.5, slower))
    measured = collect_measured(pack, monkeypatch)
    with pytest.raises(SystemExit) as exc:
        pack.main([str(v3_at(tmp_path, 4.5)), '--no-zip', '--timing', str(V3_TIMING), '--caps', '4,4.4,4.5,4.55,5'])
    [(result, _, _)] = measured
    at_4_4 = 'cap-shift bound' if slower - 0.2 <= 12.0 else None
    assert shift_figures(result) == [(4.0, 'NIGHT2', hours(slower - 1.0), 'paired bound'),
                                     (4.4, 'NIGHT2', hours(slower - 0.2), at_4_4),
                                     (4.5, 'NIGHT2', hours(slower), None),
                                     (4.55, 'NIGHT2', hours(slower + 0.1), None),
                                     (5.0, 'NIGHT2', hours(slower + 1.0), None)]
    assert result.chosen == (4.4 if at_4_4 else 4.0)
    out = capsys.readouterr().out
    assert exc.value.code == 1 and 'not the default' not in out
    [problem] = [line for line in out.splitlines() if line.startswith('PROBLEM: ')]
    assert problem.startswith('PROBLEM: max_time_minutes 4.5 is not eligible')
    assert problem.endswith(f'; cap-shift bound {slower:.2f} h from NIGHT2 is over 12 h')


def test_regression_on_the_real_v3_run_a_slower_second_draw_at_4_min_sets_the_figure(pack, tmp_path, capsys,
                                                                                     monkeypatch):
    if not V3_TIMING.exists():
        pytest.skip('the dev timing file is not in this checkout')
    # The demonstration of the re-review: a second draw of the v3-cap40 zip (cap 4 min) that took 10.8 h, next to the
    # two entries of the default file. The longer of the two nights at 4 min counts: 11.3 + 1 = 12.3 h at 4.5 min.
    keep_the_scored_runs_of_2026_11_13(pack, monkeypatch, further_v3_run(pack, 'DRAW2', 4.0, 11.3))
    measured = collect_measured(pack, monkeypatch)
    with pytest.raises(SystemExit) as exc:
        pack.main([str(v3_at(tmp_path, 4.5)), '--no-zip', '--timing', str(V3_TIMING), '--caps', '4,4.5,5'])
    [(result, _, _)] = measured
    assert shift_figures(result) == [(4.0, 'DRAW2', hours(11.3), 'paired bound'), (4.5, 'DRAW2', hours(12.3), None),
                                     (5.0, 'DRAW2', hours(13.3), None)]
    out = capsys.readouterr().out
    assert exc.value.code == 1 and 'cannot count' not in out and 'not the default' not in out
    assert 'cap-shift bound 12.30 h from DRAW2 is over 12 h' in out


@pytest.mark.parametrize('lacking', [('config_sha256',), ('max_turns',), ('config_sha256', *timing.LIMIT_KEYS)])
def test_regression_on_the_real_v3_run_a_second_draw_that_cannot_count_closes_the_route(pack, tmp_path, capsys,
                                                                                        monkeypatch, lacking):
    if not V3_TIMING.exists():
        pytest.skip('the dev timing file is not in this checkout')
    # The same second draw with an entry that lacks its config hash or a limit. Left out, it would let the first night
    # alone give 11.3825 h at 4.5 min and pass the cap, so it closes the route: no cap gets a figure, 4 min keeps its
    # paired bound, and the folder at 4.5 min is refused with the entry named. The warning stays.
    keep_the_scored_runs_of_2026_11_13(pack, monkeypatch, further_v3_run(pack, 'DRAW2', 4.0, 10.8, lacking))
    measured = collect_measured(pack, monkeypatch)
    with pytest.raises(SystemExit) as exc:
        pack.main([str(v3_at(tmp_path, 4.5)), '--no-zip', '--timing', str(V3_TIMING), '--caps', '4,4.5,5'])
    [(result, warnings, _)] = measured
    assert shift_figures(result) == [(4.0, None, None, 'paired bound'), (4.5, None, None, None),
                                     (5.0, None, None, None)]
    assert result.chosen == 4.0
    warning = f'entry DRAW2 cannot count for the cap-shift figure (no {", ".join(lacking)})'
    closed = 'cap-shift route closed: scored entry DRAW2 lacks a key the route compares'
    out = capsys.readouterr().out
    assert [line for line in out.splitlines() if 'cannot count' in line] == [f'warning: {warning}']
    assert warning in warnings and closed in warnings and f'warning: {closed}' in out
    assert exc.value.code == 1 and 'not the default' not in out
    [problem] = [line for line in out.splitlines() if line.startswith('PROBLEM: ')]
    assert problem.startswith('PROBLEM: max_time_minutes 4.5 is not eligible') and problem.endswith(f'; {closed}')


@pytest.mark.parametrize('tonight, folder, rows', [
    # Case a: 12.2 h at 4.4 min says at least 12.2 - 0.8 = 11.4 h at 4 min, slower than 58288400.
    (12.2, 4.39, [(4.0, 'TONIGHT', 11.4, 'paired bound'), (4.39, 'TONIGHT', 12.18, None),
                  (4.4, 'TONIGHT', 12.2, None)]),
    # Case b: 10.2 h at 4.4 min is quicker than 58288400 took at 4 min, so from 4.4 min on 58288400 counts. 4.4 and
    # 4.5 min pass by the paired bound against TONIGHT, which this round does not touch.
    (10.2, 5.25, [(4.4, '58288400', V3_NIGHT_H, 'paired bound'), (4.5, '58288400', 10.5825, 'paired bound'),
                  (5.25, '58288400', 12.0825, None)]),
    # Between the two, the runs agree, and the figures are those of the rule before this one.
    (10.9, 5.0, [(4.39, '58288400', 11.1625, 'cap-shift bound'), (4.4, 'TONIGHT', 10.9, 'cap-shift bound'),
                 (4.5, 'TONIGHT', 11.1, 'cap-shift bound'), (5.0, 'TONIGHT', 12.1, None)]),
])
def test_regression_on_the_real_v3_run_every_scored_run_of_the_config_is_read(pack, tmp_path, capsys, monkeypatch,
                                                                              tonight, folder, rows):
    if not V3_TIMING.exists():
        pytest.skip('the dev timing file is not in this checkout')
    # The cases of amendment 6: one more scored run of the v3 config and limits at 4.4 min next to the two entries of
    # the default file. The folder is refused at its cap, and the PROBLEM line names the figure and its run.
    keep_the_scored_runs_of_2026_11_13(pack, monkeypatch, further_v3_run(pack, 'TONIGHT', 4.4, tonight))
    measured = collect_measured(pack, monkeypatch)
    caps = ','.join(f'{cap:g}' for cap, *_ in rows)
    with pytest.raises(SystemExit) as exc:
        pack.main([str(v3_at(tmp_path, folder)), '--no-zip', '--timing', str(V3_TIMING), '--caps', caps])
    [(result, _, _)] = measured
    assert shift_figures(result) == [(cap, ref, hours(figure), by) for cap, ref, figure, by in rows]
    [(_, ref, figure, _)] = [row for row in rows if row[0] == folder]
    out = capsys.readouterr().out
    assert exc.value.code == 1 and 'not the default' not in out
    [problem] = [line for line in out.splitlines() if line.startswith('PROBLEM: ')]
    assert problem.startswith(f'PROBLEM: max_time_minutes {folder:g} is not eligible')
    assert problem.endswith(f'; cap-shift bound {figure:.2f} h from {ref} is over 12 h')


def test_regression_on_the_real_v3_run_a_cap_just_under_a_scored_cap_counts_from_the_cap_under_it(pack, capsys,
                                                                                               monkeypatch):
    if not V3_TIMING.exists():
        pytest.skip('the dev timing file is not in this checkout')
    # NIGHT2 took 11 h at 4.5 min. At 4.49 min the cap that counts is 4: NIGHT2 says 10 h there, under 10.3825 h, and
    # 58288400 gives 10.3825 + 120 * 0.49 / 60 = 11.3625 h. At 4.5 min NIGHT2 gives 11 h.
    keep_the_scored_runs_of_2026_11_13(pack, monkeypatch, further_v3_run(pack, 'NIGHT2', 4.5, 11.0))
    measured = collect_measured(pack, monkeypatch)
    pack.main([str(ROOT / 'candidates' / 'v3-cap40'), '--no-zip', '--timing', str(V3_TIMING), '--caps', '4.49,4.5'])
    [(result, _, _)] = measured
    assert shift_figures(result) == [(4.49, '58288400', hours(11.3625), 'cap-shift bound'),
                                     (4.5, 'NIGHT2', hours(11.0), 'cap-shift bound')]


# The scored interval of 58324823, v3 with 40 calls at 4.4 min: 00:03:37 to 11:11:49.
V3_CAP44_NIGHT_H = 40092 / 3600


@pytest.mark.parametrize('minutes, figure, eligible', [(4.8, V3_CAP44_NIGHT_H + 0.8, True),
                                                       (4.85, V3_CAP44_NIGHT_H + 0.9, False)])
def test_regression_on_the_real_scored_runs_the_v3_k40_folder_is_eligible_up_to_12_h(pack, tmp_path, capsys,
                                                                                     monkeypatch, minutes, figure,
                                                                                     eligible):
    if not V3_TIMING.exists():
        pytest.skip('the dev timing file is not in this checkout')
    # The three entries on file on 2026-11-14 count. 58324823 at 4.4 min is the cap that counts and its night the
    # slowest: 11.9367 h at 4.8 min is under the limit of 12 h (ADR-012, amendment of 2026-11-14), 12.0367 h at
    # 4.85 min is over it.
    keep_the_scored_runs_of_2026_11_14(pack, monkeypatch)
    sub = tmp_path / 'v3-k40'
    shutil.copytree(ROOT / 'candidates' / 'v3-k40-cap45', sub)
    set_budget(sub, max_time_minutes=minutes)
    measured = collect_measured(pack, monkeypatch)
    args = [str(sub), '--no-zip', '--timing', str(V3_TIMING), '--caps', f'{minutes:g}']
    if eligible:
        pack.main(args)
    else:
        with pytest.raises(SystemExit) as exc:
            pack.main(args)
        assert exc.value.code == 1
    [(result, _, _)] = measured
    assert shift_figures(result) == [(minutes, '58324823', hours(figure), 'cap-shift bound' if eligible else None)]
    assert result.chosen == (minutes if eligible else None)
    problems = [line for line in capsys.readouterr().out.splitlines() if line.startswith('PROBLEM: ')]
    if eligible:
        assert problems == []
    else:
        [problem] = problems
        assert problem.startswith(f'PROBLEM: max_time_minutes {minutes:g} is not eligible')
        assert problem.endswith(f'; cap-shift bound {figure:.2f} h from 58324823 is over 12 h')


def test_a_cap_that_only_the_cap_shift_route_passes_is_refused_while_a_scored_entry_is_incomplete(pack, sub, tmp_path,
                                                                                                capsys):
    # r1 alone gives 11 h at 4.5 min and the cap packs (test_a_cap_that_fails_the_projection_packs_by_the_cap_shift_
    # bound). r2 is a run of another config whose entry has no config hash and no limits, so the route is closed.
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    complete = json.loads(shift_scored(tmp_path, sub).read_text())
    scored = scored_file(tmp_path, complete + [dict(SCORED, ref='r2')])
    with pytest.raises(SystemExit) as exc:
        pack.main([str(sub), '--no-zip', '--scored-runs', str(scored), '--timing', str(meta), '--hidden-factor', '2.5'])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    closed = 'cap-shift route closed: scored entry r2 lacks a key the route compares'
    assert ('PROBLEM: max_time_minutes 4.5 is not eligible under ADR-009 and ADR-011: failed projection; '
            f'{closed}') in out.splitlines()
    assert f'warning: {closed}' in out.splitlines() and 'cap-shift bound' not in out
    lacking = 'no config_sha256, timeout_seconds, max_tool_calls, max_turns'
    assert f'warning: entry r2 cannot count for the cap-shift figure ({lacking})' in out.splitlines()


def test_a_gate_record_says_why_the_cap_shift_route_is_closed(pack, sub, tmp_path, capsys):
    # The cap passes by its projection; the route is closed by r2 and the record has no figure and says why.
    meta = write_timing_meta(tmp_path / 'a.json', sub)
    complete = json.loads(shift_scored(tmp_path, sub).read_text())
    scored = scored_file(tmp_path, complete + [dict(SCORED, ref='r2')])
    out = tmp_path / 'out' / 'submission.zip'
    pack.main([str(sub), '--out', str(out), '--scored-runs', str(scored), '--timing', str(meta)])
    closed = 'cap-shift route closed: scored entry r2 lacks a key the route compares'
    assert f'paired bound not available, {closed}, eligible by projection' in capsys.readouterr().out
    record = json.loads((out.parent / 'submission.gate.json').read_text(encoding='utf-8'))
    assert (record['cap_shift_bound_h'], record['cap_shift_reference'], record['eligible_by']) == (None, None,
                                                                                                    'projection')
    assert closed in record['warnings']


# The all-at-cap route: a candidate that differs from a scored config only in prompt text and in its time cap.

V3_CAP40 = ROOT / 'candidates' / 'v3-cap40'


def variant_pair(tmp_path: Path, source: Path = V3_CAP40) -> tuple[Path, Path]:
    """A reference folder, a copy of `source` (by default v3 at 4 min, the config H_MIN was measured on), and a
    candidate that is it with one more prompt line and a cap of 4.5 min."""
    reference, candidate = tmp_path / 'reference', tmp_path / 'candidate'
    shutil.copytree(source, reference)
    shutil.copytree(source, candidate)
    append_prompt(candidate, 'Be brief.')
    set_cap_line(candidate, '4.5')
    return reference, candidate


def variant_scored(tmp_path: Path, reference: Path, done='2026-11-11T10:00:00Z', **entry) -> Path:
    """A scored run of the reference's config and limits at cap 4.5 min that names no dev timing file: for the
    candidate at 4.5 min the bound is 10 + 120 * (4.5 + 5 / 60 - 0.838 * 4.5) / 60 = 11.6247 h. A key given as None is
    left out."""
    row = {**SCORED, 'scored_by_utc': done, 'cap_minutes': 4.5, 'config_sha256': report.submission_hashes(reference)[1],
           **limits_of(reference), **entry}
    return scored_file(tmp_path, [{key: value for key, value in row.items() if value is not None}])


def variant_args(candidate: Path, reference: Path, scored: Path, *more: str) -> list[str]:
    return [str(candidate), '--variant-of', str(reference), '--scored-runs', str(scored), *more]


def refused_variant(pack, args: list[str], capsys) -> list[str]:
    """The PROBLEM lines of a pack that exits 1."""
    with pytest.raises(SystemExit) as exc:
        pack.main(args)
    assert exc.value.code == 1
    return [line for line in capsys.readouterr().out.splitlines() if line.startswith('PROBLEM: ')]


def set_cap_line(submission: Path, minutes: str) -> None:
    """Change the value of max_time_minutes in its own line and nothing else of eval_config.yaml."""
    path = submission / 'eval_config.yaml'
    text, count = re.subn(r'(?m)^(  max_time_minutes: ).*$', rf'\g<1>{minutes}', path.read_text())
    assert count == 1
    path.write_text(text)


VARIANT_FIGURE_H = 10 + 120 * (4.5 + 5 / 60 - 0.838 * 4.5) / 60


def test_a_prompt_only_variant_packs_by_the_all_at_cap_bound_and_its_record_passes_the_watcher(pack, tmp_path, capsys):
    import submit_when_clear
    reference, candidate = variant_pair(tmp_path)
    scored = variant_scored(tmp_path, reference)
    out = tmp_path / 'out' / 'candidate.zip'
    pack.main(variant_args(candidate, reference, scored, '--out', str(out)))
    text = capsys.readouterr().out
    assert 'PROBLEM' not in text
    assert '  against r1 (cap 4.5 min, interval 10.0000 h): 11.62 h' in text.splitlines()
    assert 'all-at-cap figure 11.62 h from r1: eligible' in text.splitlines()
    record_path = out.parent / 'candidate.gate.json'
    record = json.loads(record_path.read_text(encoding='utf-8'))
    full, config = report.submission_hashes(candidate)
    assert record['eligible_by'] == 'all-at-cap bound' and record['verdict'] == 'pass'
    assert record['zip_sha256'] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert (record['submission'], record['submission_sha256'], record['config_sha256']) == ('candidate', full, config)
    assert record['max_time_minutes'] == 4.5 and record['hidden_tasks'] == 120
    assert record['all_at_cap_bound_h'] == pytest.approx(VARIANT_FIGURE_H, abs=1e-9)
    assert (record['all_at_cap_limit_h'], record['all_at_cap_h_min'], record['all_at_cap_reference']) == (12.0, 0.838,
                                                                                                          'r1')
    assert record['all_at_cap_runs'] == [{'ref': 'r1', 'cap_minutes': 4.5, 'interval_h': 10.0,
                                          'bound_h': pytest.approx(VARIANT_FIGURE_H, abs=1e-9)}]
    assert record['variant_of'] == str(reference)
    assert record['variant_of_config_sha256'] == report.submission_hashes(reference)[1] != config
    assert record['scored_runs_path'] == str(scored) and record['scored_runs_default'] is False
    assert record['scored_runs_sha256'] == hashlib.sha256(scored.read_bytes()).hexdigest()
    assert any('not the default' in w for w in record['warnings'])
    assert re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ', record['created'])
    # The record of this test names a scored-runs file of its own, which the watcher refuses; with the default file
    # the same record passes, and a figure over the limit does not.
    assert 'non-default scored-runs file' in submit_when_clear.check_gate(str(out))
    record_path.write_text(json.dumps(dict(record, scored_runs_default=True)))
    assert submit_when_clear.check_gate(str(out)) is None
    record_path.write_text(json.dumps(dict(record, scored_runs_default=True, all_at_cap_bound_h=12.01)))
    assert 'over the 12 h limit' in submit_when_clear.check_gate(str(out))


def test_an_all_at_cap_figure_over_the_limit_is_refused_with_its_figure_and_no_zip(pack, tmp_path, capsys):
    # 10.5 h at 4.5 min: 12.1247 h.
    reference, candidate = variant_pair(tmp_path)
    out = tmp_path / 'candidate.zip'
    scored = variant_scored(tmp_path, reference, done='2026-11-11T10:30:00Z')
    problems = refused_variant(pack, variant_args(candidate, reference, scored, '--out', str(out)), capsys)
    assert problems == ['PROBLEM: max_time_minutes 4.5 is not eligible by the all-at-cap bound: figure 12.12 h from r1 '
                        'is over 12 h']
    assert not out.exists() and not (tmp_path / 'candidate.gate.json').exists()


def test_variant_of_with_timing_is_refused(pack, tmp_path, capsys):
    reference, candidate = variant_pair(tmp_path)
    meta = write_timing_meta(tmp_path / 'a.json', candidate)
    with pytest.raises(SystemExit) as exc:
        pack.main(variant_args(candidate, reference, variant_scored(tmp_path, reference), '--no-zip',
                               '--timing', str(meta)))
    assert exc.value.code == 2
    assert '--variant-of and --timing are two routes' in capsys.readouterr().err


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert text.count(old) == 1
    path.write_text(text.replace(old, new))


@pytest.mark.parametrize('change, problem', [
    (lambda c: edit(c / 'agent.yaml', '  - write_file\n', ''), 'agent.yaml differs from the reference'),
    (lambda c: edit(c / 'configs' / 'sampling.yaml', 'temperature: ', 'temperature: 0.1\n# was '),
     'configs/sampling.yaml differs from the reference'),
    (lambda c: (c / 'notes.md').write_text('x\n'), 'notes.md is not in the reference'),
    (lambda c: (c / 'prompts' / 'extra.md').write_text('x\n'), 'prompts/extra.md is not in the reference'),
    (lambda c: set_budget(c, max_tool_calls=50), 'eval_config.yaml differs from the reference in more than'),
    (lambda c: edit(c / 'eval_config.yaml', 'max_turns: 60', 'max_turns: 100'),
     'eval_config.yaml differs from the reference in more than'),
    (lambda c: edit(c / 'eval_config.yaml', '# Per-task', '# per-task'),
     'eval_config.yaml differs from the reference in more than'),
])
def test_a_candidate_that_is_not_a_prompt_only_variant_is_refused(pack, tmp_path, capsys, change, problem):
    reference, candidate = variant_pair(tmp_path)
    change(candidate)
    out = tmp_path / 'candidate.zip'
    problems = refused_variant(pack, variant_args(candidate, reference, variant_scored(tmp_path, reference),
                                                  '--out', str(out)), capsys)
    assert any(problem in line and 'not a prompt-only variant of reference' in line for line in problems), problems
    assert not any('all-at-cap figure' in line for line in problems)
    assert not out.exists() and not (tmp_path / 'candidate.gate.json').exists()


def test_a_candidate_without_a_file_of_the_reference_is_refused(pack, tmp_path, capsys):
    reference, candidate = variant_pair(tmp_path)
    (reference / 'prompts' / 'unused.md').write_text('x\n')
    problems = refused_variant(pack, variant_args(candidate, reference, variant_scored(tmp_path, reference),
                                                  '--no-zip'), capsys)
    assert problems == [f'PROBLEM: candidate is not a prompt-only variant of reference {reference}: prompts/unused.md '
                        'of the reference is missing']


def test_a_prompt_file_that_is_yaml_may_not_differ(pack, tmp_path, capsys):
    # A .yaml file that agent.yaml includes is read as YAML: it can carry tools, sampling or a sub-agent.
    reference, candidate = variant_pair(tmp_path)
    for folder in (reference, candidate):
        (folder / 'prompts' / 'part.yaml').write_text('a: 1\n')
    (candidate / 'prompts' / 'part.yaml').write_text('a: 2\n')
    problems = refused_variant(pack, variant_args(candidate, reference, variant_scored(tmp_path, reference),
                                                  '--no-zip'), capsys)
    assert any('prompts/part.yaml differs from the reference and is not prompt text (.md, .txt)' in line
               for line in problems)


def test_a_candidate_at_another_cap_is_a_variant(pack, tmp_path, capsys):
    # 4.2 min against 4.5 min scored: 10 + 2 * (4.2833 - 3.771) = 11.02 h.
    reference, candidate = variant_pair(tmp_path)
    set_cap_line(candidate, '4.2')
    pack.main(variant_args(candidate, reference, variant_scored(tmp_path, reference), '--no-zip'))
    assert 'all-at-cap figure 11.02 h from r1: eligible' in capsys.readouterr().out.splitlines()


@pytest.mark.parametrize('why, entry', [
    ('another max_tool_calls in the scored run', {'max_tool_calls': 30}),
    ('a reference whose hash is not a scored entry', {'config_sha256': 'd' * 64}),
])
def test_a_scored_run_that_does_not_match_gives_no_all_at_cap_figure(pack, tmp_path, capsys, why, entry):
    reference, candidate = variant_pair(tmp_path)
    config = report.submission_hashes(reference)[1]
    problems = refused_variant(pack, variant_args(candidate, reference, variant_scored(tmp_path, reference, **entry),
                                                  '--no-zip'), capsys)
    assert problems == [f'PROBLEM: max_time_minutes 4.5 is not eligible by the all-at-cap bound: no scored run of '
                        f'config {config[:8]} with timeout_seconds 120, max_tool_calls 40, max_turns 60 and 120 hidden '
                        'tasks']


@pytest.mark.parametrize('lacking', timing.SHIFT_KEYS)
def test_an_incomplete_scored_entry_closes_the_all_at_cap_route_in_pack(pack, tmp_path, capsys, lacking):
    reference, candidate = variant_pair(tmp_path)
    complete = json.loads(variant_scored(tmp_path, reference).read_text())
    other = {key: value for key, value in dict(complete[0], ref='r2', config_sha256='d' * 64).items() if key != lacking}
    scored = scored_file(tmp_path, complete + [other])
    problems = refused_variant(pack, variant_args(candidate, reference, scored, '--no-zip'), capsys)
    assert problems == ['PROBLEM: max_time_minutes 4.5 is not eligible by the all-at-cap bound: all-at-cap route '
                        'closed: scored entry r2 lacks a key the route compares']


def keep_the_scored_runs_of_2026_11_14(pack, monkeypatch) -> None:
    """The three entries on file on 2026-11-14 from the default file; a later scored run would give bounds of its
    own."""
    load = pack.load_scored_runs
    monkeypatch.setattr(pack, 'load_scored_runs',
                        lambda path: [e for e in load(path) if e['ref'] in ('58218140', '58288400', '58324823')])


# The intervals of 58288400 (00:03:38 to 10:26:35) and 58324823 (00:03:37 to 11:11:49).
V3_CAP40_NIGHT_H = 37377 / 3600


@pytest.mark.parametrize('minutes, figure, eligible', [('4.0', 11.93, True), ('4.1', 12.13, False)])
def test_regression_on_the_real_scored_runs_v19_is_eligible_by_the_all_at_cap_bound_at_4_min_only(
        pack, tmp_path, capsys, monkeypatch, minutes, figure, eligible):
    keep_the_scored_runs_of_2026_11_14(pack, monkeypatch)
    cap = float(minutes)
    expected = {'58288400': V3_CAP40_NIGHT_H + 120 * (cap + 5 / 60 - 0.838 * 4.0) / 60,
                '58324823': V3_CAP44_NIGHT_H + 120 * (cap + 5 / 60 - 0.838 * 4.4) / 60}
    candidate = ROOT / 'candidates' / 'v19-k40-cap40'
    if minutes != '4.0':
        candidate = tmp_path / 'v19'
        shutil.copytree(ROOT / 'candidates' / 'v19-k40-cap40', candidate)
        set_cap_line(candidate, minutes)
    args = [str(candidate), '--no-zip', '--variant-of', str(ROOT / 'candidates' / 'v3-cap40')]
    if eligible:
        pack.main(args)
        problems = [line for line in capsys.readouterr().out.splitlines() if line.startswith('PROBLEM: ')]
        assert problems == []
    else:
        problems = refused_variant(pack, args, capsys)
        assert problems == [f'PROBLEM: max_time_minutes {minutes.rstrip("0").rstrip(".")} is not eligible by the '
                            f'all-at-cap bound: figure {figure:.2f} h from 58324823 is over 12 h']
    assert expected['58288400'] == pytest.approx(11.85 if eligible else 12.05, abs=0.005)
    assert max(expected.values()) == pytest.approx(figure, abs=0.005)


def test_regression_on_the_real_scored_runs_v19_prints_each_bound_and_the_figure(pack, capsys, monkeypatch):
    keep_the_scored_runs_of_2026_11_14(pack, monkeypatch)
    pack.main([str(ROOT / 'candidates' / 'v19-k40-cap40'), '--no-zip', '--variant-of',
               str(ROOT / 'candidates' / 'v3-cap40')])
    lines = capsys.readouterr().out.splitlines()
    assert ['  against 58288400 (cap 4 min, interval 10.3825 h): 11.85 h',
            '  against 58324823 (cap 4.4 min, interval 11.1367 h): 11.93 h',
            'all-at-cap figure 11.93 h from 58324823: eligible'] == [
        line for line in lines if line.startswith('  against ') or line.startswith('all-at-cap figure')]
    assert not any('not the default' in line or line.startswith('PROBLEM') for line in lines)


def test_a_variant_changed_while_packing_is_refused(pack, tmp_path, capsys, monkeypatch):
    reference, candidate = variant_pair(tmp_path)
    out = tmp_path / 'candidate.zip'
    zip_submission = pack.zip_submission

    def edit_then_zip(submission, target):
        edit(submission / 'agent.yaml', '  - write_file\n', '')
        zip_submission(submission, target)

    monkeypatch.setattr(pack, 'zip_submission', edit_then_zip)
    with pytest.raises(SystemExit) as exc:
        pack.main(variant_args(candidate, reference, variant_scored(tmp_path, reference), '--out', str(out)))
    assert exc.value.code == 1
    assert 'PROBLEM: the submission or its reference changed while packing' in capsys.readouterr().out
    assert not out.exists() and not (tmp_path / 'candidate.gate.json').exists()


FAMILY_TEXT = 'config 622b7d3c with timeout_seconds 120, max_tool_calls 40, max_turns 60'


def test_a_prompt_variant_of_v0_is_refused_because_h_min_was_not_measured_for_its_family(pack, tmp_path, capsys):
    # v0 has 30 calls and one scored run, so nothing measures its share at the cap; here a scored run of its own
    # config and limits gives 11.62 h by the formula and is still refused.
    reference, candidate = variant_pair(tmp_path, ROOT / 'submission')
    config = report.submission_hashes(reference)[1]
    out = tmp_path / 'candidate.zip'
    problems = refused_variant(pack, variant_args(candidate, reference, variant_scored(tmp_path, reference),
                                                  '--out', str(out)), capsys)
    assert problems == [f'PROBLEM: max_time_minutes 4.5 is not eligible by the all-at-cap bound: the share of sessions '
                        f'at the cap, H_MIN, has not been measured for config {config[:8]} with timeout_seconds 120, '
                        f'max_tool_calls 30, max_turns 60, only for {FAMILY_TEXT}']
    assert not out.exists() and not (tmp_path / 'candidate.gate.json').exists()


def test_a_variant_of_the_v3_config_with_other_limits_is_refused_because_h_min_was_not_measured_for_them(
        pack, tmp_path, capsys):
    # config_sha256 leaves eval_config.yaml out, so these folders keep the v3 hash with 100 turns.
    reference, candidate = variant_pair(tmp_path)
    for folder in (reference, candidate):
        set_budget(folder, max_turns=100)
    problems = refused_variant(pack, variant_args(candidate, reference, variant_scored(tmp_path, reference),
                                                  '--no-zip'), capsys)
    assert report.submission_hashes(reference)[1].startswith('622b7d3c')
    assert problems == ['PROBLEM: max_time_minutes 4.5 is not eligible by the all-at-cap bound: the share of sessions '
                        'at the cap, H_MIN, has not been measured for config 622b7d3c with timeout_seconds 120, '
                        f'max_tool_calls 40, max_turns 100, only for {FAMILY_TEXT}']


@pytest.mark.parametrize('value', ['', 'abc', '[4.0]', '.nan'])
@pytest.mark.parametrize('route', [[], ['--variant-of']])
def test_a_cap_that_is_not_a_number_is_a_problem_line_not_a_traceback(pack, tmp_path, capsys, value, route):
    reference, candidate = variant_pair(tmp_path)
    set_cap_line(candidate, value)
    args = [str(candidate), '--no-zip']
    if route:
        args += ['--variant-of', str(reference), '--scored-runs', str(variant_scored(tmp_path, reference))]
    problems = refused_variant(pack, args, capsys)
    assert any(line.startswith('PROBLEM: max_time_minutes') and 'in eval_config.yaml is not a number' in line
               for line in problems), problems
    assert not any('all-at-cap figure' in line for line in problems)


@pytest.mark.parametrize('value', ['"4.5"', "'4.5'", '.nan', '.inf', '0', '-4.5', 'true'])
def test_the_all_at_cap_route_refuses_a_cap_that_is_not_a_plain_positive_number(pack, tmp_path, capsys, value):
    # How the scorer reads a quoted cap is not known, so this route does not vouch for one.
    reference, candidate = variant_pair(tmp_path)
    set_cap_line(candidate, value)
    out = tmp_path / 'candidate.zip'
    problems = refused_variant(pack, variant_args(candidate, reference, variant_scored(tmp_path, reference),
                                                  '--out', str(out)), capsys)
    assert any(line.startswith('PROBLEM: the all-at-cap bound takes max_time_minutes only as a positive number')
               for line in problems), problems
    assert not out.exists() and not (tmp_path / 'candidate.gate.json').exists()
