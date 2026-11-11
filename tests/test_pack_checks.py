import hashlib
import json
import re
import shutil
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
             'paired_resolved_share_ref', 'paired_resolved_share_cand'}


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
