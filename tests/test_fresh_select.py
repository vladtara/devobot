import csv
import hashlib
import json

import pytest

import fresh_select as fs

MANIFEST = {'tasks': {f'{r}__x-{i}': {'repo': f'{r}/x', 'gold_async': False, 'pr_chars': 100}
                      for r in 'abc' for i in range(1, 4)}}


def test_order_is_round_robin_and_does_not_depend_on_input_order():
    ids = sorted(MANIFEST['tasks'])
    seq = fs.order(ids, MANIFEST, seed='20261114', cap=2)
    assert seq == fs.order(list(reversed(ids)), MANIFEST, seed='20261114', cap=2)
    assert len(seq) == 6
    assert len({MANIFEST['tasks'][i]['repo'] for i in seq[:3]}) == 3
    assert fs.order(ids, MANIFEST, seed='20261114', cap=3)[:6] == seq


def test_order_known_answer_pins_the_seeded_sha256_key():
    groups = {'alpha/a': 3, 'beta/b': 2, 'gamma/g': 1, 'delta/d': 3}
    manifest = {'tasks': {f'{repo.split("/")[0]}__{repo[-1]}-{n}': {'repo': repo}
                          for repo, count in groups.items() for n in range(1, count + 1)}}
    ids = sorted(manifest['tasks'])
    assert fs.order(ids, manifest, seed='20261114', cap=2) == [
        'beta__b-1', 'gamma__g-1', 'alpha__a-3', 'delta__d-1', 'beta__b-2', 'alpha__a-2', 'delta__d-2']
    assert fs.order(ids, manifest, seed='20261114', cap=3) == [
        'beta__b-1', 'gamma__g-1', 'alpha__a-3', 'delta__d-1', 'beta__b-2', 'alpha__a-2', 'delta__d-2',
        'alpha__a-1', 'delta__d-3']


def test_eligible_applies_each_rule():
    manifest = {'tasks': {'ok': {'gold_async': False, 'pr_chars': 40}, 'slow': {'gold_async': False, 'pr_chars': 90},
                          'async': {'gold_async': True, 'pr_chars': 90}, 'short': {'gold_async': False, 'pr_chars': 39}}}
    seconds = {'ok': 30.0, 'slow': 30.1, 'async': 5.0, 'short': 5.0}
    assert fs.eligible(['ok', 'slow', 'async', 'short'], seconds, manifest) == ['ok']


def sweep_row(label, arm, iid, seconds):
    return {'label': label, 'arm': arm, 'instance_id': iid, 'sound': True, 'gold_seconds': seconds}


def test_gold_time_takes_the_slowest_label_and_plain_rows_for_flat_tasks_in_paths():
    manifest = {'tasks': {'src-1': {'has_src_dir': True}, 'flat-1': {'has_src_dir': False}}}
    rows = [sweep_row('a', 'plain', 'src-1', 99.0), sweep_row('a', 'paths', 'src-1', 12.0),
            sweep_row('b', 'paths', 'src-1', 20.5), sweep_row('a', 'plain', 'flat-1', 3.0),
            sweep_row('b', 'plain', 'flat-1', 7.0)]
    assert fs.gold_time(rows, ['src-1', 'flat-1'], manifest, 'paths') == {'src-1': 20.5, 'flat-1': 7.0}
    assert fs.gold_time(rows, ['flat-1'], manifest, 'plain') == {'flat-1': 7.0}
    with pytest.raises(SystemExit, match='src-1.*label b'):
        fs.gold_time(rows[:2] + rows[3:], ['src-1', 'flat-1'], manifest, 'paths')


def ladder_manifest(seconds_by_repo):
    tasks, seconds = {}, {}
    for repo, values in seconds_by_repo.items():
        for n, value in enumerate(values):
            iid = f'{repo}__{repo}-{n}'
            tasks[iid] = {'repo': f'{repo}/{repo}', 'gold_async': False, 'pr_chars': 100}
            seconds[iid] = value
    return {'tasks': tasks}, seconds


def test_ladder_takes_the_first_step_that_fills_the_size():
    manifest, seconds = ladder_manifest({r: [10.0] * 6 + [50.0] * 2 for r in 'abcd'})
    ids = sorted(manifest['tasks'])
    chosen = fs.run_ladder(ids, seconds, manifest, '20261114', size=24)
    assert (chosen['step'], [s['lines'] for s in chosen['steps']]) == (1, [24, 24, 32])
    chosen = fs.run_ladder(ids, seconds, manifest, '20261114', size=25)
    assert (chosen['step'], chosen['max_gold_seconds'], chosen['cap']) == (3, 60.0, 8)
    assert len(chosen['order']) == 32


def test_ladder_falls_back_to_the_most_lines_and_the_earliest_on_a_tie():
    manifest, seconds = ladder_manifest({r: [10.0] * 3 + [50.0] for r in 'ab'})
    chosen = fs.run_ladder(sorted(manifest['tasks']), seconds, manifest, '20261114', size=40)
    assert [s['lines'] for s in chosen['steps']] == [6, 8, 8]
    assert chosen['step'] == 2
    assert 'no step reaches 40' in chosen['reason']


def test_first_run_arm_follows_the_fixed_thresholds():
    tasks = {f'r{r}__t-{n}': {'repo': f'r{r}/t'} for r in range(10) for n in range(5)}
    manifest = {'tasks': tasks}
    wide = [f'r{r}__t-{n}' for n in range(5) for r in range(10)]
    narrow = [f'r{r}__t-{n}' for r in range(7) for n in range(5)]
    assert fs.first_run_arm({'plain': wide[:40], 'paths': wide[:40]}, manifest)[0] == 'plain'
    assert fs.first_run_arm({'plain': wide[:39], 'paths': wide[:30]}, manifest)[0] == 'paths'
    assert fs.first_run_arm({'plain': wide[:39], 'paths': wide[:29]}, manifest)[0] is None
    assert fs.first_run_arm({'plain': narrow, 'paths': narrow}, manifest)[0] is None


def test_first_run_arm_takes_exactly_eight_repositories():
    tasks = {f'r{r}__t-{n}': {'repo': f'r{r}/t'} for r in range(8) for n in range(5)}
    manifest = {'tasks': tasks}
    eight = [f'r{r}__t-{n}' for n in range(5) for r in range(8)]
    assert fs.first_run_arm({'plain': eight, 'paths': eight}, manifest)[0] == 'plain'
    assert fs.first_run_arm({'plain': eight[:39], 'paths': eight[:30]}, manifest)[0] == 'paths'


def write_baseline(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['instance_id', 'repo', 'cohort', 'seed', 'resolved', 'agent_seconds'])
        w.writeheader()
        w.writerows(rows)


def outcome(iid, seed, resolved, seconds, cohort='validation'):
    return {'instance_id': iid, 'repo': iid.split('__')[0] + '/x', 'cohort': cohort, 'seed': seed,
            'resolved': resolved, 'agent_seconds': seconds}


def test_third_party_prior_counts_runs_both_and_time_per_repository(tmp_path):
    path = tmp_path / 'outcomes.csv'
    write_baseline(path, [outcome('a__x-1', '1', 1, 100.0), outcome('a__x-1', '2', 1, 300.0),
                          outcome('b__x-1', '1', 0, 50.0), outcome('b__x-1', '2', 1, 200.0),
                          outcome('c__x-1', '1', 1, 10.0), outcome('a__x-1', '1', 0, 1.0, cohort='fresh')])
    prior = fs.third_party_prior(path, ['a__x-1', 'b__x-1'], MANIFEST)
    assert prior['time_column'] == 'agent_seconds'
    assert prior['total'] == {'tasks': 2, 'resolved': {'1': 1, '2': 2}, 'resolved_in_both': 1,
                              'resolved_within_240s': {'1': 1, '2': 1}}
    assert prior['per_repo']['a/x']['resolved_within_240s'] == {'1': 1, '2': 0}
    assert prior['without_rows'] == {}
    assert 'not our measurements' in prior['note']


def test_third_party_prior_without_a_time_column(tmp_path):
    path = tmp_path / 'outcomes.csv'
    with path.open('w', newline='') as f:
        f.write('instance_id,cohort,seed,resolved\na__x-1,validation,1,1\na__x-1,validation,2,0\n')
    prior = fs.third_party_prior(path, ['a__x-1', 'b__x-1'], MANIFEST)
    assert prior['time_column'] is None
    assert 'resolved_within_240s' not in prior['total']
    assert prior['without_rows'] == {'1': ['b__x-1'], '2': ['b__x-1']}


def scratch_data(tmp_path):
    tasks = {}
    for r in range(9):
        for n in range(6):
            tasks[f'r{r}__t-{n}'] = {'repo': f'r{r}/t', 'gold_async': False, 'pr_chars': 100, 'has_src_dir': r < 3}
    manifest = {'bundle': {'sha256': 'b' * 64}, 'tasks': tasks}
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'manifest.json').write_text(json.dumps(manifest))
    rows = []
    for label in ('a', 'b'):
        for iid, task in tasks.items():
            arms = ('plain', 'paths') if task['has_src_dir'] else ('plain',)
            rows += [sweep_row(label, arm, iid, 45.0 if iid.endswith('-5') else 9.0) for arm in arms]
    (data / 'soundness.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (data / 'sound_plain.txt').write_text(''.join(i + '\n' for i in sorted(tasks) if not tasks[i]['has_src_dir']))
    (data / 'sound_paths.txt').write_text(''.join(i + '\n' for i in sorted(tasks)))
    baseline = tmp_path / 'outcomes.csv'
    write_baseline(baseline, [outcome(i, s, 1, 100.0) for i in tasks for s in ('1', '2')])
    return data, baseline


def test_command_writes_four_files_per_arm_and_the_decision(tmp_path, capsys):
    data, baseline = scratch_data(tmp_path)
    fs.main(['--arm', 'plain', '--data', str(data), '--baseline', str(baseline)])
    lists = data / 'lists'
    assert sorted(p.name for p in lists.iterdir()) == ['plain40.json', 'plain40.txt',
                                                       'plain_order.json', 'plain_order.txt']
    order = (lists / 'plain_order.txt').read_text().splitlines()
    size = (lists / 'plain40.txt').read_text().splitlines()
    assert len(order) == 36 and size == order
    meta = json.loads((lists / 'plain40.json').read_text())
    assert meta['ladder']['step'] == 2 and [s['lines'] for s in meta['ladder']['steps']] == [30, 36, 36]
    assert meta['bundle_sha256'] == 'b' * 64
    assert meta['soundness_sha256'] == hashlib.sha256((data / 'soundness.jsonl').read_bytes()).hexdigest()
    assert meta['third_party']['total']['resolved'] == {'1': 36, '2': 36}
    assert 'first run:' not in capsys.readouterr().out

    fs.main(['--arm', 'paths', '--data', str(data), '--baseline', str(baseline)])
    out = capsys.readouterr().out
    order = (lists / 'paths_order.txt').read_text().splitlines()
    assert (lists / 'paths40.txt').read_text().splitlines() == order[:40]
    assert len(order) == 45 and json.loads((lists / 'paths_order.json').read_text())['ladder']['step'] == 1
    assert 'first run: paths' in out


def test_explicit_options_switch_the_ladder_off(tmp_path):
    data, baseline = scratch_data(tmp_path)
    fs.main(['--arm', 'plain', '--cap', '4', '--data', str(data), '--baseline', str(baseline)])
    meta = json.loads((data / 'lists' / 'plain_order.json').read_text())
    assert meta['ladder'] == {'used': False, 'reason': 'explicit options: --cap 4'}
    assert (meta['cap'], meta['max_gold_seconds'], meta['lines']) == (4, 30.0, 24)


def test_command_exits_on_a_sound_id_without_a_gold_row(tmp_path):
    data, baseline = scratch_data(tmp_path)
    rows = [json.loads(line) for line in (data / 'soundness.jsonl').read_text().splitlines()]
    rows = [r for r in rows if not (r['label'] == 'b' and r['instance_id'] == 'r5__t-2')]
    (data / 'soundness.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    with pytest.raises(SystemExit, match='r5__t-2'):
        fs.main(['--arm', 'plain', '--data', str(data), '--baseline', str(baseline)])
    assert not (data / 'lists').exists()


def rewrite_rows(data, change):
    rows = [json.loads(line) for line in (data / 'soundness.jsonl').read_text().splitlines()]
    rows = [r for r in (change(r) for r in rows) if r is not None]
    (data / 'soundness.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))


def test_command_records_the_labels_of_the_sweep(tmp_path):
    data, baseline = scratch_data(tmp_path)
    fs.main(['--arm', 'plain', '--data', str(data), '--baseline', str(baseline)])
    for name in ('plain_order.json', 'plain40.json'):
        meta = json.loads((data / 'lists' / name).read_text())
        assert (meta['labels'], meta['label_count'], meta['allow_one_label']) == (['a', 'b'], 2, False)


def test_command_refuses_one_label(tmp_path):
    data, baseline = scratch_data(tmp_path)
    rewrite_rows(data, lambda r: r if r['label'] == 'a' else None)
    with pytest.raises(SystemExit, match='1 label') as exc:
        fs.main(['--arm', 'plain', '--data', str(data), '--baseline', str(baseline)])
    assert '--allow-one-label' in str(exc.value)
    assert not (data / 'lists').exists()


def test_command_takes_one_label_with_the_option(tmp_path):
    data, baseline = scratch_data(tmp_path)
    rewrite_rows(data, lambda r: r if r['label'] == 'a' else None)
    fs.main(['--arm', 'plain', '--allow-one-label', '--data', str(data), '--baseline', str(baseline)])
    for name in ('plain_order.json', 'plain40.json'):
        meta = json.loads((data / 'lists' / name).read_text())
        assert (meta['labels'], meta['label_count'], meta['allow_one_label']) == (['a'], 1, True)


@pytest.mark.parametrize('bad', [{'sound': False}, {'collected': False}])
def test_command_refuses_a_gold_row_that_is_not_sound(tmp_path, bad):
    data, baseline = scratch_data(tmp_path)
    rewrite_rows(data, lambda r: {**r, **bad} if (r['label'], r['instance_id']) == ('b', 'r5__t-2') else r)
    with pytest.raises(SystemExit, match='r5__t-2.*label b'):
        fs.main(['--arm', 'plain', '--data', str(data), '--baseline', str(baseline)])
    assert not (data / 'lists').exists()


def test_command_takes_collected_rows(tmp_path):
    data, baseline = scratch_data(tmp_path)
    rewrite_rows(data, lambda r: {**r, 'collected': True})
    fs.main(['--arm', 'plain', '--data', str(data), '--baseline', str(baseline)])
    assert len((data / 'lists' / 'plain_order.txt').read_text().splitlines()) == 36


def test_decision_needs_both_lists_from_one_build(tmp_path, capsys):
    data, baseline = scratch_data(tmp_path)
    common = ['--data', str(data), '--baseline', str(baseline)]
    fs.main(['--arm', 'plain', *common])
    fs.main(['--arm', 'paths', '--seed', '7', *common])
    out = capsys.readouterr().out
    assert 'first run:' not in out
    assert 'first run not decided: plain40.json and paths40.json differ in seed' in out

    rewrite_rows(data, lambda r: {**r, 'collected': True})
    fs.main(['--arm', 'paths', *common])
    out = capsys.readouterr().out
    assert 'first run:' not in out
    assert 'differ in soundness_sha256' in out and 'seed' not in out.split('differ in')[1]

    fs.main(['--arm', 'plain', '--size', '30', *common])
    fs.main(['--arm', 'paths', '--size', '30', *common])
    out = capsys.readouterr().out
    assert 'first run: paths:' in out
    assert 'the thresholds of C3 are written for --size 40, these lists have --size 30' in out


def test_no_baseline_writes_the_lists_without_a_prior(tmp_path, monkeypatch):
    data, _ = scratch_data(tmp_path)
    monkeypatch.setattr(fs, 'BASELINE', tmp_path / 'absent.csv')
    fs.main(['--arm', 'plain', '--data', str(data), '--size', '4', '--cap', '2', '--no-baseline'])
    meta = json.loads((data / 'lists' / 'plain4.json').read_text())
    assert meta['third_party'] is None and meta['lines'] == 4
    with pytest.raises(SystemExit):
        fs.main(['--arm', 'plain', '--data', str(data), '--no-baseline', '--baseline', str(tmp_path / 'x.csv')])
