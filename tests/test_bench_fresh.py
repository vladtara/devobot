import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))

import bench_fresh  # noqa: E402


def test_used_tasks_reads_bench_and_served_lists_but_not_the_output(tmp_path):
    bench = tmp_path / 'bench'
    shown = tmp_path / 'teacher'
    bench.mkdir()
    shown.mkdir()
    (bench / 'a.txt').write_text('t1\nt2\n')
    (bench / 'bench-fresh.txt').write_text('t9\n')
    (bench / 'bench-fresh-cap4.txt').write_text('t8\n')
    (shown / 'serve-x.tasks.txt').write_text('t3\n')
    (shown / 'other.tasks.txt').write_text('t4\n')
    assert bench_fresh.used_tasks(bench, shown, bench / 'bench-fresh.txt') == {'t1', 't2', 't3'}


def test_fresh_skips_used_tasks_and_spreads_projects_in_rounds():
    sound = ['a1', 'a2', 'a3', 'b1', 'b2', 'c1', 'u1']
    repo = {'a1': 'o/a', 'a2': 'o/a', 'a3': 'o/a', 'b1': 'o/b', 'b2': 'o/b', 'c1': 'o/c', 'u1': 'o/a'}
    ids = bench_fresh.fresh(sound, repo, {'u1'}, seed=1)
    assert sorted(ids) == ['a1', 'a2', 'a3', 'b1', 'b2', 'c1']
    assert {repo[t] for t in ids[:3]} == {'o/a', 'o/b', 'o/c'}
    assert {repo[t] for t in ids[3:5]} == {'o/a', 'o/b'}
    assert repo[ids[5]] == 'o/a'


def test_fresh_is_the_same_for_the_same_seed_and_counts_renamed_projects_once():
    sound = ['p1', 'p2', 'q1']
    repo = {'p1': 'jmcgeheeiv/pyfakefs', 'p2': 'pytest-dev/pyfakefs', 'q1': 'o/q'}
    first = bench_fresh.fresh(sound, repo, set(), seed=7)
    assert first == bench_fresh.fresh(sound, repo, set(), seed=7)
    assert {bench_fresh.family(repo[t]) for t in first[:2]} == {'pytest-dev/pyfakefs', 'o/q'}
    assert first[2] in ('p1', 'p2')
