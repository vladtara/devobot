from collections import Counter

import pytest

import bench_lists as bl
import sd_lists as sl

REPO = {f'{p}-{n}': p.replace('_', '/') for p, count in (('a_one', 5), ('b_two', 2), ('c_three', 4), ('v_al', 3),
                                                         ('jmcgeheeiv_pyfakefs', 2), ('p_lain', 2))
        for n in range(count)}
REPO['val-0'] = 'pytest-dev/pyfakefs'
DEPS = [i for i in REPO if not i.startswith('val')]
PLAIN = ['p_lain-0', 'p_lain-1', 'a_one-4']
VAL = ['v_al-0', 'val-0']


def draw(seed=7, cap=3):
    return sl.deps_list(DEPS, PLAIN, REPO, VAL, seed, cap)


def test_only_deps_tasks_outside_the_val_projects_at_most_cap_each():
    out = draw()
    projects = Counter(bl.family(REPO[i]) for i in out)
    assert projects == {'a/one': 3, 'b/two': 2, 'c/three': 3}
    assert not set(out) & set(PLAIN) and len(out) == len(set(out))


def test_the_same_seed_gives_the_same_list():
    assert draw(seed=3) == draw(seed=3)
    assert len({tuple(draw(seed=s)) for s in range(8)}) > 1


def test_a_val_id_outside_the_pool_is_refused():
    with pytest.raises(SystemExit, match='not in the pool'):
        sl.deps_list(DEPS, PLAIN, REPO, ['nowhere-1'], 1, 3)


def test_lanes_cover_the_list_once_with_the_larger_half_first():
    tasks = [f't{i}' for i in range(128)]
    found = sl.lanes(tasks, 3)
    flat = [t for a, b in found for t in a + b]
    assert sorted(flat) == sorted(tasks) and len(flat) == 128
    assert [(len(a), len(b)) for a, b in found] == [(22, 21), (22, 21), (21, 21)]
    assert found[0][0][:2] == ['t0', 't3']


def test_an_existing_list_with_other_content_is_refused(tmp_path):
    path = tmp_path / 'x.txt'
    assert sl.write_list(path, ['a']) == 'written' and sl.write_list(path, ['a']) == 'unchanged'
    with pytest.raises(SystemExit, match='other content'):
        sl.write_list(path, ['b'])


@pytest.mark.skipif(not (bl.POOL.exists() and sl.SOUND_DEPS.exists() and sl.BENCH_VAL.exists()),
                    reason='pool, sound lists or bench-val not on this machine')
def test_the_real_list_is_128_tasks_outside_bench_val_projects(tmp_path):
    assert sl.main(['--out', str(tmp_path)]) == 0
    tasks = bl.read_lines(tmp_path / 'sd-deps128.txt')
    repo = sl.read_repos()
    val = {bl.family(repo[i]) for i in bl.read_lines(sl.BENCH_VAL)}
    projects = Counter(bl.family(repo[i]) for i in tasks)
    assert len(tasks) == 128 and max(projects.values()) <= 3 and not set(projects) & val
    halves = [bl.read_lines(tmp_path / f'sd-deps128-lane{k}-{h}.txt') for k in (1, 2, 3) for h in 'ab']
    assert sorted(t for half in halves for t in half) == sorted(tasks)
