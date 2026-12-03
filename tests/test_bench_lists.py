import random

import pytest

import bench_lists as bl

ORDER = ['p1', 'p2', 'p3', 'big', 'banned']
TASKS = {'p1': ['p1-a', 'p1-b', 'p1-c'], 'p2': ['p2-a'], 'p3': ['p3-a', 'p3-b'],
         'big': [f'big-{n}' for n in range(10)], 'banned': ['banned-a', 'banned-b']}


def grow(size, cap=2, caps=None, start=('p1-a',), seed=1):
    return bl.extend(list(start), ORDER, TASKS, random.Random(seed), size, cap, caps or {}, {'banned'})


def project(task):
    return task.rsplit('-', 1)[0]


def test_the_start_is_kept_in_order_and_each_round_spreads_before_it_repeats():
    out = grow(20)
    assert out[0] == 'p1-a'
    # Round 1 adds the projects not yet present, in the shuffled order; round 2 gives each a second task.
    assert [project(t) for t in out[1:4]] == ['p2', 'p3', 'big']
    assert [project(t) for t in out[4:]] == ['p1', 'p3', 'big']
    assert len(out) == len(set(out)) == 7


def test_caps_hold_and_a_project_cap_overrides_the_common_one():
    out = grow(20, cap=2, caps={'big': 5})
    counts = {p: sum(project(t) == p for t in out) for p in ORDER}
    assert counts == {'p1': 2, 'p2': 1, 'p3': 2, 'big': 5, 'banned': 0}
    assert out[-3:] == [t for t in out if project(t) == 'big'][-3:]


def test_the_size_stops_the_draw_and_a_banned_project_gives_nothing():
    assert len(grow(5)) == 5
    assert not [t for t in grow(50, cap=9) if project(t) == 'banned']


def test_the_same_seed_gives_the_same_list_and_another_seed_may_not():
    assert grow(12, cap=9, seed=3) == grow(12, cap=9, seed=3)
    assert len({tuple(grow(12, cap=9, seed=s)) for s in range(6)}) > 1


def test_a_start_above_a_cap_or_in_a_banned_project_is_refused():
    with pytest.raises(SystemExit):
        grow(10, cap=1, start=('p1-a', 'p1-b'))
    with pytest.raises(SystemExit):
        grow(10, start=('banned-a',))


def test_project_caps_parse_with_renamed_projects_and_reject_bad_input():
    caps = bl.parse_caps(['jmcgeheeiv/pyfakefs=3', 'Keras-Team/keras=5'])
    assert caps == {'amaranth-lang/amaranth': 6, 'pytest-dev/pyfakefs': 3, 'keras-team/keras': 5}
    with pytest.raises(SystemExit):
        bl.parse_caps(['keras-team/keras'])


@pytest.mark.skipif(not (bl.POOL.exists() and bl.SOUND.exists()
                         and (bl.ROOT / 'results' / 'bench' / 'bench-dev.txt').exists()),
                    reason='needs the pool data and the lists on disk')
def test_the_real_draw_keeps_the_two_lists_on_disk_and_bench_big_obeys_its_rule(tmp_path, capsys):
    assert bl.main(['--out', str(tmp_path)]) == 0
    disk = bl.ROOT / 'results' / 'bench'
    for name in ('bench-dev.txt', 'bench-val.txt'):
        assert (tmp_path / name).read_bytes() == (disk / name).read_bytes()
    _, _, _, state = bl.draw_state(20261117, 24, 24)
    family_of = {i: f for f, ids in state['tasks'].items() for i in ids}
    dev = bl.read_lines(tmp_path / 'bench-dev.txt')
    big = bl.read_lines(tmp_path / 'bench-big.txt')
    val = bl.read_lines(tmp_path / 'bench-val.txt')
    assert big[:len(dev)] == dev and len(big) == len(set(big))
    assert not {family_of[i] for i in big} & {family_of[i] for i in val}
    counts: dict[str, int] = {}
    for i in big:
        counts[family_of[i]] = counts.get(family_of[i], 0) + 1
    assert all(n <= bl.BIG_CAPS.get(f, 4) for f, n in counts.items())
    for n in bl.BIG_HEADS:
        assert bl.read_lines(tmp_path / f'bench-big-first{n}.txt') == big[:n]
