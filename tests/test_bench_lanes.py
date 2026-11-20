import argparse
import io
import os
import subprocess
import time

import pytest

import bench_lanes as bl

T0 = bl.parse_time('2026-11-18T15:00:00Z')


@pytest.fixture
def files(tmp_path):
    (tmp_path / 'big24.txt').write_text(''.join(f't{n}\n' for n in range(24)))
    (tmp_path / 'big72.txt').write_text(''.join(f't{n}\n' for n in range(72)) + '\n')
    (tmp_path / 'small5.txt').write_text(''.join(f't{n}\n' for n in range(5)))
    (tmp_path / 'c.zip').write_bytes(b'zip')
    (tmp_path / 'tok').write_text('secret\n')
    return tmp_path


def argv(files, *arms, deadline='2026-11-18T18:00:00Z', extra=()):
    return ['--serve', '1.2.3.4:5678', '--host', '9.9.9.9', '--ssh-port', '4321', '--token-file',
            str(files / 'tok'), '--server-log', '/workspace/serve/hold.log', '--start', '2026-11-18T15:00:00Z',
            '--deadline', deadline, '--lock', str(files / 'push.lock'), *extra, *arms]


def arm(files, label, tasks, kernel='devobot-served'):
    return f'{label}|g31base|{files / tasks}|{files / "c.zip"}|{kernel}'


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError(f'a dry run made a call: {a}')
    monkeypatch.setattr(subprocess, 'run', refuse)
    monkeypatch.setattr(subprocess, 'Popen', refuse)


@pytest.mark.parametrize('tasks,concurrency,minutes', [(24, 2, 53.0), (72, 2, 149.0), (73, 2, 153.0),
                                                       (5, 2, 17.0), (72, 3, 101.0)])
def test_estimate_is_rounds_of_four_minutes_plus_five(tasks, concurrency, minutes):
    assert bl.estimate_minutes(tasks, concurrency, 4.0, 5.0) == minutes


def test_the_guard_keeps_the_margin_before_the_deadline():
    deadline = T0 + 120 * 60
    assert bl.fits(T0, 110, deadline, 10)
    assert not bl.fits(T0 + 1, 110, deadline, 10)
    assert not bl.fits(T0, 111, deadline, 10)


def test_times_read_as_epoch_or_utc_iso():
    assert bl.parse_time('1794927600') == 1794927600.0
    assert bl.parse_time('2026-11-18T15:00:00') == bl.parse_time('2026-11-18T15:00:00Z') == T0


def test_arm_needs_five_fields():
    assert bl.parse_arm('a|m|t|z|k') == {'label': 'a', 'model': 'm', 'tasks': 't', 'zip': 'z', 'kernel': 'k'}
    for bad in ('a|m|t|z', 'a|m||z|k', 'a|m|t|z|k|', 'a|m|t|z|k|c|3|p'):
        with pytest.raises(SystemExit):
            bl.parse_arm(bad)


def test_dry_run_prints_each_push_time_and_command_without_any_call(files, no_network, capsys):
    rc = bl.main(argv(files, arm(files, 'big-c1', 'big24.txt'), arm(files, 'big-v1', 'big72.txt', 'devobot-served-d'),
                      extra=['--dry-run', '--now', '2026-11-18T15:40:00Z']))
    assert rc == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith('15:40:00 T+40 dry run of 2 arms; count command: ssh -p 4321 -i ')
    assert out[0].endswith("root@9.9.9.9 'grep -c \"GET /v1/models\" /workspace/serve/hold.log'")
    first = next(line for line in out if 'push big-c1' in line)
    assert first.startswith('15:40:00 T+40 push big-c1 (24 tasks, about 53 min, ends about 16:33:00): ')
    assert ('kaggle_teacher.py run --label big-c1 --served-base http://1.2.3.4:5678/v1 --served-model g31base '
            f'--served-token-file {files / "tok"} --tasks {files / "big24.txt"} --submission {files / "c.zip"} '
            '--concurrency 2 --kernel devobot-served') in first
    # The second arm starts when the first ends; 149 minutes from 16:33 passes 18:00 minus 10, so it is skipped.
    skipped = next(line for line in out if 'big-v1' in line)
    assert skipped.startswith('16:33:00 T+93 skip big-v1: 149 min from now ends at 19:02:00')
    assert out[-1].startswith('16:33:00 T+93 lane done (dry run)')
    assert not (files / 'push.lock').exists()


def test_dry_run_keeps_a_shorter_arm_after_a_skipped_one(files, no_network, capsys):
    bl.main(argv(files, arm(files, 'long', 'big72.txt'), arm(files, 'short', 'small5.txt'),
                 deadline='2026-11-18T16:00:00Z', extra=['--dry-run', '--now', '2026-11-18T15:00:00Z']))
    out = capsys.readouterr().out
    assert 'skip long: 149 min' in out and 'push short (5 tasks, about 17 min, ends about 15:17:00)' in out


def test_dry_run_notes_missing_files(files, no_network, capsys):
    (files / 'tok').unlink()
    bl.main(argv(files, f'a|m|{files / "small5.txt"}|{files / "none.zip"}|k', extra=['--dry-run', '--now', str(T0)]))
    out = capsys.readouterr().out
    assert 'tok does not exist yet' in out and 'none.zip does not exist yet' in out


def test_now_is_refused_without_dry_run(files):
    with pytest.raises(SystemExit):
        bl.parse_args(argv(files, arm(files, 'a', 'small5.txt'), extra=['--now', str(T0)]))


class Fake:
    """Clock, sleep and runner of a live lane: the models count rises after the push, the kernel ends."""

    def __init__(self, now, counts, statuses, run_rc=0, ssh_err='', status_err=''):
        self.now, self.counts, self.statuses, self.run_rc, self.calls = now, list(counts), list(statuses), run_rc, []
        self.ssh_err, self.status_err = ssh_err, status_err

    def clock(self):
        return self.now

    def sleep(self, s):
        self.now += s

    def runner(self, cmd, limit):
        self.calls.append((cmd, limit))
        if cmd[0] == 'ssh':
            return 0, f'{self.counts.pop(0) if len(self.counts) > 1 else self.counts[0]}\n', self.ssh_err
        verb = cmd[2]
        if verb == 'run':
            if self.run_rc == bl.TIMED_OUT:
                return bl.TIMED_OUT, '', f'timed out after {limit:.0f} s'
            return self.run_rc, 'pushed kernel\n', 'kaggle: push refused\n' if self.run_rc else ''
        if verb == 'status':
            if self.status_err:
                return 1, '', self.status_err
            s = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
            return 0, f'x has status "KernelWorkerStatus.{s}"\n', ''
        return 0, 'pulled\n', ''


def live_lane(files, fake, *arms, deadline='2026-11-18T18:00:00Z'):
    args = bl.parse_args(argv(files, *arms, deadline=deadline))
    return bl.Lane(args, runner=fake.runner, clock=fake.clock, sleep=fake.sleep, out=io.StringIO())


def test_live_lane_holds_the_lock_until_the_count_rises_then_waits_and_pulls(files):
    fake = Fake(T0 + 40 * 60, counts=[3, 3, 3, 4], statuses=['RUNNING', 'RUNNING', 'COMPLETE'])
    lane = live_lane(files, fake, arm(files, 'big-c1', 'big24.txt'))
    assert lane.live() == 0
    verbs = [c[0][2] if c[0][0] != 'ssh' else 'ssh' for c in fake.calls]
    assert verbs == ['ssh', 'run', 'ssh', 'ssh', 'ssh', 'status', 'status', 'status', 'pull']
    assert all(limit == bl.LIMITS[v] for (cmd, limit), v in zip(fake.calls, verbs))
    assert not (files / 'push.lock').exists()
    text = lane.out.getvalue()
    assert 'big-c1 reached the server (models count 4)' in text and 'big-c1 COMPLETE' in text


def test_live_lane_skips_by_the_guard_and_makes_no_call_for_that_arm(files):
    fake = Fake(T0 + 100 * 60, counts=[0, 1], statuses=['COMPLETE'])
    lane = live_lane(files, fake, arm(files, 'long', 'big72.txt'), arm(files, 'short', 'small5.txt'))
    lane.live()
    runs = [c[0] for c in fake.calls if c[0][0] != 'ssh' and c[0][2] == 'run']
    assert len(runs) == 1 and '--label' in runs[0] and runs[0][runs[0].index('--label') + 1] == 'short'
    assert 'skip long' in lane.out.getvalue()


def test_a_failed_push_releases_the_lock_and_waits_for_nothing(files):
    fake = Fake(T0, counts=[2], statuses=['COMPLETE'], run_rc=1)
    lane = live_lane(files, fake, arm(files, 'a', 'small5.txt'))
    lane.live()
    assert [c[0][2] for c in fake.calls if c[0][0] != 'ssh'] == ['run']
    assert not (files / 'push.lock').exists() and 'run failed (exit 1): kaggle: push refused' in lane.out.getvalue()


def test_the_count_is_read_from_stdout_even_when_stderr_ends_in_digits(files):
    warning = '** WARNING: connection is not using a post-quantum key exchange algorithm.\n** 2 3 5\n17\n'
    fake = Fake(T0, counts=[3, 3, 4], statuses=['COMPLETE'], ssh_err=warning)
    lane = live_lane(files, fake, arm(files, 'a', 'small5.txt'))
    assert lane.models_count() == 3
    start = fake.now
    lane.push(bl.parse_arm(arm(files, 'a', 'small5.txt')))
    text = lane.out.getvalue()
    assert '(models count 3)' in text and 'a reached the server (models count 4)' in text
    assert fake.now - start < 60


def test_an_unread_count_puts_the_stderr_line_in_the_push_line(files):
    fake = Fake(T0, counts=[0], statuses=['COMPLETE'])
    lane = live_lane(files, fake, arm(files, 'a', 'small5.txt'))
    lane.runner = lambda cmd, limit: (255, '', 'ssh: connect to host 9.9.9.9 port 4321: Connection refused\n')
    lane.push(bl.parse_arm(arm(files, 'a', 'small5.txt')))
    assert ('(models count not read: ssh: connect to host 9.9.9.9 port 4321: Connection refused)'
            in lane.out.getvalue())


def test_a_timed_out_push_with_a_run_there_is_followed_to_the_pull(files):
    fake = Fake(T0, counts=[2, 2, 3], statuses=['RUNNING', 'RUNNING', 'COMPLETE'], run_rc=bl.TIMED_OUT)
    lane = live_lane(files, fake, arm(files, 'a', 'small5.txt'))
    lane.live()
    verbs = [c[0][2] if c[0][0] != 'ssh' else 'ssh' for c in fake.calls]
    assert verbs == ['ssh', 'run', 'status', 'ssh', 'ssh', 'status', 'status', 'pull']
    text = lane.out.getvalue()
    assert 'a: run timed out: timed out after 900 s' in text and 'a run is there (RUNNING)' in text
    assert 'a reached the server (models count 3)' in text and 'a COMPLETE' in text
    assert not (files / 'push.lock').exists()


def test_a_timed_out_push_without_a_run_releases_the_lock_at_once(files):
    fake = Fake(T0, counts=[2], statuses=['COMPLETE'], run_rc=bl.TIMED_OUT,
                status_err='a has no kernel.txt; it was never pushed\n')
    lane = live_lane(files, fake, arm(files, 'a', 'small5.txt'))
    start = fake.now
    lane.live()
    assert [c[0][2] for c in fake.calls if c[0][0] != 'ssh'] == ['run', 'status']
    assert fake.now == start and not (files / 'push.lock').exists()
    assert 'a: no run found (a has no kernel.txt; it was never pushed); not pushed' in lane.out.getvalue()


def test_an_unread_count_keeps_the_lock_for_the_reach_time(files):
    fake = Fake(T0, counts=['ssh: connect timed out'], statuses=['COMPLETE'])
    lane = live_lane(files, fake, arm(files, 'a', 'small5.txt'))
    start = fake.now
    lane.push(bl.parse_arm(arm(files, 'a', 'small5.txt')))
    assert fake.now - start >= 10 * 60 and 'lock released by time' in lane.out.getvalue()


def test_a_lock_of_a_dead_process_is_removed_and_a_live_one_is_waited_for(files, monkeypatch):
    fake = Fake(T0, counts=[0], statuses=['COMPLETE'])
    lane = live_lane(files, fake, arm(files, 'a', 'small5.txt'))
    lock = files / 'push.lock'
    lock.mkdir()
    (lock / 'pid').write_text('999999999')
    lane.take_lock()
    assert (lock / 'pid').read_text() != '999999999' and 'stale lock' in lane.out.getvalue()
    lane.drop_lock()
    lock.mkdir()
    (lock / 'pid').write_text('1')
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        if len(sleeps) == 3:
            lane.drop_lock()
    lane.sleep = sleep
    lane.take_lock()
    assert len(sleeps) == 3 and 'waiting for the push lock' in lane.out.getvalue()


def test_a_lock_without_a_pid_file_is_waited_for_while_young_and_taken_when_old(files):
    fake = Fake(T0, counts=[0], statuses=['COMPLETE'])
    lane = live_lane(files, fake, arm(files, 'a', 'small5.txt'))
    lock = files / 'push.lock'
    lock.mkdir()
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        if len(sleeps) == 2:
            old = time.time() - 61
            os.utime(lock, (old, old))
    lane.sleep = sleep
    lane.take_lock()
    assert len(sleeps) == 2 and (lock / 'pid').read_text() == str(os.getpid())
    text = lane.out.getvalue()
    assert 'waiting for the push lock' in text and 'stale lock' in text and 'no pid file, 61 s old' in text


def test_the_arm_option_reaches_the_push_command_and_plain_is_the_default(files, no_network, capsys):
    bl.main(argv(files, arm(files, 'big-c1', 'big24.txt'), extra=['--dry-run', '--now', '2026-11-18T15:40:00Z']))
    plain = next(line for line in capsys.readouterr().out.splitlines() if 'push big-c1' in line)
    assert plain.rstrip().endswith('--kernel devobot-served --arm plain')
    bl.main(argv(files, arm(files, 'sd-1a', 'big24.txt'),
                 extra=['--arm', 'deps', '--dry-run', '--now', '2026-11-18T15:40:00Z']))
    deps = next(line for line in capsys.readouterr().out.splitlines() if 'push sd-1a' in line)
    assert deps.rstrip().endswith('--kernel devobot-served --arm deps')


def test_an_arm_with_samples_and_start_patches_passes_both_to_the_push_and_sizes_the_estimate(tmp_path):
    tasks = tmp_path / 'five.txt'
    tasks.write_text('a\nb\nc\nd\ne\n')
    arm = bl.parse_arm(f'r|m|{tasks}|z.zip|k|3|patches')
    assert arm['samples'] == 3 and arm['start_patches'] == 'patches'
    args = argparse.Namespace(serve='1.2.3.4:8000', token_file='tok', concurrency=2, arm='plain', round_minutes=2.0,
                              overhead_minutes=5.0, lock=str(tmp_path / 'lock'))
    command = bl.run_command(args, arm)
    assert command[-4:] == ['--samples', '3', '--start-patches', 'patches']
    plain = bl.run_command(args, bl.parse_arm(f'r|m|{tasks}|z.zip|k'))
    assert '--samples' not in plain and '--start-patches' not in plain
    assert bl.Lane(args).estimate(arm) == 8 * 2.0 + 5.0


@pytest.mark.parametrize('bad', ['a|m|t|z|k|0|p', 'a|m|t|z|k|x|p', 'a|m|t|z|k|2|'])
def test_a_malformed_start_patch_arm_is_refused(bad):
    with pytest.raises(SystemExit):
        bl.parse_arm(bad)


def test_an_arm_with_a_sixth_field_passes_its_clue_file_to_the_push_and_one_with_five_does_not(files, no_network,
                                                                                              capsys):
    (files / 'clues.json').write_text('{}')
    clued = arm(files, 'clue-1', 'small5.txt') + f'|{files / "clues.json"}'
    assert bl.parse_arm(clued)['clues'] == str(files / 'clues.json')
    assert 'clues' not in bl.parse_arm(arm(files, 'plain-1', 'small5.txt'))
    bl.main(argv(files, clued, arm(files, 'plain-1', 'small5.txt'), extra=['--dry-run', '--now', str(T0)]))
    out = capsys.readouterr().out
    with_clues, plain = (next(line for line in out.splitlines() if f'push {label}' in line)
                         for label in ('clue-1', 'plain-1'))
    assert with_clues.endswith(f'--kernel devobot-served --arm plain --clues {files / "clues.json"}')
    assert plain.endswith('--kernel devobot-served --arm plain') and '--clues' not in plain
    assert 'does not exist' not in out


def test_a_clue_file_that_does_not_exist_is_noted_by_a_dry_run_and_refused_by_a_live_lane(files, no_network, capsys):
    clued = arm(files, 'clue-1', 'small5.txt') + f'|{files / "none.json"}'
    bl.main(argv(files, clued, extra=['--dry-run', '--now', str(T0)]))
    assert 'none.json does not exist yet' in capsys.readouterr().out
    fake = Fake(T0, counts=[0], statuses=['COMPLETE'])
    with pytest.raises(SystemExit, match='none.json does not exist'):
        live_lane(files, fake, clued).live()
    assert fake.calls == []
