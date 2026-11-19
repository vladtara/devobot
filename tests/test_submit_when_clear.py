import hashlib
import json
import shlex
import errno
import fcntl
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import submit_when_clear as swc

OWN = 'next entry'
WATCHED_MSG = 'v0 entry'


def row(ref, description, status, score='', date='2026-11-10 13:47:19.687000'):
    return {
        'ref': ref, 'fileName': 'submission.zip', 'date': date,
        'description': description, 'status': f'SubmissionStatus.{status}',
        'publicScore': score, 'privateScore': '',
    }


def by_ref(rows, ref='100'):
    return swc.decide(rows, OWN, after=ref)


def by_message(rows):
    return swc.decide(rows, OWN, after_message=WATCHED_MSG)


def test_own_message_already_present_is_done():
    rows = [row('101', OWN, 'PENDING'), row('100', 'old', 'COMPLETE', '0.5')]
    d = by_ref(rows)
    assert d.action == 'done'


def test_own_message_checked_before_watched_ref_lookup():
    assert by_ref([row('101', OWN, 'COMPLETE', '0.4')], ref='999').action == 'done'


def test_watched_ref_missing_stops():
    d = by_ref([row('7', 'other', 'COMPLETE', '0.5')])
    assert d.action == 'stop'
    assert '100' in d.reason


def test_watched_message_not_yet_present_waits():
    d = by_message([row('7', 'other', 'COMPLETE', '0.5')])
    assert d.action == 'wait'
    assert d.ref is None
    assert WATCHED_MSG in d.reason


def test_empty_listing_with_message_waits():
    assert by_message([]).action == 'wait'


def test_watched_pending_waits():
    d = by_ref([row('100', 'old', 'PENDING')])
    assert d.action == 'wait'
    assert d.ref == '100'


def test_watched_complete_but_other_pending_waits():
    rows = [row('100', 'old', 'COMPLETE', '0.5'), row('55', 'x', 'PENDING')]
    d = by_ref(rows)
    assert d.action == 'wait'
    assert '55' in d.reason


def test_watched_errored_stops():
    d = by_ref([row('100', 'old', 'ERROR')])
    assert d.action == 'stop'


def test_watched_complete_without_score_stops():
    d = by_ref([row('100', 'old', 'COMPLETE', '  ')])
    assert d.action == 'stop'


def test_watched_complete_with_score_and_nothing_pending_submits():
    d = by_ref([row('100', 'old', 'COMPLETE', '0.5'), row('99', 'x', 'ERROR')])
    assert d.action == 'submit'
    assert '0.5' in d.reason


def test_two_with_watched_message_uses_later_one():
    rows = [
        row('10', WATCHED_MSG, 'ERROR', date='2026-11-09 08:00:00.000000'),
        row('11', WATCHED_MSG, 'COMPLETE', '0.6', date='2026-11-10 08:00:00.000000'),
    ]
    d = by_message(rows)
    assert d.ref == '11'
    assert d.action == 'submit'


def test_later_watched_message_pending_waits_even_if_earlier_complete():
    rows = [
        row('11', WATCHED_MSG, 'PENDING', date='2026-11-10 08:00:00.000000'),
        row('10', WATCHED_MSG, 'COMPLETE', '0.6', date='2026-11-09 08:00:00.000000'),
    ]
    d = by_message(rows)
    assert d.ref == '11'
    assert d.action == 'wait'


def test_status_without_prefix_and_lowercase_is_parsed():
    r = row('100', 'old', 'x', '0.5')
    r['status'] = 'complete'
    assert by_ref([r]).action == 'submit'


def parse(*argv):
    return swc.build_parser().parse_args(['--zip', 'z', '--message', 'm', *argv])


def test_after_only_is_accepted():
    assert parse('--after', '1').after == '1'


def test_after_message_only_is_accepted():
    assert parse('--after-message', 'text').after_message == 'text'


def test_both_options_is_an_argument_error():
    with pytest.raises(SystemExit) as exc:
        parse('--after', '1', '--after-message', 'text')
    assert exc.value.code == 2


def test_neither_option_is_an_argument_error():
    with pytest.raises(SystemExit) as exc:
        parse()
    assert exc.value.code == 2


# Argument checks

def test_empty_message_is_an_argument_error():
    with pytest.raises(SystemExit) as exc:
        swc.build_parser().parse_args(['--zip', 'z', '--message', '  ', '--after', '1'])
    assert exc.value.code == 2


def test_empty_after_message_is_an_argument_error():
    with pytest.raises(SystemExit) as exc:
        parse('--after-message', '   ')
    assert exc.value.code == 2


def test_after_message_equal_to_message_is_an_argument_error():
    with pytest.raises(SystemExit) as exc:
        parse('--after-message', 'm')
    assert exc.value.code == 2


def test_empty_no_gate_reason_is_an_argument_error():
    with pytest.raises(SystemExit) as exc:
        parse('--after', '1', '--no-gate', ' ')
    assert exc.value.code == 2


def test_new_option_defaults():
    a = parse('--after', '1')
    assert (a.on_error, a.standby_for, a.state, a.stall_hours, a.no_gate) == ('stop', None, None, 40.0, None)


def test_status_needs_no_other_options():
    assert swc.build_parser().parse_args(['--status']).status == []


# Gate record

def write_gate(tmp_path, data=None, raw=None, payload=b'zip bytes'):
    zp = tmp_path / 'submission.zip'
    zp.write_bytes(payload)
    rec = {'verdict': 'pass', 'zip_sha256': hashlib.sha256(payload).hexdigest()}
    rec.update(data or {})
    (tmp_path / 'submission.gate.json').write_text(raw if raw is not None else json.dumps(rec))
    return str(zp)


def test_gate_passes_with_matching_record(tmp_path):
    assert swc.check_gate(write_gate(tmp_path)) is None


def test_gate_fails_when_packed_with_another_scored_runs_file(tmp_path):
    reason = swc.check_gate(write_gate(tmp_path, {'scored_runs_default': False}))
    assert 'non-default scored-runs file' in reason


def test_gate_passes_when_packed_with_the_default_scored_runs_file(tmp_path):
    assert swc.check_gate(write_gate(tmp_path, {'scored_runs_default': True})) is None


def test_gate_passes_a_record_without_the_scored_runs_key(tmp_path):
    zp = write_gate(tmp_path)
    assert 'scored_runs_default' not in json.loads((tmp_path / 'submission.gate.json').read_text())
    assert swc.check_gate(zp) is None


def test_gate_fails_without_zip(tmp_path):
    assert 'zip' in swc.check_gate(str(tmp_path / 'submission.zip'))


def test_gate_fails_without_record(tmp_path):
    zp = tmp_path / 'submission.zip'
    zp.write_bytes(b'x')
    assert 'record' in swc.check_gate(str(zp))


def test_gate_fails_on_bad_json(tmp_path):
    assert 'parse' in swc.check_gate(write_gate(tmp_path, raw='{not json'))


def test_gate_fails_when_record_is_not_an_object(tmp_path):
    assert swc.check_gate(write_gate(tmp_path, raw='[1]')) is not None


def test_gate_fails_on_other_verdict(tmp_path):
    assert 'verdict' in swc.check_gate(write_gate(tmp_path, {'verdict': 'fail'}))


def test_gate_fails_on_missing_verdict(tmp_path):
    zp = write_gate(tmp_path, raw=json.dumps({'zip_sha256': hashlib.sha256(b'zip bytes').hexdigest()}))
    assert 'verdict' in swc.check_gate(zp)


def test_gate_fails_on_sha_mismatch(tmp_path):
    assert 'sha256' in swc.check_gate(write_gate(tmp_path, {'zip_sha256': '0' * 64}))


def test_gate_fails_when_zip_changed_after_record(tmp_path):
    zp = write_gate(tmp_path)
    (tmp_path / 'submission.zip').write_bytes(b'other bytes')
    assert 'sha256' in swc.check_gate(zp)


# Loop harness

class Clock:
    def __init__(self):
        self.now = datetime(2026, 11, 10, 12, 0, 0, tzinfo=timezone.utc)
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        # A loop that never ends would hang the suite instead of failing it.
        assert len(self.slept) < 500, 'loop did not stop'
        self.slept.append(seconds)
        self.now += timedelta(seconds=seconds)


class Listing:
    def __init__(self, *steps):
        self.steps = list(steps)
        self.calls = 0

    def __call__(self):
        step = self.steps[min(self.calls, len(self.steps) - 1)]
        self.calls += 1
        return step


class Submit:
    def __init__(self, *outputs):
        self.outputs = list(outputs) or ['Successfully submitted to the competition']
        self.calls = []

    def __call__(self, zip_path, message):
        self.calls.append((zip_path, message))
        return self.outputs[min(len(self.calls) - 1, len(self.outputs) - 1)]


ZIP_BYTES = b'zip bytes'
READY = [row('100', WATCHED_MSG, 'COMPLETE', '0.5')]
BUSY = [row('100', WATCHED_MSG, 'COMPLETE', '0.5'), row('55', 'x', 'PENDING')]


def make(tmp_path, listing, submit=None, gate=None, alive=None, clock=None):
    clock = clock or Clock()
    submit = submit or Submit()
    deps = swc.Deps(
        list_rows=listing if callable(listing) else Listing(*listing),
        submit=submit, sleep=clock.sleep, clock=clock,
        primary_alive=alive or (lambda pid: False),
        gate_check=gate or (lambda zip_path: None),
        root=tmp_path,
    )
    return deps, submit, clock


def run(tmp_path, listing, *argv, submit=None, gate=None, alive=None, clock=None):
    deps, submit, clock = make(tmp_path, listing, submit, gate, alive, clock)
    (tmp_path / 'submission.zip').write_bytes(ZIP_BYTES)
    base = ['--zip', str(tmp_path / 'submission.zip'), '--message', OWN, '--after', '100',
            '--poll-minutes', '1', '--max-hours', '2']
    code = swc.main([*base, *argv], deps)
    return code, submit, clock


def state_of(tmp_path):
    return json.loads((tmp_path / 'submission.watch.json').read_text())


# Gate in the loop

def test_failed_gate_at_start_submits_nothing(tmp_path, capsys):
    code, submit, _ = run(tmp_path, [READY], gate=lambda z: 'no gate record')
    assert code == 2
    assert submit.calls == []
    assert 'no gate record' in capsys.readouterr().out
    assert state_of(tmp_path)['action'] == 'gate_failed'


def test_real_gate_with_missing_record_stops_before_listing(tmp_path):
    listing = Listing(READY)
    deps = swc.Deps(list_rows=listing, submit=Submit(), sleep=Clock().sleep, clock=Clock(), root=tmp_path)
    code = swc.main(['--zip', str(tmp_path / 'submission.zip'), '--message', OWN, '--after', '100'], deps)
    assert code == 2
    assert listing.calls == 0


def test_gate_is_checked_again_before_submit(tmp_path):
    results = iter([None, 'record turned bad'])
    code, submit, _ = run(tmp_path, [READY], gate=lambda z: next(results))
    assert code == 2
    assert submit.calls == []
    assert state_of(tmp_path)['action'] == 'gate_failed'


def test_gate_runs_once_at_start_and_once_before_submit(tmp_path):
    seen = []
    code, submit, _ = run(tmp_path, [BUSY, READY], gate=lambda z: seen.append(z))
    assert code == 0
    assert len(seen) == 2
    assert len(submit.calls) == 1


def test_no_gate_skips_check_and_logs_reason(tmp_path, capsys):
    def never(z):
        raise AssertionError('gate must not run')
    code, submit, _ = run(tmp_path, [READY], '--no-gate', 'sized elsewhere', gate=never)
    assert code == 0
    assert len(submit.calls) == 1
    assert 'sized elsewhere' in capsys.readouterr().out
    assert state_of(tmp_path)['no_gate'] == 'sized elsewhere'


def test_dry_run_reports_failed_gate_without_changing_the_rest(tmp_path, capsys):
    ok, _, _ = run(tmp_path, [READY], '--dry-run')
    out_ok = capsys.readouterr().out
    bad, submit, _ = run(tmp_path, [READY], '--dry-run', gate=lambda z: 'no gate record')
    out_bad = capsys.readouterr().out
    assert ok == bad == 0
    assert submit.calls == []
    assert 'no gate record' in out_bad
    watched_line = [ln for ln in out_ok.splitlines() if 'watched 100' in ln][0].split(' ', 1)[1]
    assert watched_line in out_bad


# Failed predecessor

ERRORED_WITH_SCORE = row('100', 'old', 'ERROR', '0.4')


def test_error_row_with_score_stops_by_default():
    d = by_ref([ERRORED_WITH_SCORE])
    assert d.action == 'stop'


def test_complete_without_score_submits_when_asked_and_idle():
    d = swc.decide([row('100', 'old', 'COMPLETE', '')], OWN, after='100', on_error='submit')
    assert d.action == 'submit'
    assert 'failed' in d.reason


def test_error_row_with_score_submits_when_asked_and_idle():
    d = swc.decide([ERRORED_WITH_SCORE], OWN, after='100', on_error='submit')
    assert d.action == 'submit'
    assert 'failed' in d.reason


def test_failed_predecessor_waits_while_anything_is_pending():
    for failed in (ERRORED_WITH_SCORE, row('100', 'old', 'COMPLETE', '')):
        d = swc.decide([failed, row('55', 'x', 'PENDING')], OWN, after='100', on_error='submit')
        assert d.action == 'wait'
        assert '55' in d.reason


def test_complete_without_score_stops_by_default_in_main(tmp_path):
    code, submit, _ = run(tmp_path, [[row('100', 'old', 'COMPLETE', '')]])
    assert code == 2
    assert submit.calls == []
    assert state_of(tmp_path)['action'] == 'stop'


def test_error_row_with_score_stops_in_main(tmp_path):
    code, submit, _ = run(tmp_path, [[ERRORED_WITH_SCORE]])
    assert code == 2
    assert submit.calls == []


def test_on_error_submit_in_main_submits_after_failed_predecessor(tmp_path):
    code, submit, _ = run(tmp_path, [[ERRORED_WITH_SCORE]], '--on-error', 'submit')
    assert code == 0
    assert len(submit.calls) == 1


def test_on_error_submit_in_main_waits_while_pending(tmp_path):
    busy = [ERRORED_WITH_SCORE, row('55', 'x', 'PENDING')]
    code, submit, _ = run(tmp_path, [busy], '--on-error', 'submit')
    assert code == 3
    assert submit.calls == []


# Standby

def test_standby_hold_turns_submit_into_wait_naming_primary():
    d = swc.Decision('submit', 'ready', '100')
    held, gone = swc.standby_hold(d, 4242, True, False)
    assert held.action == 'wait'
    assert '4242' in held.reason
    assert gone is False


def test_standby_hold_first_poll_after_primary_gone_still_waits():
    d = swc.Decision('submit', 'ready', '100')
    held, gone = swc.standby_hold(d, 4242, False, False)
    assert held.action == 'wait'
    assert 'gone' in held.reason
    assert gone is True


def test_standby_hold_next_poll_passes_the_decision_through():
    d = swc.Decision('submit', 'ready', '100')
    held, gone = swc.standby_hold(d, 4242, False, True)
    assert held == d
    assert gone is True


def test_standby_hold_does_nothing_without_a_primary():
    d = swc.Decision('submit', 'ready', '100')
    assert swc.standby_hold(d, None, False, False) == (d, False)


def test_standby_hold_leaves_done_and_stop_alone():
    for action in ('done', 'stop', 'wait'):
        d = swc.Decision(action, 'r', '100')
        assert swc.standby_hold(d, 4242, True, False)[0] == d


def test_standby_in_main_primary_alive_never_submits(tmp_path):
    code, submit, _ = run(tmp_path, [READY], '--standby-for', '4242', alive=lambda pid: True)
    assert code == 3
    assert submit.calls == []


def test_standby_in_main_waits_one_poll_after_primary_dies_then_submits(tmp_path):
    alive = iter([True, False, False, False])
    code, submit, clock = run(tmp_path, [READY], '--standby-for', '4242', alive=lambda pid: next(alive))
    assert code == 0
    assert len(submit.calls) == 1
    # alive poll, first gone poll, then the poll that submits
    assert len(clock.slept) == 2


def test_standby_in_main_primary_already_dead_still_holds_first_poll(tmp_path):
    code, submit, clock = run(tmp_path, [READY], '--standby-for', '4242')
    assert code == 0
    assert len(clock.slept) == 1
    assert len(submit.calls) == 1


def test_standby_in_main_own_message_exits_0_in_every_state(tmp_path):
    listing = [[row('101', OWN, 'PENDING'), READY[0]]]
    for alive in (lambda pid: True, lambda pid: False):
        code, submit, _ = run(tmp_path, listing, '--standby-for', '4242', alive=alive)
        assert code == 0
        assert submit.calls == []
    alive = iter([True, False, False])
    code, submit, _ = run(tmp_path, [BUSY, BUSY, listing[0]], '--standby-for', '4242',
                          alive=lambda pid: next(alive))
    assert code == 0
    assert submit.calls == []


def test_primary_alive_reads_proc_cmdline(tmp_path, monkeypatch):
    real_path = swc.Path

    def fake_path(p):
        mapping = {'/proc/1/cmdline': 'python\0tools/submit_when_clear.py\0', '/proc/2/cmdline': 'bash\0'}
        if p in mapping:
            f = tmp_path / p.replace('/', '_')
            f.write_bytes(mapping[p].encode())
            return f
        return real_path(p)
    monkeypatch.setattr(swc, 'Path', fake_path)
    assert swc.primary_alive(1) is True
    assert swc.primary_alive(2) is False
    assert swc.primary_alive(3) is False


# State file

STATE_KEYS = {
    'pid', 'started', 'updated', 'zip', 'zip_sha256', 'message', 'after', 'after_message', 'on_error', 'standby_for',
    'no_gate', 'poll_minutes', 'max_hours', 'stall_hours', 'watched_ref', 'watched_state', 'pending',
    'action', 'reason', 'polls', 'stalled', 'exit_code',
}


def test_state_file_has_exactly_the_documented_keys(tmp_path):
    run(tmp_path, [BUSY, READY])
    st = state_of(tmp_path)
    assert set(st) == STATE_KEYS
    assert st['message'] == OWN
    assert st['after'] == '100'
    assert st['updated'].endswith('Z') and len(st['updated']) == 20


def test_state_file_is_written_while_running(tmp_path):
    seen = []

    def listing():
        seen.append(state_of(tmp_path)['exit_code'])
        return BUSY if len(seen) < 3 else READY
    run(tmp_path, listing)
    assert seen == [None, None, None]


def test_state_file_final_record_has_exit_code(tmp_path):
    run(tmp_path, [BUSY, READY])
    st = state_of(tmp_path)
    assert (st['exit_code'], st['action'], st['polls']) == (0, 'submitted', 2)
    assert st['watched_ref'] == '100'
    assert st['pending'] == []


def test_state_file_records_pending_refs_while_waiting(tmp_path):
    seen = []

    def listing():
        seen.append(state_of(tmp_path) if seen else None)
        return BUSY if len(seen) < 2 else READY
    run(tmp_path, listing)
    assert seen[1]['pending'] == ['55']
    assert seen[1]['action'] == 'wait'


def test_state_write_is_atomic_and_leaves_no_temp_file(tmp_path):
    run(tmp_path, [BUSY, READY])
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        'submission.watch.json', 'submission.watch.json.lock', 'submission.zip']


def test_state_write_goes_through_a_synced_temp_file_in_the_same_directory(tmp_path, monkeypatch):
    target = tmp_path / 's.json'
    calls = []
    real_replace, real_fsync = swc.os.replace, swc.os.fsync
    monkeypatch.setattr(swc.os, 'fsync', lambda fd: (calls.append('fsync'), real_fsync(fd))[1])
    monkeypatch.setattr(swc.os, 'replace', lambda a, b: (calls.append(('replace', a, b)), real_replace(a, b))[1])
    swc.write_state(target, {'a': 1})
    assert calls[0] == 'fsync'
    kind, src, dst = calls[1]
    assert Path(src) != target and Path(src).parent == target.parent and Path(dst) == target
    assert json.loads(target.read_text()) == {'a': 1}


def test_state_write_failure_keeps_old_file_and_no_temp(tmp_path, monkeypatch):
    target = tmp_path / 's.json'
    swc.write_state(target, {'a': 1})

    def boom(src, dst):
        raise OSError('disk')
    monkeypatch.setattr(swc.os, 'replace', boom)
    with pytest.raises(OSError):
        swc.write_state(target, {'a': 2})
    assert json.loads(target.read_text()) == {'a': 1}
    assert sorted(p.name for p in tmp_path.iterdir()) == ['s.json']


def test_unwritable_state_at_start_returns_2_before_any_poll(tmp_path):
    listing = Listing(READY)
    # An existing directory lets the lock file open, so only the state write can fail here.
    (tmp_path / 'sdir').mkdir()
    code, submit, _ = run(tmp_path, listing, '--state', str(tmp_path / 'sdir'))
    assert code == 2
    assert listing.calls == 0
    assert submit.calls == []


def test_state_path_option(tmp_path):
    run(tmp_path, [READY], '--state', str(tmp_path / 'custom.json'))
    assert (tmp_path / 'custom.json').exists()
    assert not (tmp_path / 'submission.watch.json').exists()


def test_dry_run_writes_no_state_file_and_no_lock(tmp_path):
    run(tmp_path, [READY], '--dry-run')
    assert [p.name for p in tmp_path.iterdir()] == ['submission.zip']


# Stalled predecessor

NOW = datetime(2026, 11, 10, 12, 0, 0, tzinfo=timezone.utc)


def pending_decision(date, hours=40.0):
    return swc.decide([row('100', 'old', 'PENDING', date=date)], OWN, after='100',
                      stall_hours=hours, now=NOW)


def test_pending_older_than_limit_is_stalled_and_still_waits():
    d = pending_decision('2026-11-08 17:00:00.000000')
    assert d.action == 'wait'
    assert d.stalled is True
    assert 'stalled' in d.reason.lower()


def test_pending_younger_than_limit_is_not_stalled():
    d = pending_decision('2026-11-09 12:00:00.000000')
    assert d.stalled is False
    assert 'stalled' not in d.reason.lower()


def test_pending_date_without_fraction_is_parsed():
    assert pending_decision('2026-11-01 12:00:00').stalled is True


def test_unparseable_date_is_not_stalled_and_says_so():
    d = pending_decision('yesterday')
    assert d.action == 'wait'
    assert d.stalled is False
    assert 'could not be read' in d.reason


def test_other_pending_does_not_mark_a_finished_watched_as_stalled():
    rows = [row('100', 'old', 'COMPLETE', '0.5', date='2026-01-01 00:00:00.000000'), row('55', 'x', 'PENDING')]
    assert swc.decide(rows, OWN, after='100', stall_hours=1.0, now=NOW).stalled is False


def test_stalled_reaches_the_state_file(tmp_path):
    old = [row('100', 'old', 'PENDING', date='2026-11-01 00:00:00.000000')]
    code, submit, _ = run(tmp_path, [old], '--stall-hours', '40')
    assert code == 3
    assert state_of(tmp_path)['stalled'] is True


# Status

def state_dict(**over):
    st = {
        'zip_sha256': 'ab' * 32, 'pid': 4242, 'started': '2026-11-10T10:00:00Z', 'updated': '2026-11-10T10:30:00Z',
        'zip': 'results/submissions/x/submission.zip', 'message': OWN, 'after': None,
        'after_message': WATCHED_MSG, 'on_error': 'submit', 'standby_for': 77, 'no_gate': 'sized elsewhere',
        'poll_minutes': 5.0, 'max_hours': 90.0, 'stall_hours': 30.0, 'watched_ref': '100',
        'watched_state': 'PENDING', 'pending': ['100'], 'action': 'wait', 'reason': 'waiting: 100',
        'polls': 3, 'stalled': False, 'exit_code': None,
    }
    st.update(over)
    return st


def put_state(root, name, **over):
    d = root / 'results' / 'submissions'
    d.mkdir(parents=True, exist_ok=True)
    f = d / f'{name}.watch.json'
    f.write_text(json.dumps(state_dict(**over)))
    return f


def status(tmp_path, listing=None, alive=lambda pid: True, files=()):
    deps, _, clock = make(tmp_path, [listing if listing is not None else BUSY], alive=alive)
    clock.now = datetime(2026, 11, 10, 12, 0, 0, tzinfo=timezone.utc)
    return swc.main(['--status', *map(str, files)], deps)


def test_status_without_state_files(tmp_path, capsys):
    assert status(tmp_path) == 0
    out = capsys.readouterr().out
    assert 'no state file' in out
    assert 'pending: 55' in out


def test_status_lists_three_most_recent_rows(tmp_path, capsys):
    rows = [row(str(i), f'desc{i}', 'COMPLETE', '0.1', date=f'2026-11-0{i} 00:00:00.000000') for i in range(1, 6)]
    status(tmp_path, rows)
    out = capsys.readouterr().out
    assert 'desc5' in out and 'desc4' in out and 'desc3' in out
    assert 'desc2' not in out


def test_status_alive_watcher_exits_0_without_recovery(tmp_path, capsys):
    put_state(tmp_path, 'a')
    assert status(tmp_path) == 0
    out = capsys.readouterr().out
    assert OWN in out and 'waiting: 100' in out and 'alive' in out
    assert '1h30m' in out
    assert 'recovery:' not in out


def test_status_stalled_alive_watcher_exits_1(tmp_path):
    put_state(tmp_path, 'a', stalled=True)
    assert status(tmp_path) == 1


def test_status_dead_watcher_prints_recovery_with_every_option(tmp_path, capsys):
    f = put_state(tmp_path, 'a')
    assert status(tmp_path, alive=lambda pid: False) == 1
    out = capsys.readouterr().out
    line = [ln for ln in out.splitlines() if ln.startswith('recovery:')][0]
    argv = shlex.split(line[len('recovery:'):])
    assert argv[:2] == ['.venv/bin/python', 'tools/submit_when_clear.py']
    opts = dict(zip(argv[2::2], argv[3::2]))
    assert opts == {
        '--zip': 'results/submissions/x/submission.zip', '--message': OWN, '--after-message': WATCHED_MSG,
        '--on-error': 'submit', '--standby-for': '77', '--no-gate': 'sized elsewhere',
        '--poll-minutes': '5.0', '--max-hours': '90.0', '--stall-hours': '30.0', '--state': str(f),
    }


def test_status_recovery_uses_after_ref_and_omits_unset_options(tmp_path, capsys):
    put_state(tmp_path, 'a', after='100', after_message=None, standby_for=None, no_gate=None)
    status(tmp_path, alive=lambda pid: False)
    line = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith('recovery:')][0]
    assert '--after 100' in line
    assert '--after-message' not in line and '--standby-for' not in line and '--no-gate' not in line


def test_status_finished_watchers_are_healthy_without_recovery(tmp_path, capsys):
    put_state(tmp_path, 'a', action='done', exit_code=0)
    put_state(tmp_path, 'b', action='submitted', exit_code=0)
    assert status(tmp_path, alive=lambda pid: False) == 0
    assert 'recovery:' not in capsys.readouterr().out


def test_status_dead_watcher_that_stopped_gets_recovery(tmp_path, capsys):
    put_state(tmp_path, 'a', action='stop', exit_code=2)
    assert status(tmp_path, alive=lambda pid: False) == 1
    assert 'recovery:' in capsys.readouterr().out


def test_status_listing_failure_exits_1(tmp_path):
    deps, _, _ = make(tmp_path, lambda: None)
    assert swc.main(['--status'], deps) == 1


def test_status_reads_candidates_directory_too(tmp_path, capsys):
    d = tmp_path / 'results' / 'candidates' / 'c'
    d.mkdir(parents=True)
    (d / 'w.watch.json').write_text(json.dumps(state_dict(message='from candidates')))
    status(tmp_path)
    assert 'from candidates' in capsys.readouterr().out


def test_status_named_file_is_read_instead_of_search(tmp_path, capsys):
    put_state(tmp_path, 'a', message='searched')
    other = tmp_path / 'other.watch.json'
    other.write_text(json.dumps(state_dict(message='named')))
    status(tmp_path, files=[other])
    out = capsys.readouterr().out
    assert 'named' in out and 'searched' not in out


def test_status_unreadable_state_file_exits_1(tmp_path):
    f = tmp_path / 'bad.watch.json'
    f.write_text('{')
    assert status(tmp_path, files=[f]) == 1


def test_status_never_submits_or_writes(tmp_path):
    f = put_state(tmp_path, 'a')
    before = f.read_text()
    deps, submit, _ = make(tmp_path, [READY], alive=lambda pid: False)
    swc.main(['--status'], deps)
    assert submit.calls == []
    assert f.read_text() == before
    assert sorted(p.name for p in f.parent.iterdir()) == ['a.watch.json']


# Loop

def test_a_wait_never_reaches_submit(tmp_path):
    code, submit, clock = run(tmp_path, [BUSY])
    assert code == 3
    assert submit.calls == []
    assert len(clock.slept) > 0


def test_dry_run_never_submits(tmp_path):
    code, submit, clock = run(tmp_path, [READY], '--dry-run')
    assert code == 0
    assert submit.calls == []
    assert clock.slept == []


def test_dry_run_prints_watched_line(tmp_path, capsys):
    run(tmp_path, [BUSY], '--dry-run')
    out = capsys.readouterr().out
    assert "watched 100: state=COMPLETE publicScore='0.5' pending=['55']" in out


def test_accepted_submit_returns_0_with_state_submitted(tmp_path):
    code, submit, _ = run(tmp_path, [READY])
    assert code == 0
    assert submit.calls == [(str(tmp_path / 'submission.zip'), OWN)]
    st = state_of(tmp_path)
    assert (st['action'], st['exit_code']) == ('submitted', 0)


def test_rejected_submit_relists_before_retry_and_retries(tmp_path):
    listing = Listing(READY, READY, READY)
    submit = Submit('limit reached', 'Successfully submitted')
    code, submit, _ = run(tmp_path, listing, submit=submit)
    assert code == 0
    assert len(submit.calls) == 2
    assert listing.calls == 2


def test_rejected_submit_does_not_retry_when_listing_shows_own_message(tmp_path):
    listing = Listing(READY, [row('101', OWN, 'PENDING'), READY[0]])
    code, submit, _ = run(tmp_path, listing, submit=Submit('limit reached'))
    assert code == 0
    assert len(submit.calls) == 1
    assert state_of(tmp_path)['action'] == 'done'


def test_listing_failure_is_recorded_and_retried(tmp_path):
    listing = Listing(None, None, READY)
    seen = []

    def spy():
        seen.append(state_of(tmp_path)['action'])
        return listing()
    code, submit, _ = run(tmp_path, spy)
    assert code == 0
    assert 'listing_failed' in seen
    assert len(submit.calls) == 1


def test_time_limit_returns_3_with_gave_up(tmp_path):
    code, submit, clock = run(tmp_path, [BUSY], '--max-hours', '1')
    assert code == 3
    assert submit.calls == []
    st = state_of(tmp_path)
    assert (st['action'], st['exit_code']) == ('gave_up', 3)
    assert len(clock.slept) == 60


def test_stop_in_main_returns_2_with_state(tmp_path):
    code, submit, _ = run(tmp_path, [[row('7', 'other', 'COMPLETE', '0.5')]])
    assert code == 2
    assert submit.calls == []
    assert state_of(tmp_path)['action'] == 'stop'


def test_missing_watched_message_waits_and_never_submits(tmp_path):
    deps, submit, _ = make(tmp_path, [[]])
    (tmp_path / 'submission.zip').write_bytes(ZIP_BYTES)
    code = swc.main(['--zip', str(tmp_path / 'submission.zip'), '--message', OWN,
                     '--after-message', WATCHED_MSG, '--max-hours', '1'], deps)
    assert code == 3
    assert submit.calls == []


# Restart safety

def test_restart_with_own_message_present_exits_0_without_submit(tmp_path):
    code, submit, _ = run(tmp_path, [[row('101', OWN, 'COMPLETE', '0.6'), READY[0]]])
    assert code == 0
    assert submit.calls == []


def test_restart_with_something_pending_never_submits(tmp_path):
    code, submit, _ = run(tmp_path, [[row('55', 'x', 'PENDING'), READY[0]]])
    assert code == 3
    assert submit.calls == []


def test_restart_after_primary_submitted_but_listing_lags_does_not_submit_twice(tmp_path):
    # the primary's submit is not in the first listing, shows in the second
    alive = iter([False, False])
    listing = Listing(READY, [row('101', OWN, 'PENDING'), READY[0]])
    code, submit, _ = run(tmp_path, listing, '--standby-for', '4242', alive=lambda pid: next(alive))
    assert code == 0
    assert submit.calls == []


# Fix round 1

def test_recovery_line_reproduces_a_real_run(tmp_path, capsys):
    messy = "it's: a, b and c"
    argv = ['--zip', str(tmp_path / 'submission.zip'), '--message', f'own {messy}',
            '--after-message', f'prior {messy}', '--on-error', 'submit', '--standby-for', '4242',
            '--no-gate', f'reason {messy}', '--poll-minutes', '3.5', '--max-hours', '5',
            '--stall-hours', '7']
    waiting = [row('100', f'prior {messy}', 'PENDING')]
    deps, _, _ = make(tmp_path, [waiting], alive=lambda pid: True)
    (tmp_path / 'submission.zip').write_bytes(ZIP_BYTES)
    assert swc.main(argv, deps) == 3
    capsys.readouterr()
    state_file = tmp_path / 'submission.standby.watch.json'
    deps, _, _ = make(tmp_path, [waiting], alive=lambda pid: False)
    assert swc.main(['--status', str(state_file)], deps) == 1
    line = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith('recovery:')][0]
    again = swc.build_parser().parse_args(shlex.split(line[len('recovery:'):])[2:])
    original = swc.build_parser().parse_args(argv)
    original.state = state_file
    assert vars(again) == vars(original)


def test_standby_names_the_gone_primary_whatever_the_action():
    for action in ('wait', 'stop'):
        held, gone = swc.standby_hold(swc.Decision(action, 'because', '100'), 4242, False, False)
        assert held.action == action
        assert 'primary watcher pid 4242 is gone' in held.reason
        assert 'because' in held.reason
        assert gone is True


def test_standby_takeover_on_a_wait_poll_is_logged_and_recorded(tmp_path, capsys):
    alive = iter([True, False, False])
    busy = [row('100', WATCHED_MSG, 'PENDING')]
    run(tmp_path, [busy, busy, busy], '--standby-for', '4242', '--max-hours', '0.05', alive=lambda pid: next(alive))
    assert 'primary watcher pid 4242 is gone' in capsys.readouterr().out


def put_raw(tmp_path, name, data):
    f = tmp_path / f'{name}.watch.json'
    f.write_text(json.dumps(data))
    return f


def test_status_with_a_missing_key_says_so_and_still_shows_the_rest(tmp_path, capsys):
    bad = state_dict()
    del bad['message']
    a = put_raw(tmp_path, 'a', bad)
    b = put_raw(tmp_path, 'b', state_dict(message='the good one'))
    assert status(tmp_path, files=[a, b]) == 1
    out = capsys.readouterr().out
    assert "state file lacks message; no recovery command" in out
    assert 'the good one' in out


def test_status_with_a_null_option_does_not_build_a_broken_recovery_line(tmp_path, capsys):
    for key in ('on_error', 'poll_minutes', 'stalled'):
        f = put_raw(tmp_path, key, state_dict(**{key: None}))
        assert status(tmp_path, alive=lambda pid: False, files=[f]) == 1
        out = capsys.readouterr().out
        assert f'state file lacks {key}; no recovery command' in out
        assert 'recovery:' not in out


def test_status_with_neither_after_option_set_lacks_after(tmp_path, capsys):
    f = put_raw(tmp_path, 'a', state_dict(after=None, after_message=None))
    assert status(tmp_path, files=[f]) == 1
    assert 'state file lacks after' in capsys.readouterr().out


def test_status_treats_an_exit_code_as_ended_whatever_the_pid_says(tmp_path, capsys):
    put_state(tmp_path, 'a', action='gave_up', exit_code=3)
    assert status(tmp_path, alive=lambda pid: True) == 1
    out = capsys.readouterr().out
    assert 'recovery:' in out
    assert 'restart' in out


def test_on_error_submit_only_counts_error_or_unscored_complete_as_failed():
    for odd in ('RUNNING', ''):
        r = row('100', 'old', 'X', '0.5')
        r['status'] = odd
        d = swc.decide([r], OWN, after='100', on_error='submit')
        assert d.action == 'stop'


def test_submit_state_is_written_before_the_submit_call(tmp_path):
    seen = []

    def spy(zip_path, message):
        seen.append(state_of(tmp_path))
        return 'Successfully submitted'
    run(tmp_path, [READY], submit=spy)
    assert seen[0]['action'] == 'submit'
    assert 'scored 0.5' in seen[0]['reason']


def test_default_state_path_for_a_standby_is_its_own_file(tmp_path):
    run(tmp_path, [READY], '--standby-for', '4242')
    assert (tmp_path / 'submission.standby.watch.json').exists()
    assert not (tmp_path / 'submission.watch.json').exists()


def test_a_held_state_lock_stops_a_second_watcher(tmp_path, capsys):
    held = open(tmp_path / 'submission.watch.json.lock', 'a')
    # A shared hold blocks only an exclusive request, so this pins the tool's lock to exclusive.
    fcntl.flock(held, fcntl.LOCK_SH | fcntl.LOCK_NB)
    try:
        listing = Listing(READY)
        code, submit, _ = run(tmp_path, listing)
    finally:
        held.close()
    assert code == 2
    assert listing.calls == 0
    assert submit.calls == []
    assert 'another watcher' in capsys.readouterr().out


def test_the_lock_is_released_when_main_returns(tmp_path):
    assert run(tmp_path, [READY])[0] == 0
    assert run(tmp_path, [[row('101', OWN, 'COMPLETE', '0.6'), READY[0]]])[0] == 0


def test_status_and_dry_run_ignore_a_held_lock(tmp_path):
    held = open(tmp_path / 'submission.watch.json.lock', 'a')
    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        assert run(tmp_path, [READY], '--dry-run')[0] == 0
        assert status(tmp_path) == 0
    finally:
        held.close()


def test_zip_sha256_is_logged_and_stored_at_start(tmp_path, capsys):
    run(tmp_path, [BUSY, READY])
    digest = hashlib.sha256(ZIP_BYTES).hexdigest()
    assert state_of(tmp_path)['zip_sha256'] == digest
    out = capsys.readouterr().out
    assert digest in out
    assert f'submitting {tmp_path / "submission.zip"} (sha256 {digest[:12]})' in out


def test_zip_changed_after_start_is_not_sent_even_with_no_gate(tmp_path):
    zp = tmp_path / 'submission.zip'
    steps = iter([BUSY, READY])

    def listing():
        rows = next(steps)
        if rows is READY:
            zp.write_bytes(b'repacked')
        return rows
    code, submit, _ = run(tmp_path, listing, '--no-gate', 'sized elsewhere')
    assert code == 2
    assert submit.calls == []
    assert state_of(tmp_path)['action'] == 'gate_failed'


def test_zip_changed_after_start_is_not_sent_even_with_a_new_passing_record(tmp_path):
    zp = tmp_path / 'submission.zip'
    steps = iter([BUSY, READY])

    def listing():
        rows = next(steps)
        if rows is READY:
            zp.write_bytes(b'repacked')
        return rows
    code, submit, _ = run(tmp_path, listing)
    assert code == 2
    assert submit.calls == []


def test_missing_zip_under_no_gate_returns_2_at_start(tmp_path):
    deps, submit, _ = make(tmp_path, [READY])
    listing = deps.list_rows
    code = swc.main(['--zip', str(tmp_path / 'nope' / 'submission.zip'), '--message', OWN, '--after', '100',
                     '--no-gate', 'why'], deps)
    assert code == 2
    assert listing.calls == 0
    assert submit.calls == []


@pytest.mark.parametrize('option', ['--max-hours', '--poll-minutes', '--stall-hours'])
@pytest.mark.parametrize('value', ['0', '-1', 'inf', 'nan'])
def test_non_finite_or_non_positive_numbers_are_argument_errors(option, value):
    with pytest.raises(SystemExit) as exc:
        parse('--after', '1', option, value)
    assert exc.value.code == 2


def fake_kaggle(monkeypatch, stdout, code=0):
    monkeypatch.setattr(swc.subprocess, 'run', lambda *a, **k: subprocess.CompletedProcess(
        a, code, stdout=stdout, stderr=''))


def test_listing_with_no_data_rows_is_a_failed_listing(monkeypatch):
    fake_kaggle(monkeypatch, 'No submissions found\n')
    assert swc.list_submissions() is None
    fake_kaggle(monkeypatch, '')
    assert swc.list_submissions() is None


def test_listing_with_rows_is_returned(monkeypatch):
    fake_kaggle(monkeypatch, 'ref,description,status\n1,a,SubmissionStatus.PENDING\n')
    assert swc.list_submissions()[0]['ref'] == '1'


# Fix round 2

@pytest.mark.parametrize('key', ['zip', 'message', 'after', 'after_message', 'on_error', 'no_gate'])
def test_status_treats_a_non_string_value_as_missing(tmp_path, capsys, key):
    over = {key: 123}
    if key == 'after_message':
        over['after'] = None
    bad = put_raw(tmp_path, 'a', state_dict(**over))
    good = put_raw(tmp_path, 'b', state_dict(message='the good one'))
    assert status(tmp_path, alive=lambda pid: False, files=[bad, good]) == 1
    out = capsys.readouterr().out
    assert f'state file lacks {key}; no recovery command' in out
    assert 'the good one' in out


def test_lock_error_other_than_contention_is_named_as_such(tmp_path, monkeypatch, capsys):
    def no_locks(fh, op):
        raise OSError(errno.ENOLCK, 'no locks available')
    monkeypatch.setattr(swc.fcntl, 'flock', no_locks)
    listing = Listing(READY)
    code, submit, _ = run(tmp_path, listing)
    out = capsys.readouterr().out
    assert code == 2
    assert 'cannot lock' in out
    assert 'another watcher' not in out
    assert listing.calls == 0


def test_lock_contention_is_named_as_another_watcher(tmp_path, monkeypatch, capsys):
    def busy(fh, op):
        raise BlockingIOError(errno.EWOULDBLOCK, 'busy')
    monkeypatch.setattr(swc.fcntl, 'flock', busy)
    assert run(tmp_path, [READY])[0] == 2
    assert 'another watcher holds' in capsys.readouterr().out


def test_dry_run_logs_the_zip_sha_even_under_no_gate(tmp_path, capsys):
    code, _, _ = run(tmp_path, [READY], '--dry-run', '--no-gate', 'why')
    assert code == 0
    assert hashlib.sha256(ZIP_BYTES).hexdigest() in capsys.readouterr().out


def test_dry_run_logs_an_unreadable_zip_without_changing_the_exit_code(tmp_path, capsys):
    deps, _, _ = make(tmp_path, [READY])
    code = swc.main(['--zip', str(tmp_path / 'nope' / 'submission.zip'), '--message', OWN, '--after', '100',
                     '--no-gate', 'why', '--dry-run'], deps)
    assert code == 0
    assert 'zip cannot be read' in capsys.readouterr().out


@pytest.mark.parametrize('option', ['--max-hours', '--poll-minutes', '--stall-hours'])
@pytest.mark.parametrize('value', ['10001', '1e12'])
def test_numbers_above_the_upper_bound_are_argument_errors(option, value):
    with pytest.raises(SystemExit) as exc:
        parse('--after', '1', option, value)
    assert exc.value.code == 2


def test_numbers_at_the_upper_bound_are_accepted():
    assert parse('--after', '1', '--max-hours', '10000').max_hours == 10000


def test_dry_run_with_a_failed_or_empty_listing_returns_1_without_waiting(tmp_path, capsys):
    code, submit, clock = run(tmp_path, [None], '--dry-run')
    assert code == 1
    assert clock.slept == []
    assert 'dry run' in capsys.readouterr().out


def test_a_real_run_still_retries_a_failed_listing(tmp_path):
    code, _, clock = run(tmp_path, [None, READY])
    assert code == 0
    assert len(clock.slept) == 1


AT_CAP = {'eligible_by': 'all-at-cap bound', 'all_at_cap_h_min': 0.838}


def test_gate_passes_a_record_of_the_all_at_cap_route_under_its_limit(tmp_path):
    zp = write_gate(tmp_path, {**AT_CAP, 'all_at_cap_bound_h': 11.93})
    assert swc.check_gate(zp) is None
    assert swc.check_gate(write_gate(tmp_path, {**AT_CAP, 'all_at_cap_bound_h': 12.0})) is None


def test_gate_fails_a_record_of_the_all_at_cap_route_over_its_limit(tmp_path):
    reason = swc.check_gate(write_gate(tmp_path, {**AT_CAP, 'all_at_cap_bound_h': 12.13}))
    assert reason == 'gate record figure 12.13 h of the all-at-cap bound is over the 12 h limit'


@pytest.mark.parametrize('figure', [None, '11.9', True, float('nan')])
def test_gate_fails_a_record_of_the_all_at_cap_route_without_a_figure(tmp_path, figure):
    data = dict(AT_CAP)
    if figure is not None:
        data['all_at_cap_bound_h'] = figure
    reason = swc.check_gate(write_gate(tmp_path, data))
    assert reason.startswith('gate record of the all-at-cap bound has no figure')


@pytest.mark.parametrize('h_min', [0.838, 0.83, 0.5])
def test_gate_passes_a_record_of_the_all_at_cap_route_with_an_h_min_no_higher_than_the_gates(tmp_path, h_min):
    data = {**AT_CAP, 'all_at_cap_bound_h': 11.93, 'all_at_cap_h_min': h_min}
    assert swc.check_gate(write_gate(tmp_path, data)) is None


def test_gate_fails_a_record_of_the_all_at_cap_route_with_a_higher_h_min_than_the_gates(tmp_path):
    # A record packed under the H_MIN of 0.84 gave figures 0.016 h lower than the logs allow.
    data = {**AT_CAP, 'all_at_cap_bound_h': 11.91, 'all_at_cap_h_min': 0.84}
    reason = swc.check_gate(write_gate(tmp_path, data))
    assert reason == 'gate record H_MIN 0.84 of the all-at-cap bound is above the 0.838 the gate uses now'


@pytest.mark.parametrize('h_min', [None, '0.838', True, float('nan')])
def test_gate_fails_a_record_of_the_all_at_cap_route_without_an_h_min(tmp_path, h_min):
    data = {'eligible_by': 'all-at-cap bound', 'all_at_cap_bound_h': 11.93}
    if h_min is not None:
        data['all_at_cap_h_min'] = h_min
    reason = swc.check_gate(write_gate(tmp_path, data))
    assert reason.startswith('gate record of the all-at-cap bound has no H_MIN')


@pytest.mark.parametrize('route', ['projection', 'paired bound', 'cap-shift bound'])
def test_gate_passes_the_records_of_the_other_routes_as_before(tmp_path, route):
    data = {'eligible_by': route, 'all_at_cap_bound_h': 99.0, 'all_at_cap_h_min': 0.99}
    assert swc.check_gate(write_gate(tmp_path, data)) is None


def test_a_zip_under_another_name_stops_before_listing_even_without_a_gate(tmp_path):
    (tmp_path / 'bench-x.submission.zip').write_bytes(ZIP_BYTES)
    listing, submit = Listing(READY), Submit()
    deps = swc.Deps(list_rows=listing, submit=submit, sleep=Clock().sleep, clock=Clock(), root=tmp_path)
    code = swc.main(['--zip', str(tmp_path / 'bench-x.submission.zip'), '--message', OWN, '--after', '100',
                     '--no-gate', 'reason'], deps)
    assert code == 2
    assert listing.calls == 0 and submit.calls == []
    state = json.loads((tmp_path / 'bench-x.submission.watch.json').read_text())
    assert state['action'] == 'gate_failed' and 'submission.zip' in state['reason']
