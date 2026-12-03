#!/usr/bin/env python3
"""Submit one approved zip as soon as the pending leaderboard run clears.

Kaggle allows one pending submission per team, and a run can wait a day or
more in the queue, so the next entry cannot be sent by hand at a fixed time.
This waits for a named earlier submission to finish, then submits once.

Before the first poll and again just before the submit call it checks the
gate record that tools/pack.py --timing writes next to a zip that passed the
time gate; --no-gate REASON skips that for an entry sized elsewhere. A failed
predecessor stops the watcher unless --on-error submit says to go on, and a
second watcher can sit behind a running one with --standby-for PID. The
watcher keeps a state file (--state) after every poll, and --status reads
those files and the live listing without submitting or writing anything.
A process whose command line names this tool counts as the primary watcher.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, NamedTuple

import timing

COMPETITION = 'gemma-4-developer-agent'
ZIP_NAME = 'submission.zip'
REPO_ROOT = Path(__file__).resolve().parent.parent
STATE_DIRS = ('results/submissions', 'results/candidates')
DATE_FORMATS = ('%Y-%m-%d %H:%M:%S.%f', '%Y-%m-%d %H:%M:%S')
TEXT_KEYS = ('zip', 'message', 'after', 'after_message', 'on_error', 'no_gate')
MAX_NUMBER = 10_000
FINISHED = ('done', 'submitted')
REQUIRED_KEYS = ('pid', 'updated', 'zip', 'message', 'on_error', 'poll_minutes', 'max_hours', 'stall_hours',
                 'action', 'reason', 'stalled')


def log(msg: str) -> None:
    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    print(f'{stamp} {msg}', flush=True)


def list_submissions() -> list[dict[str, str]] | None:
    try:
        res = subprocess.run(
            ['kaggle', 'competitions', 'submissions', COMPETITION, '-v'],
            capture_output=True, text=True, timeout=120,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        log(f'list failed: {exc}')
        return None
    if res.returncode != 0:
        log(f'list failed: {res.stderr.strip()[:200]}')
        return None
    rows = list(csv.DictReader(io.StringIO(res.stdout)))
    if not rows:
        # The CLI prints "No submissions found" and exits 0; retrying beats a stop on a transient blank.
        log('listing has no rows')
        return None
    if 'ref' not in rows[0]:
        log(f'unexpected listing columns: {list(rows[0])}')
        return None
    return rows


def state(row: dict[str, str]) -> str:
    return (row.get('status') or '').rsplit('.', 1)[-1].upper()


class Decision(NamedTuple):
    action: str  # done, wait, stop or submit
    reason: str
    ref: str | None = None  # the watched submission, None until it exists
    stalled: bool = False


def pending_refs(rows: list[dict[str, str]]) -> list[str | None]:
    return [r.get('ref') for r in rows if state(r) == 'PENDING']


def pending_hours(row: dict[str, str], now: datetime) -> float | None:
    text = (row.get('date') or '').strip()
    for fmt in DATE_FORMATS:
        try:
            # The listing's dates carry no zone; Kaggle reports them in UTC.
            when = datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        return (now - when).total_seconds() / 3600
    return None


def wait_reason(watched: dict[str, str], pending: list[str | None],
                stall_hours: float, now: datetime | None) -> tuple[str, bool]:
    reason = f'waiting: {watched.get("ref")} state={state(watched)} pending={pending}'
    if now is None or state(watched) != 'PENDING':
        return reason, False
    hours = pending_hours(watched, now)
    if hours is None:
        return reason + '; its date could not be read, so a stall cannot be judged', False
    if hours > stall_hours:
        return reason + f'; STALLED: pending for {hours:.1f} h, over the {stall_hours:g} h limit', True
    return reason, False


def decide(rows: list[dict[str, str]], message: str,
           after: str | None = None, after_message: str | None = None,
           on_error: str = 'stop', stall_hours: float = 40.0,
           now: datetime | None = None) -> Decision:
    if any((r.get('description') or '') == message for r in rows):
        return Decision('done', 'a submission with this message already exists; nothing to do')

    if after is not None:
        watched = next((r for r in rows if r.get('ref') == after), None)
        if watched is None:
            return Decision('stop', f'submission {after} not found in the listing')
    else:
        matches = [r for r in rows if (r.get('description') or '') == after_message]
        if not matches:
            return Decision('wait', f'waiting for a submission described {after_message!r} to appear')
        # Dates are zero-padded ISO text, so string order is time order.
        watched = max(matches, key=lambda r: r.get('date') or '')

    ref = watched.get('ref')
    st = state(watched)
    score = (watched.get('publicScore') or '').strip()
    pending = pending_refs(rows)
    if st == 'PENDING' or pending:
        reason, stalled = wait_reason(watched, pending, stall_hours, now)
        return Decision('wait', reason, ref, stalled)
    # An errored or unscored run means the package shape may be broken, and
    # the next entry shares that shape, so a person should look first.
    if st != 'COMPLETE' or not score:
        # Only a known failure frees the slot; an unfamiliar state may be a run still going.
        if on_error == 'submit' and st in ('ERROR', 'COMPLETE'):
            return Decision('submit', f'watched {ref} failed (state={st} publicScore={score!r}); '
                            'submitting because of --on-error submit', ref)
        return Decision('stop', f'watched {ref} ended as state={st} publicScore={score!r}; not submitting', ref)
    return Decision('submit', f'watched {ref} scored {score}', ref)


def standby_hold(d: Decision, primary: int | None, alive: bool, gone_seen: bool) -> tuple[Decision, bool]:
    """Keep a submit decision from firing while the primary watcher may still act."""
    if primary is None:
        return d, False
    if alive:
        if d.action == 'submit':
            d = Decision('wait', f'standby: primary watcher pid {primary} is still running', d.ref, d.stalled)
        return d, False
    if gone_seen:
        return d, True
    gone = f'standby: primary watcher pid {primary} is gone'
    if d.action == 'submit':
        # What the primary just submitted can lag in the listing; one more poll shows it.
        return Decision('wait', f'{gone}; waiting one poll for its submission to show', d.ref, d.stalled), True
    return d._replace(reason=f'{d.reason}; {gone}'), True


def primary_alive(pid: int) -> bool:
    try:
        cmdline = Path(f'/proc/{pid}/cmdline').read_bytes()
    except OSError:
        return False
    return b'submit_when_clear' in cmdline


def sibling(zip_path: str, suffix: str) -> str:
    stem = zip_path[:-4] if zip_path.endswith('.zip') else zip_path
    return stem + suffix


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def check_gate(zip_path: str) -> str | None:
    """Return why the zip may not be sent, or None when its gate record is good."""
    zp = Path(zip_path)
    record = Path(sibling(zip_path, '.gate.json'))
    if not zp.is_file():
        return f'zip not found: {zip_path}'
    if not record.is_file():
        return f'no gate record at {record}; run tools/pack.py --timing'
    try:
        data = json.loads(record.read_text())
        actual = sha256_file(zp)
    except (OSError, ValueError) as exc:
        return f'gate record could not be read or parsed: {exc}'
    if not isinstance(data, dict):
        return f'gate record {record} is not a JSON object'
    if data.get('verdict') != 'pass':
        return f'gate record verdict is {data.get("verdict")!r}, not \'pass\''
    if data.get('zip_sha256') != actual:
        return 'gate record zip_sha256 does not match the zip now; it was packed again or changed'
    if data.get('scored_runs_default') is False:
        return ('the zip was packed with a non-default scored-runs file, so its hidden-factor floor '
                'is not the repository\'s')
    if data.get('eligible_by') == timing.ALL_AT_CAP_ROUTE:
        # The other routes are judged by tools/pack.py alone; this one names its figure, so a record written by hand or
        # under an older limit is caught here too.
        figure = data.get('all_at_cap_bound_h')
        if isinstance(figure, bool) or not isinstance(figure, (int, float)) or not math.isfinite(figure):
            return f'gate record of the {timing.ALL_AT_CAP_ROUTE} has no figure: {figure!r}'
        if figure > timing.ALL_AT_CAP_LIMIT_H:
            return (f'gate record figure {figure:.2f} h of the {timing.ALL_AT_CAP_ROUTE} is over the '
                    f'{timing.ALL_AT_CAP_LIMIT_H:g} h limit')
        # A larger H_MIN gives a smaller figure, so a record packed before H_MIN was lowered understates its run.
        h_min = data.get('all_at_cap_h_min')
        if isinstance(h_min, bool) or not isinstance(h_min, (int, float)) or not math.isfinite(h_min):
            return f'gate record of the {timing.ALL_AT_CAP_ROUTE} has no H_MIN: {h_min!r}'
        if h_min > timing.H_MIN:
            return (f'gate record H_MIN {h_min:g} of the {timing.ALL_AT_CAP_ROUTE} is above the {timing.H_MIN:g} the '
                    'gate uses now')
    return None


def submit_zip(zip_path: str, message: str) -> str:
    try:
        res = subprocess.run(
            ['kaggle', 'competitions', 'submit', COMPETITION, '-f', zip_path, '-m', message],
            capture_output=True, text=True, timeout=300,
        )
        return (res.stdout + res.stderr).strip()
    except (subprocess.TimeoutExpired, OSError) as exc:
        return f'submit call failed: {exc}'


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Deps(NamedTuple):
    """Everything the loop touches outside itself, so tests can replace it."""
    list_rows: Callable[[], list[dict[str, str]] | None] = list_submissions
    submit: Callable[[str, str], str] = submit_zip
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], datetime] = utc_now
    primary_alive: Callable[[int], bool] = primary_alive
    gate_check: Callable[[str], str | None] = check_gate
    root: Path = REPO_ROOT


def stamp(when: datetime) -> str:
    return when.strftime('%Y-%m-%dT%H:%M:%SZ')


def take_lock(state_path: Path) -> io.TextIOWrapper | None:
    """Hold an exclusive lock for the life of the process; None when it cannot be had."""
    lock_path = state_path.with_name(state_path.name + '.lock')
    try:
        fh = lock_path.open('a')
    except OSError as exc:
        log(f'cannot open lock file {lock_path}: {exc}')
        return None
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        fh.close()
        if isinstance(exc, BlockingIOError):
            log(f'another watcher holds {lock_path}; two watchers must not share one state file')
        else:
            log(f'cannot lock {lock_path}: {exc}')
        return None
    return fh


def write_state(path: Path, data: dict) -> None:
    # Same directory so os.replace is a rename, never a copy a reader could catch half done.
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + '.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w') as fh:
            json.dump(data, fh, indent=2)
            fh.write('\n')
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class Recorder:
    """The state file of one run; a no-op when path is None (dry run)."""

    def __init__(self, path: Path | None, args: argparse.Namespace, clock: Callable[[], datetime]):
        self.path = path
        self.clock = clock
        now = stamp(clock())
        self.data: dict = {
            'pid': os.getpid(), 'started': now, 'updated': now, 'zip': args.zip, 'zip_sha256': None,
            'message': args.message,
            'after': args.after, 'after_message': args.after_message, 'on_error': args.on_error,
            'standby_for': args.standby_for, 'no_gate': args.no_gate, 'poll_minutes': args.poll_minutes,
            'max_hours': args.max_hours, 'stall_hours': args.stall_hours, 'watched_ref': None,
            'watched_state': None, 'pending': [], 'action': 'wait', 'reason': 'starting', 'polls': 0,
            'stalled': False, 'exit_code': None,
        }

    def update(self, **fields: object) -> bool:
        """Record and write; False when the write failed. A later failure only logs, since a full
        disk must not end a watcher with hours of waiting behind it."""
        self.data.update(fields, updated=stamp(self.clock()))
        if self.path is None:
            return True
        try:
            write_state(self.path, self.data)
        except OSError as exc:
            log(f'state file not written: {exc}')
            return False
        return True

    def finish(self, code: int, action: str, reason: str) -> int:
        log(reason)
        self.update(action=action, reason=reason, exit_code=code)
        return code


def build_parser() -> argparse.ArgumentParser:
    ap = WatchParser(description=__doc__)
    ap.add_argument('--zip', help='submission zip to send')
    ap.add_argument('--message', help='submission description; also used to detect an earlier send')
    which = ap.add_mutually_exclusive_group()
    which.add_argument('--after', help='ref of the submission that must finish first')
    which.add_argument('--after-message', help='description of the submission that must finish first, '
                       'for one that is not submitted yet')
    ap.add_argument('--poll-minutes', type=float, default=10.0)
    ap.add_argument('--max-hours', type=float, default=72.0)
    ap.add_argument('--on-error', choices=('stop', 'submit'), default='stop',
                    help='what to do when the watched submission failed (default stop)')
    ap.add_argument('--no-gate', metavar='REASON', help='skip the gate record check, for an entry sized '
                    'outside the time gate; the reason is logged')
    ap.add_argument('--standby-for', type=int, metavar='PID', help='hold back while this watcher runs, '
                    'and for one poll after it is gone')
    ap.add_argument('--state', type=Path, help='state file (default: the zip path with .watch.json)')
    ap.add_argument('--stall-hours', type=float, default=40.0,
                    help='flag a watched submission pending longer than this (default 40)')
    ap.add_argument('--status', nargs='*', metavar='STATE_FILE',
                    help='show the listing and these state files (default: all under results/); '
                    'read-only, needs no other option')
    ap.add_argument('--dry-run', action='store_true', help='print the parsed state and exit')
    return ap


class WatchParser(argparse.ArgumentParser):
    def parse_args(self, args: list[str] | None = None,
                   namespace: argparse.Namespace | None = None) -> argparse.Namespace:
        ns = super().parse_args(args, namespace)
        if ns.status is None:
            self.check(ns)
        return ns

    def check(self, ns: argparse.Namespace) -> None:
        if not ns.zip:
            self.error('--zip is required')
        if not (ns.message or '').strip():
            self.error('--message must not be empty')
        if ns.after is None and ns.after_message is None:
            self.error('one of --after or --after-message is required')
        if ns.after_message is not None:
            if not ns.after_message.strip():
                self.error('--after-message must not be empty')
            if ns.after_message == ns.message:
                self.error('--after-message must differ from --message, or the watcher would wait for its own entry')
        if ns.no_gate is not None and not ns.no_gate.strip():
            self.error('--no-gate needs a reason')
        for name in ('max_hours', 'poll_minutes', 'stall_hours'):
            value = getattr(ns, name)
            # The bound keeps the deadline arithmetic inside what datetime can hold.
            if not math.isfinite(value) or not 0 < value <= MAX_NUMBER:
                self.error(f'--{name.replace("_", "-")} must be above 0 and at most {MAX_NUMBER}')


def dry_run_report(d: Decision, rows: list[dict[str, str]]) -> int:
    if d.ref is None:
        log(d.reason)
        return 2 if d.action == 'stop' else 0
    watched = next(r for r in rows if r.get('ref') == d.ref)
    score = (watched.get('publicScore') or '').strip()
    log(f'watched {d.ref}: state={state(watched)} publicScore={score!r} pending={pending_refs(rows)}')
    return 0


def gate_start(args: argparse.Namespace, deps: Deps) -> str | None:
    """Log the gate outcome at start; return the failure, if any."""
    if args.no_gate is not None:
        log(f'gate check skipped: {args.no_gate}')
        return None
    failure = deps.gate_check(args.zip)
    log(f'gate check failed: {failure}' if failure else 'gate check passed')
    return failure


def report_zip(args: argparse.Namespace) -> None:
    try:
        log(f'zip sha256 {sha256_file(Path(args.zip))}')
    except OSError as exc:
        log(f'zip cannot be read: {exc}')


def pin_zip(args: argparse.Namespace, rec: Recorder) -> int | None:
    """Fix the bytes this run may send; the exit code when they cannot be read."""
    try:
        digest = sha256_file(Path(args.zip))
    except OSError as exc:
        return rec.finish(2, 'gate_failed', f'zip cannot be read: {exc}')
    log(f'zip sha256 {digest}')
    rec.update(zip_sha256=digest)
    return None


def submit_once(args: argparse.Namespace, deps: Deps, rec: Recorder, reason: str) -> int | None:
    """One submit attempt; the exit code when the run is over, None to retry."""
    if args.no_gate is None:
        failure = deps.gate_check(args.zip)
        if failure:
            return rec.finish(2, 'gate_failed', f'gate check failed before submit: {failure}')
    pinned = rec.data['zip_sha256']
    try:
        now = sha256_file(Path(args.zip))
    except OSError as exc:
        return rec.finish(2, 'gate_failed', f'zip cannot be read before submit: {exc}')
    if now != pinned:
        return rec.finish(2, 'gate_failed', f'zip changed since start (sha256 {pinned[:12]} then, {now[:12]} now)')
    log(f'{reason}; submitting {args.zip} (sha256 {pinned[:12]})')
    rec.update(action='submit', reason=reason)
    out = deps.submit(args.zip, args.message)
    if 'Successfully submitted' in out:
        return rec.finish(0, 'submitted', 'submitted: ' + out.splitlines()[-1][:200])
    # Usually the daily limit; the loop re-checks the listing before any retry,
    # so an attempt that did go through is not sent twice.
    reason = 'submit not accepted, will retry: ' + out.replace('\n', ' ')[-300:]
    log(reason)
    rec.update(action='submit', reason=reason)
    return None


def watch(args: argparse.Namespace, deps: Deps, rec: Recorder) -> int:
    pause = args.poll_minutes * 60
    deadline = deps.clock() + timedelta(hours=args.max_hours)
    gone_seen = False
    while deps.clock() < deadline:
        rows = deps.list_rows()
        polls = rec.data['polls'] + 1
        if rows is None:
            if args.dry_run:
                log('dry run: the listing failed or is empty')
                return 1
            rec.update(action='listing_failed', reason='the listing call failed', polls=polls)
            deps.sleep(pause)
            continue

        d = decide(rows, args.message, args.after, args.after_message,
                   args.on_error, args.stall_hours, deps.clock())
        watched = next((r for r in rows if r.get('ref') == d.ref), None)
        rec.update(watched_ref=d.ref, watched_state=state(watched) if watched else None,
                   pending=pending_refs(rows), stalled=d.stalled, polls=polls)
        if d.action == 'done':
            return rec.finish(0, 'done', d.reason)
        if args.dry_run:
            return dry_run_report(d, rows)
        if args.standby_for is not None:
            d, gone_seen = standby_hold(d, args.standby_for, deps.primary_alive(args.standby_for), gone_seen)
        if d.action == 'stop':
            return rec.finish(2, 'stop', d.reason)
        if d.action == 'wait':
            log(d.reason)
            rec.update(action='wait', reason=d.reason)
            deps.sleep(pause)
            continue

        code = submit_once(args, deps, rec, d.reason)
        if code is not None:
            return code
        deps.sleep(pause)

    return rec.finish(3, 'gave_up', 'gave up: time limit reached')


def age_text(seconds: float) -> str:
    hours, minutes = divmod(int(seconds) // 60, 60)
    return f'{hours}h{minutes:02d}m'


def recovery_command(st: dict, path: Path) -> str:
    argv = ['.venv/bin/python', 'tools/submit_when_clear.py', '--zip', st['zip'], '--message', st['message']]
    if st.get('after') is not None:
        argv += ['--after', st['after']]
    else:
        argv += ['--after-message', st['after_message']]
    argv += ['--on-error', st['on_error'], '--poll-minutes', str(st['poll_minutes']),
             '--max-hours', str(st['max_hours']), '--stall-hours', str(st['stall_hours'])]
    if st.get('standby_for') is not None:
        argv += ['--standby-for', str(st['standby_for'])]
    if st.get('no_gate') is not None:
        argv += ['--no-gate', st['no_gate']]
    argv += ['--state', str(path)]
    return shlex.join(argv)


def missing_keys(st: dict) -> list[str]:
    missing = [k for k in REQUIRED_KEYS if st.get(k) is None]
    # A foreign or hand-edited file can hold numbers here, which the recovery line cannot quote.
    missing += [k for k in TEXT_KEYS if st.get(k) is not None and not isinstance(st[k], str)]
    if st.get('after') is None and st.get('after_message') is None:
        missing.append('after')
    return missing


def report_watcher(path: Path, deps: Deps) -> bool:
    """Print one state file; return True when that watcher needs no attention."""
    print(f'\n{path}')
    try:
        st = json.loads(path.read_text())
        missing = missing_keys(st)
        if missing:
            print(f'  state file lacks {missing[0]}; no recovery command')
            return False
        updated = datetime.strptime(st['updated'], '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc)
        # An exit code means the watcher ended, so a pid that now belongs to another process is moot.
        alive = st.get('exit_code') is None and deps.primary_alive(st['pid'])
    except (OSError, ValueError, AttributeError, TypeError) as exc:
        print(f'  unreadable state file: {exc}')
        return False
    age = age_text((deps.clock() - updated).total_seconds())
    print(f'  message: {st["message"]}')
    print(f'  action: {st["action"]}')
    print(f'  reason: {st["reason"]}')
    print(f'  last update: {age} ago, pid {st["pid"]} {"alive" if alive else "dead"}')
    if st['action'] in FINISHED:
        return True
    if not alive:
        print('  a restart pins the zip bytes present at restart, not the ones approved earlier')
        print('recovery: ' + recovery_command(st, path))
        return False
    return not st['stalled']


def run_status(files: list[str], deps: Deps) -> int:
    rows = deps.list_rows()
    if rows is None:
        print('listing call failed')
        healthy = False
    else:
        recent = sorted(rows, key=lambda r: r.get('date') or '', reverse=True)[:3]
        print('pending: ' + (', '.join(map(str, pending_refs(rows))) or 'none'))
        for r in recent:
            score = (r.get('publicScore') or '').strip() or '-'
            print(f'  {r.get("ref")} {state(r)} {score} {r.get("description")}')
        healthy = True
    paths = [Path(f) for f in files] or sorted(
        p for d in STATE_DIRS for p in (deps.root / d).rglob('*.watch.json'))
    if not paths:
        print('\nno state file found under ' + ' or '.join(STATE_DIRS))
    for path in paths:
        healthy = report_watcher(path, deps) and healthy
    return 0 if healthy else 1


def main(argv: list[str] | None = None, deps: Deps | None = None) -> int:
    args = build_parser().parse_args(argv)
    deps = deps or Deps()
    if args.status is not None:
        return run_status(args.status, deps)

    if args.dry_run:
        return start(args, deps, None)
    suffix = '.standby.watch.json' if args.standby_for is not None else '.watch.json'
    state_path = args.state or Path(sibling(args.zip, suffix))
    lock = take_lock(state_path)
    if lock is None:
        return 2
    try:
        return start(args, deps, state_path)
    finally:
        lock.close()


def start(args: argparse.Namespace, deps: Deps, state_path: Path | None) -> int:
    rec = Recorder(state_path, args, deps.clock)
    if not rec.update():
        # Better to stop while the operator is at the keyboard than to run unseen by --status.
        return 2
    # Kaggle answers 400 to any other file name, and only at the moment of the submit (entry of 2026-11-19).
    if Path(args.zip).name != ZIP_NAME:
        return rec.finish(2, 'gate_failed', f'the competition accepts only a file named {ZIP_NAME}, not '
                                            f'{Path(args.zip).name}; copy the zip under that name')
    failure = gate_start(args, deps)
    if failure and not args.dry_run:
        return rec.finish(2, 'gate_failed', f'gate check failed: {failure}')
    if args.dry_run:
        report_zip(args)
    else:
        code = pin_zip(args, rec)
        if code is not None:
            return code
    return watch(args, deps, rec)


if __name__ == '__main__':
    sys.exit(main())
