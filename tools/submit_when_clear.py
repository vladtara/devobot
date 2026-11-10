#!/usr/bin/env python3
"""Submit one approved zip as soon as the pending leaderboard run clears.

Kaggle allows one pending submission per team, and a run can wait a day or
more in the queue, so the next entry cannot be sent by hand at a fixed time.
This waits for a named earlier submission to finish, then submits once.
"""
from __future__ import annotations

import argparse
import csv
import io
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import NamedTuple

COMPETITION = 'gemma-4-developer-agent'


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
    if rows and 'ref' not in rows[0]:
        log(f'unexpected listing columns: {list(rows[0])}')
        return None
    return rows


def state(row: dict[str, str]) -> str:
    return (row.get('status') or '').rsplit('.', 1)[-1].upper()


class Decision(NamedTuple):
    action: str  # done, wait, stop or submit
    reason: str
    ref: str | None = None  # the watched submission, None until it exists


def decide(rows: list[dict[str, str]], message: str,
           after: str | None = None, after_message: str | None = None) -> Decision:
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
    pending = [r.get('ref') for r in rows if state(r) == 'PENDING']
    if st == 'PENDING' or pending:
        return Decision('wait', f'waiting: {ref} state={st} pending={pending}', ref)
    # An errored or unscored run means the package shape may be broken, and
    # the next entry shares that shape, so a person should look first.
    if st != 'COMPLETE' or not score:
        return Decision('stop', f'watched {ref} ended as state={st} publicScore={score!r}; not submitting', ref)
    return Decision('submit', f'watched {ref} scored {score}', ref)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--zip', required=True, help='submission zip to send')
    ap.add_argument('--message', required=True, help='submission description; also used to detect an earlier send')
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument('--after', help='ref of the submission that must finish first')
    which.add_argument('--after-message', help='description of the submission that must finish first, '
                       'for one that is not submitted yet')
    ap.add_argument('--poll-minutes', type=float, default=10.0)
    ap.add_argument('--max-hours', type=float, default=72.0)
    ap.add_argument('--dry-run', action='store_true', help='print the parsed state and exit')
    return ap


def main() -> int:
    args = build_parser().parse_args()

    deadline = time.monotonic() + args.max_hours * 3600
    while time.monotonic() < deadline:
        rows = list_submissions()
        if rows is None:
            time.sleep(args.poll_minutes * 60)
            continue

        d = decide(rows, args.message, args.after, args.after_message)
        if d.action == 'done':
            log(d.reason)
            return 0
        if args.dry_run:
            if d.ref is None:
                log(d.reason)
                return 2 if d.action == 'stop' else 0
            watched = next(r for r in rows if r.get('ref') == d.ref)
            pending = [r.get('ref') for r in rows if state(r) == 'PENDING']
            score = (watched.get('publicScore') or '').strip()
            log(f'watched {d.ref}: state={state(watched)} publicScore={score!r} pending={pending}')
            return 0
        if d.action == 'wait':
            log(d.reason)
            time.sleep(args.poll_minutes * 60)
            continue
        if d.action == 'stop':
            log(d.reason)
            return 2

        log(f'{d.reason}; submitting {args.zip}')
        try:
            res = subprocess.run(
                ['kaggle', 'competitions', 'submit', COMPETITION, '-f', args.zip, '-m', args.message],
                capture_output=True, text=True, timeout=300,
            )
            out = (res.stdout + res.stderr).strip()
        except (subprocess.TimeoutExpired, OSError) as exc:
            out = f'submit call failed: {exc}'
        if 'Successfully submitted' in out:
            log('submitted: ' + out.splitlines()[-1][:200])
            return 0
        # Usually the daily limit; the loop re-checks the listing before any retry,
        # so an attempt that did go through is not sent twice.
        log('submit not accepted, will retry: ' + out.replace('\n', ' ')[-300:])
        time.sleep(args.poll_minutes * 60)

    log('gave up: time limit reached')
    return 3


if __name__ == '__main__':
    sys.exit(main())
