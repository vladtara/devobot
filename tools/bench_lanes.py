"""One lane of a test-bench session: its arms run one after the other, each on its own Kaggle CPU kernel, against a
rented server that serves the model.

  bench_lanes.py --serve IP:PORT --host HOST --ssh-port PORT --token-file FILE --server-log PATH
      --start T0 --deadline D [--margin 10] [--concurrency 2] [--dry-run [--now T]] ARM [ARM ...]

ARM is label|model|tasks|zip|kernel: the run label, the served model id, the task list, the submission zip and the
kernel name; two more fields, |samples|start-patches, start every session from a saved patch (sessions per task and
the folder of tools/kaggle_teacher.py run --start-patches), and the estimate then counts tasks times samples; one
more field instead, |clues-file, gives every task a clue at the end of its statement (the file of
tools/kaggle_teacher.py run --clues); relative paths are read from the current directory, the repository root. Times are epoch seconds or ISO 8601 in UTC (2026-11-18T15:36:42). T0 is the moment the pod was
created; log lines carry T+minutes from it. Three lanes run as three processes with the same --lock.

Per arm:
 1. Take the lock (a directory). All kernels mount one shared run dataset, and a kernel refuses a version written
    after it started, so only one push may be on its way at a time.
 2. Time guard: skip the arm unless now + estimate ends by the deadline minus the margin. Estimate: rounds of
    --round-minutes (tasks / concurrency, rounded up) plus --overhead-minutes for the push, the first call and the
    kernel's end (4.0 and 5 by default, from the bench of 2026-11-17: a 24-task arm at concurrency 2 took about 48
    minutes). A later, shorter arm of the lane may still fit.
 3. Count the lines "GET /v1/models" in the server log over SSH, push with tools/kaggle_teacher.py run, and keep the
    lock until the count rises (the kernel sends that request once, after its mount), at most --reach-minutes. If
    the count cannot be read, the lock is kept for --reach-minutes. Do not query /v1/models by hand meanwhile: one
    extra line releases the lock one kernel early. The count is read from the remote command's stdout only. If the
    push times out, the label's status is asked once: a run there is followed as if pushed; without one the lock is
    released and the arm is not pushed.
 4. Poll the kernel's status every 30 s until it ends (at most the estimate plus 30 minutes), then pull its output.

A lock folder whose holder has died, or one without a pid file older than 60 s, is stale and taken over.
Every kaggle and ssh call runs under a time limit. --dry-run prints the plan (when each arm would be pushed, its
estimate, the guard's verdict and the exact command) and makes no kaggle or ssh call.
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / '.venv' / 'bin' / 'python')
TEACHER = str(ROOT / 'tools' / 'kaggle_teacher.py')
ENDED = ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED', 'CANCEL_REQUESTED')
LIMITS = {'ssh': 40, 'run': 900, 'status': 120, 'pull': 900}
TIMED_OUT = 124
LOCK_WITHOUT_PID_S = 60


def parse_time(text: str) -> float:
    if re.fullmatch(r'\d+(\.\d+)?', text):
        return float(text)
    value = dt.datetime.fromisoformat(text.replace('Z', '+00:00'))
    if value.tzinfo is None:
        value = value.replace(tzinfo=dt.timezone.utc)
    return value.timestamp()


def clock_text(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime('%H:%M:%S')


def parse_arm(text: str) -> dict:
    parts = text.split('|')
    if len(parts) not in (5, 6, 7) or not all(parts):
        raise SystemExit(f'an arm is label|model|tasks|zip|kernel, label|model|tasks|zip|kernel|clues-file or '
                         f'label|model|tasks|zip|kernel|samples|start-patches, got {text!r}')
    arm = dict(zip(('label', 'model', 'tasks', 'zip', 'kernel'), parts))
    if len(parts) == 6:
        arm['clues'] = parts[5]
    if len(parts) == 7:
        if not parts[5].isdigit() or int(parts[5]) < 1:
            raise SystemExit(f'samples is a whole number from 1, got {parts[5]!r} in {text!r}')
        arm['samples'], arm['start_patches'] = int(parts[5]), parts[6]
    return arm


def task_count(path: str) -> int:
    try:
        return sum(1 for line in Path(path).read_text().splitlines() if line.strip())
    except OSError as exc:
        raise SystemExit(f'task list {path}: {exc}')


def estimate_minutes(tasks: int, concurrency: int, round_minutes: float, overhead_minutes: float) -> float:
    return math.ceil(tasks / concurrency) * round_minutes + overhead_minutes


def fits(now: float, minutes: float, deadline: float, margin_minutes: float) -> bool:
    return now + minutes * 60 <= deadline - margin_minutes * 60


def run_command(args: argparse.Namespace, arm: dict) -> list[str]:
    return [PY, TEACHER, 'run', '--label', arm['label'], '--served-base', f'http://{args.serve}/v1',
            '--served-model', arm['model'], '--served-token-file', args.token_file, '--tasks', arm['tasks'],
            '--submission', arm['zip'], '--concurrency', str(args.concurrency), '--kernel', arm['kernel'],
            '--arm', args.arm] + (['--samples', str(arm['samples']), '--start-patches', arm['start_patches']]
                                  if 'samples' in arm else []) + (['--clues', arm['clues']] if 'clues' in arm else [])


def ssh_command(args: argparse.Namespace, remote: str) -> list[str]:
    return ['ssh', '-p', str(args.ssh_port), '-i', args.ssh_key, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20',
            '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3', f'root@{args.host}', remote]


def count_remote(args: argparse.Namespace) -> str:
    return f'grep -c "GET /v1/models" {shlex.quote(args.server_log)}'


def call(cmd: list[str], limit: float) -> tuple[int, str, str]:
    """Exit code, stdout and stderr of one call."""
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=limit, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return TIMED_OUT, '', f'timed out after {limit:.0f} s'
    return res.returncode, res.stdout, res.stderr


def last_line(text: str) -> str:
    return text.strip().splitlines()[-1].strip() if text.strip() else ''


def kernel_status(text: str) -> str | None:
    found = re.findall(r'KernelWorkerStatus\.([A-Z_]+)', text)
    return found[-1] if found else None


class Lane:
    def __init__(self, args: argparse.Namespace, runner: Callable[[list[str], float], tuple[int, str, str]] = call,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
                 out=None):
        self.args, self.runner, self.clock, self.sleep, self.out = args, runner, clock, sleep, out
        self.lock = Path(args.lock)
        self.count_error = ''

    def say(self, now: float, text: str) -> None:
        print(f'{clock_text(now)} T+{(now - self.args.start) / 60:.0f} {text}', file=self.out or sys.stdout,
              flush=True)

    def estimate(self, arm: dict) -> float:
        return estimate_minutes(task_count(arm['tasks']) * arm.get('samples', 1), self.args.concurrency,
                                self.args.round_minutes, self.args.overhead_minutes)

    def guard(self, now: float, arm: dict) -> bool:
        minutes = self.estimate(arm)
        if fits(now, minutes, self.args.deadline, self.args.margin):
            return True
        self.say(now, f'skip {arm["label"]}: {minutes:.0f} min from now ends at {clock_text(now + minutes * 60)}, '
                      f'after the deadline {clock_text(self.args.deadline)} minus {self.args.margin:g} min')
        return False

    def dry_run(self, now: float) -> int:
        self.say(now, f'dry run of {len(self.args.arms)} arms; count command: '
                      f'{shlex.join(ssh_command(self.args, count_remote(self.args)))}')
        if not Path(self.args.token_file).is_file():
            self.say(now, f'note: {self.args.token_file} does not exist yet')
        for arm in self.args.arms:
            for path in filter(None, (arm['zip'], arm.get('clues'))):
                if not Path(path).is_file():
                    self.say(now, f'note: {path} does not exist yet')
            if not self.guard(now, arm):
                continue
            minutes = self.estimate(arm)
            self.say(now, f'push {arm["label"]} ({task_count(arm["tasks"])} tasks, about {minutes:.0f} min, ends '
                          f'about {clock_text(now + minutes * 60)}): {shlex.join(run_command(self.args, arm))}')
            now += minutes * 60
        self.say(now, 'lane done (dry run)')
        return 0

    def take_lock(self) -> None:
        waited = False
        while True:
            try:
                self.lock.mkdir()
                (self.lock / 'pid').write_text(str(os.getpid()))
                return
            except FileExistsError:
                reason = self.stale()
                if reason:
                    self.say(self.clock(), f'removing the stale lock {self.lock} ({reason})')
                    self.drop_lock()
                    continue
                if not waited:
                    self.say(self.clock(), 'waiting for the push lock')
                    waited = True
                self.sleep(5)

    def stale(self) -> str | None:
        try:
            pid = int((self.lock / 'pid').read_text())
        except (OSError, ValueError):
            # A holder killed between mkdir and the pid write leaves a folder no pid can clear; a live holder
            # writes its pid within moments, so an old pid-less folder is a dead one.
            try:
                age = time.time() - self.lock.stat().st_mtime
            except FileNotFoundError:
                return None
            return f'no pid file, {age:.0f} s old' if age > LOCK_WITHOUT_PID_S else None
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return f'process {pid} is gone'
        except PermissionError:
            return None
        return None

    def drop_lock(self) -> None:
        (self.lock / 'pid').unlink(missing_ok=True)
        try:
            self.lock.rmdir()
        except FileNotFoundError:
            pass

    def models_count(self) -> int | None:
        rc, out, err = self.runner(ssh_command(self.args, count_remote(self.args)), LIMITS['ssh'])
        # ssh writes its own warnings to stderr, after the count; only stdout is grep's.
        digits = last_line(out)
        # grep -c exits 1 with "0" when no line matches yet.
        if rc in (0, 1) and digits.isdigit():
            return int(digits)
        self.count_error = last_line(err) or f'exit {rc}'
        return None

    def wait_reach(self, label: str, before: int | None) -> None:
        end = self.clock() + self.args.reach_minutes * 60
        while self.clock() < end:
            if before is not None:
                now_count = self.models_count()
                if now_count is not None and now_count > before:
                    self.say(self.clock(), f'{label} reached the server (models count {now_count})')
                    return
            self.sleep(10)
        self.say(self.clock(), f'{label}: no rise of the models count in {self.args.reach_minutes:g} min; '
                               'lock released by time')

    def wait_end(self, arm: dict) -> str | None:
        end = self.clock() + (self.estimate(arm) + 30) * 60
        status = None
        while self.clock() < end:
            _, out, err = self.runner([PY, TEACHER, 'status', '--label', arm['label']], LIMITS['status'])
            status = kernel_status(out + err) or status
            if status in ENDED:
                return status
            self.sleep(30)
        return status

    def push(self, arm: dict) -> bool:
        self.take_lock()
        try:
            now = self.clock()
            if not self.guard(now, arm):
                return False
            before = self.models_count()
            count = before if before is not None else f'not read: {self.count_error}'
            self.say(now, f'push {arm["label"]}, {task_count(arm["tasks"])} tasks of {arm["tasks"]} '
                          f'(models count {count})')
            rc, out, err = self.runner(run_command(self.args, arm), LIMITS['run'])
            if rc == TIMED_OUT:
                self.say(self.clock(), f'{arm["label"]}: run timed out: {last_line(err)}')
                # The push may have landed before the limit; a kernel left unwatched could mount a run dataset
                # that the next lane's push has already replaced.
                _, s_out, s_err = self.runner([PY, TEACHER, 'status', '--label', arm['label']], LIMITS['status'])
                status = kernel_status(s_out + s_err)
                if status is None:
                    self.say(self.clock(), f'{arm["label"]}: no run found ({last_line(s_err) or last_line(s_out)}); '
                                           'not pushed')
                    return False
                self.say(self.clock(), f'{arm["label"]}: a run is there ({status}); followed as pushed')
            elif rc != 0:
                self.say(self.clock(), f'{arm["label"]}: run failed (exit {rc}): {last_line(err) or last_line(out)}')
                return False
            else:
                self.say(self.clock(), f'{arm["label"]} pushed: {last_line(out)}')
            self.wait_reach(arm['label'], before)
            return True
        finally:
            self.drop_lock()

    def live(self) -> int:
        if not Path(self.args.token_file).is_file():
            raise SystemExit(f'{self.args.token_file} does not exist')
        for arm in self.args.arms:
            for path in filter(None, (arm['zip'], arm.get('clues'))):
                if not Path(path).is_file():
                    raise SystemExit(f'{path} does not exist')
        for arm in self.args.arms:
            if not self.push(arm):
                continue
            status = self.wait_end(arm)
            self.say(self.clock(), f'{arm["label"]} {status or "status unknown"}')
            if status == 'COMPLETE':
                rc, out, err = self.runner([PY, TEACHER, 'pull', '--label', arm['label']], LIMITS['pull'])
                tail = last_line(out) if rc == 0 else last_line(err) or last_line(out)
                self.say(self.clock(), f'{arm["label"]} pull: {tail}')
        self.say(self.clock(), 'lane done')
        return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('arms', nargs='+', type=parse_arm, metavar='ARM', help='label|model|tasks|zip|kernel')
    ap.add_argument('--serve', required=True, help='IP:PORT of the server, as rent_pod.py status prints it')
    ap.add_argument('--host', required=True, help='SSH host of the pod')
    ap.add_argument('--ssh-port', type=int, required=True)
    ap.add_argument('--ssh-key', default=str(Path.home() / '.ssh' / 'zenBook'))
    ap.add_argument('--token-file', required=True, help='local file with the server token')
    ap.add_argument('--server-log', required=True, help='the server log on the pod')
    ap.add_argument('--start', type=parse_time, required=True, help='T0, the moment the pod was created')
    ap.add_argument('--deadline', type=parse_time, required=True, help='the pod deadline or an earlier stop')
    ap.add_argument('--margin', type=float, default=10.0, help='minutes kept free before the deadline')
    ap.add_argument('--concurrency', type=int, default=2)
    ap.add_argument('--arm', choices=('plain', 'deps'), default='plain',
                    help='sweep arm of the task lists: deps installs each task\'s install lines before its sessions')
    ap.add_argument('--round-minutes', type=float, default=4.0)
    ap.add_argument('--overhead-minutes', type=float, default=5.0)
    ap.add_argument('--reach-minutes', type=float, default=10.0)
    ap.add_argument('--lock', default=str(ROOT / 'results' / 'bench' / 'push.lock'))
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--now', type=parse_time, help='dry run only: the moment the plan starts (default: now)')
    args = ap.parse_args(argv)
    if args.concurrency < 1:
        ap.error('--concurrency must be at least 1')
    if args.now is not None and not args.dry_run:
        ap.error('--now is for --dry-run only')
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    lane = Lane(args)
    if args.dry_run:
        return lane.dry_run(args.now if args.now is not None else time.time())
    return lane.live()


if __name__ == '__main__':
    raise SystemExit(main())
