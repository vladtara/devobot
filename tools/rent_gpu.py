"""Run the trainer on a rented GPU machine over SSH: build the upload folder, push it, start the remote setup and runs
detached from the connection, follow them, pull the output back and wipe the machine. There is no provider API here:
the owner creates and stops the machine at the provider. See tools/rent/RUNBOOK.md for the order of the commands.

  python tools/rent_gpu.py bundle --train F [--heldout F] --canary F [--tokenizer F] --out DIR
      [--train-b F --heldout-b F] [--guard-prompts F] [--smoke-adapter DIR]
  python tools/rent_gpu.py push --bundle DIR
  python tools/rent_gpu.py setup [--repo ID]
  python tools/rent_gpu.py probe --label L [remote_run.py probe options]
  python tools/rent_gpu.py train --label L [remote_run.py train options]
  python tools/rent_gpu.py guard --label L [--smoke] -- --adapter DIR [train_guard.py run or smoke options]
  python tools/rent_gpu.py tail [--lines N] [--log NAME]
  python tools/rent_gpu.py follow --label L [--every 120] [--max-minutes 600]
  python tools/rent_gpu.py status
  python tools/rent_gpu.py pull --out DIR [--label L] [--resume]
  python tools/rent_gpu.py wipe

The connection comes from --host, --port, --user and --identity, or else from the keys of the same names in
~/.config/devobot/gpu_host.json, the owner's file: it is never written here, and only the host name is printed.
Every remote command works in --work (default /workspace/devobot). `bundle` refuses a path that names 'hold', a
wheel, anything under the organizers' wheel folder, the local weights or the fresh tasks, a window whose source or
session is a competition or fresh task's run (or is not given), and any file, or decoded window, that holds the
teacher key's variable name or a line that looks like an API key. `push` compares the remote sha256 sums with
bundle.json.

For the A/B on training targets (.docs/sdd/2026-11-17-selfdistill/plan.md, revised 2026-11-17) the bundle also
takes B's windows (--train-b and --heldout-b, shipped as train_b.jsonl and heldout_b.jsonl and refused unless
train_select.pair_check finds them A's windows with the thoughts unlabelled), the guard's prompts (--guard-prompts,
shipped with train_guard.py, held to the same origin and secret rules as the windows, by their names) and an
adapter folder for the guard's smoke run (--smoke-adapter, its config and weights under smoke_adapter/). `guard`
starts train_guard.py run, or smoke with --smoke, detached like a training run, with the model, the prompts and
runs/LABEL/samples.jsonl set here.

Every remote call has a time limit: --ssh-timeout (default 90 s) for the short calls, --transfer-timeout (default
1800 s) for rsync. A call past its limit is stopped with its children and the command ends with exit 124. After a
start line (setup, probe, train) past its limit, or whose ssh ends with 255, the remote state is unknown: run status
before starting again.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / 'tools'
CONFIG = Path.home() / '.config' / 'devobot' / 'gpu_host.json'
DEFAULT_WORK = '/workspace/devobot'
DEFAULT_REPO = 'google/gemma-4-31B-it-qat-w4a16-ct'
CODE = {'train_lora.py': TOOLS / 'train_lora.py', 'adapter_probe.py': TOOLS / 'adapter_probe.py',
        'test_train_lora.py': ROOT / 'tests' / 'test_train_lora.py',
        'train_requirements.txt': TOOLS / 'train_requirements.txt',
        'remote_setup.sh': TOOLS / 'rent' / 'remote_setup.sh', 'remote_run.py': TOOLS / 'rent' / 'remote_run.py'}
REMOTE_RUN = TOOLS / 'rent' / 'remote_run.py'
GUARD = TOOLS / 'rent' / 'train_guard.py'
GUARD_PROMPTS = 'guard_prompts.jsonl'
# B's file of each A file: the same windows, other labels.
B_WINDOWS = {'train_b.jsonl': 'train.jsonl', 'heldout_b.jsonl': 'heldout.jsonl'}
SMOKE_ADAPTER = 'smoke_adapter'
ADAPTER_FILES = ('adapter_config.json', 'adapter_model.safetensors')
GUARD_SET = ('--model', '--prompts', '--out')
MANIFEST = 'bundle.json'
REFUSED_DIRS = (Path('/home/kreng/data/adapter/wheel'), Path('/home/kreng/data/gemma4'), Path('/home/kreng/data/fresh'))
SECRET_NAME = b'TEACHER_API_KEY'
# Hyphens inside: OpenRouter keys (the teacher's) are sk-or-v1-<hex>, others sk-proj- or sk-ant-. The word boundary
# keeps names such as task-maintenance-window-... out.
KEY_LINE = re.compile(rb'\bsk-[\w-]{20,}')
# The served tokenizer, whose ids the windows hold; expected.json carries its sha256.
TOKENIZER = Path('/home/kreng/data/train/tokenizer/tokenizer.json')
# Plan, Phase 3: the rented machine gets no session of a competition or fresh task. Eval sessions are saved under
# results/kaggle, and the fresh tasks' runs carry 'fresh' in their names.
REFUSED_SOURCES = ('results/kaggle', 'fresh')
WINDOW_FILES = ('train.jsonl', 'heldout.jsonl', *B_WINDOWS)
LABEL = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*')
RSYNC_TEMP = re.compile(r'\..+\.[A-Za-z0-9]{6}')
# ServerAliveInterval=30 alone once let a tail sit in ssh for 80 minutes; the limit of run is the guard that holds,
# these options only make a dead link end sooner.
SSH_OPTIONS = ('-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', '-o', 'ServerAliveInterval=15', '-o',
               'ServerAliveCountMax=3', '-o', 'StrictHostKeyChecking=accept-new')
SSH_TIMEOUT = 90
TRANSFER_TIMEOUT = 1800
TIMED_OUT = 124
KILL_GRACE = 5
# ssh's own failure, such as a lost connection; the start lines and the push checks never exit with it themselves.
SSH_FAILED = 255
# follow reads the time and waits through these two, so tests replace them.
sleep = time.sleep


def now() -> datetime:
    return datetime.now(timezone.utc)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def stop_group(proc: subprocess.Popen) -> None:
    """SIGTERM first: rsync --partial then keeps the file in flight under its own name, where SIGKILL leaves only
    its hidden temporary file. What still lives after KILL_GRACE seconds gets SIGKILL."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + KILL_GRACE
    try:
        proc.wait(timeout=KILL_GRACE)
    except subprocess.TimeoutExpired:
        pass
    while time.monotonic() < deadline and group_alive(proc.pid):
        time.sleep(0.05)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def run(argv: list[str], timeout: float, capture: bool = False) -> subprocess.CompletedProcess:
    """Every ssh and rsync call passes here, so tests replace this one function and open no connection. The child
    leads a process group of its own, and past TIMEOUT the whole group is stopped before TimeoutExpired is raised:
    the ssh that rsync starts, or a child holding a captured pipe, would otherwise outlive the call or hold it.
    A byte that is not UTF-8, such as half a character left by a run killed mid-write, is replaced, not raised."""
    pipe = subprocess.PIPE if capture else None
    proc = subprocess.Popen(argv, text=True, encoding='utf-8', errors='replace', stdin=subprocess.DEVNULL,
                            stdout=pipe, stderr=pipe, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
    except BaseException:
        stop_group(proc)
        for stream in (proc.stdout, proc.stderr):
            if stream:
                stream.close()
        raise
    return subprocess.CompletedProcess(argv, proc.returncode, out, err)


class TimedOut(Exception):
    def __init__(self, kind: str, limit: float):
        super().__init__(f'{kind}: no answer within {limit:g} s; the call was stopped (exit {TIMED_OUT})')
        self.kind, self.limit = kind, limit


def call(kind: str, argv: list[str], limit: float, capture: bool = False) -> subprocess.CompletedProcess:
    try:
        return run(argv, timeout=limit, capture=capture)
    except subprocess.TimeoutExpired:
        raise TimedOut(kind, limit) from None


def say(line: str) -> None:
    """The controller reads the output from a file while the command runs."""
    print(line, flush=True)


def path_refusals(name: str, path: Path) -> list[str]:
    resolved = path.resolve()
    found = []
    if 'hold' in str(path).lower() or 'hold' in str(resolved).lower():
        found.append(f'{name} {path}: its path names "hold"')
    if path.suffix == '.whl' or resolved.suffix == '.whl':
        found.append(f'{name} {path}: a .whl file')
    for folder in REFUSED_DIRS:
        if resolved.is_relative_to(folder.resolve()) or path.absolute().is_relative_to(folder):
            found.append(f'{name} {path}: under {folder}')
    return found


def secret_refusals(where: str, data: bytes) -> list[str]:
    """The teacher key's variable name, or a line that looks like a key; the key itself is never printed."""
    found = []
    if SECRET_NAME in data:
        found.append(f'{where}: holds the string {SECRET_NAME.decode()}')
    match = KEY_LINE.search(data)
    if match:
        line = data.count(b'\n', 0, match.start()) + 1
        found.append(f'{where} line {line}: looks like an API key (sk- and 20 or more word characters or hyphens)')
    return found


def content_refusals(name: str, path: Path) -> list[str]:
    return secret_refusals(f'{name} {path}', path.read_bytes())


def load_tokenizer(path: Path, expected: Path):
    """The tokenizer that decodes the windows for the secret scan; refused when expected.json names another one,
    since text decoded with the wrong vocabulary hides nothing and shows nothing."""
    from tokenizers import Tokenizer
    if not path.is_file():
        raise SystemExit(f'--tokenizer {path}: missing; the windows are token ids, and the secret scan reads them '
                         f'decoded with the served tokenizer.json')
    want = json.loads(expected.read_text()).get('tokenizer_sha256')
    if want and sha256(path) != want:
        raise SystemExit(f'--tokenizer {path}: sha256 {sha256(path)[:12]} is not the {want[:12]} of {expected}')
    return Tokenizer.from_file(str(path))


def window_refusals(name: str, path: Path, tokenizer) -> list[str]:
    """Windows of a competition or fresh task, or of unknown origin, and secrets in the decoded text of any row with
    token ids: a byte scan of the ids cannot see them. A guard prompt's origin is its name."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    found = []
    if name in WINDOW_FILES or name == GUARD_PROMPTS:
        keys = ('name',) if name == GUARD_PROMPTS else ('source', 'session')
        bad: dict[str, int] = {}
        for row in rows:
            origin = ' '.join(str(row[k]) for k in keys if k in row)
            if not origin or any(piece in origin.lower() for piece in REFUSED_SOURCES):
                bad[origin or 'no source or session'] = bad.get(origin or 'no source or session', 0) + 1
        if bad:
            shown = '; '.join(f'{k} ({n})' for k, n in list(bad.items())[:3])
            found.append(f'{name} {path}: {sum(bad.values())} windows from a competition or fresh task or of unknown '
                         f'origin ({" or ".join(REFUSED_SOURCES)} in source or session), such as {shown}')
    texts = tokenizer.decode_batch([r['input_ids'] for r in rows], skip_special_tokens=False)
    for i, text in enumerate(texts, 1):
        found += secret_refusals(f'{name} {path} row {i} decoded', text.encode())
    return found


def pair_refusals(sources: dict[str, Path], tokenizer) -> list[str]:
    """B's windows that are not A's windows with the thoughts unlabelled (train_select.pair_check)."""
    import train_select as ts
    found = []
    for b_name, a_name in B_WINDOWS.items():
        if b_name not in sources:
            continue
        a_rows, b_rows = ([json.loads(line) for line in sources[name].read_text().splitlines() if line.strip()]
                          for name in (a_name, b_name))
        for problem in ts.pair_check(a_rows, b_rows, tokenizer)['problems'][:5]:
            found.append(f'{b_name} {sources[b_name]}: not the windows of {a_name} with other labels: {problem}')
    return found


def cmd_bundle(args: argparse.Namespace) -> int:
    import kaggle_train as ktr
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists; give a new folder')
    if args.heldout_b and not args.train_b:
        raise SystemExit('--heldout-b needs --train-b')
    if args.train_b and (args.heldout is None) != (args.heldout_b is None):
        raise SystemExit('--train-b needs --heldout-b when --heldout is given, and none without it: B is trained and '
                         'measured as A is')
    sources = {**CODE, 'train.jsonl': Path(args.train), 'canary.jsonl': Path(args.canary),
               **({'heldout.jsonl': Path(args.heldout)} if args.heldout else {}),
               **({'train_b.jsonl': Path(args.train_b)} if args.train_b else {}),
               **({'heldout_b.jsonl': Path(args.heldout_b)} if args.heldout_b else {}),
               **({GUARD_PROMPTS: Path(args.guard_prompts), 'train_guard.py': GUARD} if args.guard_prompts else {}),
               **({f'{SMOKE_ADAPTER}/{name}': Path(args.smoke_adapter) / name for name in ADAPTER_FILES}
                  if args.smoke_adapter else {}),
               **{name: ktr.UPLOAD_CODE / name for name in ktr.SIDE_FILES}}
    missing = [f'{name} {path}' for name, path in sources.items() if not path.is_file()]
    if missing:
        raise SystemExit('missing: ' + '; '.join(missing))
    refusals = [r for name, path in sources.items() for r in path_refusals(name, path) + content_refusals(name, path)]
    if refusals:
        print('\n'.join(refusals))
        raise SystemExit(f'{len(refusals)} refusals; nothing bundled')
    for name, option in (('train.jsonl', '--train'), ('heldout.jsonl', '--heldout'), ('train_b.jsonl', '--train-b'),
                         ('heldout_b.jsonl', '--heldout-b')):
        if name in sources:
            ktr.check_windows(str(sources[name]), option)
    ktr.check_canary(args.canary)
    tokenizer = load_tokenizer(Path(args.tokenizer or TOKENIZER), sources['expected.json'])
    refusals = [r for name in (*WINDOW_FILES, 'canary.jsonl', GUARD_PROMPTS) if name in sources
                for r in window_refusals(name, sources[name], tokenizer)]
    refusals += pair_refusals(sources, tokenizer)
    if refusals:
        print('\n'.join(refusals))
        raise SystemExit(f'{len(refusals)} refusals; nothing bundled')
    out.mkdir(parents=True)
    files = {}
    for name, path in sorted(sources.items()):
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, out / name)
        files[name] = {'sha256': sha256(out / name), 'bytes': (out / name).stat().st_size}
    (out / MANIFEST).write_text(json.dumps({'files': files}, indent=1) + '\n')
    for name, entry in files.items():
        print(f'{entry["bytes"]:>12,}  {name}')
    print(f'{sum(e["bytes"] for e in files.values()):>12,}  in {len(files)} files, hashes in {out / MANIFEST}')
    return 0


def check_work(work: str) -> str:
    path = PurePosixPath(work)
    if not path.is_absolute() or '..' in path.parts or len(path.parts) < 3:
        raise SystemExit(f'--work {work!r}: give an absolute folder of its own, at least two levels down, such as '
                         f'{DEFAULT_WORK}')
    return str(path)


def check_label(label: str) -> str:
    if not LABEL.fullmatch(label):
        raise SystemExit(f'label {label!r}: use letters, digits, dot, underscore, hyphen')
    return label


def connection(args: argparse.Namespace) -> dict:
    stored = json.loads(CONFIG.read_text()) if CONFIG.is_file() else {}
    conn = {k: getattr(args, k) if getattr(args, k) is not None else stored.get(k)
            for k in ('host', 'port', 'user', 'identity')}
    if not conn['host']:
        raise SystemExit(f'no host: give --host or write {CONFIG} with the keys host, port, user, identity')
    conn['port'] = int(conn['port'] or 22)
    conn['user'] = conn['user'] or 'root'
    conn['ssh_timeout'], conn['transfer_timeout'] = args.ssh_timeout, args.transfer_timeout
    return conn


def ssh_base(conn: dict) -> list[str]:
    return ['ssh', '-p', str(conn['port']), *(['-i', str(conn['identity'])] if conn['identity'] else []),
            *SSH_OPTIONS]


def remote(conn: dict) -> str:
    return f'{conn["user"]}@{conn["host"]}'


def ssh(conn: dict, command: str, kind: str, capture: bool = False,
        show: bool = True) -> subprocess.CompletedProcess:
    """KIND names the call in the line printed when it runs past the short limit."""
    if show:
        say(f'ssh {conn["host"]}: {command}')
    return call(kind, [*ssh_base(conn), remote(conn), command], conn['ssh_timeout'], capture=capture)


def rsync(conn: dict, source: str, dest: str, kind: str) -> subprocess.CompletedProcess:
    shown = [p.replace(remote(conn), conn['host']) for p in (source, dest)]
    say(f'rsync {shown[0]} -> {shown[1]}')
    return call(kind, ['rsync', '-rtz', '--partial', '-e', shlex.join(ssh_base(conn)), source, dest],
                conn['transfer_timeout'])


def transfer(conn: dict, source: str, dest: str, kind: str) -> tuple[int, str]:
    """The exit code of one rsync, 124 past its limit, and the line that says why it failed."""
    try:
        code = rsync(conn, source, dest, kind).returncode
    except TimedOut as exc:
        return TIMED_OUT, str(exc)
    return code, f'{kind}: rsync failed (exit {code}); see its message above' if code else ''


def check_bundle(bundle: Path) -> dict:
    """bundle.json, refused when a file differs from it or is not named in it."""
    try:
        files = json.loads((bundle / MANIFEST).read_text())['files']
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f'{bundle / MANIFEST}: unreadable ({exc}); build the bundle with the bundle command')
    present = {p.relative_to(bundle).as_posix() for p in bundle.rglob('*') if p.is_file()} - {MANIFEST}
    wrong = [f'{n} not in {MANIFEST}' for n in sorted(present - set(files))]
    wrong += [f'{n} missing' for n in sorted(set(files) - present)]
    wrong += [f'{n} changed' for n in sorted(present & set(files)) if sha256(bundle / n) != files[n]['sha256']]
    if wrong:
        raise SystemExit(f'{bundle} differs from its {MANIFEST}: {"; ".join(wrong)}; build it again')
    return files


def parse_sums(text: str) -> dict[str, str]:
    sums = {}
    for line in text.splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and re.fullmatch(r'[0-9a-f]{64}', parts[0]):
            sums[parts[1].strip().lstrip('*')] = parts[0]
    return sums


def cmd_push(args: argparse.Namespace) -> int:
    bundle = Path(args.bundle)
    files = check_bundle(bundle)
    conn, work = connection(args), check_work(args.work)
    w = shlex.quote(work)
    code = ssh(conn, f'mkdir -p {w} && command -v rsync >/dev/null', 'push check').returncode
    if code == SSH_FAILED:
        say(f'push check: ssh ended with exit {SSH_FAILED}, its own error, such as a lost connection; see its '
            f'message above')
        return code
    if code:
        raise SystemExit(f'the remote machine has no rsync, or {work} cannot be made there; install rsync there '
                         f'(apt-get install -y rsync) and push again')
    code, why = transfer(conn, f'{bundle}/', f'{remote(conn)}:{work}/', 'push transfer')
    if code:
        say(why)
        return code
    names = sorted(files) + [MANIFEST]
    done = ssh(conn, f'cd {w} && sha256sum -- {" ".join(shlex.quote(n) for n in names)}', 'push sums', capture=True)
    if done.returncode == SSH_FAILED:
        why = ''.join(f' ({e})' for e in (done.stderr or '').strip().splitlines()[-1:])
        say(f'push sums: ssh ended with exit {SSH_FAILED}, its own error, such as a lost connection{why}; the '
            f'files were copied but not compared: push again')
        return done.returncode
    sums = parse_sums(done.stdout)
    want = {**{n: e['sha256'] for n, e in files.items()}, MANIFEST: sha256(bundle / MANIFEST)}
    wrong = [f'{n} missing' if n not in sums else f'{n} {sums[n][:12]} (bundle {want[n][:12]})'
             for n in names if sums.get(n) != want[n]]
    if wrong:
        raise SystemExit(f'the remote files differ from {MANIFEST}: {"; ".join(wrong)}')
    print(f'push: {len(files)} files match {MANIFEST} in {conn["host"]}:{work}')
    return 0


def detached(work: str, name: str, command: str, guard: str = '') -> str:
    """A shell line that starts COMMAND in WORK with nohup, its output in logs/NAME.log and its pid in logs/NAME.pid,
    so a dropped connection does not stop it; GUARD may refuse first with exit 3."""
    w = shlex.quote(work)
    return (f'cd {w} || exit 3; mkdir -p logs runs; {guard}nohup {command} > logs/{name}.log 2>&1 < /dev/null & '
            f'echo $! > logs/{name}.pid; echo "started {name}, pid $(cat logs/{name}.pid), log {work}/logs/{name}.log"')


def started(conn: dict, command: str, kind: str) -> int:
    """A start line past its limit, or whose ssh lost the link (ServerAlive ends a dead one with 255 before the
    limit), may have started its process all the same, so neither is reported as failed."""
    unknown = 'The state is unknown: the remote process may have started. Run status before starting anything again'
    try:
        done = ssh(conn, command, kind)
    except TimedOut as exc:
        say(f'{kind}: no answer within {exc.limit:g} s. {unknown} (exit {TIMED_OUT}).')
        return TIMED_OUT
    if done.returncode == SSH_FAILED:
        say(f'{kind}: ssh ended with exit {SSH_FAILED}, its own error, such as a lost connection. {unknown} '
            f'(exit {SSH_FAILED}).')
        return SSH_FAILED
    if done.returncode:
        raise SystemExit('the remote command did not start; see its message above')
    return 0


def cmd_setup(args: argparse.Namespace) -> int:
    work = check_work(args.work)
    command = f'bash remote_setup.sh {shlex.quote(work)} {shlex.quote(args.repo)}'
    return started(connection(args), detached(work, 'setup', command), 'setup start')


def remote_run_module():
    spec = importlib.util.spec_from_file_location('remote_run', REMOTE_RUN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cmd_run(args: argparse.Namespace) -> int:
    """probe or train: the options after the label go to remote_run.py, checked here by its own parser first."""
    work, label = check_work(args.work), check_label(args.label)
    options = list(args.options)
    if '--out' in options or any(o.startswith('--out=') for o in options):
        raise SystemExit('--out is set from the label; leave it out')
    remote_run_module().parse_args([args.cmd, '--out', f'runs/{label}', *options])
    command = f'venv/bin/python remote_run.py {args.cmd} --out runs/{label} {shlex.join(options)}'.rstrip()
    guard = (f'if [ ! -x venv/bin/python ]; then echo "no venv in {work}: run setup first"; exit 3; fi; '
             f'if [ -e runs/{label} ] || [ -e logs/{label}.log ]; then echo "{label} was used in {work}; choose a '
             f'new label"; exit 3; fi; ')
    return started(connection(args), detached(work, label, command, guard), f'{args.cmd} start')


def guard_module():
    spec = importlib.util.spec_from_file_location('train_guard', GUARD)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cmd_guard(args: argparse.Namespace) -> int:
    """train_guard.py run (or smoke) on the bundle's model and prompts, its samples in runs/LABEL; the options after
    the label go to it, checked here by its own parser first."""
    work, label = check_work(args.work), check_label(args.label)
    options = list(args.options)
    given = [o for o in options for flag in GUARD_SET if o == flag or o.startswith(flag + '=')]
    if given:
        raise SystemExit(f'{", ".join(given)}: set from the bundle and the label; leave it out')
    mode = 'smoke' if args.smoke else 'run'
    fixed = ['--model', 'model', '--prompts', GUARD_PROMPTS, '--out', f'runs/{label}/samples.jsonl']
    guard_module().parse_args([mode, *fixed, *options])
    command = f'venv/bin/python train_guard.py {mode} {shlex.join(fixed + options)}'
    guard = (f'if [ ! -x venv/bin/python ]; then echo "no venv in {work}: run setup first"; exit 3; fi; '
             f'[ -e train_guard.py ] && [ -e {GUARD_PROMPTS} ] || {{ echo "no guard in {work}: bundle with '
             f'--guard-prompts"; exit 3; }}; '
             f'if [ -e runs/{label} ] || [ -e logs/{label}.log ]; then echo "{label} was used in {work}; choose a '
             f'new label"; exit 3; fi; ')
    return started(connection(args), detached(work, label, command, guard), f'guard {mode} start')


def cmd_tail(args: argparse.Namespace) -> int:
    w = shlex.quote(check_work(args.work))
    if args.log:
        command = f'tail -n {args.lines} {w}/logs/{check_label(args.log)}.log'
    else:
        command = (f'f=$(ls -t {w}/logs/*.log 2>/dev/null | head -n 1); if [ -z "$f" ]; then echo "no log in '
                   f'{w}/logs"; exit 3; fi; echo "== $f"; tail -n {args.lines} "$f"')
    return ssh(connection(args), command, 'tail').returncode


def cmd_status(args: argparse.Namespace) -> int:
    w = shlex.quote(check_work(args.work))
    # The loop's status would hide a failed nvidia-smi.
    command = ('s=0; nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader '
               f'|| s=$?; for f in {w}/logs/*.pid; do [ -e "$f" ] || continue; p=$(cat "$f"); n=$(basename "$f" .pid); '
               'if kill -0 "$p" 2>/dev/null; then echo "$n running (pid $p)"; else echo "$n ended"; fi; done; exit $s')
    return ssh(connection(args), command, 'status').returncode


def check_adapter(adapter: Path, sample: Path) -> int:
    """train_lora.py check of ADAPTER against the organizers' sample config, which check reads as
    adapter_config.json of a folder."""
    import train_lora as tl
    with tempfile.TemporaryDirectory(prefix='sample-') as tmp:
        shutil.copyfile(sample, Path(tmp) / 'adapter_config.json')
        try:
            return tl.main(['check', str(adapter), '--sample', tmp])
        except (OSError, ValueError, KeyError) as exc:
            print(f'check of {adapter} did not run: {type(exc).__name__}: {exc}')
            return 1


def show_run(out: Path) -> None:
    """The verdict line, the measure rows, the projection, the overfit rule and the held-out loss of rent.json."""
    try:
        record = json.loads((out / 'rent.json').read_text())
    except (OSError, ValueError):
        record = {}
    print(record.get('verdict') or f'no verdict in {out / "rent.json"}; read the log')
    for row in record.get('measure') or []:
        if 'error' in row:
            print(f'  measure {row["length"]:6d}  error {row["error"]}')
        else:
            print(f'  measure {row["length"]:6d}  {row["seconds"]:8.2f} s  {row["tokens_per_s"]:9.1f} tokens/s  '
                  f'peak {row["peak_gb"]} GB')
    if 'projected_hours' in record:
        hours = record['projected_hours']
        print(f'projected hours: {"unknown" if hours is None else f"{hours:.2f}"}')
    if 'overfit' in record:
        print(f'overfit: {record["overfit"].get("rule")}')
    if 'heldout' in record:
        print(f'heldout: base {record["heldout"]["base"]:.4f} adapter {record["heldout"]["adapter"]:.4f}')


def retry_line(args: argparse.Namespace, label: str, resume: bool) -> str:
    """The pull command again, with the options given here; the key path is not printed, as everywhere here."""
    argv = ['.venv/bin/python', 'tools/rent_gpu.py', 'pull', '--label', label, '--out', args.out]
    for key in ('host', 'port', 'user'):
        if getattr(args, key) is not None:
            argv += [f'--{key}', str(getattr(args, key))]
    if args.work != DEFAULT_WORK:
        argv += ['--work', args.work]
    for key, default in (('ssh_timeout', SSH_TIMEOUT), ('transfer_timeout', TRANSFER_TIMEOUT)):
        if getattr(args, key) != default:
            argv += [f'--{key.replace("_", "-")}', f'{getattr(args, key):g}']
    line = shlex.join(argv + (['--resume'] if resume else []))
    return line + ('  (with the --identity given here)' if args.identity else '')


def rsync_leftovers(out: Path) -> list[str]:
    """rsync's temporary files (.NAME.XXXXXX), left when an rsync was killed; a later rsync does not remove them."""
    return sorted(str(p.relative_to(out)) for p in out.rglob('.*') if p.is_file() and RSYNC_TEMP.fullmatch(p.name))


def cmd_pull(args: argparse.Namespace) -> int:
    import kaggle_train as ktr
    out = Path(args.out)
    if out.exists() and not out.is_dir():
        raise SystemExit(f'{out} is not a folder; give a new one')
    if out.is_dir() and any(out.iterdir()) and not args.resume:
        raise SystemExit(f'{out} exists and is not empty; give a new or empty folder, or add --resume to continue '
                         f'a pull into it')
    conn, work = connection(args), check_work(args.work)
    label = args.label
    if label is None:
        done = ssh(conn, f'ls -1 {shlex.quote(work)}/runs', 'pull listing', capture=True)
        if done.returncode:
            raise SystemExit(f'the listing of {work}/runs failed (exit {done.returncode}); give --label')
        runs = [line.strip() for line in done.stdout.splitlines() if line.strip()]
        if len(runs) != 1:
            raise SystemExit(f'{len(runs)} runs in {work}/runs ({", ".join(runs) or "none"}); give --label')
        label = runs[0]
    label = check_label(label)
    made = not out.exists()
    out.mkdir(parents=True, exist_ok=True)
    code, why = transfer(conn, f'{remote(conn)}:{work}/runs/{label}/', f'{out}/', 'pull transfer')
    if code:
        say(why)
        kept = any(out.iterdir())
        if kept:
            say(f'{out} holds part of runs/{label} and is kept; --resume continues into it')
            leftovers = rsync_leftovers(out)
            if leftovers:
                say(f'rsync temporary files there, not part of the run: {", ".join(leftovers)}')
        elif made:
            out.rmdir()
            say(f'removed {out}, which this pull made and which holds nothing')
        say(f'retry: {retry_line(args, label, kept)}')
        return code
    log_code, why = transfer(conn, f'{remote(conn)}:{work}/logs/{label}.log', f'{out}/{label}.log',
                             'pull log transfer')
    if log_code:
        say(why)
        say(f'the log logs/{label}.log was not copied; retry: {retry_line(args, label, True)}')
    leftovers = rsync_leftovers(out)
    if leftovers:
        say(f'{out} holds temporary files of an earlier rsync that was stopped; they are not part of the run. '
            f'Remove them before the folder is used: {", ".join(leftovers)}')
    code = 0
    if (out / 'adapter').is_dir():
        code = check_adapter(out / 'adapter', ktr.UPLOAD_CODE / 'sample_adapter_config.json')
    show_run(out)
    return code or log_code


def cmd_wipe(args: argparse.Namespace) -> int:
    work = check_work(args.work)
    w = shlex.quote(work)
    command = (f'if [ ! -d {w} ]; then echo "{work} is not there; nothing removed"; exit 0; fi; '
               f'for f in {w}/logs/*.pid; do [ -e "$f" ] || continue; '
               f'kill "$(cat "$f")" 2>/dev/null && echo "stopped $(basename "$f" .pid)"; done; '
               f'du -sh {w}; rm -rf -- {w} && echo removed {w}')
    return ssh(connection(args), command, 'wipe').returncode


def follow_command(work: str, label: str, printed: int) -> str:
    """One poll: whether the pid of LABEL lives (a zombie counts as ended), its last step line, the rent: lines
    after the first PRINTED, and once it has ended the count of its verdict PASS lines and the last 30 lines of its
    log. The pid is read before the log, so a log read after 'gone' is the whole log. The log is read up to a size
    taken once, a carriage return counts as a line end (a progress bar may end its line with one only), and while
    the run lives a last line with no line end yet is left for the next poll, so a half-written line is read whole.
    grep -a: under a UTF-8 locale grep takes a log with one byte that is not UTF-8 for binary and hides its lines."""
    log = f'logs/{label}.log'
    return (f'cd {shlex.quote(work)} || exit 3; p=$(cat logs/{label}.pid 2>/dev/null); '
            "s=$(awk '/^State:/ {print $2}' \"/proc/$p/status\" 2>/dev/null); a=gone; "
            'if [ -n "$p" ] && kill -0 "$p" 2>/dev/null && [ "$s" != Z ]; then a=alive; fi; echo "@@pid $a $p"; '
            f'n=$(wc -c 2>/dev/null < {log}); n=${{n:-0}}; c=; '
            f'e=$(head -c $n {log} 2>/dev/null | tail -c 1 | tr -d "\\r"); '
            "if [ $a = alive ] && [ -n \"$e\" ]; then c='$d'; fi; "
            f'r() {{ head -c $n {log} 2>/dev/null | tr "\\r" "\\n" | sed "$c"; }}; '
            "echo \"@@step $(r | grep -a '^step ' | tail -n 1)\"; echo @@rent; "
            f"r | grep -a '^rent: ' | tail -n +{printed + 1}; "
            "if [ $a = gone ]; then echo \"@@pass $(r | grep -acE '^rent: verdict PASS( |$)')\"; "
            f'echo @@tail; tail -n 30 {log} 2>/dev/null; fi; exit 0')


def parse_poll(text: str) -> tuple[str, str, list[str], list[str], int]:
    """The state ('alive' or 'gone'), the last step line, the new rent: lines and, once the run has ended, the last
    lines of its log and the count of verdict PASS lines in it. An answer with no pid line, a marker line without
    its field, or an ended run without its PASS count raises ValueError: follow counts it as a failed poll, since
    reading it as 'no PASS' could end the follow of a run that passed with exit 3."""
    state, step, rent, tail, passes, section = None, '', [], [], None, ''
    for line in text.splitlines():
        if section == 'tail':
            tail.append(line)
        elif line.startswith('@@pid'):
            fields = line.split()
            if len(fields) < 2 or fields[1] not in ('alive', 'gone'):
                raise ValueError(f'malformed line {line!r}')
            state = fields[1]
        elif line.startswith('@@step'):
            step = line[len('@@step'):].strip()
        elif line.startswith('@@pass'):
            fields = line.split()
            if len(fields) != 2 or not fields[1].isdigit():
                raise ValueError(f'malformed line {line!r}')
            passes = int(fields[1])
        elif line in ('@@rent', '@@tail'):
            section = line[2:]
        elif section == 'rent' and line.startswith('rent: '):
            rent.append(line)
    if state is None:
        raise ValueError('no @@pid line')
    if state == 'gone' and passes is None:
        raise ValueError('no @@pass line for an ended run')
    return state, step, rent, tail, passes or 0


def stamp() -> str:
    return f'{now():%Y-%m-%d %H:%M:%S}Z'


def cmd_follow(args: argparse.Namespace) -> int:
    work, label = check_work(args.work), check_label(args.label)
    conn = connection(args)
    say(f'follow: {label} on {conn["host"]}, a poll every {args.every:g} s for at most {args.max_minutes:g} minutes')
    deadline = now() + timedelta(minutes=args.max_minutes)
    printed, failures, passed = 0, 0, False
    while True:
        polled = now()
        try:
            done = ssh(conn, follow_command(work, label, printed), 'follow poll', capture=True, show=False)
            if done.returncode:
                problem = f'exit {done.returncode}' + ''.join(
                    f': {e}' for e in (done.stderr or '').strip().splitlines()[-1:])
            else:
                state, step, rent, tail, passes = parse_poll(done.stdout or '')
                problem = ''
        except TimedOut as exc:
            problem = f'no answer within {exc.limit:g} s'
        except ValueError as exc:
            # UnicodeDecodeError is a ValueError too, should a transport ever decode strictly.
            problem = f'unreadable answer: {exc}'
        if problem:
            failures += 1
            say(f'{stamp()} follow: poll failed ({problem}), {failures} in a row')
        else:
            failures = 0
            for line in rent:
                say(f'{stamp()} {line}')
                passed = passed or line == 'rent: verdict PASS' or line.startswith('rent: verdict PASS ')
            printed += len(rent)
            if state == 'gone' and (passed or passes):
                say(f'{stamp()} follow: {label} ended with verdict PASS; pull it next')
                return 0
            if state == 'gone':
                say(f'{stamp()} follow: {label} ended without a verdict PASS; the last 30 lines of its log:')
                for line in tail:
                    say(line)
                if label == 'setup':
                    last = next((line.strip() for line in reversed(tail) if line.strip()), '')
                    say(f'{stamp()} follow: setup ' + ('passed: its last line is "setup: ok"' if last == 'setup: ok'
                                                       else 'did not pass: its last line is not "setup: ok"'))
                return 3
            say(f'{stamp()} follow: {label} alive, {step or "no step line yet"}')
        left = (deadline - now()).total_seconds()
        if left <= 0:
            say(f'{stamp()} follow: stopped after {args.max_minutes:g} minutes; {label} may still be alive. Run '
                f'status, or follow again')
            return 4
        sleep(max(0.0, min(args.every - (now() - polled).total_seconds(), left)))


def positive(text: str) -> float:
    value = float(text)
    if not (value > 0 and math.isfinite(value)):
        raise argparse.ArgumentTypeError(f'{text}: give a finite number above 0')
    return value


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    sub = ap.add_subparsers(dest='cmd', required=True)
    conn = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    conn.add_argument('--host')
    conn.add_argument('--port', type=int)
    conn.add_argument('--user')
    conn.add_argument('--identity', help='private key file for ssh')
    conn.add_argument('--work', default=DEFAULT_WORK, help='folder on the remote machine')
    conn.add_argument('--ssh-timeout', type=positive, default=SSH_TIMEOUT, metavar='SECONDS',
                      help=f'limit of each short remote call (default {SSH_TIMEOUT})')
    conn.add_argument('--transfer-timeout', type=positive, default=TRANSFER_TIMEOUT, metavar='SECONDS',
                      help=f'limit of each rsync (default {TRANSFER_TIMEOUT})')
    b = sub.add_parser('bundle', allow_abbrev=False, help='build the upload folder and bundle.json')
    b.add_argument('--train', required=True)
    b.add_argument('--heldout')
    b.add_argument('--canary', required=True)
    b.add_argument('--tokenizer', help=f'tokenizer.json that decodes the windows for the secret scan; default '
                                       f'{TOKENIZER}')
    b.add_argument('--out', required=True)
    b.add_argument('--train-b', help='B\'s training windows: train.jsonl\'s windows with the thoughts unlabelled')
    b.add_argument('--heldout-b', help='B\'s held-out windows, beside --heldout')
    b.add_argument('--guard-prompts', help='guard_prompts.jsonl of train_guard.py prompts; ships train_guard.py too')
    b.add_argument('--smoke-adapter', help='an exported adapter folder for the guard\'s smoke run')
    b.set_defaults(fn=cmd_bundle)
    p = sub.add_parser('push', parents=[conn], allow_abbrev=False, help='rsync the bundle and compare the sums')
    p.add_argument('--bundle', required=True)
    p.set_defaults(fn=cmd_push)
    s = sub.add_parser('setup', parents=[conn], allow_abbrev=False, help='start remote_setup.sh, detached')
    s.add_argument('--repo', default=DEFAULT_REPO)
    s.set_defaults(fn=cmd_setup)
    for mode in ('probe', 'train'):
        r = sub.add_parser(mode, parents=[conn], allow_abbrev=False,
                           help=f'start remote_run.py {mode}, detached; other options go to it')
        r.add_argument('--label', required=True, help='names runs/LABEL and logs/LABEL.log on the remote machine')
        r.set_defaults(fn=cmd_run)
    g = sub.add_parser('guard', parents=[conn], allow_abbrev=False,
                       help='start train_guard.py run, detached; other options go to it')
    g.add_argument('--label', required=True, help='names runs/LABEL and logs/LABEL.log on the remote machine')
    g.add_argument('--smoke', action='store_true', help='start train_guard.py smoke instead of run')
    g.set_defaults(fn=cmd_guard)
    t = sub.add_parser('tail', parents=[conn], allow_abbrev=False, help='last lines of the newest remote log')
    t.add_argument('--lines', type=int, default=60)
    t.add_argument('--log', help='setup or a label; default: the newest log')
    t.set_defaults(fn=cmd_tail)
    f = sub.add_parser('follow', parents=[conn], allow_abbrev=False, help='follow a detached run to its end')
    f.add_argument('--label', required=True)
    f.add_argument('--every', type=positive, default=120.0, metavar='SECONDS',
                   help='seconds from the start of one poll to the start of the next')
    f.add_argument('--max-minutes', type=positive, default=600.0, help='end with exit 4 after this many minutes')
    f.set_defaults(fn=cmd_follow)
    st = sub.add_parser('status', parents=[conn], allow_abbrev=False, help='the cards and which runs live')
    st.set_defaults(fn=cmd_status)
    pl = sub.add_parser('pull', parents=[conn], allow_abbrev=False, help='copy a run back and check its adapter')
    pl.add_argument('--out', required=True)
    pl.add_argument('--label', help='default: the one run on the remote machine')
    pl.add_argument('--resume', action='store_true', help='continue a pull into a folder that holds part of it')
    pl.set_defaults(fn=cmd_pull)
    w = sub.add_parser('wipe', parents=[conn], allow_abbrev=False, help='remove the work folder on the remote machine')
    w.set_defaults(fn=cmd_wipe)
    args, extra = ap.parse_known_args(argv)
    if extra and extra[0] == '--':
        extra = extra[1:]
    if extra and args.cmd not in ('probe', 'train', 'guard'):
        ap.error(f'unrecognized arguments: {" ".join(extra)}')
    args.options = extra
    try:
        return args.fn(args)
    except TimedOut as exc:
        say(str(exc))
        return TIMED_OUT


if __name__ == '__main__':
    sys.exit(main())
