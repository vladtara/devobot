"""Run the trainer on a rented GPU machine over SSH: build the upload folder, push it, start the remote setup and runs
detached from the connection, follow them, pull the output back and wipe the machine. There is no provider API here:
the owner creates and stops the machine at the provider. See tools/rent/RUNBOOK.md for the order of the commands.

  python tools/rent_gpu.py bundle --train F [--heldout F] --canary F [--tokenizer F] --out DIR
  python tools/rent_gpu.py push --bundle DIR
  python tools/rent_gpu.py setup [--repo ID]
  python tools/rent_gpu.py probe --label L [remote_run.py probe options]
  python tools/rent_gpu.py train --label L [remote_run.py train options]
  python tools/rent_gpu.py tail [--lines N] [--log NAME]
  python tools/rent_gpu.py status
  python tools/rent_gpu.py pull --out DIR [--label L]
  python tools/rent_gpu.py wipe

The connection comes from --host, --port, --user and --identity, or else from the keys of the same names in
~/.config/devobot/gpu_host.json, the owner's file: it is never written here, and only the host name is printed.
Every remote command works in --work (default /workspace/devobot). `bundle` refuses a path that names 'hold', a
wheel, anything under the organizers' wheel folder, the local weights or the fresh tasks, a window whose source or
session is a competition or fresh task's run (or is not given), and any file, or decoded window, that holds the
teacher key's variable name or a line that looks like an API key. `push` compares the remote sha256 sums with
bundle.json.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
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
WINDOW_FILES = ('train.jsonl', 'heldout.jsonl')
LABEL = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*')
SSH_OPTIONS = ('-o', 'BatchMode=yes', '-o', 'ServerAliveInterval=30', '-o', 'StrictHostKeyChecking=accept-new')


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run(argv: list[str], capture: bool = False) -> subprocess.CompletedProcess:
    """Every ssh and rsync call passes here, so tests replace this one function and open no connection."""
    return subprocess.run(argv, text=True, capture_output=capture, check=False)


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
    token ids: a byte scan of the ids cannot see them."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    found = []
    if name in WINDOW_FILES:
        bad: dict[str, int] = {}
        for row in rows:
            origin = ' '.join(str(row[k]) for k in ('source', 'session') if k in row)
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


def cmd_bundle(args: argparse.Namespace) -> int:
    import kaggle_train as ktr
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists; give a new folder')
    sources = {**CODE, 'train.jsonl': Path(args.train), 'canary.jsonl': Path(args.canary),
               **({'heldout.jsonl': Path(args.heldout)} if args.heldout else {}),
               **{name: ktr.UPLOAD_CODE / name for name in ktr.SIDE_FILES}}
    missing = [f'{name} {path}' for name, path in sources.items() if not path.is_file()]
    if missing:
        raise SystemExit('missing: ' + '; '.join(missing))
    refusals = [r for name, path in sources.items() for r in path_refusals(name, path) + content_refusals(name, path)]
    if refusals:
        print('\n'.join(refusals))
        raise SystemExit(f'{len(refusals)} refusals; nothing bundled')
    ktr.check_windows(args.train, '--train')
    if args.heldout:
        ktr.check_windows(args.heldout, '--heldout')
    ktr.check_canary(args.canary)
    tokenizer = load_tokenizer(Path(args.tokenizer or TOKENIZER), sources['expected.json'])
    refusals = [r for name in (*WINDOW_FILES, 'canary.jsonl') if name in sources
                for r in window_refusals(name, sources[name], tokenizer)]
    if refusals:
        print('\n'.join(refusals))
        raise SystemExit(f'{len(refusals)} refusals; nothing bundled')
    out.mkdir(parents=True)
    files = {}
    for name, path in sorted(sources.items()):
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
    return conn


def ssh_base(conn: dict) -> list[str]:
    return ['ssh', '-p', str(conn['port']), *(['-i', str(conn['identity'])] if conn['identity'] else []),
            *SSH_OPTIONS]


def remote(conn: dict) -> str:
    return f'{conn["user"]}@{conn["host"]}'


def ssh(conn: dict, command: str, capture: bool = False) -> subprocess.CompletedProcess:
    print(f'ssh {conn["host"]}: {command}', flush=True)
    return run([*ssh_base(conn), remote(conn), command], capture=capture)


def rsync(conn: dict, source: str, dest: str) -> subprocess.CompletedProcess:
    shown = [p.replace(remote(conn), conn['host']) for p in (source, dest)]
    print(f'rsync {shown[0]} -> {shown[1]}', flush=True)
    return run(['rsync', '-rtz', '--partial', '-e', shlex.join(ssh_base(conn)), source, dest])


def check_bundle(bundle: Path) -> dict:
    """bundle.json, refused when a file differs from it or is not named in it."""
    try:
        files = json.loads((bundle / MANIFEST).read_text())['files']
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f'{bundle / MANIFEST}: unreadable ({exc}); build the bundle with the bundle command')
    present = {p.name for p in bundle.iterdir() if p.name != MANIFEST}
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
    if ssh(conn, f'mkdir -p {w} && command -v rsync >/dev/null').returncode:
        raise SystemExit(f'the remote machine has no rsync, or {work} cannot be made there; install rsync there '
                         f'(apt-get install -y rsync) and push again')
    if rsync(conn, f'{bundle}/', f'{remote(conn)}:{work}/').returncode:
        raise SystemExit('rsync failed; see its message above')
    names = sorted(files) + [MANIFEST]
    done = ssh(conn, f'cd {w} && sha256sum -- {" ".join(shlex.quote(n) for n in names)}', capture=True)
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


def started(conn: dict, command: str) -> int:
    if ssh(conn, command).returncode:
        raise SystemExit('the remote command did not start; see its message above')
    return 0


def cmd_setup(args: argparse.Namespace) -> int:
    work = check_work(args.work)
    command = f'bash remote_setup.sh {shlex.quote(work)} {shlex.quote(args.repo)}'
    return started(connection(args), detached(work, 'setup', command))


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
    return started(connection(args), detached(work, label, command, guard))


def cmd_tail(args: argparse.Namespace) -> int:
    w = shlex.quote(check_work(args.work))
    if args.log:
        command = f'tail -n {args.lines} {w}/logs/{check_label(args.log)}.log'
    else:
        command = (f'f=$(ls -t {w}/logs/*.log 2>/dev/null | head -n 1); if [ -z "$f" ]; then echo "no log in '
                   f'{w}/logs"; exit 3; fi; echo "== $f"; tail -n {args.lines} "$f"')
    return ssh(connection(args), command).returncode


def cmd_status(args: argparse.Namespace) -> int:
    w = shlex.quote(check_work(args.work))
    command = ('nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader; '
               f'for f in {w}/logs/*.pid; do [ -e "$f" ] || continue; p=$(cat "$f"); n=$(basename "$f" .pid); '
               'if kill -0 "$p" 2>/dev/null; then echo "$n running (pid $p)"; else echo "$n ended"; fi; done')
    return ssh(connection(args), command).returncode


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


def cmd_pull(args: argparse.Namespace) -> int:
    import kaggle_train as ktr
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists; give a new folder')
    conn, work = connection(args), check_work(args.work)
    label = args.label
    if label is None:
        done = ssh(conn, f'ls -1 {shlex.quote(work)}/runs', capture=True)
        runs = [line.strip() for line in done.stdout.splitlines() if line.strip()]
        if len(runs) != 1:
            raise SystemExit(f'{len(runs)} runs in {work}/runs ({", ".join(runs) or "none"}); give --label')
        label = runs[0]
    label = check_label(label)
    out.mkdir(parents=True)
    if rsync(conn, f'{remote(conn)}:{work}/runs/{label}/', f'{out}/').returncode:
        raise SystemExit(f'rsync of runs/{label} failed; see its message above')
    if rsync(conn, f'{remote(conn)}:{work}/logs/{label}.log', f'{out}/{label}.log').returncode:
        print(f'the log logs/{label}.log was not copied')
    code = 0
    if (out / 'adapter').is_dir():
        code = check_adapter(out / 'adapter', ktr.UPLOAD_CODE / 'sample_adapter_config.json')
    show_run(out)
    return code


def cmd_wipe(args: argparse.Namespace) -> int:
    work = check_work(args.work)
    w = shlex.quote(work)
    command = (f'if [ ! -d {w} ]; then echo "{work} is not there; nothing removed"; exit 0; fi; '
               f'for f in {w}/logs/*.pid; do [ -e "$f" ] || continue; '
               f'kill "$(cat "$f")" 2>/dev/null && echo "stopped $(basename "$f" .pid)"; done; '
               f'du -sh {w}; rm -rf -- {w} && echo removed {w}')
    return ssh(connection(args), command).returncode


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
    b = sub.add_parser('bundle', allow_abbrev=False, help='build the upload folder and bundle.json')
    b.add_argument('--train', required=True)
    b.add_argument('--heldout')
    b.add_argument('--canary', required=True)
    b.add_argument('--tokenizer', help=f'tokenizer.json that decodes the windows for the secret scan; default '
                                       f'{TOKENIZER}')
    b.add_argument('--out', required=True)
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
    t = sub.add_parser('tail', parents=[conn], allow_abbrev=False, help='last lines of the newest remote log')
    t.add_argument('--lines', type=int, default=60)
    t.add_argument('--log', help='setup or a label; default: the newest log')
    t.set_defaults(fn=cmd_tail)
    st = sub.add_parser('status', parents=[conn], allow_abbrev=False, help='the cards and which runs live')
    st.set_defaults(fn=cmd_status)
    pl = sub.add_parser('pull', parents=[conn], allow_abbrev=False, help='copy a run back and check its adapter')
    pl.add_argument('--out', required=True)
    pl.add_argument('--label', help='default: the one run on the remote machine')
    pl.set_defaults(fn=cmd_pull)
    w = sub.add_parser('wipe', parents=[conn], allow_abbrev=False, help='remove the work folder on the remote machine')
    w.set_defaults(fn=cmd_wipe)
    args, extra = ap.parse_known_args(argv)
    if extra and extra[0] == '--':
        extra = extra[1:]
    if extra and args.cmd not in ('probe', 'train'):
        ap.error(f'unrecognized arguments: {" ".join(extra)}')
    args.options = extra
    return args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
