"""Drive dev-set evaluations on Kaggle L4x4 from the command line.

A run = one version of the private dataset <owner>/devobot-runs holding
submission.zip and run.json, plus one push of the devobot-eval kernel that
reads them. Results come back with `pull`.

  python tools/kaggle_eval.py run --label v0-dev40 --tasks data/dev40.txt --concurrency 3
  python tools/kaggle_eval.py status
  python tools/kaggle_eval.py pull --label v0-dev40

`--kernel NAME` runs under another kernel name so two runs can be in flight.
`run` refuses to push over a kernel that is running or queued, or to reuse a label
that already has output, unless --force. A kernel keeps only its latest run, so
`pull` downloads next to the label's output/, and moves the files in only when
the kernel is COMPLETE and its run_meta.json carries the label (--force skips both).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNEL_DIR = ROOT / 'notebooks' / 'eval'
RUNS_DIR = ROOT / 'results' / 'kaggle'
OWNER = os.environ.get('KAGGLE_OWNER', 'surtrootsurtroot')
DATASET = f'{OWNER}/devobot-runs'
DEFAULT_KERNEL = 'devobot-eval'
ACCELERATOR = os.environ.get('KAGGLE_ACCELERATOR', 'NvidiaL4')


def validate_kernel_name(name: str) -> str:
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]*', name):
        raise SystemExit(f'invalid kernel name {name!r}: use lowercase letters, digits and hyphens')
    return name


def named_kernel_metadata(base: dict, owner: str, name: str) -> dict:
    return {**base, 'id': f'{owner}/{name}', 'title': name}


def prepare_named_kernel(src: Path, dest: Path, owner: str, name: str) -> Path:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    shutil.copy(src / 'eval.py', dest / 'eval.py')
    base = json.loads((src / 'kernel-metadata.json').read_text())
    (dest / 'kernel-metadata.json').write_text(
        json.dumps(named_kernel_metadata(base, owner, name), indent=2) + '\n')
    return dest


def kernel_status(text: str) -> str | None:
    m = re.search(r'has status "(?:KernelWorkerStatus\.)?([A-Z_]+)"', text)
    return m.group(1) if m else None


# Terminal states of KernelWorkerStatus (kagglesdk/kernels/types/kernels_enums.py:31). Anything
# else, including a name this list does not know, may still be going and blocks the push.
FREE_STATUSES = ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED')


def push_allowed(status: str | None) -> bool:
    return status is None or status in FREE_STATUSES


def recorded_kernel(label: str, runs_dir: Path) -> str | None:
    f = runs_dir / label / 'kernel.txt'
    return f.read_text().strip() if f.exists() else None


def resolve_kernel(label: str | None, kernel: str | None, runs_dir: Path) -> str:
    if kernel:
        return kernel
    return (recorded_kernel(label, runs_dir) if label else None) or DEFAULT_KERNEL


def kaggle(*args: str, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    cmd = ['kaggle', *args]
    print('$', ' '.join(cmd))
    return subprocess.run(cmd, check=check, text=True, capture_output=capture)


def dataset_exists() -> bool:
    res = kaggle('datasets', 'status', DATASET, check=False, capture=True)
    return res.returncode == 0 and 'not found' not in (res.stdout + res.stderr).lower()


def wait_dataset_ready(timeout: int = 900) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        res = kaggle('datasets', 'status', DATASET, check=False, capture=True)
        text = (res.stdout + res.stderr).strip().lower()
        if 'ready' in text:
            return
        print(f'dataset status: {text[:80]} ... waiting')
        time.sleep(20)
    raise SystemExit('dataset version did not become ready in time')


def check_kernel_free(slug: str) -> None:
    res = kaggle('kernels', 'status', slug, check=False, capture=True)
    text = res.stdout + res.stderr
    status = kernel_status(text)
    if not push_allowed(status):
        raise SystemExit(f'{slug} is {status}, not finished; wait for it or pass --force')
    # A kernel that was never pushed is reported as an access error, which counts as free.
    if status is None and 'cannot access kernel' not in text.lower():
        raise SystemExit(f'could not read the status of {slug}: {text.strip()[:200]}')


def cmd_run(args: argparse.Namespace) -> None:
    label = args.label
    name = validate_kernel_name(args.kernel)
    slug = f'{OWNER}/{name}'
    run_dir = RUNS_DIR / label
    if (run_dir / 'output').exists() and not args.force:
        raise SystemExit(f'{label} already has output/ from an earlier run; choose a new label or pass --force')
    if not args.force:
        check_kernel_free(slug)
    upload = run_dir / 'upload'
    if upload.exists():
        shutil.rmtree(upload)
    upload.mkdir(parents=True)
    shutil.copy(args.submission, upload / 'submission.zip')

    run_cfg: dict = {'label': label, 'concurrency': args.concurrency}
    if args.tasks:
        ids = [l.strip() for l in Path(args.tasks).read_text().splitlines() if l.strip()]
        run_cfg['task_ids'] = ids
    elif args.repo:
        run_cfg['repos'] = args.repo
    else:
        run_cfg['task_ids'] = 'all'
    if args.limit:
        run_cfg['limit'] = args.limit
    for k in ('max_time_minutes', 'max_tool_calls', 'max_turns', 'timeout_seconds'):
        v = getattr(args, k)
        if v is not None:
            run_cfg[k] = v
    (upload / 'run.json').write_text(json.dumps(run_cfg, indent=1))
    (upload / 'dataset-metadata.json').write_text(json.dumps({
        'title': 'devobot-runs', 'id': DATASET, 'licenses': [{'name': 'CC0-1.0'}],
    }, indent=1))
    (run_dir / 'run.json').write_text(json.dumps(run_cfg, indent=1))
    print(f'run config: {run_cfg}')

    if dataset_exists():
        kaggle('datasets', 'version', '-p', str(upload), '-m', label, '--dir-mode', 'zip')
    else:
        kaggle('datasets', 'create', '-p', str(upload), '--dir-mode', 'zip')
    wait_dataset_ready()

    kernel_dir = KERNEL_DIR
    if name != DEFAULT_KERNEL:
        kernel_dir = prepare_named_kernel(KERNEL_DIR, run_dir / 'kernel', OWNER, name)
    push = ['kernels', 'push', '-p', str(kernel_dir)]
    if ACCELERATOR:
        push += ['--accelerator', ACCELERATOR]
    if args.timeout_hours:
        push += ['-t', str(int(args.timeout_hours * 3600))]
    # Until this push succeeds the label has no kernel, rather than one that holds another run.
    (run_dir / 'kernel.txt').unlink(missing_ok=True)
    kaggle(*push)
    (run_dir / 'kernel.txt').write_text(name)
    (run_dir / 'pushed_at.txt').write_text(time.strftime('%Y-%m-%dT%H:%M:%S'))
    print(f'pushed {slug}; check with: python tools/kaggle_eval.py status --label {label}')


def cmd_status(args: argparse.Namespace) -> None:
    name = resolve_kernel(args.label, args.kernel, RUNS_DIR)
    kaggle('kernels', 'status', f'{OWNER}/{validate_kernel_name(name)}', check=False)


def read_label(results: Path) -> str | None:
    try:
        meta = json.loads((results / 'run_meta.json').read_text())
    except (OSError, ValueError):
        return None
    return meta.get('label') if isinstance(meta, dict) else None


def move_into(staging: Path, out: Path) -> None:
    """Replace each entry of out/ that the download also has; keep the rest, such as report.json."""
    out.mkdir(parents=True, exist_ok=True)
    for item in staging.iterdir():
        target = out / item.name
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        elif target.exists() or target.is_symlink():
            target.unlink()
        shutil.move(str(item), str(target))


def cmd_pull(args: argparse.Namespace) -> None:
    recorded = recorded_kernel(args.label, RUNS_DIR)
    name = validate_kernel_name(resolve_kernel(args.label, args.kernel, RUNS_DIR))
    if args.kernel and recorded and args.kernel != recorded:
        print(f'warning: {args.label} was pushed to kernel {recorded}, not {args.kernel}')
    slug = f'{OWNER}/{name}'
    if not args.force:
        res = kaggle('kernels', 'status', slug, check=False, capture=True)
        status = kernel_status(res.stdout + res.stderr)
        if status != 'COMPLETE':
            raise SystemExit(f'{slug} is {status or "of unknown status"}, not COMPLETE; nothing pulled '
                             '(pass --force to pull anyway)')
    label_dir = RUNS_DIR / args.label
    label_dir.mkdir(parents=True, exist_ok=True)
    out = label_dir / 'output'
    staging = Path(tempfile.mkdtemp(prefix='pull-', dir=label_dir))
    try:
        kaggle('kernels', 'output', slug, '-p', str(staging))
        tar = staging / 'results.tar.gz'
        if tar.exists():
            subprocess.run(['tar', 'xzf', str(tar), '-C', str(staging)], check=True)
        found = read_label(staging / 'results')
        if found != args.label and not args.force:
            held = f'the output of {found}' if found else 'output with no run_meta.json label'
            raise SystemExit(f'{slug} holds {held}, not {args.label}; nothing moved into {out} '
                             '(pass --force to take it anyway)')
        move_into(staging, out)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    meta = out / 'results' / 'run_meta.json'
    if meta.exists():
        m = json.loads(meta.read_text())
        print(f"\n{m['label']}: resolved {m['resolved']}/{m['tasks']}  "
              f"vllm startup {m['vllm_startup_s']}s  eval wall {m['eval_wall_s']}s")
        for r in m['per_task']:
            flag = 'OK ' if r['resolved'] else '-- '
            print(f"  {flag}{r['id']:16s} {r['duration_s']:6.0f}s calls={r['tool_calls']} patch={r['patch_chars']} {r['error'][:60]}")
    else:
        print('no run_meta.json in output; check the kernel log')
        log = out / f'{name}.log'
        if log.exists():
            print(log.read_text()[-3000:])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--label', required=True)
    r.add_argument('--submission', default='submission.zip')
    r.add_argument('--tasks', help='file with one instance_id per line')
    r.add_argument('--repo', action='append')
    r.add_argument('--limit', type=int)
    r.add_argument('--concurrency', type=int, default=1)
    r.add_argument('--max-time-minutes', type=float)
    r.add_argument('--max-tool-calls', type=int)
    r.add_argument('--max-turns', type=int)
    r.add_argument('--timeout-seconds', type=int)
    r.add_argument('--timeout-hours', type=float, help='kernel run limit')
    r.add_argument('--kernel', default=DEFAULT_KERNEL, help='kernel name (default: %(default)s)')
    r.add_argument('--force', action='store_true',
                   help='push even if the kernel is running or queued, or the label already has output')
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser('status')
    s.add_argument('--label', help='status of the kernel that ran this label')
    s.add_argument('--kernel', help=f'kernel name (default: {DEFAULT_KERNEL})')
    s.set_defaults(fn=cmd_status)
    p = sub.add_parser('pull')
    p.add_argument('--label', required=True)
    p.add_argument('--kernel', help='kernel name (default: the one recorded for the label)')
    p.add_argument('--force', action='store_true',
                   help='pull even if the kernel is not COMPLETE or its output names another label')
    p.set_defaults(fn=cmd_pull)
    args = ap.parse_args()
    args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
