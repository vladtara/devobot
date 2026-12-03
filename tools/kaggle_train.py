"""Push, follow and pull GPU training sessions: the kernel notebooks/traingpu/traingpu.py on Kaggle's 4 L4 cards.

  python tools/kaggle_train.py run --label L --model {e4b,31b} --mode {measure,train} --train TRAIN_JSONL \\
      [--heldout F] --canary F --estimate-minutes E --limit-minutes M [--steps N --crop N --save-every N ...] \\
      [--train-minutes T] [--session-minutes S] [--device cuda:0|auto] [--offload-table] [--kernel devobot-train-gpu]
  python tools/kaggle_train.py status --label L
  python tools/kaggle_train.py pull --label L

A run is one version of the private dataset <owner>/devobot-train-set (run.json, train.jsonl, [heldout.jsonl],
canary.jsonl, expected.json, sample_adapter_config.json) and one push of the GPU kernel, which mounts it beside
<owner>/devobot-train-code, the code, versioned apart. run.json holds every setting and the sha256 of each data file.
`run` refuses a label that already has a folder under results/train, a kernel limit outside 1.5 to 2.2 times the
estimate (the owner's rule: about twice), and a session whose cost at the limit (limit minutes x 2 / 60 quota-hours
on 4 L4 cards) passes the GPU hours `kaggle quota` reports as remaining, and, before any upload, a code dataset that
serves another train_lora.py or adapter_probe.py than this tree; no flag overrides these. It pushes only once
the dataset serves the new run.json, from a copy of the kernel whose EXPECTED_RUN_SHA256 holds that file's sha256,
with the limit as the kernel's run time (-t). `pull` takes the output of a finished session into
results/train/<label>/output and prints the verdict line, the measure rows and whether the log holds the guard line.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import kaggle_eval as ke
from adapter_gate import CANARY_SIZE, FIRST_REQUEST
from train_lora import DEFAULTS, MAX_MEMORY_GB

ROOT = ke.ROOT
KERNEL_DIR = ROOT / 'notebooks' / 'traingpu'
CODE_FILE = 'traingpu.py'
RUNS_DIR = ROOT / 'results' / 'train'
DATASET_NAME = 'devobot-train-set'
DATASET = f'{ke.OWNER}/{DATASET_NAME}'
DEFAULT_KERNEL = 'devobot-train-gpu'
# expected.json and sample_adapter_config.json, as the rehearsal's code dataset holds them.
UPLOAD_CODE = Path('/home/kreng/data/train/upload-code')
SIDE_FILES = ('expected.json', 'sample_adapter_config.json')
MODELS = {'e4b': 'gemma-4-e4b-it-qat-w4a16-ct', '31b': 'gemma-4-31b-it-qat-w4a16-ct'}
# Measured on 2026-11-10: a 4 L4 session raises the used GPU hours by about 2 per wall-clock hour.
QUOTA_PER_HOUR = 2
LIMIT_RATIO = (1.5, 2.2)
# The settings of tl.train that run.json carries; base_name is the model's, and the kernel keeps time itself.
SETTINGS = ('lr', 'epochs', 'accum', 'warmup', 'max_token_passes', 'steps', 'chunk', 'crop', 'save_every', 'seed')
SESSION_MARGIN_MINUTES = 2
# The kernel stops before its install when the code dataset holds other versions of these than this tree, and
# `run` refuses before the upload when the code dataset serves other versions.
CODE_CHECKED = ('train_lora.py', 'adapter_probe.py')
CODE_DATASET = f'{ke.OWNER}/devobot-train-code'
GUARD_TEXT = 'the mounted run.json is the pushed one'


def slug(name: str) -> str:
    return f'{ke.OWNER}/{name}'


def check_label(label: str) -> str:
    # A label names a folder under results/train/, so it must not climb out of it.
    if not ke.LABEL_PATTERN.fullmatch(label):
        raise SystemExit(f'label {label!r}: use letters, digits, dot, underscore, hyphen')
    return label


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: str, what: str) -> list[dict]:
    try:
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    except (OSError, ValueError) as e:
        raise SystemExit(f'{what} {path}: unreadable: {e}')
    if not rows or not all(isinstance(r, dict) and isinstance(r.get('input_ids'), list) for r in rows):
        raise SystemExit(f'{what} {path}: expected JSON lines, each with input_ids')
    return rows


def check_windows(path: str, what: str) -> None:
    rows = read_rows(path, what)
    bad = [i for i, r in enumerate(rows) if not isinstance(r.get('spans'), list)]
    if bad:
        raise SystemExit(f'{what} {path}: rows {bad[:5]} have no spans')


def check_canary(path: str) -> None:
    """The canary prompts of train_render.py prompts: adapter_gate.py g3 refuses any other canary, so a session
    without them would spend quota on a reading no gate can use."""
    names = [r.get('name') for r in read_rows(path, '--canary')]
    if len(names) != CANARY_SIZE or names.count(FIRST_REQUEST) != 1:
        raise SystemExit(f'--canary {path}: {len(names)} prompts named {names}; a canary is {CANARY_SIZE} prompts, one '
                         f'of them {FIRST_REQUEST} (train_render.py prompts --request)')


def check_minutes(args: argparse.Namespace) -> None:
    estimate, limit = args.estimate_minutes, args.limit_minutes
    if estimate <= 0 or not LIMIT_RATIO[0] * estimate <= limit <= LIMIT_RATIO[1] * estimate:
        raise SystemExit(f'--limit-minutes {limit:g} is {limit / estimate if estimate > 0 else float("inf"):.2f} '
                         f'times --estimate-minutes {estimate:g}; the limit must be {LIMIT_RATIO[0]:g} to '
                         f'{LIMIT_RATIO[1]:g} times the estimate')
    if not 0 < args.session_minutes < limit:
        raise SystemExit(f'--session-minutes {args.session_minutes:g} must be above 0 and below the limit {limit:g}')
    if args.mode == 'train' and not 0 < args.train_minutes < args.session_minutes:
        raise SystemExit(f'--train-minutes {args.train_minutes:g} must be above 0 and below --session-minutes '
                         f'{args.session_minutes:g}')


def check_device(model: str, device: str, offload_table: bool = False) -> None:
    if model == '31b' and device != 'auto':
        raise SystemExit('31b takes about 62 GB in bf16 and one L4 card holds 22.5 GB: use --device auto')
    if model == 'e4b' and device == 'auto':
        raise SystemExit('e4b shares keys and values between layers, which train_lora.py cannot spread over cards; it '
                         'fits one card: use --device cuda:0')
    if offload_table and (model, device) != ('e4b', 'cuda:0'):
        raise SystemExit('--offload-table moves the per-layer table of a small model off its one card: only with '
                         '--model e4b --device cuda:0')


def check_kernel_free(kernel: str) -> None:
    """ke.check_kernel_free, except that Kaggle may answer 404 Not Found for a name never pushed (seen on
    devobot-train-gpu2), which counts as free too."""
    res = ke.kaggle('kernels', 'status', kernel, check=False, capture=True)
    text = res.stdout + res.stderr
    status = ke.kernel_status(text)
    if not ke.push_allowed(status):
        raise SystemExit(f'{kernel} is {status}, not finished; wait for it')
    lower = text.lower()
    never_pushed = ('cannot access kernel' in lower or ('404' in lower and 'not found' in lower)
                    or 'the resource was not found' in lower)
    if status is None and not never_pushed:
        raise SystemExit(f'could not read the status of {kernel}: {text.strip()[:200]}')


def parse_quota(text: str) -> tuple[float, float, float]:
    """Used, remaining and total GPU hours from the GPU row of `kaggle quota`."""
    for line in text.splitlines():
        parts = line.split()
        if parts[:1] == ['GPU'] and len(parts) >= 4:
            try:
                used, remaining, total = (float(p.rstrip('h')) for p in parts[1:4])
            except ValueError:
                break
            return used, remaining, total
    raise SystemExit(f'kaggle quota printed no GPU row of used, remaining and total hours; nothing pushed: '
                     f'{text.strip()[:200]!r}')


def check_quota(limit_minutes: float, estimate_minutes: float) -> dict:
    res = ke.kaggle('quota', check=False, capture=True)
    used, remaining, total = parse_quota(res.stdout + res.stderr)
    cost = limit_minutes * QUOTA_PER_HOUR / 60
    print(f'GPU quota: {remaining:.2f} of {total:.2f} hours left ({used:.2f} used); estimate {estimate_minutes:g} '
          f'minutes; limit {limit_minutes:g} minutes, which costs {cost:.2f} quota-hours at most')
    if cost > remaining:
        raise SystemExit(f'the limit of {limit_minutes:g} minutes costs {cost:.2f} quota-hours and {remaining:.2f} are '
                         'left; nothing pushed')
    return {'used': used, 'remaining': remaining, 'total': total, 'cost_at_limit': round(cost, 3)}


def run_config(args: argparse.Namespace, files: dict[str, str]) -> dict:
    model = MODELS[args.model]
    return {'label': args.label, 'model': model, 'base_name': f'google/{model}', 'mode': args.mode,
            'device': args.device, 'offload_table': args.offload_table, 'max_memory_gb': args.max_memory_gb,
            'rank': args.rank, 'alpha': args.alpha,
            **{k: getattr(args, k) for k in SETTINGS},
            'measure_lengths': [int(x) for x in args.measure_lengths.split(',')],
            'train_minutes': args.train_minutes if args.mode == 'train' else 0,
            'session_minutes': args.session_minutes, 'estimate_minutes': args.estimate_minutes,
            'limit_minutes': args.limit_minutes, 'files': files, 'code_sha256': code_hashes()}


def code_hashes() -> dict[str, str]:
    return {name: sha256(ROOT / 'tools' / name) for name in CODE_CHECKED}


def served_sha256(folder: Path, name: str) -> str:
    """The sha256 of NAME as `datasets download -f` left it in FOLDER: the file itself, or the member of the zip the
    server wraps large files in; 'missing' when neither holds it."""
    if (folder / name).is_file():
        return sha256(folder / name)
    try:
        with zipfile.ZipFile(folder / f'{name}.zip') as archive:
            return hashlib.sha256(archive.read(name)).hexdigest()
    except (OSError, KeyError, zipfile.BadZipFile):
        return 'missing'


def check_code_served() -> None:
    """The kernel refuses a stale code dataset only once the GPU session has started and is paid for; this refuses
    it before anything is uploaded, so the label stays free for the retry."""
    stale = []
    for name, want in code_hashes().items():
        with tempfile.TemporaryDirectory(prefix='served-code-') as tmp:
            ke.kaggle('datasets', 'download', CODE_DATASET, '-f', name, '-p', tmp, '--force', '--unzip', check=False,
                      capture=True)
            got = served_sha256(Path(tmp), name)
        if got != want:
            stale.append(f'{name} {got[:12]} (this tree {want[:12]})')
    if stale:
        raise SystemExit(f'{CODE_DATASET} serves other code than this tree: {"; ".join(stale)}. Version it from '
                         f'tools/ and wait until it serves the new files; nothing pushed')
    print(f'{CODE_DATASET} serves this tree\'s {" and ".join(CODE_CHECKED)}')


def prepare_kernel(dest: Path, name: str, run_sha: str) -> Path:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    source = KERNEL_DIR / CODE_FILE
    (dest / CODE_FILE).write_text(ke.stamp_run_sha(source.read_text(), run_sha, source))
    base = json.loads((KERNEL_DIR / 'kernel-metadata.json').read_text())
    meta = ke.named_kernel_metadata(base, ke.OWNER, name)
    (dest / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dest


def cmd_run(args: argparse.Namespace) -> None:
    label = check_label(args.label)
    name = ke.validate_kernel_name(args.kernel)
    ke.check_run_sha_line((KERNEL_DIR / CODE_FILE).read_text(), KERNEL_DIR / CODE_FILE)
    run_dir = RUNS_DIR / label
    if run_dir.exists():
        raise SystemExit(f'{run_dir} exists; choose a new label')
    if args.session_minutes is None:
        args.session_minutes = args.limit_minutes - SESSION_MARGIN_MINUTES
    check_device(args.model, args.device, args.offload_table)
    check_minutes(args)
    try:
        lengths = [int(x) for x in args.measure_lengths.split(',')]
    except ValueError:
        lengths = []
    if not lengths or min(lengths) <= 0:
        raise SystemExit(f'--measure-lengths {args.measure_lengths!r}: expected positive token counts, comma separated')
    check_windows(args.train, '--train')
    if args.heldout:
        check_windows(args.heldout, '--heldout')
    check_canary(args.canary)
    missing = [str(UPLOAD_CODE / f) for f in SIDE_FILES if not (UPLOAD_CODE / f).is_file()]
    if missing:
        raise SystemExit(f'missing: {", ".join(missing)}')
    quota = check_quota(args.limit_minutes, args.estimate_minutes)
    check_kernel_free(slug(name))
    check_code_served()

    upload = run_dir / 'upload'
    upload.mkdir(parents=True)
    sources = {'train.jsonl': args.train, 'canary.jsonl': args.canary,
               **({'heldout.jsonl': args.heldout} if args.heldout else {}),
               **{f: UPLOAD_CODE / f for f in SIDE_FILES}}
    for target, source in sources.items():
        shutil.copyfile(source, upload / target)
    run_cfg = run_config(args, {target: sha256(upload / target) for target in sorted(sources)})
    run_json = json.dumps(run_cfg, indent=1)
    (upload / 'run.json').write_text(run_json)
    (upload / 'dataset-metadata.json').write_text(json.dumps(
        {'title': DATASET_NAME, 'id': DATASET, 'licenses': [{'name': 'CC0-1.0'}]}, indent=1))
    (run_dir / 'run.json').write_text(run_json)
    (run_dir / 'quota.json').write_text(json.dumps(quota) + '\n')
    print(f'run config: {run_json}')
    if ke.dataset_exists(DATASET):
        ke.kaggle('datasets', 'version', '-p', str(upload), '-m', label, '--dir-mode', 'zip')
    else:
        ke.kaggle('datasets', 'create', '-p', str(upload), '--dir-mode', 'zip')
    ke.wait_dataset_ready(dataset=DATASET)
    ke.wait_dataset_serves(run_json, dataset=DATASET)
    kernel_dir = prepare_kernel(run_dir / 'kernel', name, sha256(upload / 'run.json'))
    push = ['kernels', 'push', '-p', str(kernel_dir), '-t', str(int(args.limit_minutes * 60))]
    if ke.ACCELERATOR:
        push += ['--accelerator', ke.ACCELERATOR]
    ke.kaggle(*push)
    (run_dir / 'kernel.txt').write_text(name)
    (run_dir / 'pushed_at.txt').write_text(time.strftime('%Y-%m-%dT%H:%M:%S'))
    print(f'pushed {slug(name)}; check with: python tools/kaggle_train.py status --label {label}')


def recorded_slug(label: str) -> str:
    name = ke.recorded_kernel(label, RUNS_DIR)
    if not name:
        raise SystemExit(f'{label} has no kernel.txt; it was never pushed')
    return slug(ke.validate_kernel_name(name))


def cmd_status(args: argparse.Namespace) -> None:
    ke.kaggle('kernels', 'status', recorded_slug(check_label(args.label)), check=False)


def show_output(out: Path) -> None:
    """The verdict line, the measure rows and whether the log holds the stale mount guard's pass line."""
    try:
        record = json.loads((out / 'traingpu.json').read_text())
    except (OSError, ValueError):
        record = {}
    print(record.get('verdict') or 'no verdict in traingpu.json; read the log')
    for row in record.get('measure') or []:
        if 'error' in row:
            print(f'  measure {row["length"]:6d}  error {row["error"]}')
        else:
            print(f'  measure {row["length"]:6d}  {row["seconds"]:8.2f} s  {row["tokens_per_s"]:9.1f} tokens/s  '
                  f'peak {row["peak_gb"]} GB  cards {row.get("peak_gb_cards", [row["peak_gb"]])}')
    logs = sorted(out.glob('*.log'))
    held = any(GUARD_TEXT in log.read_text(errors='replace') for log in logs)
    print(f'guard line in the log: {"yes" if held else "no"} ({", ".join(p.name for p in logs) or "no log"})')


def cmd_pull(args: argparse.Namespace) -> None:
    label = check_label(args.label)
    kernel = recorded_slug(label)
    res = ke.kaggle('kernels', 'status', kernel, check=False, capture=True)
    status = ke.kernel_status(res.stdout + res.stderr)
    if status not in ke.FREE_STATUSES:
        raise SystemExit(f'{kernel} is {status or "of unknown status"}, not finished; nothing pulled')
    run_dir = RUNS_DIR / label
    pushed = sha256(run_dir / 'run.json')
    staging = Path(tempfile.mkdtemp(prefix='pull-', dir=run_dir))
    try:
        ke.kaggle('kernels', 'output', kernel, '-p', str(staging))
        try:
            found = json.loads((staging / 'traingpu.json').read_text()).get('run_sha256_expected')
        except (OSError, ValueError, AttributeError):
            found = None
            print('the output has no traingpu.json; the session stopped before its first record')
        if found is not None and found != pushed:
            raise SystemExit(f'{kernel} holds the output of a push with run.json sha256 {str(found)[:12]}, not '
                             f'{pushed[:12]} of {label}; nothing moved')
        ke.move_into(staging, run_dir / 'output')
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    print(f'{kernel} {status}: output in {run_dir / "output"}')
    show_output(run_dir / 'output')


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run', help='upload the run set, then push the GPU kernel with the limit as its run time')
    r.add_argument('--label', required=True)
    r.add_argument('--model', choices=sorted(MODELS), required=True)
    r.add_argument('--mode', choices=('measure', 'train'), required=True,
                   help='measure skips the training; both measure, export and run the canary')
    r.add_argument('--train', required=True, help='rendered training windows (train_render.py), JSON lines')
    r.add_argument('--heldout', help='held-out windows; their loss is read with the adapter off and on')
    r.add_argument('--canary', required=True, help='canary prompts of train_render.py prompts (5, one first_request)')
    r.add_argument('--estimate-minutes', type=float, required=True)
    r.add_argument('--limit-minutes', type=float, required=True,
                   help=f'kernel run time, {LIMIT_RATIO[0]:g} to {LIMIT_RATIO[1]:g} times the estimate')
    r.add_argument('--train-minutes', type=float, default=0.0,
                   help='mode train: no step starts that would end past this many minutes of training')
    r.add_argument('--session-minutes', type=float,
                   help=f'no stage starts past this minute of the session (default: limit - {SESSION_MARGIN_MINUTES})')
    r.add_argument('--device', choices=('cuda:0', 'auto'), default='cuda:0',
                   help='auto spreads the model over the four cards (31b)')
    r.add_argument('--offload-table', action='store_true',
                   help='e4b on cuda:0: keep the per-layer token table and the towers on the second card')
    r.add_argument('--max-memory-gb', type=float, default=MAX_MEMORY_GB, help='weights per card with --device auto')
    r.add_argument('--measure-lengths', default='2048,8192,16384',
                   help='token counts of the measure stage; a length above the longest window is cut from the join')
    r.add_argument('--rank', type=int, default=16)
    r.add_argument('--alpha', type=int, default=16)
    r.add_argument('--lr', type=float, default=DEFAULTS['lr'])
    r.add_argument('--epochs', type=int, default=DEFAULTS['epochs'])
    r.add_argument('--accum', type=int, default=DEFAULTS['accum'])
    r.add_argument('--warmup', type=float, default=DEFAULTS['warmup'], help='share of the planned steps')
    r.add_argument('--max-token-passes', type=float, default=DEFAULTS['max_token_passes'])
    r.add_argument('--steps', type=int, default=DEFAULTS['steps'])
    r.add_argument('--chunk', type=int, default=DEFAULTS['chunk'])
    r.add_argument('--crop', type=int, default=DEFAULTS['crop'], help='keep the last N tokens of each window')
    r.add_argument('--save-every', type=int, default=DEFAULTS['save_every'])
    r.add_argument('--seed', type=int, default=DEFAULTS['seed'])
    r.add_argument('--kernel', default=DEFAULT_KERNEL)
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser('status')
    s.add_argument('--label', required=True)
    s.set_defaults(fn=cmd_status)
    p = sub.add_parser('pull', help='download the output of a finished session into results/train/<label>/output')
    p.add_argument('--label', required=True)
    p.set_defaults(fn=cmd_pull)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
