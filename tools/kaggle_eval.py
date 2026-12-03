"""Drive dev-set evaluations on Kaggle L4x4 from the command line.

A run = one version of the private dataset <owner>/devobot-runs holding
submission.zip and run.json, plus one push of the devobot-eval kernel that
reads them. Results come back with `pull`.

  python tools/kaggle_eval.py run --label v0-dev40 --tasks data/dev40.txt --concurrency 3
  python tools/kaggle_eval.py status
  python tools/kaggle_eval.py pull --label v0-dev40

`--and LABEL=ZIP[,tasks=FILE,concurrency=N,max-time-minutes=X]` (repeatable) adds more runs to the
same kernel session, which starts the model server once. Tasks, concurrency and budgets are the first
run's unless given. Every label gets its own results/kaggle/<label>/, and `pull` of any label of the
session places all of their outputs.

`--kernel NAME` runs under another kernel name so two runs can be in flight.
`--source fresh-pr --arm plain --tasks FILE` runs on the fresh dev set from other repositories: every
task id of the session must be in the arm's sound list, and the kernel also mounts <owner>/devobot-fresh.
`run` refuses to push over a kernel that is running or queued, or to reuse a label
that already has output, unless --force. A kernel keeps only its latest run, so
`pull` downloads next to the label's output/, and moves the files in only when
the kernel is COMPLETE and its run_meta.json carries the label (--force skips both).
Every push goes out from a copy of notebooks/eval under results/kaggle/<label>/kernel, whose line
EXPECTED_RUN_SHA256 = '' holds the sha256 of the uploaded run.json; the kernel refuses a mount that differs.
`--canary FILE` takes the canary prompts that tools/train_render.py prompts writes (5, one of them first_request)
and uploads their request bodies, without token ids, as canary.json; run.json then names its sha256 and the
kernel's probe sends each body to the base and every adapter (gate G3).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from adapter_gate import CANARY_SIZE, FIRST_REQUEST
from devset_kernel import FRESH_TASK_FILES

ROOT = Path(__file__).resolve().parent.parent
KERNEL_DIR = ROOT / 'notebooks' / 'eval'
RUNS_DIR = ROOT / 'results' / 'kaggle'
OWNER = os.environ.get('KAGGLE_OWNER', 'surtrootsurtroot')
DATASET = f'{OWNER}/devobot-runs'
DEFAULT_KERNEL = 'devobot-eval'
FRESH_DATASET = f'{OWNER}/devobot-fresh'
FRESH_LISTS = ROOT / 'data' / 'fresh'
ACCELERATOR = os.environ.get('KAGGLE_ACCELERATOR', 'NvidiaL4')
# The same pattern eval.py applies, because a label becomes a directory name there too.
LABEL_PATTERN = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*')
# Keys of --and: the option name, the run.json key and how to read the value.
AND_OVERRIDES = {
    'concurrency': ('concurrency', int),
    'max-time-minutes': ('max_time_minutes', float),
    'max-tool-calls': ('max_tool_calls', int),
    'max-turns': ('max_turns', int),
    'timeout-seconds': ('timeout_seconds', int),
}
# The kernel's guard against a stale mount compares the mounted run.json with the hash a push writes here.
RUN_SHA_LINE = "EXPECTED_RUN_SHA256 = ''"


def validate_kernel_name(name: str) -> str:
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]*', name):
        raise SystemExit(f'invalid kernel name {name!r}: use lowercase letters, digits and hyphens')
    return name


def named_kernel_metadata(base: dict, owner: str, name: str) -> dict:
    return {**base, 'id': f'{owner}/{name}', 'title': name}


def check_run_sha_line(text: str, where: Path) -> None:
    count = text.split('\n').count(RUN_SHA_LINE)
    if count != 1:
        raise SystemExit(f'{where} holds the line {RUN_SHA_LINE!r} {count} times, expected once; nothing pushed')


def stamp_run_sha(text: str, run_sha: str, where: Path) -> str:
    """The kernel text with the sha256 of its run.json in the guard line."""
    check_run_sha_line(text, where)
    lines = text.split('\n')
    lines[lines.index(RUN_SHA_LINE)] = f"EXPECTED_RUN_SHA256 = '{run_sha}'"
    return '\n'.join(lines)


def prepare_named_kernel(src: Path, dest: Path, owner: str, name: str, extra_datasets: tuple[str, ...] = (),
                         run_sha: str | None = None) -> Path:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    if run_sha is None:
        shutil.copy(src / 'eval.py', dest / 'eval.py')
    else:
        (dest / 'eval.py').write_text(stamp_run_sha((src / 'eval.py').read_text(), run_sha, src / 'eval.py'))
    base = json.loads((src / 'kernel-metadata.json').read_text())
    meta = named_kernel_metadata(base, owner, name)
    if extra_datasets:
        meta['dataset_sources'] = [*meta['dataset_sources'], *extra_datasets]
    (dest / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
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


def read_task_ids(path: str) -> list[str]:
    return [l.strip() for l in Path(path).read_text().splitlines() if l.strip()]


def parse_and(spec: str) -> tuple[dict, Path]:
    """One --and value: the run.json entry (zip name filled in later) and the zip to upload."""
    head, *options = spec.split(',')
    label, sep, zip_path = head.partition('=')
    if not sep or not LABEL_PATTERN.fullmatch(label) or not zip_path:
        raise SystemExit(f'--and {spec!r}: expected LABEL=ZIP with a label of letters, digits, dot, underscore, hyphen')
    if not Path(zip_path).is_file():
        raise SystemExit(f'--and {spec!r}: {zip_path} is not a file')
    entry: dict = {'label': label, 'submission': f'submission-{label}.zip'}
    seen = set()
    for option in options:
        key, sep, value = option.partition('=')
        if not sep or key in seen or (key != 'tasks' and key not in AND_OVERRIDES):
            raise SystemExit(f'--and {spec!r}: unknown, repeated or valueless option {option!r}; '
                             f'allowed: tasks, {", ".join(AND_OVERRIDES)}')
        seen.add(key)
        try:
            if key == 'tasks':
                entry['task_ids'] = read_task_ids(value)
                # An empty list would make the kernel run every task.
                if not entry['task_ids']:
                    raise ValueError(f'{value} has no task ids')
            else:
                name, kind = AND_OVERRIDES[key]
                entry[name] = kind(value)
        except (OSError, ValueError) as e:
            raise SystemExit(f'--and {spec!r}: bad value for {key}: {e}')
    return entry, Path(zip_path)


def zip_model(path: Path) -> str:
    """The one model a submission zip declares, read the way tools/pack.py does."""
    from adk_submission import discover_declared_models

    if not zipfile.is_zipfile(path):
        raise SystemExit(f'{path} is not a zip file')
    with tempfile.TemporaryDirectory(prefix='zipmodel-') as tmp:
        with zipfile.ZipFile(path) as zf:
            zf.extractall(tmp)
        try:
            models = discover_declared_models(Path(tmp))
        except Exception as e:
            raise SystemExit(f'{path}: cannot read the declared model: {e}')
    if len(models) != 1:
        raise SystemExit(f'{path} declares {len(models)} models, expected one: {sorted(models)}')
    return next(iter(models))


def canary_bodies(path: str) -> list[dict]:
    """The rows of canary.json from the prompts file of train_render.py (JSON lines, or one JSON list): name and
    request body of each prompt, without its token ids."""
    try:
        text = Path(path).read_text()
        if text.lstrip().startswith('['):
            rows = json.loads(text)
        else:
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    except (OSError, ValueError) as e:
        raise SystemExit(f'--canary {path}: unreadable: {e}')
    bad = [i for i, row in enumerate(rows) if not isinstance(row, dict) or not isinstance(row.get('body'), dict)
           or not isinstance(row['body'].get('messages'), list)]
    if not rows or bad:
        raise SystemExit(f'--canary {path}: expected rows with a request body that holds messages; '
                         f'{"no rows" if not rows else f"rows {bad[:5]} have none"}')
    names = [row.get('name') for row in rows]
    # g3 refuses any other canary, so pushing one would spend a session for no reading.
    if len(rows) != CANARY_SIZE or names.count(FIRST_REQUEST) != 1:
        raise SystemExit(f'--canary {path}: {len(rows)} prompts named {names}; a canary is {CANARY_SIZE} prompts, one '
                         f'of them {FIRST_REQUEST} (train_render.py prompts --request)')
    return [{'name': row.get('name'), 'body': row['body']} for row in rows]


def check_session_zips(zips: list[Path]) -> None:
    models = {str(z): zip_model(z) for z in zips}
    if len(set(models.values())) != 1:
        raise SystemExit(f'the zips declare different models, a session has one model server: {models}')


def kaggle(*args: str, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    cmd = ['kaggle', *args]
    print('$', ' '.join(cmd))
    return subprocess.run(cmd, check=check, text=True, capture_output=capture)


def dataset_exists(dataset: str = DATASET) -> bool:
    res = kaggle('datasets', 'status', dataset, check=False, capture=True)
    return res.returncode == 0 and 'not found' not in (res.stdout + res.stderr).lower()


def wait_dataset_ready(timeout: int = 900, dataset: str = DATASET) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        res = kaggle('datasets', 'status', dataset, check=False, capture=True)
        text = (res.stdout + res.stderr).strip().lower()
        if 'ready' in text:
            return
        print(f'dataset status: {text[:80]} ... waiting')
        time.sleep(20)
    raise SystemExit('dataset version did not become ready in time')


def wait_dataset_serves(run_json: str, timeout: int = 900, pause: int = 15, dataset: str = DATASET) -> None:
    """Waits until the dataset serves this run.json.

    A kernel mounts the newest processed version, and `datasets status` still says ready, for the
    previous version, while a large upload is processed: a session pushed then runs the previous run.
    """
    t0 = time.time()
    while True:
        with tempfile.TemporaryDirectory(prefix='served-') as tmp:
            kaggle('datasets', 'download', dataset, '-f', 'run.json', '-p', tmp, '--force', check=False, capture=True)
            served = Path(tmp) / 'run.json'
            if served.is_file() and served.read_text() == run_json:
                return
        if time.time() - t0 >= timeout:
            raise SystemExit('the dataset does not serve the new run.json; nothing pushed')
        print('the dataset still serves an earlier run.json ... waiting')
        time.sleep(pause)


def check_kernel_free(slug: str) -> None:
    res = kaggle('kernels', 'status', slug, check=False, capture=True)
    text = res.stdout + res.stderr
    status = kernel_status(text)
    if not push_allowed(status):
        raise SystemExit(f'{slug} is {status}, not finished; wait for it or pass --force')
    # A kernel that was never pushed is reported as an access error, which counts as free.
    if status is None and 'cannot access kernel' not in text.lower():
        raise SystemExit(f'could not read the status of {slug}: {text.strip()[:200]}')


def fresh_keys(args: argparse.Namespace, extra: list[tuple[dict, Path]]) -> dict:
    """run.json keys of a run on the fresh dev set, after its task lists, sound list and dataset are checked."""
    source, arm = getattr(args, 'source', None), getattr(args, 'arm', None)
    if source is None:
        # Without a source the kernel ignores both and runs the competition tasks, often all of them.
        if arm or getattr(args, 'sound', None):
            raise SystemExit('--arm and --sound belong to a fresh run and need --source')
        return {}
    if not arm or not args.tasks:
        raise SystemExit(f'--source {source} needs --arm and --tasks')
    sound_file = Path(getattr(args, 'sound', None) or FRESH_LISTS / f'sound_{arm}.txt')
    try:
        sound = set(read_task_ids(str(sound_file)))
    except OSError as e:
        raise SystemExit(f'cannot read the sound list of arm {arm}: {e}')
    # An --and entry cannot set source or arm (parse_and refuses both), so all entries share the session's.
    lists = {args.label: read_task_ids(args.tasks), **{e['label']: e['task_ids'] for e, _ in extra if 'task_ids' in e}}
    outside = {each: [i for i in ids if i not in sound] for each, ids in lists.items()}
    if any(outside.values()):
        raise SystemExit(f'task ids outside {sound_file}: ' +
                         '; '.join(f'{each}: {", ".join(ids)}' for each, ids in outside.items() if ids))
    task_file = FRESH_TASK_FILES[source]
    try:
        manifest = json.loads((FRESH_LISTS / 'manifest.json').read_text())
        hashes = {'bundle_sha256': manifest['bundle']['sha256'], 'tasks_sha256': manifest['files'][task_file]['sha256']}
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(f'{FRESH_LISTS / "manifest.json"} gives no sha256 of the bundle and {task_file}: {e!r}')
    if not dataset_exists(FRESH_DATASET):
        raise SystemExit(f'dataset {FRESH_DATASET} does not exist; the kernel would have no tasks to read')
    keys = {'source': source, 'arm': arm, **hashes}
    if arm == 'paths':
        keys['workspace_paths'] = True
    return keys


def cmd_run(args: argparse.Namespace) -> None:
    label = args.label
    name = validate_kernel_name(args.kernel)
    check_run_sha_line((KERNEL_DIR / 'eval.py').read_text(), KERNEL_DIR / 'eval.py')
    slug = f'{OWNER}/{name}'
    run_dir = RUNS_DIR / label
    extra = [parse_and(spec) for spec in args.and_runs or []]
    labels = [label, *(entry['label'] for entry, _ in extra)]
    if len(set(labels)) != len(labels):
        raise SystemExit(f'a label is used more than once: {", ".join(labels)}')
    if extra:
        if not LABEL_PATTERN.fullmatch(label):
            raise SystemExit(f'label {label!r} of a session needs letters, digits, dot, underscore, hyphen')
        check_session_zips([Path(args.submission), *(zip_path for _, zip_path in extra)])
    for each in labels:
        if (RUNS_DIR / each / 'output').exists() and not args.force:
            raise SystemExit(f'{each} already has output/ from an earlier run; choose a new label or pass --force')
    # getattr, because callers that build the argument object by hand may not set the option.
    canary = canary_bodies(args.canary) if getattr(args, 'canary', None) else None
    fresh = fresh_keys(args, extra)
    if not args.force:
        check_kernel_free(slug)
    upload = run_dir / 'upload'
    if upload.exists():
        shutil.rmtree(upload)
    upload.mkdir(parents=True)
    shutil.copy(args.submission, upload / 'submission.zip')
    for entry, zip_path in extra:
        shutil.copy(zip_path, upload / entry['submission'])
    if canary is not None:
        (upload / 'canary.json').write_text(json.dumps(canary, indent=1))

    run_cfg: dict = {'label': label, 'concurrency': args.concurrency}
    if args.tasks:
        run_cfg['task_ids'] = read_task_ids(args.tasks)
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
    run_cfg.update(fresh)
    # getattr, because callers that build the argument object by hand may not set the flag.
    if getattr(args, 'probe_only', False):
        run_cfg['probe_only'] = True
    if getattr(args, 'concurrency_speed', False):
        run_cfg['concurrency_speed'] = True
    if canary is not None:
        # run.json carries the kernel's stale-mount guard, so naming the file here guards it too.
        run_cfg['canary_sha256'] = hashlib.sha256((upload / 'canary.json').read_bytes()).hexdigest()
    if extra:
        run_cfg['runs'] = [{'label': label, 'submission': 'submission.zip'}, *(entry for entry, _ in extra)]
    (upload / 'run.json').write_text(json.dumps(run_cfg, indent=1))
    (upload / 'dataset-metadata.json').write_text(json.dumps({
        'title': 'devobot-runs', 'id': DATASET, 'licenses': [{'name': 'CC0-1.0'}],
    }, indent=1))
    for each in labels:
        (RUNS_DIR / each).mkdir(parents=True, exist_ok=True)
        (RUNS_DIR / each / 'run.json').write_text(json.dumps(run_cfg, indent=1))
    print(f'run config: {run_cfg}')

    if dataset_exists():
        kaggle('datasets', 'version', '-p', str(upload), '-m', '+'.join(labels), '--dir-mode', 'zip')
    else:
        kaggle('datasets', 'create', '-p', str(upload), '--dir-mode', 'zip')
    wait_dataset_ready()
    wait_dataset_serves((upload / 'run.json').read_text())

    kernel_dir = prepare_named_kernel(KERNEL_DIR, run_dir / 'kernel', OWNER, name,
                                      extra_datasets=(FRESH_DATASET,) if fresh else (),
                                      run_sha=hashlib.sha256((upload / 'run.json').read_bytes()).hexdigest())
    push = ['kernels', 'push', '-p', str(kernel_dir)]
    if ACCELERATOR:
        push += ['--accelerator', ACCELERATOR]
    if args.timeout_hours:
        push += ['-t', str(int(args.timeout_hours * 3600))]
    # Until this push succeeds the label has no kernel, rather than one that holds another run.
    for each in labels:
        (RUNS_DIR / each / 'kernel.txt').unlink(missing_ok=True)
        (RUNS_DIR / each / 'session.json').unlink(missing_ok=True)
    kaggle(*push)
    pushed_at = time.strftime('%Y-%m-%dT%H:%M:%S')
    for index, each in enumerate(labels):
        (RUNS_DIR / each / 'kernel.txt').write_text(name)
        (RUNS_DIR / each / 'pushed_at.txt').write_text(pushed_at)
        if extra:
            (RUNS_DIR / each / 'session.json').write_text(
                json.dumps({'kernel': name, 'labels': labels, 'index': index}))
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


def session_labels(label: str, runs_dir: Path) -> list[str] | None:
    """The labels that shared a kernel session with this one, or None for a run of its own."""
    try:
        labels = json.loads((runs_dir / label / 'session.json').read_text())['labels']
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return labels if isinstance(labels, list) and label in labels else None


def show_run(out: Path, name: str) -> None:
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


def failed_entry(sub: Path) -> str | None:
    """The error of an entry that raised in the kernel, from the failure.json it left."""
    try:
        return str(json.loads((sub / 'failure.json').read_text())['error'])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def wanted_labels(label: str, labels: list[str], force: bool) -> list[str]:
    """The labels to place; one line for each that is left alone because its output exists."""
    wanted = []
    for each in labels:
        if (RUNS_DIR / each / 'output').exists() and not force:
            print(f'{each}: skipped, output/ already exists (pass --force to replace it)')
        else:
            wanted.append(each)
    return wanted


def place_session(staging: Path, slug: str, label: str, wanted: list[str], force: bool) -> list[Path]:
    """Move each wanted label's subdirectory of the download into its own output/; returns the outputs written.

    The asked label is checked first and refuses the pull when it does not hold; any other label that
    does not hold, or is missing, is reported and left out, so one bad entry never blocks the others.
    An entry that raised is placed with its failure.json copied into results/.
    """
    shared = [f for f in staging.iterdir() if f.is_file()]
    placing = []
    for each in sorted(wanted, key=lambda l: l != label):
        sub = staging / each
        tar = sub / 'results.tar.gz'
        if tar.exists():
            subprocess.run(['tar', 'xzf', str(tar), '-C', str(sub)], check=True)
        found = read_label(sub / 'results') if sub.is_dir() else None
        error = failed_entry(sub) if sub.is_dir() and found is None else None
        if found == each or error is not None or (force and sub.is_dir()):
            placing.append((each, sub, error))
            continue
        if not sub.is_dir():
            reason = f'the download has no {each}/'
        else:
            reason = f'it holds the output of {found}' if found else 'it has no run_meta.json label'
        if each == label:
            raise SystemExit(f'{slug}: {reason}; nothing moved (pass --force to take what is there anyway)')
        print(f'{each}: skipped, {reason}')
    outputs = []
    for each, sub, error in placing:
        if error is not None:
            (sub / 'results').mkdir(exist_ok=True)
            shutil.copy2(sub / 'failure.json', sub / 'results' / 'failure.json')
            print(f'{each}: the entry failed: {error}; placed with what it wrote')
        for f in shared:
            shutil.copy2(f, sub / f.name)
        out = RUNS_DIR / each / 'output'
        move_into(sub, out)
        outputs.append(out)
    return outputs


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
    labels = session_labels(args.label, RUNS_DIR)
    wanted = wanted_labels(args.label, labels, args.force) if labels else []
    if labels and not wanted:
        return
    staging = Path(tempfile.mkdtemp(prefix='pull-', dir=label_dir))
    try:
        kaggle('kernels', 'output', slug, '-p', str(staging))
        if labels:
            outputs = place_session(staging, slug, args.label, wanted, args.force)
        else:
            tar = staging / 'results.tar.gz'
            if tar.exists():
                subprocess.run(['tar', 'xzf', str(tar), '-C', str(staging)], check=True)
            found = read_label(staging / 'results')
            if found != args.label and not args.force:
                held = f'the output of {found}' if found else 'output with no run_meta.json label'
                raise SystemExit(f'{slug} holds {held}, not {args.label}; nothing moved into {out} '
                                 '(pass --force to take it anyway)')
            move_into(staging, out)
            outputs = [out]
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    for each in outputs:
        show_run(each, name)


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
    r.add_argument('--and', dest='and_runs', action='append', metavar='LABEL=ZIP[,OPTION=VALUE]',
                   help='one more run in the same kernel session; options: tasks=FILE, concurrency=N, '
                        'max-time-minutes=X, max-tool-calls=N, max-turns=N, timeout-seconds=N')
    r.add_argument('--source', choices=sorted(FRESH_TASK_FILES),
                   help='run on the fresh dev set with this task file (needs --arm and --tasks)')
    r.add_argument('--arm', choices=('plain', 'paths'),
                   help='sandbox arm of a fresh run; paths adds the workspace src directory to each sandbox')
    r.add_argument('--sound', help='sound list of the arm (default: data/fresh/sound_<arm>.txt)')
    r.add_argument('--timeout-hours', type=float, help='kernel run limit')
    r.add_argument('--probe-only', action='store_true',
                   help='stop after the adapter probe of gate G0; no task runs (push it without task options)')
    r.add_argument('--concurrency-speed', action='store_true',
                   help='after the probe, measure tokens per second per stream with 1 to 4 requests in flight')
    r.add_argument('--canary', metavar='FILE',
                   help='canary prompts of train_render.py prompts; the probe sends their bodies (gate G3)')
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
