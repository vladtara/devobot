"""Stage and upload the fresh dev set, sweep it on Kaggle and turn the sweeps into sound lists.

The fresh tasks travel to Kaggle once, in two private datasets: <owner>/devobot-fresh holds the snapshot
bundle, the manifest, the two task files (each with an empty patch) and the notice; <owner>/devobot-fresh-gold
holds the gold patches, so a kernel that mounts only the first never sees them. The CPU kernel
notebooks/soundness/soundness.py checks every task, once per label under a kernel name of its own, and a
task counts as sound only when every label agrees.

  python tools/kaggle_sweep.py stage
  python tools/kaggle_sweep.py create
  python tools/kaggle_sweep.py run --label fresh-sweep-a --kernel devobot-soundness-fresh
  python tools/kaggle_sweep.py status --label fresh-sweep-a
  python tools/kaggle_sweep.py pull --label fresh-sweep-a
  python tools/kaggle_sweep.py summarize --label fresh-sweep-a --label fresh-sweep-b

`version --message M` uploads the staged folders as new versions after a rebuild of the bundle. `run` is
refused until `create` or `version` has listed both datasets and found the bundle and the gold file there.

`--set train`, before or after the subcommand, does the same for the training pool of tools/fresh_build.py
pool: datasets devobot-train and devobot-train-gold, data folder ~/data/train, versioned folder data/train.
`--set fresh` is the default.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import devset_kernel as dk
import kaggle_eval as ke

DATA_DIR = Path.home() / 'data' / 'fresh'
UPLOAD_DIR = DATA_DIR / 'upload'
VERSIONED_DIR = ke.ROOT / 'data' / 'fresh'
SOUNDNESS_DIR = ke.ROOT / 'notebooks' / 'soundness'
RUNS_DIR = ke.RUNS_DIR
FRESH = 'devobot-fresh'
GOLD = 'devobot-fresh-gold'
TASK_FILES = ('tasks_pr.jsonl', 'tasks_issue.jsonl')
# Kaggle unpacks an uploaded archive, and the kernel would then find no bundle to check against the manifest.
ARCHIVE_SUFFIXES = ('.zip', '.tar', '.tgz', '.gz', '.7z')
LISTED = {FRESH: 'snapshots.bundle', GOLD: 'gold.jsonl'}
# Each task set: its two datasets and the folder name under ~/data/ and data/.
SETS = {'fresh': ('devobot-fresh', 'devobot-fresh-gold', 'fresh'),
        'train': ('devobot-train', 'devobot-train-gold', 'train')}
LISTING_MARKER = 'listing.checked'
POLL_SECONDS = 20
READY_TIMEOUT = 1800


def use_set(name: str) -> None:
    """Point the datasets and folders at one task set; every command reads them from here."""
    global FRESH, GOLD, LISTED, DATA_DIR, UPLOAD_DIR, VERSIONED_DIR
    FRESH, GOLD, folder = SETS[name]
    LISTED = {FRESH: 'snapshots.bundle', GOLD: 'gold.jsonl'}
    DATA_DIR = Path.home() / 'data' / folder
    UPLOAD_DIR = DATA_DIR / 'upload'
    VERSIONED_DIR = ke.ROOT / 'data' / folder


def slug(name: str) -> str:
    return f'{ke.OWNER}/{name}'


def check_label(label: str) -> str:
    # A label names a folder under results/kaggle/, so it must not climb out of it.
    if not ke.LABEL_PATTERN.fullmatch(label):
        raise SystemExit(f'label {label!r}: use letters, digits, dot, underscore, hyphen')
    return label


def upload_files(manifest: dict) -> dict[str, list[str]]:
    return {FRESH: [manifest['bundle']['file'], 'manifest.json', *TASK_FILES, 'NOTICE.md'], GOLD: ['gold.jsonl']}


def check_staging_input(data: Path, manifest: dict) -> None:
    names = [n for files in upload_files(manifest).values() for n in files]
    archives = [n for n in names if n.lower().endswith(ARCHIVE_SUFFIXES)]
    if archives:
        raise SystemExit(f'{", ".join(archives)}: Kaggle unpacks a file with an archive extension; nothing staged')
    for name in TASK_FILES:
        for number, line in enumerate((data / name).read_text().splitlines(), 1):
            record = json.loads(line) if line.strip() else {}
            if record.get('patch'):
                raise SystemExit(f'{name} line {number}: task {record.get("instance_id")} carries a non-empty patch; '
                                 'gold belongs in gold.jsonl only; nothing staged')
    expected = {manifest['bundle']['file']: manifest['bundle']['sha256'],
                **{n: manifest['files'][n]['sha256'] for n in TASK_FILES}}
    for name, want in expected.items():
        got = dk.file_sha256(data / name)
        if got != want:
            raise SystemExit(f'{name}: sha256 {got} differs from the manifest {want}; nothing staged')


def stage(data: Path, out: Path) -> dict[str, Path]:
    """Write one folder per dataset under out, each with its dataset-metadata.json; refuse before writing anything."""
    manifest = json.loads((data / 'manifest.json').read_text())
    check_staging_input(data, manifest)
    # A staged set that changed has not been uploaded and listed yet.
    (out / LISTING_MARKER).unlink(missing_ok=True)
    folders = {}
    for name, files in upload_files(manifest).items():
        folder = out / name
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        for f in files:
            shutil.copyfile(data / f, folder / f)
        meta = {'title': name, 'id': slug(name), 'licenses': [{'name': 'other'}]}
        (folder / 'dataset-metadata.json').write_text(json.dumps(meta, indent=1) + '\n')
        folders[name] = folder
    return folders


def sweep_kernel_metadata(base: dict, owner: str, name: str, datasets: list[str]) -> dict:
    meta = ke.named_kernel_metadata(base, owner, name)
    sources = list(meta.get('dataset_sources', []))
    for dataset in datasets:
        if dataset not in sources:
            sources.append(dataset)
    return {**meta, 'dataset_sources': sources}


def sound_pairs(rows: list[dict]) -> set[tuple[str, str]]:
    """(arm, id) pairs whose every row is sound with the gold collected; a pair without a row is not sound."""
    verdicts: dict[tuple[str, str], bool] = {}
    for r in rows:
        key = (r.get('arm'), r.get('instance_id'))
        verdicts[key] = verdicts.get(key, True) and r.get('sound') is True and r.get('collected', True) is True
    return {key for key, sound in verdicts.items() if sound}


def sound_lists(rows_by_label: dict[str, list[dict]], manifest: dict) -> dict[str, list[str]]:
    if not rows_by_label:
        raise ValueError('no sweep labels to read')
    sets = [sound_pairs(rows) for rows in rows_by_label.values()]
    tasks = manifest['tasks']

    def everywhere(arm: str, task_id: str) -> bool:
        return all((arm, task_id) in s for s in sets)

    plain = [i for i in sorted(tasks) if everywhere('plain', i)]
    paths = {i for i in tasks if tasks[i].get('has_src_dir') and everywhere('paths', i)}
    # Without a src directory the paths arm adds nothing, so those tasks take their plain verdict.
    paths |= {i for i in plain if not tasks[i].get('has_src_dir')}
    return {'plain': plain, 'paths': sorted(paths)}


def dataset_status(name: str) -> tuple[bool, str]:
    """Whether the dataset exists, and the status text the CLI gave."""
    res = ke.kaggle('datasets', 'status', slug(name), check=False, capture=True)
    text = (res.stdout + res.stderr).strip().lower()
    return res.returncode == 0 and 'not found' not in text, text


def wait_ready(name: str) -> None:
    deadline = time.time() + READY_TIMEOUT
    while True:
        exists, text = dataset_status(name)
        if exists and 'ready' in text:
            return
        if time.time() > deadline:
            raise SystemExit(f'{slug(name)} did not become ready in {READY_TIMEOUT} s: {text[:80]}')
        print(f'{slug(name)}: {text[:80]} ... waiting')
        time.sleep(POLL_SECONDS)


def staged_folders() -> dict[str, Path]:
    folders = {}
    for name in (FRESH, GOLD):
        folder = UPLOAD_DIR / name
        meta_path = folder / 'dataset-metadata.json'
        if not meta_path.is_file():
            raise SystemExit(f'{folder} is not staged; run: python tools/kaggle_sweep.py stage')
        if json.loads(meta_path.read_text())['id'] != slug(name):
            raise SystemExit(f'{meta_path} names another dataset than {slug(name)}; stage again')
        folders[name] = folder
    return folders


def staged_bundle_sha() -> str:
    return json.loads((UPLOAD_DIR / FRESH / 'manifest.json').read_text())['bundle']['sha256']


def check_listing() -> None:
    """List both datasets and mark the staging folder once the bundle and the gold file show in them."""
    for name, wanted in LISTED.items():
        res = ke.kaggle('datasets', 'files', slug(name), check=False, capture=True)
        print((res.stdout + res.stderr).rstrip())
        listed = {line.split()[0] for line in res.stdout.splitlines() if line.split()}
        if res.returncode != 0 or wanted not in listed:
            raise SystemExit(f'{slug(name)}: the listing shows no file named {wanted}; run stays refused')
    (UPLOAD_DIR / LISTING_MARKER).write_text(staged_bundle_sha() + '\n')


def cmd_stage(args: argparse.Namespace) -> None:
    data, out = args.data or DATA_DIR, args.out or UPLOAD_DIR
    versioned = json.loads((VERSIONED_DIR / 'manifest.json').read_text())
    if json.loads((data / 'manifest.json').read_text()) != versioned:
        raise SystemExit(f'{data / "manifest.json"} differs from {VERSIONED_DIR / "manifest.json"}, '
                         'which summarize checks the sweeps against; nothing staged')
    for name, folder in stage(data, out).items():
        files = sorted(folder.iterdir())
        size = sum(f.stat().st_size for f in files)
        print(f'{folder}: {len(files)} files, {size} bytes: {", ".join(f.name for f in files)}')


def upload(name: str, *args: str) -> None:
    """Run one dataset upload and refuse when the CLI reports an error, which it does with exit code 0."""
    res = ke.kaggle('datasets', *args, check=False, capture=True)
    text = (res.stdout + res.stderr).rstrip()
    print(text)
    if res.returncode != 0 or 'error' in text.lower():
        raise SystemExit(f'{slug(name)}: the upload reported an error (exit {res.returncode}); run stays refused')


def cmd_create(args: argparse.Namespace) -> None:
    folders = staged_folders()
    for name in folders:
        if dataset_status(name)[0]:
            raise SystemExit(f'{slug(name)} exists; upload a new version with: python tools/kaggle_sweep.py version')
    (UPLOAD_DIR / LISTING_MARKER).unlink(missing_ok=True)
    for name, folder in folders.items():
        upload(name, 'create', '-p', str(folder))
        wait_ready(name)
    check_listing()


def cmd_version(args: argparse.Namespace) -> None:
    folders = staged_folders()
    for name in folders:
        if not dataset_status(name)[0]:
            raise SystemExit(f'{slug(name)} does not exist; create it with: python tools/kaggle_sweep.py create')
    (UPLOAD_DIR / LISTING_MARKER).unlink(missing_ok=True)
    for name, folder in folders.items():
        upload(name, 'version', '-p', str(folder), '-m', args.message)
        wait_ready(name)
    check_listing()


def prepare_kernel(dest: Path, name: str) -> Path:
    base = json.loads((SOUNDNESS_DIR / 'kernel-metadata.json').read_text())
    meta = sweep_kernel_metadata(base, ke.OWNER, name, [slug(FRESH), slug(GOLD)])
    # The sweep runs third-party tests, which must never see the network, and it must never use GPU quota.
    if meta.get('enable_gpu') != 'false' or meta.get('enable_internet') != 'false':
        raise SystemExit(f'{SOUNDNESS_DIR / "kernel-metadata.json"} must set enable_gpu and enable_internet to "false"')
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    shutil.copyfile(SOUNDNESS_DIR / 'soundness.py', dest / 'soundness.py')
    (dest / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dest


def check_staged_manifest() -> None:
    staged, versioned = UPLOAD_DIR / FRESH / 'manifest.json', VERSIONED_DIR / 'manifest.json'
    same = (staged.is_file() and versioned.is_file()
            and json.loads(staged.read_text()) == json.loads(versioned.read_text()))
    if not same:
        raise SystemExit(f'{staged} differs from {versioned}, which summarize checks the sweep against; '
                         'stage and version again; nothing pushed')


def cmd_run(args: argparse.Namespace) -> None:
    label = check_label(args.label)
    name = ke.validate_kernel_name(args.kernel)
    check_staged_manifest()
    marker = UPLOAD_DIR / LISTING_MARKER
    if not marker.is_file() or marker.read_text().strip() != staged_bundle_sha():
        raise SystemExit('the staged bundle has not passed the listing check of create or version; nothing pushed')
    for dataset in (FRESH, GOLD):
        exists, text = dataset_status(dataset)
        if not (exists and 'ready' in text):
            raise SystemExit(f'{slug(dataset)} is not ready ({text[:80]}); nothing pushed')
    run_dir = RUNS_DIR / label
    if (run_dir / 'output').exists():
        raise SystemExit(f'{label} already has output/; choose a new label')
    ke.check_kernel_free(slug(name))
    kernel_dir = prepare_kernel(run_dir / 'kernel', name)
    (run_dir / 'kernel.txt').unlink(missing_ok=True)
    ke.kaggle('kernels', 'push', '-p', str(kernel_dir))
    (run_dir / 'kernel.txt').write_text(name)
    print(f'pushed {slug(name)}; check with: python tools/kaggle_sweep.py status --label {label}')


def recorded_slug(label: str) -> str:
    name = ke.recorded_kernel(label, RUNS_DIR)
    if not name:
        raise SystemExit(f'{label} has no kernel.txt; it was never pushed')
    return slug(ke.validate_kernel_name(name))


def cmd_status(args: argparse.Namespace) -> None:
    ke.kaggle('kernels', 'status', recorded_slug(check_label(args.label)), check=False)


def cmd_pull(args: argparse.Namespace) -> None:
    kernel = recorded_slug(check_label(args.label))
    res = ke.kaggle('kernels', 'status', kernel, check=False, capture=True)
    status = ke.kernel_status(res.stdout + res.stderr)
    if status != 'COMPLETE':
        raise SystemExit(f'{kernel} is {status or "of unknown status"}, not COMPLETE; nothing pulled')
    label_dir = RUNS_DIR / args.label
    staging = Path(tempfile.mkdtemp(prefix='pull-', dir=label_dir))
    try:
        ke.kaggle('kernels', 'output', kernel, '-p', str(staging))
        ke.move_into(staging, label_dir / 'output')
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    rows = label_dir / 'output' / 'soundness.jsonl'
    if rows.is_file():
        print(f'{args.label}: {len(rows.read_text().splitlines())} rows in {rows}')
    else:
        print(f'{args.label}: the output has no soundness.jsonl; read the kernel log there')


def read_output(label: str) -> tuple[list[dict], dict]:
    out = RUNS_DIR / label / 'output'
    try:
        rows = [json.loads(line) for line in (out / 'soundness.jsonl').read_text().splitlines() if line.strip()]
        env = json.loads((out / 'environment.json').read_text())
    except OSError as e:
        raise SystemExit(f'{label}: {e}; pull it first')
    return rows, env


def hash_problems(envs: dict[str, dict], manifest: dict) -> list[str]:
    """Each label must have swept the bundle and task file that the versioned manifest of the set describes."""
    wanted = {'bundle_sha256': manifest['bundle']['sha256'],
              'tasks_sha256': manifest['files']['tasks_pr.jsonl']['sha256']}
    problems = []
    for key, value in wanted.items():
        seen = {label: env.get(key) for label, env in envs.items()}
        if len(set(seen.values())) > 1:
            problems.append(f'the labels disagree on {key}: {seen}')
        problems += [f'{label}: {key} {got} differs from the manifest {value}'
                     for label, got in seen.items() if got != value]
    return problems


def same_sweep_problems(labels: list[str]) -> list[str]:
    """Two labels read from one kernel, or with the same rows, are one run counted twice."""
    problems = []
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            kernel = ke.recorded_kernel(a, RUNS_DIR)
            if kernel and kernel == ke.recorded_kernel(b, RUNS_DIR):
                problems.append(f'{a} and {b} were both swept by kernel {kernel}; one kernel name per label')
            rows_a, rows_b = (RUNS_DIR / label / 'output' / 'soundness.jsonl' for label in (a, b))
            # Rows carry timings, so two real runs never write the same bytes.
            if rows_a.read_bytes() == rows_b.read_bytes():
                problems.append(f'{a} and {b} have identical soundness.jsonl files; they are one run')
    return problems


def tasks_word(count: int) -> str:
    return f'{count} task' + ('' if count == 1 else 's')


def print_summary(rows_by_label: dict[str, list[dict]], lists: dict[str, list[str]], manifest: dict) -> None:
    planned = set(dk.sweep_plan(list(manifest['tasks']), manifest))
    for label, rows in rows_by_label.items():
        got = {(r.get('arm'), r.get('instance_id')) for r in rows}
        print(f'{label}: rows for {len(got & planned)} of {len(planned)} planned pairs')
    sound = {arm: set(ids) for arm, ids in lists.items()}
    per_repo: dict[str, list[int]] = {}
    for task_id, task in manifest['tasks'].items():
        counts = per_repo.setdefault(task['repo'], [0, 0, 0])
        counts[0] += task_id in sound['plain']
        counts[1] += task_id in sound['paths']
        counts[2] += 1
    print('sound per repository (paths: src tasks by the paths arm, the others by plain)')
    for repo, (plain, paths, total) in sorted(per_repo.items()):
        print(f'  {repo}: plain {plain}/{total}, paths {paths}/{total}')
    total = len(manifest['tasks'])
    print(f'  total: plain {len(lists["plain"])}/{total}, paths {len(lists["paths"])}/{total}')
    missing: dict[str, set[str]] = {}
    for rows in rows_by_label.values():
        for r in rows:
            for item in r.get('missing') or []:
                missing.setdefault(item, set()).add(r.get('instance_id'))
    # The names come from third-party test output; repr keeps a newline in one from forging a line here.
    for item, ids in sorted(missing.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        print(f'missing {item!r}: {tasks_word(len(ids))}')


def cmd_summarize(args: argparse.Namespace) -> None:
    labels = [check_label(label) for label in args.label]
    if len(set(labels)) != len(labels):
        raise SystemExit(f'a label is given more than once: {", ".join(labels)}')
    manifest = json.loads((VERSIONED_DIR / 'manifest.json').read_text())
    outputs = {label: read_output(label) for label in labels}
    problems = same_sweep_problems(labels)
    problems += hash_problems({label: env for label, (_, env) in outputs.items()}, manifest)
    if problems:
        raise SystemExit('\n'.join([*problems, 'nothing written']))
    rows_by_label = {label: rows for label, (rows, _) in outputs.items()}
    lists = sound_lists(rows_by_label, manifest)
    (VERSIONED_DIR / 'soundness.jsonl').write_text(''.join(
        json.dumps({**r, 'label': label}) + '\n' for label, rows in rows_by_label.items() for r in rows))
    for arm, ids in lists.items():
        (VERSIONED_DIR / f'sound_{arm}.txt').write_text(''.join(i + '\n' for i in ids))
    shutil.copyfile(RUNS_DIR / labels[0] / 'output' / 'environment.json', VERSIONED_DIR / 'environment.json')
    print_summary(rows_by_label, lists, manifest)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--set', choices=sorted(SETS), default='fresh', help='task set (default fresh)')
    # The same option after the subcommand; SUPPRESS keeps it from overwriting the one given before.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--set', choices=sorted(SETS), default=argparse.SUPPRESS, help='task set (default fresh)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('stage', parents=[common],
                       help='copy the upload folders of both datasets into the staging folder')
    s.add_argument('--data', type=Path, default=None, help='build folder of tools/fresh_build.py (default: of the set)')
    s.add_argument('--out', type=Path, default=None,
                   help='staging folder (default: upload/ in the data folder of the set)')
    s.set_defaults(fn=cmd_stage)
    sub.add_parser('create', parents=[common],
                   help='create both private datasets, wait, check the listing').set_defaults(fn=cmd_create)
    v = sub.add_parser('version', parents=[common],
                       help='upload a new version of both datasets, wait, check the listing')
    v.add_argument('--message', required=True)
    v.set_defaults(fn=cmd_version)
    r = sub.add_parser('run', parents=[common], help='push the CPU sweep kernel with both datasets mounted')
    r.add_argument('--label', required=True)
    r.add_argument('--kernel', required=True,
                   help='kernel name, one per label: summarize refuses two labels swept by one kernel')
    r.set_defaults(fn=cmd_run)
    st = sub.add_parser('status', parents=[common])
    st.add_argument('--label', required=True)
    st.set_defaults(fn=cmd_status)
    p = sub.add_parser('pull', parents=[common],
                       help='download the output of a COMPLETE kernel into results/kaggle/<label>/output')
    p.add_argument('--label', required=True)
    p.set_defaults(fn=cmd_pull)
    m = sub.add_parser('summarize', parents=[common],
                       help='write soundness.jsonl, the sound lists and environment.json into data/<set>/')
    m.add_argument('--label', action='append', required=True)
    m.set_defaults(fn=cmd_summarize)
    args = ap.parse_args(argv)
    use_set(args.set)
    args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
