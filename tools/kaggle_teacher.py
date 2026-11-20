"""Push, pull and summarize teacher runs: hosted models through the competition harness on training tasks.

  python tools/kaggle_teacher.py access --kernel devobot-teacher
  python tools/kaggle_teacher.py run --label L --arms data/train/pilot_arms.json --tasks FILE --submission ZIP \\
      --budget-usd X [--samples 1] [--concurrency 4] [--max-time-minutes M] [--arm deps] --kernel devobot-teacher
  python tools/kaggle_teacher.py run --label L --served-base http://HOST:PORT/v1 --served-model ID \\
      --served-token-file FILE --tasks FILE --submission ZIP [--concurrency 3] --kernel devobot-served
  python tools/kaggle_teacher.py run ... --start-patches DIR
  python tools/kaggle_teacher.py run ... --clues FILE
  python tools/kaggle_teacher.py run --label L --start-patches DIR --verify-only --tasks FILE --submission ZIP \\
      [--samples 1] [--concurrency 4] [--arm deps] --kernel NAME
  python tools/kaggle_teacher.py status --label L
  python tools/kaggle_teacher.py pull --label L
  python tools/kaggle_teacher.py summarize --label L --token-budget B
  python tools/kaggle_teacher.py served-report --label L [--scorer-request FILE]

A run is one version of the private dataset <owner>/devobot-teacher-runs (run.json and submission.zip) and one push
of the CPU kernel notebooks/teacher/teacher.py, which mounts it beside <owner>/devobot-train. `run` refuses a task
outside data/train/sound_plain.txt (sound_deps.txt with --arm deps) or data/train/pool.jsonl, a budget above 56
dollars (amendment A4), an arm without its pins (A2: provider, quantization, reasoning) and a submission that
tools/pack.py does not pass, and pushes only once the dataset serves the new run.json, from a copy of the kernel
whose EXPECTED_RUN_SHA256 holds the sha256 of that run.json, so the kernel refuses a stale mount before the key.
The arms file is {"arms": [{name, model, price_in, price_out, provider, quantization, reasoning}, ...]}, with
LiteLLM model strings and dollars per million tokens. `access` pushes notebooks/teacher/access_check.py under the kernel name, to see
whether a pushed kernel reaches the router and reads the key secret. --key-dataset also mounts
<owner>/devobot-teacher-key, for when the secret does not reach a pushed kernel. --arm deps (default plain) takes
the tasks of the sweep arm deps: the kernel installs each task's install lines once, before its first session, and
every session of the task gets them on its sandbox path; a failed install skips the task's sessions without a model
call.

A served run sends the harness's calls to a vLLM server on a rented card instead of the router: one arm
served-<ID> (model openai/<ID>, prices 0, no pins, no dollar guard), built here, so --arms, --budget-usd and
--key-dataset are refused with it. The token file's content goes into the private run dataset as served_token.txt
and nowhere else; the pushed kernel copy names its sha256. A served run goes only to a kernel named devobot-served or
devobot-served-*, and no hosted run or access check goes there: Kaggle attaches a secret to a notebook, not to a
version, and the agent's commands run as the kernel's user, so a served kernel must be one the teacher key was never
attached to. --max-time-minutes is refused too, so a served session has the entry's own cap. served-report prints
per session how it ended (submitted, time cap, call limit, turn limit, nudge limit, model error) and what its calls
looked like, and the parameters the calls sent, compared with a recorded call of the eval kernel when
--scorer-request names one.

--start-patches DIR gives every session a patch that the kernel applies to the workspace after the harness's
baseline commit, uncommitted, so the agent starts on it and the session's final patch holds it. The session
<task_id>.s<N> takes DIR/<task_id>.s<N>.patch, else DIR/<task_id>.patch; a session without a file refuses the run
before any upload. The texts go into the private run dataset as start_patches.json and run.json names the sha256 of
each, so the kernel refuses a stale file. A patch that does not apply skips its session (skipped "start_patch", with
the reason) before a model call; a session that ended before its patch was tried is skipped "setup". The harness
drops tests and runner configuration from every final patch, so a start patch with such files gets a warning and
its count of them in run.json (start_patch_stripped_files), and one with nothing else is refused: it would be
graded as an empty patch. --verify-only, with --start-patches, makes no model call: each start patch goes straight
to verification. Its one arm is verify-only, built here, and --arms, --budget-usd, the --served options,
--key-dataset and --max-time-minutes are refused with it; it needs no key, so any kernel name takes it. A
verify-only row whose verification ended before the test command ran has no_verdict true and resolved null.

--clues FILE gives every task one more sentence, a diagnostic of what kind of help the model lacks: FILE is a JSON
object {task_id: text}, and the kernel hands each task to the harness with a statement that ends with two newlines
and its text, so every session of the task reads the clue as the end of the task's own text. A task of the run
without a clue, a clue of a task outside the run, and a text that is empty, longer than 600 characters or holds a
newline refuse the run before any upload. The texts go into the private run dataset as clues.json and run.json names
the sha256 of each (clues), so the kernel refuses a stale file; each session row holds clue_sha256 and clue_chars.
--verify-only refuses it: no model call would read it.

summarize reads the pulled output and writes results/teacher/<label>/summary.json. Per arm: the verified task ids
(resolved in a session without a network command), sessions, dollars, the share of calls with thought text in
verified sessions, sessions dropped for a network command, output tokens per second, the median generated
characters of verified sessions; the tasks asked, the tasks ran (a session neither skipped nor ended in a model-call
failure), the sessions skipped by the budget guard, the sessions and tasks skipped for a failed install and the
sessions skipped for a start patch that did not apply or before it was tried (each counted apart), the verify-only
sessions without a verdict, the failed sessions, the transient
model errors that sessions recovered from, and the calls priced by fallback; per session every filter of amendment
A1 (resolved, no network command, the exclusion rule of tools/train_exclude.py, no thought above 2,048 tokens, a
generated part within the token budget B); and the sessions that pass them all, at most 2 per task and 16 per
repository, shortest first. Tokens are counted with the served tokenizer over the thought text, the text and the
tool calls of each agent call.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import statistics
import sys
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path

import devset_kernel as dk
import kaggle_eval as ke
import train_exclude as te

ROOT = ke.ROOT
KERNEL_DIR = ROOT / 'notebooks' / 'teacher'
RUNS_DIR = ROOT / 'results' / 'teacher'
TRAIN_DIR = ROOT / 'data' / 'train'
DATASET_NAME = 'devobot-teacher-runs'
DATASET = f'{ke.OWNER}/{DATASET_NAME}'
KEY_DATASET = f'{ke.OWNER}/devobot-teacher-key'
BUDGET_CAP = 56.0
THOUGHT_MAX = 2048
TASK_CAP = 2
REPO_CAP = 16
PATH_ARGUMENTS = ('filepath', 'path', 'file_path')
# The skips that are not the budget guard's, each with a count of its own.
SKIPS_APART = ('install', 'start_patch', 'setup')
# The files the harness drops from every final patch, the agent's and so a start patch's: tests, conftest and runner
# configuration (_is_protected_test_or_config_path of swegemma/harness/verification.py, build 0.2.11).
PROTECTED_NAMES = frozenset({'conftest.py', 'pytest.ini', 'pyproject.toml', 'tox.ini', 'setup.cfg', '.pytest.ini',
                             'sitecustomize.py', 'usercustomize.py', '_swegemma_stubs.py'})
TEST_FOLDERS = frozenset({'tests', 'test', 'testing'})
PATH_LINES = ('--- ', '+++ ', 'rename from ', 'rename to ', 'copy from ', 'copy to ')
SERVED_TOKEN_FILE = 'served_token.txt'
START_PATCHES_FILE = 'start_patches.json'
CLUES_FILE = 'clues.json'
CLUE_MAX = 600
TOKEN_SHA_LINE = "EXPECTED_TOKEN_SHA256 = ''"
TOKEN = re.compile(r'[A-Za-z0-9._~+/=-]{16,512}')
# The forms the kernel takes (SERVED_BASE and SERVED_MODEL of notebooks/teacher/teacher.py).
SERVED_BASE = re.compile(r'http://[A-Za-z0-9.-]+:[0-9]{1,5}/v1'
                         r'|https://[A-Za-z0-9.-]+(:[0-9]{1,5})?(/[A-Za-z0-9._~-]+)*/v1')
SERVED_MODEL = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}')
SERVED_KERNEL = re.compile(r'devobot-served(-[a-z0-9-]+)?')


def check_label(label: str) -> str:
    # A label names a folder under results/teacher/, so it must not climb out of it.
    if not ke.LABEL_PATTERN.fullmatch(label):
        raise SystemExit(f'label {label!r}: use letters, digits, dot, underscore, hyphen')
    return label


def slug(name: str) -> str:
    return f'{ke.OWNER}/{name}'


def read_arms(path: Path) -> list[dict]:
    try:
        arms = json.loads(path.read_text())['arms']
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(f'{path}: expected {{"arms": [...]}}: {e!r}')
    if not isinstance(arms, list) or not arms or not all(isinstance(a, dict) for a in arms):
        raise SystemExit(f'{path}: arms must be a non-empty list of objects')
    problems = [p for arm in arms for p in dk.arm_problems(arm)]
    names = [a.get('name') for a in arms]
    if len(set(names)) != len(names):
        problems.append(f'two arms share a name: {names}')
    if problems:
        raise SystemExit(f'{path}: ' + '; '.join(problems))
    return arms


def read_tasks(path: Path, sweep_arm: str = 'plain') -> list[str]:
    """The task ids of a run, each in the sound list of the sweep arm and in the pool."""
    ids = ke.read_task_ids(str(path))
    if not ids or len(set(ids)) != len(ids):
        raise SystemExit(f'{path}: expected distinct task ids, one per line')
    sound_file, pool_file = TRAIN_DIR / f'sound_{sweep_arm}.txt', TRAIN_DIR / 'pool.jsonl'
    try:
        sound = set(ke.read_task_ids(str(sound_file)))
        pool = {row['instance_id'] for row in te.read_jsonl(pool_file)}
    except (OSError, ValueError, KeyError) as e:
        raise SystemExit(f'cannot read the sound list or the pool: {e!r}')
    for name, allowed in ((sound_file, sound), (pool_file, pool)):
        outside = [i for i in ids if i not in allowed]
        if outside:
            raise SystemExit(f'task ids outside {name}: {", ".join(outside)}')
    return ids


def check_submission(path: Path, sessions: int = 120) -> None:
    """Refuse a zip that tools/pack.py does not pass, or one with adapters, which a hosted model cannot load.

    The worst-case runtime is projected for the sessions of this run, not for the 120 hidden tasks: a bench arm
    may test a cap that could not be entered, and the entry path has its own check."""
    import pack

    if not zipfile.is_zipfile(path):
        raise SystemExit(f'{path} is not a zip file that tools/pack.py could check')
    with tempfile.TemporaryDirectory(prefix='teacher-submission-') as tmp:
        with zipfile.ZipFile(path) as zf:
            zf.extractall(tmp)
        try:
            problems = pack.check(Path(tmp), sessions, pack.DEFAULT_SETUP_SECONDS, pack.DEFAULT_STARTUP_MINUTES)
            if getattr(pack.discover_adapters(Path(tmp)), 'adapters', None):
                problems.append('the submission carries adapters, which a hosted model cannot load')
        except Exception as e:
            problems = [f'{type(e).__name__}: {e}']
    if problems:
        raise SystemExit(f'tools/pack.py does not pass {path}: ' + '; '.join(problems))


def train_hashes(sweep_arm: str = 'plain') -> dict:
    """The hashes the kernel checks the mounted devobot-train against; install.jsonl too for arm deps."""
    manifest_path = TRAIN_DIR / 'manifest.json'
    try:
        manifest = json.loads(manifest_path.read_text())
        hashes = {'bundle_sha256': manifest['bundle']['sha256'],
                  'tasks_sha256': manifest['files']['tasks_pr.jsonl']['sha256']}
        if sweep_arm == 'deps':
            hashes['install_sha256'] = manifest['files']['install.jsonl']['sha256']
        return hashes
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(f'{manifest_path} gives no sha256 of the bundle, tasks_pr.jsonl'
                         f'{" and install.jsonl" if sweep_arm == "deps" else ""}: {e!r}')


def kernel_metadata(name: str, code_file: str, key_dataset: bool) -> dict:
    base = json.loads((KERNEL_DIR / 'kernel-metadata.json').read_text())
    meta = {**ke.named_kernel_metadata(base, ke.OWNER, name), 'code_file': code_file}
    # The teacher must reach the router and must never use GPU quota; the agent must never see gold patches.
    if meta.get('enable_gpu') != 'false' or meta.get('enable_internet') != 'true':
        raise SystemExit(f'{KERNEL_DIR / "kernel-metadata.json"} must set enable_gpu "false" and enable_internet "true"')
    if any('gold' in source for source in meta.get('dataset_sources', [])):
        raise SystemExit(f'{KERNEL_DIR / "kernel-metadata.json"} mounts a gold dataset')
    if key_dataset:
        meta['dataset_sources'] = [*meta['dataset_sources'], KEY_DATASET]
    return meta


def prepare_kernel(dest: Path, name: str, code_file: str = 'teacher.py', key_dataset: bool = False,
                   run_sha: str | None = None, token_sha: str | None = None) -> Path:
    meta = kernel_metadata(name, code_file, key_dataset)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    if run_sha is None:
        shutil.copyfile(KERNEL_DIR / code_file, dest / code_file)
    else:
        source = KERNEL_DIR / code_file
        text = ke.stamp_run_sha(source.read_text(), run_sha, source)
        if token_sha is not None:
            text = stamp_token_sha(text, token_sha, source)
        (dest / code_file).write_text(text)
    (dest / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dest


def served_arm(model_id: str) -> dict:
    """The one arm of a served run; the kernel refuses a run.json whose arms are not exactly this."""
    return {'name': f'served-{model_id}', 'model': f'openai/{model_id}', 'price_in': 0, 'price_out': 0}


def read_token(path: Path) -> bytes:
    """The bytes of the token file, checked; no message shows any of the token."""
    try:
        data = path.read_bytes()
    except OSError as e:
        raise SystemExit(f'--served-token-file {path}: {type(e).__name__}: {e.strerror}')
    lines = data.decode('utf-8', 'replace').strip().splitlines()
    if len(lines) != 1 or not TOKEN.fullmatch(lines[0].strip()):
        raise SystemExit(f'--served-token-file {path}: expected one line of 16 to 512 letters, digits or ._~+/=-')
    return data


def served_options(args: argparse.Namespace) -> dict | None:
    """The served part of run.json, or None for a hosted run; refuses a mix of the two."""
    given = [args.served_base, args.served_model, args.served_token_file]
    if not any(v is not None for v in given):
        if args.arms is None or args.budget_usd is None:
            raise SystemExit('a hosted run needs --arms and --budget-usd')
        return None
    if None in given:
        raise SystemExit('a served run needs --served-base, --served-model and --served-token-file together')
    clash = [flag for flag, value in (('--arms', args.arms), ('--budget-usd', args.budget_usd),
                                      ('--key-dataset', args.key_dataset or None),
                                      ('--max-time-minutes', args.max_time_minutes)) if value is not None]
    if clash:
        raise SystemExit(f'a served run takes no {", ".join(clash)}: its one arm is built here, no dollar guard '
                         'or teacher key belongs to it, and its sessions keep the entry\'s own time cap')
    if not SERVED_BASE.fullmatch(args.served_base):
        raise SystemExit(f'--served-base {args.served_base!r}: expected http://HOST:PORT/v1 or https://.../v1')
    if not SERVED_MODEL.fullmatch(args.served_model):
        raise SystemExit(f'--served-model {args.served_model!r}: the id the server lists, letters, digits, dot, '
                         'underscore, hyphen')
    return {'base': args.served_base, 'model': args.served_model}


def verify_only_arm() -> dict:
    """The one arm of a verify-only run: it names the output folder, and no model is behind it."""
    return {'name': 'verify-only', 'model': 'none', 'price_in': 0, 'price_out': 0}


def check_verify_only(args: argparse.Namespace) -> None:
    """A verify-only run makes no model call, so it takes its patches and no option of a model."""
    if args.start_patches is None:
        raise SystemExit('--verify-only needs --start-patches: the patches it verifies')
    clash = [flag for flag, value in (('--arms', args.arms), ('--budget-usd', args.budget_usd),
                                      ('--served-base', args.served_base), ('--served-model', args.served_model),
                                      ('--served-token-file', args.served_token_file),
                                      ('--key-dataset', args.key_dataset or None),
                                      ('--max-time-minutes', args.max_time_minutes),
                                      ('--clues', args.clues)) if value is not None]
    if clash:
        raise SystemExit(f'a verify-only run takes no {", ".join(clash)}: it makes no model call')


def protected_path(path: str) -> bool:
    name = Path(path).name
    if name in PROTECTED_NAMES or name.endswith(('.pth', '_test.py')) or (
            name.startswith('test_') and name.endswith('.py')):
        return True
    return name.endswith('.py') and bool(TEST_FOLDERS & {part.lower() for part in Path(path).parts[:-1]})


def unquote_git_path(raw: str) -> str:
    """A path of a diff line without its quotes and its a/ or b/ (_unquote_git_path of swegemma/models/task.py)."""
    s = raw.strip()
    if s.startswith('"'):
        end = 1
        while end < len(s) and not (s[end] == '"' and s[end - 1] != '\\'):
            end += 1
        s = s[1:end].encode('utf-8').decode('unicode_escape')
    else:
        s = s.split('\t', 1)[0].strip()
    return (s[2:] if s.startswith(('a/', 'b/')) else s).strip()


def patch_sections(text: str) -> list[list[str]]:
    """The paths of each file section of a patch, split as the harness splits a final patch before it drops the
    sections of protected files (strip_protected_files_from_patch of swegemma/harness/verification.py). The line
    counts of a hunk are followed, so a removed line that reads like a header starts no section."""
    sections, paths, lines, in_hunk, saw_hunk, git_header, old, new = [], [], 0, False, False, False, 0, 0
    for line in text.splitlines():
        header = line.startswith('diff --git ')
        if lines and (header or (not in_hunk and line.startswith(('--- a/', '--- "a/', '--- /dev/null'))
                                 and (saw_hunk or not git_header))):
            sections.append(paths)
            paths, lines, in_hunk, saw_hunk, git_header, old, new = [], 0, False, False, False, 0, 0
        lines += 1
        if header:
            in_hunk, saw_hunk, git_header, old, new = False, False, True, 0, 0
            match = re.match(r'^diff --git ("?a/.*?"?) ("?b/.*?"?)$', line)
            paths += [p for p in map(unquote_git_path, match.groups() if match else ()) if p]
        elif line.startswith('@@ '):
            in_hunk = saw_hunk = True
            match = re.match(r'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@', line)
            if match:
                old, new = (1 if match.group(i) is None else int(match.group(i)) for i in (2, 4))
            in_hunk = not (match and old <= 0 and new <= 0)
        elif in_hunk and line.startswith((' ', '+', '-', '\\')):
            old, new = old - (line[0] in ' -'), new - (line[0] in ' +')
            in_hunk = old > 0 or new > 0
        else:
            in_hunk = False
            if not saw_hunk:
                paths += [p for prefix in PATH_LINES if line.startswith(prefix)
                          if (p := unquote_git_path(line[len(prefix):]))][:1]
    return sections + ([paths] if lines else [])


def stripped_files(text: str) -> tuple[int, int]:
    """How many files of a patch the harness drops from a final patch, and how many files the patch names."""
    named = [paths for paths in patch_sections(text) if paths]
    return sum(any(protected_path(p) for p in paths if p != '/dev/null') for paths in named), len(named)


def read_start_patches(folder: Path, task_ids: list[str], samples: int) -> dict[str, str]:
    """The start patch of every session of the run, by <task_id>.s<N>: the file <task_id>.s<N>.patch, else
    <task_id>.patch for the samples of a task without a file of their own. A session without a file refuses the
    run, so a run names exactly the sessions it starts; so does a file that is empty or not UTF-8, and one that
    changes only files the harness drops from a final patch, which would be graded as an empty patch."""
    if not folder.is_dir():
        raise SystemExit(f'--start-patches {folder} is not a folder')
    texts, problems = {}, []
    for task_id in task_ids:
        for sample in range(samples):
            name = f'{task_id}.s{sample}'
            path = next((p for p in (folder / f'{name}.patch', folder / f'{task_id}.patch') if p.is_file()), None)
            if path is None:
                problems.append(f'no {name}.patch or {task_id}.patch')
                continue
            try:
                # Bytes, not read_text: the patch of a file with CRLF lines must keep them.
                text = path.read_bytes().decode('utf-8')
            except (OSError, UnicodeDecodeError) as e:
                problems.append(f'{path.name}: {type(e).__name__}')
                continue
            if not text.strip():
                problems.append(f'{path.name} is empty')
            elif (files := stripped_files(text))[0] and files[0] == files[1]:
                problems.append(f'{path.name} changes only tests or runner configuration, which the harness drops '
                                'from a final patch: it would be graded as an empty patch')
            texts[name] = text
    if problems:
        raise SystemExit(f'--start-patches {folder}: ' + '; '.join(problems))
    return texts


def read_clues(path: Path, task_ids: list[str]) -> dict[str, str]:
    """The clue of every task of the run, by task id: one line that the kernel puts at the end of the task's
    statement. A task without a clue refuses the run, and so does a clue of a task outside it, so a run names
    exactly the clues its sessions read."""
    try:
        clues = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise SystemExit(f'--clues {path}: expected a JSON object {{task_id: text}}: {e!r}')
    if not isinstance(clues, dict) or not all(isinstance(text, str) for text in clues.values()):
        raise SystemExit(f'--clues {path}: expected a JSON object {{task_id: text}}')
    problems = [f'no clue for {task_id}' for task_id in task_ids if task_id not in clues]
    for task_id, text in clues.items():
        if task_id not in task_ids:
            problems.append(f'{task_id} is not a task of the run')
        elif not text.strip():
            problems.append(f'the clue of {task_id} is empty')
        elif len(text) > CLUE_MAX:
            problems.append(f'the clue of {task_id} has {len(text)} characters, more than {CLUE_MAX}')
        elif '\n' in text:
            problems.append(f'the clue of {task_id} has a newline')
    if problems:
        raise SystemExit(f'--clues {path}: ' + '; '.join(problems))
    return clues


def check_kernel_use(name: str, served: bool) -> None:
    """A served run only on a devobot-served kernel, and nothing else there, so that kernel never holds the teacher
    key secret that the agent's commands, run as the kernel's user, could reach."""
    if served and not SERVED_KERNEL.fullmatch(name):
        raise SystemExit(f'--kernel {name}: a served run goes to a kernel named devobot-served or devobot-served-*, '
                         'which the teacher key secret was never attached to')
    if not served and SERVED_KERNEL.fullmatch(name):
        raise SystemExit(f'--kernel {name}: devobot-served kernels are kept for served runs, without the teacher key '
                         'secret; use another kernel name')


def stamp_token_sha(text: str, token_sha: str, where: Path) -> str:
    if text.split('\n').count(TOKEN_SHA_LINE) != 1:
        raise SystemExit(f'{where} holds the line {TOKEN_SHA_LINE!r} other than once; nothing pushed')
    return text.replace(TOKEN_SHA_LINE, f"EXPECTED_TOKEN_SHA256 = '{token_sha}'")


def cmd_run(args: argparse.Namespace) -> None:
    label = check_label(args.label)
    name = ke.validate_kernel_name(args.kernel)
    kernel_text = (KERNEL_DIR / 'teacher.py').read_text()
    ke.check_run_sha_line(kernel_text, KERNEL_DIR / 'teacher.py')
    served = None if args.verify_only else served_options(args)
    if args.verify_only:
        # It holds no key and no token, so the rule that keeps a served kernel free of the teacher key is not asked.
        check_verify_only(args)
    else:
        check_kernel_use(name, served is not None)
    hosted = served is None and not args.verify_only
    token = None
    if args.verify_only:
        arms = [verify_only_arm()]
    elif served is not None:
        stamp_token_sha(kernel_text, '', KERNEL_DIR / 'teacher.py')
        token = read_token(Path(args.served_token_file))
        arms = [served_arm(served['model'])]
    else:
        arms = read_arms(Path(args.arms))
    task_ids = read_tasks(Path(args.tasks), args.arm)
    if hosted and not 0 < args.budget_usd <= BUDGET_CAP:
        raise SystemExit(f'--budget-usd {args.budget_usd:g}: a teacher run spends more than 0 and at most '
                         f'{BUDGET_CAP:g} dollars (A4)')
    if args.samples < 1 or args.concurrency < 1:
        raise SystemExit('--samples and --concurrency must be at least 1')
    if args.max_time_minutes is not None and args.max_time_minutes <= 0:
        raise SystemExit('--max-time-minutes must be positive')
    start_patches = None
    if args.start_patches is not None:
        start_patches = read_start_patches(Path(args.start_patches), task_ids, args.samples)
    clues = None if args.clues is None else read_clues(Path(args.clues), task_ids)
    check_submission(Path(args.submission), len(task_ids) * args.samples)
    run_cfg = {'label': label, 'arms': arms, 'task_ids': task_ids, 'samples': args.samples, 'seed': args.seed,
               'concurrency': args.concurrency, 'budget_usd': args.budget_usd, 'sweep_arm': args.arm,
               **train_hashes(args.arm)}
    if not hosted:
        del run_cfg['budget_usd']
    if served is not None:
        run_cfg['served'] = served
    if start_patches is not None:
        run_cfg['start_patches'] = {session: hashlib.sha256(text.encode()).hexdigest()
                                    for session, text in start_patches.items()}
        stripped = {session: stripped_files(text)[0] for session, text in start_patches.items()}
        run_cfg['start_patch_stripped_files'] = stripped
        if any(stripped.values()):
            print(f'warning: {sum(n > 0 for n in stripped.values())} of {len(stripped)} start patches change tests or '
                  'runner configuration, which the harness drops from a final patch, so that part is not graded: '
                  + ', '.join(f'{session} ({n} files)' for session, n in stripped.items() if n))
    if clues is not None:
        run_cfg['clues'] = {task_id: hashlib.sha256(text.encode()).hexdigest() for task_id, text in clues.items()}
    if args.verify_only:
        run_cfg['verify_only'] = True
    if args.max_time_minutes is not None:
        run_cfg['max_time_minutes'] = args.max_time_minutes
    run_dir = RUNS_DIR / label
    if (run_dir / 'output').exists():
        raise SystemExit(f'{label} already has output/; choose a new label')
    ke.check_kernel_free(slug(name))
    upload = run_dir / 'upload'
    if upload.exists():
        shutil.rmtree(upload)
    upload.mkdir(parents=True)
    shutil.copyfile(args.submission, upload / 'submission.zip')
    run_json = json.dumps(run_cfg, indent=1)
    (upload / 'run.json').write_text(run_json)
    (upload / 'dataset-metadata.json').write_text(json.dumps(
        {'title': DATASET_NAME, 'id': DATASET, 'licenses': [{'name': 'CC0-1.0'}]}, indent=1))
    (run_dir / 'run.json').write_text(run_json)
    print(f'run config: {run_json}')
    if start_patches is not None:
        (upload / START_PATCHES_FILE).write_bytes(json.dumps(start_patches).encode())
    if clues is not None:
        (upload / CLUES_FILE).write_bytes(json.dumps(clues).encode())
    if token is not None:
        (upload / SERVED_TOKEN_FILE).write_bytes(token)
    try:
        if ke.dataset_exists(DATASET):
            ke.kaggle('datasets', 'version', '-p', str(upload), '-m', label, '--dir-mode', 'zip')
        else:
            ke.kaggle('datasets', 'create', '-p', str(upload), '--dir-mode', 'zip')
    finally:
        # The private dataset is the token's only copy outside the owner's file.
        (upload / SERVED_TOKEN_FILE).unlink(missing_ok=True)
    ke.wait_dataset_ready(dataset=DATASET)
    ke.wait_dataset_serves(run_json, dataset=DATASET)
    kernel_dir = prepare_kernel(run_dir / 'kernel', name, key_dataset=args.key_dataset,
                                run_sha=hashlib.sha256((upload / 'run.json').read_bytes()).hexdigest(),
                                token_sha=None if token is None else hashlib.sha256(token).hexdigest())
    # Until this push succeeds the label has no kernel, rather than one that holds another run.
    (run_dir / 'kernel.txt').unlink(missing_ok=True)
    ke.kaggle('kernels', 'push', '-p', str(kernel_dir))
    (run_dir / 'kernel.txt').write_text(name)
    (run_dir / 'pushed_at.txt').write_text(time.strftime('%Y-%m-%dT%H:%M:%S'))
    print(f'pushed {slug(name)}; check with: python tools/kaggle_teacher.py status --label {label}')


def cmd_access(args: argparse.Namespace) -> None:
    name = ke.validate_kernel_name(args.kernel)
    check_kernel_use(name, served=False)
    ke.check_kernel_free(slug(name))
    kernel_dir = prepare_kernel(RUNS_DIR / 'access' / name, name, 'access_check.py', args.key_dataset)
    ke.kaggle('kernels', 'push', '-p', str(kernel_dir))
    print(f'pushed {slug(name)}; read its log in the web editor or with: kaggle kernels output {slug(name)}')


def recorded_slug(label: str) -> str:
    name = ke.recorded_kernel(label, RUNS_DIR)
    if not name:
        raise SystemExit(f'{label} has no kernel.txt; it was never pushed')
    return slug(ke.validate_kernel_name(name))


def cmd_status(args: argparse.Namespace) -> None:
    ke.kaggle('kernels', 'status', recorded_slug(check_label(args.label)), check=False)


def cmd_pull(args: argparse.Namespace) -> None:
    label = check_label(args.label)
    kernel = recorded_slug(label)
    res = ke.kaggle('kernels', 'status', kernel, check=False, capture=True)
    status = ke.kernel_status(res.stdout + res.stderr)
    if status != 'COMPLETE':
        raise SystemExit(f'{kernel} is {status or "of unknown status"}, not COMPLETE; nothing pulled')
    label_dir = RUNS_DIR / label
    staging = Path(tempfile.mkdtemp(prefix='pull-', dir=label_dir))
    try:
        ke.kaggle('kernels', 'output', kernel, '-p', str(staging))
        tar = staging / 'results.tar.gz'
        if tar.exists() and not (staging / 'run_meta.json').exists():
            with tarfile.open(tar) as archive:
                archive.extractall(staging, filter='data')
        try:
            found = json.loads((staging / 'run_meta.json').read_text()).get('label')
        except (OSError, ValueError, AttributeError):
            found = None
        if found != label:
            raise SystemExit(f'{kernel} holds the output of {found or "no labelled run"}, not {label}; '
                             'nothing moved; read its log')
        ke.move_into(staging, label_dir / 'output')
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    for summary in sorted((label_dir / 'output').glob('*/summary.json')):
        arm = json.loads(summary.read_text())
        print(f'{arm["arm"]}: {arm["resolved"]}/{arm["sessions"]} resolved, {arm["skipped_sessions"]} not run, '
              f'{arm.get("start_patch_skipped", 0)} skipped for a start patch that did not apply, '
              f'{arm.get("setup_skipped", 0)} ended before their start patch was tried, '
              f'{arm.get("no_verdict_sessions", 0)} verified without a verdict, '
              f'{arm["dollars"]:.4f} dollars, stopped: {arm.get("stopped")}, failure: {arm.get("failure")}')


def session_requests(rows: list[dict]) -> list[dict]:
    """Call rows with the full request of each call in 'messages', rebuilt along its session and kind."""
    chains: dict[tuple, list[dict]] = {}
    for row in rows:
        chains.setdefault((row.get('task'), row.get('sample'), row.get('kind', 'agent')), []).append(row)
    rebuilt = {key: iter(dk.rebuild_requests(chain)) for key, chain in chains.items()}
    return [{**row, 'messages': next(rebuilt[(row.get('task'), row.get('sample'), row.get('kind', 'agent'))])}
            for row in rows]


def tool_arguments(call: dict) -> dict:
    try:
        args = json.loads(call.get('arguments') or '{}')
    except (TypeError, ValueError):
        return {}
    return args if isinstance(args, dict) else {}


def generated_text(record: dict) -> str:
    """What the model wrote in one call: thought text, text and its tool calls."""
    calls = [f'{c.get("name")} {c.get("arguments") or ""}' for c in record.get('tool_calls') or []]
    return '\n'.join([record.get('reasoning') or '', record.get('content') or '', *calls])


def session_filters(session: dict, calls: list[dict], token_budget: int, count_tokens, blocks) -> dict:
    """Every filter of amendment A1 for one session, and whether it passes them all."""
    records = [c['response_record'] for c in calls if c.get('kind', 'agent') == 'agent']
    tool_calls = [c for r in records for c in r.get('tool_calls') or []]
    commands = [tool_arguments(c).get('command') for c in tool_calls if c.get('name') == 'run_command']
    paths = [value for c in tool_calls for key in PATH_ARGUMENTS
             if isinstance(value := tool_arguments(c).get(key), str)]
    exclusion = None
    if blocks is not None:
        row = {'instance_id': session['task'], 'repo': session.get('repo'), 'base_commit': session.get('base_commit')}
        exclusion = te.row_reason(row, blocks) or te.paths_reason(paths, blocks)
    thoughts = [count_tokens(r.get('reasoning') or '') for r in records]
    texts = [generated_text(r) for r in records]
    generated = sum(count_tokens(t) for t in texts)
    out = {'task': session['task'], 'sample': session.get('sample', 0), 'repo': session.get('repo'),
           'resolved': session.get('resolved') is True,
           'no_network': not any(dk.uses_network(c) for c in commands if isinstance(c, str)),
           'exclusion': exclusion, 'max_thought_tokens': max(thoughts, default=0),
           'generated_tokens': generated, 'generated_chars': sum(len(t) for t in texts), 'calls': len(records)}
    out['thought_ok'] = out['max_thought_tokens'] <= THOUGHT_MAX
    out['within_budget'] = generated <= token_budget
    out['passes'] = (out['resolved'] and out['no_network'] and exclusion is None and out['thought_ok']
                     and out['within_budget'])
    return out


def select_sessions(rows: list[dict]) -> tuple[list[dict], dict]:
    """The passing sessions, shortest first, at most TASK_CAP per task and REPO_CAP per repository."""
    kept, per_task, per_repo = [], {}, {}
    dropped = {'task_cap': 0, 'repository_cap': 0}
    for row in sorted((r for r in rows if r['passes']), key=lambda r: (r['generated_tokens'], r['task'], r['sample'])):
        if per_task.get(row['task'], 0) >= TASK_CAP:
            dropped['task_cap'] += 1
        elif per_repo.get(row['repo'], 0) >= REPO_CAP:
            dropped['repository_cap'] += 1
        else:
            per_task[row['task']] = per_task.get(row['task'], 0) + 1
            per_repo[row['repo']] = per_repo.get(row['repo'], 0) + 1
            kept.append({k: row[k] for k in ('task', 'sample', 'repo', 'generated_tokens')})
    return kept, dropped


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []


def summarize_arm(arm_dir: Path, token_budget: int, count_tokens, blocks, task_ids: list[str] | None = None) -> dict:
    sessions = read_rows(arm_dir / 'sessions.jsonl')
    calls = read_rows(arm_dir / 'calls.jsonl')
    # Calls the kernel priced but could not record: their dollars and their pricing still count.
    unrecorded = read_rows(arm_dir / 'unrecorded.jsonl')
    by_session: dict[tuple, list[dict]] = {}
    for call in calls:
        by_session.setdefault((call.get('task'), call.get('sample')), []).append(call)
    ran = [s for s in sessions if not s.get('skipped')]
    failed = [s for s in ran if s.get('model_error')]
    rows = [session_filters(s, by_session.get((s['task'], s.get('sample', 0)), []), token_budget, count_tokens,
                            blocks) for s in ran]
    verified = [r for r in rows if r['resolved'] and r['no_network']]
    verified_keys = {(r['task'], r['sample']) for r in verified}
    verified_calls = [c for key in verified_keys for c in by_session.get(key, []) if c.get('kind', 'agent') == 'agent']
    timed = [c for c in calls if c.get('kind', 'agent') == 'agent' and c.get('latency_s')
             and (c.get('usage') or {}).get('completion_tokens')]
    kept, dropped = select_sessions(rows)
    filters = {'resolved': sum(not r['resolved'] for r in rows), 'network': sum(not r['no_network'] for r in rows),
               'exclusion': sum(r['exclusion'] is not None for r in rows),
               'thought': sum(not r['thought_ok'] for r in rows),
               'token_budget': sum(not r['within_budget'] for r in rows), **dropped}
    latency = sum(c['latency_s'] for c in timed)
    return {
        'verified': sorted({r['task'] for r in verified}),
        'sessions': len(ran),
        # A failed install is per task and shared by the arms, so G1 reads it apart from the budget guard's skips.
        'skipped_sessions': sum(1 for s in sessions if s.get('skipped') and s.get('skipped') not in SKIPS_APART),
        'install_skipped': sum(1 for s in sessions if s.get('skipped') == 'install'),
        'start_patch_skipped': sum(1 for s in sessions if s.get('skipped') == 'start_patch'),
        'setup_skipped': sum(1 for s in sessions if s.get('skipped') == 'setup'),
        'no_verdict_sessions': sum(1 for s in ran if s.get('no_verdict')),
        'install_failed_tasks': sorted({s['task'] for s in sessions if s.get('skipped') == 'install'}),
        'failed_sessions': len(failed),
        'transient_model_errors': sum(s.get('transient_model_errors') or 0 for s in ran),
        # A task asked but never in sessions.jsonl (a kill of the kernel) is asked and not ran.
        'tasks_asked': len(task_ids) if task_ids is not None else len({s['task'] for s in sessions}),
        'ran_tasks': sorted({s['task'] for s in ran if not s.get('model_error')}),
        'calls': len(calls) + len(unrecorded),
        'unrecorded_calls': len(unrecorded),
        'cost_usd': round(sum(c.get('dollars') or 0.0 for c in calls + unrecorded), 6),
        'cost_fallback_calls': sum(c.get('cost_source') != 'router' for c in calls + unrecorded),
        'reasoning_share': (sum(bool((c['response_record'].get('reasoning') or '').strip()) for c in verified_calls)
                            / len(verified_calls)) if verified_calls else None,
        'network_dropped': filters['network'],
        'output_tps': round(sum(c['usage']['completion_tokens'] for c in timed) / latency, 2) if latency else None,
        'median_generated_chars': statistics.median(r['generated_chars'] for r in verified) if verified else None,
        'filters': filters,
        'kept': kept,
        'session_filters': rows,
    }


def summarize_output(out: Path, arms: list[str], token_budget: int, count_tokens, blocks=None,
                     task_ids: list[str] | None = None) -> dict:
    """Per arm the readings of G1 and the filters of A1; blocks None leaves out the exclusion rule, task_ids None
    takes the tasks asked from sessions.jsonl."""
    return {name: summarize_arm(out / name, token_budget, count_tokens, blocks, task_ids) for name in arms}


def cmd_summarize(args: argparse.Namespace) -> None:
    import train_render

    label = check_label(args.label)
    out = RUNS_DIR / label / 'output'
    try:
        meta = json.loads((out / 'run_meta.json').read_text())
    except (OSError, ValueError) as e:
        raise SystemExit(f'{label}: {e}; pull it first')
    tokenizer = train_render.load_tokenizer(args.tokenizer)
    count = lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids) if text else 0  # noqa: E731
    blocks = te.load_blocks(te.read_packages())
    arms = summarize_output(out, [a['name'] for a in meta['run_cfg']['arms']], args.token_budget, count, blocks,
                            meta['run_cfg'].get('task_ids'))
    summary = {'label': label, 'token_budget': args.token_budget, 'thought_max': THOUGHT_MAX, 'task_cap': TASK_CAP,
               'repository_cap': REPO_CAP, 'arms': arms}
    path = RUNS_DIR / label / 'summary.json'
    path.write_text(json.dumps(summary, indent=1) + '\n')
    print('arm         sessions  verified  dropped(net)  kept  dollars   share  tok/s  median chars')
    for name, arm in arms.items():
        share = f'{arm["reasoning_share"]:.2f}' if arm['reasoning_share'] is not None else '-'
        print(f'{name:10s}  {arm["sessions"]:8d}  {len(arm["verified"]):8d}  {arm["network_dropped"]:12d}  '
              f'{len(arm["kept"]):4d}  {arm["cost_usd"]:7.4f}  {share:>5s}  {arm["output_tps"]!s:>5s}  '
              f'{arm["median_generated_chars"]}')
        print(f'            filters: {arm["filters"]}')
    for name, arm in arms.items():
        print(f'{name}: asked {arm["tasks_asked"]}, ran {len(arm["ran_tasks"])}, skipped {arm["skipped_sessions"]}, '
              f'failed {arm["failed_sessions"]}, transient model errors {arm["transient_model_errors"]}; '
              f'{arm["cost_fallback_calls"]} of {arm["calls"]} calls priced by fallback; '
              f'{arm["install_skipped"]} sessions skipped for a failed install '
              f'({len(arm["install_failed_tasks"])} tasks), {arm["start_patch_skipped"]} for a start patch that did '
              f'not apply, {arm["setup_skipped"]} ended before their start patch was tried, '
              f'{arm["no_verdict_sessions"]} verified without a verdict')
    print(f'wrote {path}')


def tool_names(call: dict) -> list:
    return [c.get('name') for c in (call.get('response_record') or {}).get('tool_calls') or []]


LIMIT_ENDINGS = (('exceeded session timeout', 'time cap'), ('exceeded tool call budget', 'call limit'),
                 ('exceeded turns budget', 'turn limit'), ('maximum allowed LLM turns', 'turn limit'))
NO_SUBMIT = 'Agent completed execution without calling submit_patch'


def session_ending(session: dict, agent_calls: list[dict]) -> str:
    """How the harness ended a session (swegemma/harness/agent_runner.py). The agent loop's own error, which the
    kernel keeps as agent.error because verification overwrites the result's error whenever a patch exists, names
    the time cap, the tool-call limit and the turn limit; an exception there is a model error when the last model
    call failed, else a harness error; with no error the loop ended on a submit_patch call or, the only other way
    out of it, at the nudge limit. A row without the agent part (the session raised before the loop returned) is
    read from the result's error and the calls instead."""
    if session.get('skipped'):
        return f'not run ({session["skipped"]})'
    agent = session.get('agent')
    if isinstance(agent, dict):
        error = agent.get('error') or ''
        for needle, ending in LIMIT_ENDINGS:
            if needle in error:
                return ending
        if error.startswith('Sandbox execution error'):
            return 'model error' if session.get('model_error') else 'harness error'
        if error and not error.startswith(NO_SUBMIT):
            return 'harness error'
        return 'submitted' if agent.get('patch_submitted') else 'nudge limit'
    if session.get('model_error'):
        return 'model error'
    error = session.get('error') or ''
    for needle, ending in LIMIT_ENDINGS:
        if needle in error:
            return ending
    if error and not error.startswith(NO_SUBMIT):
        return 'harness error'
    trailing = 0
    for call in reversed(agent_calls):
        if tool_names(call):
            break
        trailing += 1
    if trailing >= 4:
        return 'nudge limit'
    if any('submit_patch' in tool_names(c) for c in agent_calls):
        return 'submitted'
    return 'not known'


def served_rows(arm_dir: Path) -> list[dict]:
    calls = read_rows(arm_dir / 'calls.jsonl')
    by_session: dict[tuple, list[dict]] = {}
    for call in calls:
        by_session.setdefault((call.get('task'), call.get('sample')), []).append(call)
    rows = []
    for session in read_rows(arm_dir / 'sessions.jsonl'):
        own = sorted(by_session.get((session['task'], session.get('sample', 0)), []), key=lambda c: c.get('call', 0))
        agent = [c for c in own if c.get('kind', 'agent') == 'agent']
        compaction = [c for c in own if c.get('kind') == 'compaction']
        completion = [(c.get('usage') or {}).get('completion_tokens') or 0 for c in own]
        answered = sum(len(tool_names(c)) for c in agent)
        rows.append({
            'task': session['task'], 'sample': session.get('sample', 0), 'resolved': session.get('resolved'),
            'seconds': session.get('seconds'), 'ending': session_ending(session, agent),
            'model_calls': session.get('calls', len(own)),
            'tool_calls': session['tool_calls'] if session.get('tool_calls') is not None else answered,
            'length_calls': sum((c.get('response_record') or {}).get('finish_reason') == 'length' for c in own),
            'multi_tool_calls': sum(len(tool_names(c)) >= 2 for c in agent),
            'no_tool_calls': sum(not tool_names(c) for c in agent),
            'compaction_completion_tokens': [(c.get('usage') or {}).get('completion_tokens') for c in compaction],
            'max_completion_tokens': max(completion, default=None),
            'patch_empty': None if session.get('patch_chars') is None else session['patch_chars'] == 0,
            'agent_error': (session.get('agent') or {}).get('error'), 'error': session.get('error'),
            'model_error': session.get('model_error')})
    return rows


def flat_params(params: dict, prefix: str = '') -> dict:
    """extra_body.top_k style paths of a nested parameter object."""
    out = {}
    for key, value in (params or {}).items():
        if isinstance(value, dict):
            out.update(flat_params(value, f'{prefix}{key}.'))
        else:
            out[f'{prefix}{key}'] = value
    return out


def params_difference(sent: dict, scorer: dict) -> list[str]:
    a, b = flat_params(sent), flat_params(scorer)
    return [f'{k}: sent {a.get(k)!r}, scorer {b.get(k)!r}' for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]


def served_report(out: Path, arm: str, scorer_params: dict | None = None) -> dict:
    """Per session how it ended and what its calls looked like, the totals, and the distinct parameter sets the
    kernel sent, each compared with the scorer's recorded call when one is given."""
    rows = served_rows(out / arm)
    ran = [r for r in rows if not r['ending'].startswith('not run')]
    endings: dict[str, int] = {}
    for row in rows:
        endings[row['ending']] = endings.get(row['ending'], 0) + 1
    totals = {'sessions': len(ran), 'resolved': sum(bool(r['resolved']) for r in ran), 'endings': endings,
              'seconds': round(sum(r['seconds'] or 0 for r in ran), 1),
              **{key: sum(r[key] for r in ran) for key in ('model_calls', 'tool_calls', 'length_calls',
                                                           'multi_tool_calls', 'no_tool_calls')},
              'compaction_calls': sum(len(r['compaction_completion_tokens']) for r in ran),
              'max_completion_tokens': max((r['max_completion_tokens'] or 0 for r in ran), default=None),
              'empty_patches': sum(r['patch_empty'] is True for r in ran)}
    sets: list[dict] = []
    for call in read_rows(out / arm / 'calls.jsonl'):
        params = call.get('sent_params')
        found = next((s for s in sets if s['params'] == params), None)
        if found is None:
            sets.append(found := {'params': params, 'calls': 0})
        found['calls'] += 1
    if scorer_params is not None:
        for entry in sets:
            entry['differs_from_scorer'] = params_difference(entry['params'], scorer_params)
    return {'arm': arm, 'sessions': rows, 'totals': totals, 'sent_params': sets}


def cmd_served_report(args: argparse.Namespace) -> None:
    label = check_label(args.label)
    out = RUNS_DIR / label / 'output'
    try:
        meta = json.loads((out / 'run_meta.json').read_text())
    except (OSError, ValueError) as e:
        raise SystemExit(f'{label}: {e}; pull it first')
    served = meta['run_cfg'].get('served')
    if not served:
        raise SystemExit(f'{label} is not a served run; use summarize')
    scorer = None
    if args.scorer_request:
        try:
            # Only the parameter names and values of the scorer's call are read, never its messages.
            scorer = json.loads(Path(args.scorer_request).read_text())['params']
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise SystemExit(f'{args.scorer_request}: no params of a recorded call: {e!r}')
    report = served_report(out, served_arm(served['model'])['name'], scorer)
    report.update(label=label, served=served)
    path = RUNS_DIR / label / 'served_report.json'
    path.write_text(json.dumps(report, indent=1) + '\n')
    print('task                            s  res   secs  ending         calls tools len  2+  none compaction    '
          'max out  empty')
    for r in report['sessions']:
        compaction = ','.join(str(t) for t in r['compaction_completion_tokens']) or '-'
        print(f'{r["task"][:30]:30s}  {r["sample"]:1d}  {str(r["resolved"])[:5]:5s}  {r["seconds"]!s:>5s}  '
              f'{r["ending"]:13s}  {r["model_calls"]:5d} {r["tool_calls"]!s:>5s} {r["length_calls"]:3d}  '
              f'{r["multi_tool_calls"]:2d}  {r["no_tool_calls"]:4d}  {compaction:12s}  '
              f'{r["max_completion_tokens"]!s:>7s}  {r["patch_empty"]}')
        said = [f'{what}: {r[key]}' for what, key in (('agent', 'agent_error'), ('result', 'error'),
                                                      ('model error', 'model_error')) if r.get(key)]
        if said:
            print('    ' + '; '.join(said))
    t = report['totals']
    print(f'totals: {t["resolved"]} of {t["sessions"]} resolved, endings {t["endings"]}, {t["model_calls"]} model '
          f'calls, {t["tool_calls"]} tool calls, {t["length_calls"]} at the length limit, {t["multi_tool_calls"]} '
          f'with 2 or more tool calls, {t["no_tool_calls"]} without a tool call, {t["compaction_calls"]} compaction '
          f'calls, largest completion {t["max_completion_tokens"]} tokens, {t["empty_patches"]} empty patches, '
          f'{t["seconds"]} s of sessions')
    for entry in report['sent_params']:
        note = ''
        if 'differs_from_scorer' in entry:
            differs = entry['differs_from_scorer']
            note = '; same as the scorer\'s call' if not differs else f'; differs from the scorer\'s call: {differs}'
        print(f'sent params of {entry["calls"]} calls: {json.dumps(entry["params"], sort_keys=True)}{note}')
    print(f'wrote {path}')


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run', help='upload run.json and the submission, then push the teacher kernel')
    r.add_argument('--label', required=True)
    r.add_argument('--arms', help='JSON file {"arms": [...]}, with the pins of A2 (a hosted run)')
    r.add_argument('--tasks', required=True, help='file with one task id per line')
    r.add_argument('--submission', required=True, help='submission zip that tools/pack.py passes')
    r.add_argument('--budget-usd', type=float, help=f'run cap in dollars, at most {BUDGET_CAP:g} (a hosted run)')
    r.add_argument('--served-base', help='a served run: the rented server, http://HOST:PORT/v1 or https://.../v1')
    r.add_argument('--served-model', help='a served run: the id the server lists, e.g. g31a')
    r.add_argument('--served-token-file', help='a served run: a local file with the server\'s token on one line')
    r.add_argument('--start-patches', help='folder of start patches, <task_id>.s<N>.patch for sample N or '
                                           '<task_id>.patch: each session starts with its patch applied to the '
                                           'workspace, uncommitted')
    r.add_argument('--verify-only', action='store_true',
                   help='with --start-patches: no model call, each start patch goes straight to verification')
    r.add_argument('--clues', help='JSON file {task_id: text}: each task\'s statement ends with its text, one line of '
                                   f'at most {CLUE_MAX} characters, for every session of the task')
    r.add_argument('--samples', type=int, default=1, help='sessions per task and arm')
    r.add_argument('--concurrency', type=int, default=4)
    r.add_argument('--max-time-minutes', type=float, help='agent cap per session instead of the submission\'s')
    r.add_argument('--seed', type=int, default=0, help='recorded in run.json')
    r.add_argument('--kernel', required=True)
    r.add_argument('--key-dataset', action='store_true', help=f'also mount {KEY_DATASET}')
    r.add_argument('--arm', choices=('plain', 'deps'), default='plain',
                   help='sweep arm of the tasks: deps installs each task\'s install lines before its sessions')
    r.set_defaults(fn=cmd_run)
    a = sub.add_parser('access', help='push notebooks/teacher/access_check.py under the kernel name')
    a.add_argument('--kernel', required=True)
    a.add_argument('--key-dataset', action='store_true', help=f'also mount {KEY_DATASET}')
    a.set_defaults(fn=cmd_access)
    s = sub.add_parser('status')
    s.add_argument('--label', required=True)
    s.set_defaults(fn=cmd_status)
    p = sub.add_parser('pull', help='download the output of a COMPLETE kernel into results/teacher/<label>/output')
    p.add_argument('--label', required=True)
    p.set_defaults(fn=cmd_pull)
    m = sub.add_parser('summarize', help='write results/teacher/<label>/summary.json with the filters of A1')
    m.add_argument('--label', required=True)
    m.add_argument('--token-budget', type=int, required=True,
                   help='largest generated part of a kept session in served tokens (B, from the slowdown of G0)')
    m.add_argument('--tokenizer', default=None, help='served tokenizer.json (default: train_render.TOKENIZER_PATH)')
    m.set_defaults(fn=cmd_summarize)
    v = sub.add_parser('served-report', help='how each session of a served run ended, written to '
                                             'results/teacher/<label>/served_report.json')
    v.add_argument('--label', required=True)
    v.add_argument('--scorer-request', help='a request_NNNN.json of the eval kernel: its params are compared with '
                                            'the parameters each served call sent')
    v.set_defaults(fn=cmd_served_report)
    args = ap.parse_args(argv)
    if args.cmd == 'summarize' and args.tokenizer is None:
        import train_render

        args.tokenizer = str(train_render.TOKENIZER_PATH)
    args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
