"""Kaggle CPU kernel: gold-patch soundness sweep in the environment the dev runs use.

The dev runs verify patches with the harness's subprocess sandbox inside the Kaggle
image. That is a different environment from the local subprocess sweep and from the
local Docker sweep, and the three disagree on many fastapi tasks, so the only reliable
list of usable dev tasks comes from running the same check here. The logic mirrors
tools/soundness.py. No model and no GPU are involved.

The source is the fresh dev set when a devobot-fresh dataset is mounted, under
datasets/<owner>/ or right under the input root (gold patches from devobot-fresh-gold,
every task in the plain arm and the src-layout tasks also in the paths arm), the training
pool the same way when devobot-train is mounted (gold from devobot-train-gold), else the
competition tasks with their own patches in the plain arm. Arm deps (the training pool only) first runs a task's
install lines, when they pass the allow-list, into a venv of its own with internet on, then checks the task with that
venv and the workspace src directory on the sandbox path. The run options (arms, task ids, install concurrency) are
written into SWEEP_OPTIONS by tools/kaggle_sweep.py run. Both sets mounted is refused. Each gold patch first goes
through the steps an agent run takes to submit a patch, and the diff collected there is
what the verifier gets; a pair whose diff cannot be collected is not verified. The roots come from DEVOBOT_KAGGLE_INPUT,
DEVOBOT_KAGGLE_WORKING and DEVOBOT_TMP, so the tests can run it on synthetic tasks.
"""

import asyncio
import glob
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

T_START = time.time()

assert sys.version_info[:2] == (3, 12), (
    f'kernel runs Python {sys.version.split()[0]}; the docker_image pin in kernel-metadata.json was not applied')

INPUT = Path(os.environ.get('DEVOBOT_KAGGLE_INPUT', '/kaggle/input'))
WORKING = Path(os.environ.get('DEVOBOT_KAGGLE_WORKING', '/kaggle/working'))
TMP = Path(os.environ.get('DEVOBOT_TMP', '/tmp'))
FRESH_WORK = TMP / 'fresh'
WHEELHOUSE_DIR = INPUT / 'datasets' / 'metric' / 'gemma-4-developer-agent-wheelhouse'
DATA_DIR = INPUT / 'competitions' / 'gemma-4-developer-agent'
# Same verification timeout as the dev runs, so a task too slow to verify there is unsound here.
VERIFY_TIMEOUT = 300
CONCURRENCY = 3
# The command the agent runner and submit_patch use to take a patch (swegemma tools/execution.py).
# The launcher writes this run's options here; DEVOBOT_SWEEP_OPTIONS replaces them in the tests.
SWEEP_OPTIONS = '{}'
OPTIONS = json.loads(os.environ.get('DEVOBOT_SWEEP_OPTIONS') or SWEEP_OPTIONS)
ARMS = tuple(OPTIONS.get('arms') or ('plain', 'paths'))
INSTALL_CONCURRENCY = int(OPTIONS.get('install_concurrency', 4))
# pip runs from the kernel's interpreter; the tests name one that has pip and add offline options.
PIP_PYTHON = os.environ.get('DEVOBOT_PIP_PYTHON', sys.executable)
PIP_OPTIONS = tuple(json.loads(os.environ.get('DEVOBOT_PIP_OPTIONS', '[]')))
KEEP_INSTALLS = os.environ.get('DEVOBOT_KEEP_INSTALLS') == '1'
INSTALL_ROOT = TMP / 'deps'
PIP_CACHE = TMP / 'pip-cache'
DIFF_COMMAND = 'cd /workspace && (git diff --binary _swegemma_baseline 2>/dev/null || git diff --binary HEAD)'
PROBE_COMMANDS = {
    'sys_path': 'python3 -c "import sys; print(sys.path)"',
    'pytest': 'command -v pytest',
    'pytest_first_line': 'head -1 "$(command -v pytest)"',
    'sitecustomize': 'python3 -c "import sys; print(getattr(sys.modules.get(\'sitecustomize\'), \'__file__\', None))"',
}


def log(msg: str) -> None:
    print(f'[{time.time() - T_START:7.0f}s] {msg}', flush=True)


# >>> devset:shared
import hashlib
import json
import re
import shutil
import tarfile
from collections.abc import Callable, Container
from pathlib import Path

FRESH_TASK_FILES = {'fresh-pr': 'tasks_pr.jsonl', 'fresh-issue': 'tasks_issue.jsonl'}
SNAPSHOT_MEMBER = re.compile(r'[A-Za-z0-9._-]+\.tgz')
UNPACKED_MARKER = '.bundle.sha256'
# The name sorts before the harness's _host_env.pth: site reads .pth files in name order, and a host
# package of the same name would otherwise shadow the workspace's src directory.
WORKSPACE_PTH = '00_workspace_paths.pth'
VENV_PYTEST = '#!/bin/sh\nexec python3 -m pytest "$@"\n'


def resolve_source(name: str | None, data_dir: Path, fresh_dir: Path | None, work_dir: Path) -> dict:
    """Task file and snapshot directory of a task source; None is the competition mount."""
    if name in (None, 'competition'):
        return {'name': 'competition', 'tasks_path': data_dir / 'tasks.jsonl',
                'snapshots_dir': data_dir / 'snapshots', 'fresh': False}
    if name not in FRESH_TASK_FILES:
        raise ValueError(f'unknown task source {name!r}, expected competition or one of {sorted(FRESH_TASK_FILES)}')
    if fresh_dir is None:
        raise ValueError(f'task source {name} needs the devobot-fresh dataset, which is not mounted')
    return {'name': name, 'tasks_path': fresh_dir / FRESH_TASK_FILES[name],
            'snapshots_dir': work_dir / 'snapshots', 'fresh': True}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def guard_run_file(path: Path, expected: str, log: Callable[[str], None], refuse: Callable[[str], None]) -> None:
    """Refuse a session whose mounted run file is not the one the push tool hashed into the kernel text.

    The push tool waits until the service serves the new run file, but a kernel's mount can still hold the
    previous version, and a session on it repeats an earlier run. An empty expected is a kernel pushed by hand.
    """
    if not expected:
        log(f'stale mount guard off: this kernel text names no sha256 of {path.name}')
        return
    try:
        mounted = file_sha256(path)
    except OSError as e:
        refuse(f'cannot read the mounted {path.name}: {type(e).__name__}: {e}')
        return
    if mounted != expected:
        try:
            label = json.loads(path.read_bytes()).get('label')
        except (ValueError, AttributeError):
            label = None
        refuse(f'the mounted {path.name} is not the pushed one: label {label!r}, sha256 {mounted[:12]}, '
               f'pushed {expected[:12]}')
        return
    log(f'the mounted {path.name} is the pushed one: sha256 {mounted[:12]}')


def check_member(name: str, is_file: bool, ids: Container[str] | None, bundle: Path) -> None:
    if not is_file or not SNAPSHOT_MEMBER.fullmatch(name) or (ids is not None and name[:-len('.tgz')] not in ids):
        raise ValueError(f'{bundle.name}: unexpected member {name!r}, expected <id>.tgz files of manifest ids only')


def extract_bundle(bundle: Path, dest: Path, ids: Container[str] | None = None) -> None:
    """Write every member of the bundle into dest, after checking that each is a plain snapshot file."""
    with tarfile.open(bundle) as tar:
        members = tar.getmembers()
        for member in members:
            check_member(member.name, member.isreg(), ids, bundle)
        dest.mkdir(parents=True, exist_ok=True)
        for member in members:
            with tar.extractfile(member) as src, (dest / member.name).open('wb') as out:
                for chunk in iter(lambda: src.read(1 << 20), b''):
                    out.write(chunk)


def copy_bundle_dir(bundle: Path, dest: Path, ids: Container[str]) -> None:
    """The same for a bundle that Kaggle unpacked into a directory of snapshot files."""
    entries = sorted(bundle.iterdir())
    for entry in entries:
        check_member(entry.name, entry.is_file() and not entry.is_symlink(), ids, bundle)
    dest.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        shutil.copyfile(entry, dest / entry.name)


def unpack_snapshots(fresh_dir: Path, work_dir: Path, wanted: list[str] | None = None) -> int:
    """Check and unpack the snapshot bundle into work_dir/snapshots; return the number of snapshot files."""
    manifest = json.loads((fresh_dir / 'manifest.json').read_text())
    tasks = manifest['tasks']
    ids = list(tasks) if wanted is None else wanted
    missing = [i for i in ids if i not in tasks]
    if missing:
        raise ValueError(f'task ids not in the fresh manifest: {", ".join(missing)}')
    bundle = fresh_dir / manifest['bundle']['file']
    dest = work_dir / 'snapshots'
    marker = dest / UNPACKED_MARKER
    if bundle.is_dir():
        # No bundle hash to compare here, so every file is copied and the per-snapshot hashes below decide.
        marker.unlink(missing_ok=True)
        copy_bundle_dir(bundle, dest, tasks)
    else:
        bundle_sha = file_sha256(bundle)
        if bundle_sha != manifest['bundle']['sha256']:
            raise ValueError(
                f'{bundle.name}: sha256 {bundle_sha} differs from the manifest {manifest["bundle"]["sha256"]}')
        if not marker.is_file() or marker.read_text().strip() != bundle_sha:
            marker.unlink(missing_ok=True)
            extract_bundle(bundle, dest, tasks)
            marker.write_text(bundle_sha + '\n')
    for task_id in ids:
        snapshot = dest / f'{task_id}.tgz'
        if not snapshot.is_file():
            raise ValueError(f'{task_id}: snapshot {snapshot.name} missing after unpacking')
        if file_sha256(snapshot) != tasks[task_id]['snapshot_sha256']:
            raise ValueError(f'{task_id}: snapshot {snapshot.name} differs from the manifest sha256')
    return sum(1 for _ in dest.glob('*.tgz'))


def add_workspace_paths(manager, extra_dirs: tuple[str, ...] = ()) -> None:
    """Make each new sandbox import from <workspace>/src and run the venv's interpreter for a bare pytest."""
    # The harness skips its install steps by this class name, so a subclass or another manager is refused.
    if type(manager).__name__ != 'SubprocessManager':
        raise RuntimeError(f'add_workspace_paths needs a SubprocessManager, got {type(manager).__name__}')
    plain_start = manager.start

    def start() -> str:
        sandbox_id = plain_start()
        paths = manager.sandboxes[sandbox_id]
        site_dirs = list(paths['venv'].glob('lib/python*/site-packages'))
        if not site_dirs:
            # Without the file the sandbox would run as the plain arm while its rows say paths.
            manager.stop(sandbox_id)
            raise RuntimeError(
                f'sandbox {sandbox_id}: no lib/python*/site-packages in {paths["venv"]} for {WORKSPACE_PTH}')
        lines = [str(paths['workspace'] / 'src'), *extra_dirs]
        for site_dir in site_dirs:
            (site_dir / WORKSPACE_PTH).write_text('\n'.join(lines) + '\n')
        for name in ('pytest', 'py.test'):
            script = paths['venv'] / 'bin' / name
            script.unlink(missing_ok=True)
            script.write_text(VENV_PYTEST)
            script.chmod(0o755)
        return sandbox_id

    manager.start = start
# <<< devset:shared

# >>> devset:sweep
import importlib.metadata
import re
import subprocess
import sys
from collections.abc import Container

# (task dataset, gold dataset) of each task set a sweep can take.
SOURCE_SETS = (('devobot-fresh', 'devobot-fresh-gold'), ('devobot-train', 'devobot-train-gold'))
FAILURE_PATTERNS = (
    (re.compile(r"No module named '([^']+)'"), 'module:{0}'),
    (re.compile(r"fixture '([^']+)' not found"), 'fixture:{0}'),
    (re.compile(r"cannot import name '([^']+)' from '([^']+)'"), 'import:{1}.{0}'),
)


def mounted_set(mounted: Container[str]) -> tuple[str, str] | None:
    """The one set whose task dataset is mounted; None means the competition tasks."""
    found = [pair for pair in SOURCE_SETS if pair[0] in mounted]
    if len(found) > 1:
        # One sweep reads one manifest, and its rows would not say which set a task came from.
        raise ValueError(f'task datasets of more than one set are mounted: {", ".join(p[0] for p in found)}; '
                         'mount one set per sweep')
    return found[0] if found else None


def missing_gold(ids: list[str], gold: Container[str], gold_name: str) -> str | None:
    """The exit message for tasks without a gold patch, naming the gold dataset of the mounted set."""
    missing = [i for i in ids if i not in gold]
    return f'no gold patch in {gold_name} for: {", ".join(missing)}' if missing else None


def sweep_plan(ids: list[str], manifest: dict | None, arms: Container[str] | None = None,
               installable: Container[str] = ()) -> list[tuple[str, str]]:
    """Every task in the plain arm, then the tasks with a top-level src directory in the paths arm, then the tasks
    with an install plan in the deps arm; arms keeps only the pairs of those arms."""
    plan = [('plain', i) for i in ids]
    if manifest is not None:
        plan += [('paths', i) for i in ids if manifest['tasks'].get(i, {}).get('has_src_dir')]
        plan += [('deps', i) for i in ids if i in installable]
    return plan if arms is None else [(arm, i) for arm, i in plan if arm in arms]


def classify_failure(output: str) -> list[str]:
    """Labels for the missing modules, fixtures and names that a failed test run reports."""
    labels = set()
    for pattern, label in FAILURE_PATTERNS:
        labels.update(label.format(*m.groups()) for m in pattern.finditer(output))
    return sorted(labels)


def tool_version(command: str) -> str | None:
    try:
        out = subprocess.run([command, '--version'], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return out.splitlines()[0] if out else None


def environment_report() -> dict:
    """What the image offers a task: interpreter, pytest and its plugins, packages, paths, tools."""
    distributions = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata['Name']
        if name:
            distributions.setdefault(name, dist.version)
    try:
        pytest_version = importlib.metadata.version('pytest')
    except importlib.metadata.PackageNotFoundError:
        pytest_version = None
    sitecustomize = sys.modules.get('sitecustomize')
    return {
        'python': sys.version.split()[0],
        'pytest': pytest_version,
        'pytest_plugins': sorted({ep.name for ep in importlib.metadata.entry_points(group='pytest11')}),
        'distributions': dict(sorted(distributions.items(), key=lambda kv: kv[0].lower())),
        'sys_path': list(sys.path),
        'sitecustomize': getattr(sitecustomize, '__file__', None),
        'tools': {'git': tool_version('git'), 'tar': tool_version('tar')},
    }
# <<< devset:sweep

# >>> devset:deps
import codecs
import csv
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import tarfile
import time
import venv
from pathlib import Path

INSTALL_SECONDS = 600
PIP_FLAGS = frozenset({'-q', '--quiet', '-U', '--upgrade', '--no-deps', '--pre'})
PIP_PATH_OPTIONS = frozenset({'-e', '-r'})
SPECIFIER = r'(~=|===|==|!=|<=|>=|<|>)[A-Za-z0-9.*+!_-]+'
EXTRAS = r'\[[A-Za-z0-9._-]+(,[A-Za-z0-9._-]+)*\]'
REQUIREMENT = re.compile(rf'[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?({EXTRAS})?({SPECIFIER}(,{SPECIFIER})*)?')
LOCAL_PATH = re.compile(rf'([A-Za-z0-9._/-]+)({EXTRAS})?')
URL_OR_VCS = re.compile(r'://|^(git|hg|svn|bzr)\+|@')
VARIABLE = re.compile(r'[$`]')
ASSIGNMENT = re.compile(r'[A-Za-z_][A-Za-z0-9_]*=')
# Bash starts a comment only at the start of a word; shlex would also cut one inside a word.
WORD_COMMENT = re.compile(r'\S#')
# The names pip takes as a local archive file (its ARCHIVE_EXTENSIONS).
ARCHIVE = re.compile(r'\.(whl|zip|tar|tgz|tar\.gz|tar\.bz2|tbz|tar\.xz|txz|tlz|tar\.lz|tar\.lzma)$', re.IGNORECASE)
# A requirement line of a file as the real files write it: spaces, a parenthesised clause and a marker, no URL.
FILE_SPECIFIER = r'(~=|===|==|!=|<=|>=|<|>) *[A-Za-z0-9.*+!_-]+'
FILE_SPECS = rf'{FILE_SPECIFIER}( *, *{FILE_SPECIFIER})*'
FILE_EXTRAS = r'\[ *[A-Za-z0-9._-]+( *, *[A-Za-z0-9._-]+)* *\]'
FILE_REQUIREMENT = re.compile(rf'[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?( *{FILE_EXTRAS})?'
                              rf'( *({FILE_SPECS}|\( *{FILE_SPECS} *\)))?( *;[A-Za-z0-9_.<>=!~()\'" ,-]*)?')
HASH_OPTION = re.compile(r'--hash=[A-Za-z0-9]+:[A-Fa-f0-9]+')
# pip takes any unambiguous abbreviation of a long option, so a file passes only these exact spellings.
FILE_INCLUDE_OPTIONS = frozenset({'-r', '--requirement'})
FILE_EDITABLE_OPTIONS = frozenset({'-e', '--editable'})
FILE_COMMENT = re.compile(r'(^|\s+)#.*$')
# pip's order: the UTF-16 LE mark is a prefix of the UTF-32 LE mark.
BOMS = ((codecs.BOM_UTF8, 'utf-8'), (codecs.BOM_UTF32, 'utf-32'), (codecs.BOM_UTF32_BE, 'utf-32-be'),
        (codecs.BOM_UTF32_LE, 'utf-32-le'), (codecs.BOM_UTF16, 'utf-16'), (codecs.BOM_UTF16_BE, 'utf-16-be'),
        (codecs.BOM_UTF16_LE, 'utf-16-le'))
# pip's PEP 263 pattern, searched in line 1 or 2 when the line starts with #.
CODING = re.compile(rb'coding[:=]\s*([-\w.]+)')
# The name pip tests for an archive extension: what is left before extras, a version clause or a marker.
ARCHIVE_NAME = re.compile(r'[^\[(<>=!~; ]*')
# A chain through a folder that points at itself names a new text path at each step.
REQUIREMENT_FILES_MAX = 100
# The errors of pip itself; any other error (a refusal of the check, an empty plan, setup) comes out the same again.
PIP_FAILURE = re.compile(r'command \d+ exited|time limit of ')
# Passed through when set, for a kernel whose network needs a proxy or its own certificates.
PASSED_ENV = ('LANG', 'LC_ALL', 'SSL_CERT_FILE', 'SSL_CERT_DIR', 'REQUESTS_CA_BUNDLE', 'HTTP_PROXY', 'HTTPS_PROXY',
              'NO_PROXY', 'http_proxy', 'https_proxy', 'no_proxy')
SECRET_NAME = re.compile(r'KEY|TOKEN|SECRET|KAGGLE', re.IGNORECASE)


def path_reason(value: str, extras: bool) -> str | None:
    """None when value is a relative path inside the repository, with extras only where pip takes them."""
    match = LOCAL_PATH.fullmatch(value)
    if match is None or (match.group(2) and not extras):
        return 'argument form'
    if match.group(1).startswith('/'):
        return 'absolute path'
    if '..' in match.group(1).split('/'):
        return 'path outside the repository'
    return None


def is_archive(word: str) -> bool:
    """True when pip takes word as a local archive: it strips a marker and extras before it tests the name."""
    return bool(ARCHIVE.search(ARCHIVE_NAME.match(word.strip()).group()))


def line_plan(line: str) -> tuple[list[str] | None, str | None]:
    """The argument list of one install line, or why the line is not a plain pip install."""
    if '\n' in line or '\r' in line:
        return None, 'line break'
    try:
        lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        words = list(lexer)
    except ValueError:
        return None, 'shell syntax'
    if any(set(w) <= set('();<>|&') for w in words):
        return None, 'shell operator'
    if any(VARIABLE.search(w) for w in words) or (words and ASSIGNMENT.match(words[0])):
        return None, 'variable'
    if words[:1] == ['pip']:
        rest = words[1:]
    elif words[:1] in (['python'], ['python3']):
        if words[1:3] != ['-m', 'pip']:
            return None, 'python without -m pip'
        rest = words[3:]
    else:
        return None, f'program {words[0].rsplit("/", 1)[-1]}' if words else 'empty line'
    if rest[:1] != ['install']:
        return None, f'pip {rest[0] if rest else "without a command"}'
    args, targets, i = rest[1:], 0, 0
    while i < len(args):
        arg = args[i]
        if arg in PIP_PATH_OPTIONS:
            if i + 1 >= len(args):
                return None, f'option {arg} without a value'
            i += 1
            arg = args[i]
            reason = 'url or vcs reference' if URL_OR_VCS.search(arg) else path_reason(arg, extras=args[i - 1] == '-e')
            targets += 1
        elif arg.startswith('-'):
            reason = None if arg in PIP_FLAGS else f'option {arg.split("=", 1)[0]}'
        elif URL_OR_VCS.search(arg):
            reason = 'url or vcs reference'
        elif is_archive(arg):
            reason = 'archive file'
        elif arg.startswith('.') or '/' in arg:
            reason = path_reason(arg, extras=True)
            targets += 1
        else:
            reason = None if REQUIREMENT.fullmatch(arg) else 'argument form'
            targets += 1
        if reason:
            return None, reason
        i += 1
    if not targets:
        return None, 'nothing to install'
    # Checked last: a quoted URL with #egg= keeps its own reason, and shlex has already cut an unquoted one here.
    if WORD_COMMENT.search(line):
        return None, 'comment inside a word'
    return ['pip', 'install', *args], None


def install_refusal(lines: list[str]) -> str | None:
    """Why a task's install lines are not installable: the reason of the first refused line; None when all pass."""
    if not lines:
        return 'no install lines'
    for line in lines:
        reason = line_plan(line)[1]
        if reason:
            return reason
    return None


def install_plan(lines: list[str]) -> list[list[str]] | None:
    """One argument list per line when every line is a plain pip install, else None; never a shell string."""
    if install_refusal(lines):
        return None
    return [line_plan(line)[0] for line in lines]


def task_plan(row: dict) -> tuple[list[list[str]] | None, str | None]:
    """The plan of one row of install.jsonl and why there is none; the kernels run Python 3.12, not 3.7."""
    if row.get('base_image_name') == 'python_base_37':
        return None, 'python_base_37'
    reason = install_refusal(list(row.get('install') or []))
    return (None, reason) if reason else (install_plan(list(row['install'])), None)


def install_env(home: Path, tmp: Path, cache: Path, venv_bin: Path) -> dict[str, str]:
    """The whole environment of an install command: no credential of the kernel reaches third-party build code."""
    env = {k: os.environ[k] for k in PASSED_ENV if k in os.environ}
    env.update({'PATH': f'{venv_bin}:{os.environ.get("PATH", "/usr/bin:/bin")}', 'HOME': str(home),
                'TMPDIR': str(tmp), 'PIP_CACHE_DIR': str(cache), 'PIP_NO_INPUT': '1',
                'PIP_DISABLE_PIP_VERSION_CHECK': '1', 'PYTHONNOUSERSITE': '1'})
    return {k: v for k, v in env.items() if not SECRET_NAME.search(k)}


def inside(path: Path, root: Path) -> bool:
    return path.resolve().is_relative_to(root)


def requirement_text(data: bytes) -> tuple[str | None, str | None]:
    """The text of a requirements file as pip decodes it (byte order mark, then a coding line, then UTF-8), or why
    the check does not read it: a coding other than UTF-8, or bytes that do not decode."""
    bom, name = next(((bom, name) for bom, name in BOMS if data.startswith(bom)), (b'', None))
    data = data[len(bom):]
    if name is None:
        name = 'utf-8'
        for line in data.split(b'\n')[:2]:
            match = CODING.search(line) if line[:1] == b'#' else None
            if match:
                declared = match.group(1).decode('ascii')
                try:
                    utf8 = codecs.lookup(declared).name == 'utf-8'
                except LookupError:
                    utf8 = False
                if not utf8:
                    return None, f'coding {declared} in a requirements file'
                break
    try:
        return data.decode(name), None
    except UnicodeDecodeError:
        return None, f'requirements file that does not decode as {name}'


def requirement_lines(text: str) -> list[str]:
    """The logical lines of a requirements file as pip reads them: a line that ends in a backslash joined with the
    next, comments and blank lines dropped."""
    lines, pending = [], []
    for line in text.splitlines():
        if line.endswith('\\') and not FILE_COMMENT.match(line):
            pending.append(line.strip('\\'))
            continue
        lines.append(''.join(pending) + (' ' + line if FILE_COMMENT.match(line) else line))
        pending = []
    if pending:
        lines.append(''.join(pending))
    return [line for line in (FILE_COMMENT.sub('', line).strip() for line in lines) if line]


def requirement_line_problem(line: str, path: Path, root: Path, seen: set[Path]) -> str | None:
    """Why one logical line of a requirements file breaks the rule; pip splits a line at the first word that
    starts with a dash into a requirement and its options."""
    # pip expands ${VAR} in every line once the comments are gone.
    if '$' in line:
        return 'variable in a requirements file'
    words = line.split(' ')
    first_option = next((i for i, w in enumerate(words) if w.startswith('-')), len(words))
    requirement, options = ' '.join(words[:first_option]).strip(), ' '.join(words[first_option:])
    try:
        option_words = shlex.split(options)
    except ValueError:
        return 'line form in a requirements file'
    if requirement:
        if '://' in requirement or re.match(r'(git|hg|svn|bzr)\+', requirement) or '@' in requirement:
            return 'url or vcs reference in a requirements file'
        if is_archive(requirement):
            return 'archive file in a requirements file'
        if not FILE_REQUIREMENT.fullmatch(requirement):
            return 'line form in a requirements file'
        wrong = [w for w in option_words if not HASH_OPTION.fullmatch(w)]
        return f'option {wrong[0].split("=", 1)[0]} in a requirements file' if wrong else None
    option, value = option_words[0], option_words[1] if len(option_words) == 2 else None
    if '=' in option and option.startswith('--') and len(option_words) == 1:
        option, value = option.split('=', 1)
    if value is None or option not in FILE_INCLUDE_OPTIONS | FILE_EDITABLE_OPTIONS:
        return f'option {option.split("=", 1)[0]} in a requirements file'
    if URL_OR_VCS.search(value):
        return 'url or vcs reference in a requirements file'
    # The rule of a path on an install line: pip reads a -r value that starts with file: or http: as a URL.
    match = LOCAL_PATH.fullmatch(value)
    if match is None or (match.group(2) and option in FILE_INCLUDE_OPTIONS):
        return 'path form in a requirements file'
    if option in FILE_INCLUDE_OPTIONS:
        # pip joins a nested path with the folder of the file as named and normalises the text (os.path.abspath).
        return requirements_problem(Path(os.path.normpath(path.parent / value)), root, seen)
    # pip takes an editable path from its working directory, the repository root.
    if path_reason(value, extras=True) or not inside(root / LOCAL_PATH.fullmatch(value).group(1), root):
        return 'path outside the repository in a requirements file'
    return None


def requirements_problem(path: Path, root: Path, seen: set[Path]) -> str | None:
    """Why a requirements file cannot be installed under the rule of the task lines, following its includes:
    each line is empty, a requirement (with --hash options only), or -r/--requirement and -e/--editable with a
    path inside the repository; any other option, abbreviated or not, is refused."""
    named = Path(os.path.normpath(path))
    if not (named.is_relative_to(root) and inside(path, root)):
        return 'requirements file outside the repository'
    # Keyed on the path as pip names it: pip joins an include with the folder as named, so one file reached
    # through a symlinked folder includes other files there.
    if named in seen:
        return None
    if len(seen) >= REQUIREMENT_FILES_MAX:
        return f'more than {REQUIREMENT_FILES_MAX} requirements files'
    seen.add(named)
    real = path.resolve()
    if not real.is_file():
        return f'requirements file {real.relative_to(root)} not found'
    text, problem = requirement_text(real.read_bytes())
    if problem:
        return problem
    for line in requirement_lines(text):
        problem = requirement_line_problem(line, path, root, seen)
        if problem:
            return problem
    return None


def drop_missing(plan: list[list[str]], root: Path) -> tuple[list[list[str]], list[dict]]:
    """The plan without the commands whose -r file is not in the repository, and those files by command number.
    Upstream the tasks exist although such a command failed, so its chain went on after the failure."""
    kept, dropped = [], []
    for number, command in enumerate(plan, 1):
        missing = [value for option, value in zip(command[2:], command[3:])
                   if option == '-r' and not (root / value).exists()]
        if missing:
            dropped += [{'command': number, 'file': value} for value in missing]
        else:
            kept.append(command)
    return kept, dropped


def plan_problem(plan: list[list[str]], root: Path) -> str | None:
    """Paths of a plan that leave the repository copy (a symlink can), and requirements files that break the rule."""
    seen: set[Path] = set()
    for command in plan:
        args = command[2:]
        for i, arg in enumerate(args):
            after = args[i - 1] if i else None
            if after == '-r':
                problem = requirements_problem(root / arg, root, seen)
                if problem:
                    return problem
            elif after == '-e' or (not arg.startswith('-') and (arg.startswith('.') or '/' in arg)):
                if not inside(root / LOCAL_PATH.fullmatch(arg).group(1), root):
                    return 'path outside the repository'
    return None


def run_limited(argv: list[str], cwd: Path, env: dict[str, str], seconds: float) -> tuple[int | None, str]:
    """Exit code and output of a command run without a shell; None as the code when the time ran out."""
    proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors='replace', start_new_session=True)
    try:
        out, _ = proc.communicate(timeout=max(seconds, 0.1))
        return proc.returncode, out
    except subprocess.TimeoutExpired:
        # A build runs in pip's children, so the whole process group goes.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            out, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            out = ''
        return None, out or ''


def neutralise_project(site: Path, copy: Path) -> list[str]:
    """Remove what would import the project from the install copy: editable hooks, path lines into the copy and
    the code of a distribution installed from the copy itself. Its metadata stays, for importlib.metadata and the
    entry points of the project."""
    roots = {str(copy), str(copy.resolve())}
    removed = []
    for hook in sorted([*site.glob('__editable__*'), *site.glob('*.egg-link')]):
        hook.unlink()
        removed.append(hook.name)
    for pth in sorted(site.glob('*.pth')):
        lines = pth.read_text(errors='replace').splitlines()
        kept = [line for line in lines if not any(r in line for r in roots)]
        if kept != lines:
            pth.write_text(''.join(line + '\n' for line in kept))
            removed.append(pth.name)
    uris = {Path(r).as_uri() for r in roots}
    for direct in sorted(site.glob('*.dist-info/direct_url.json')):
        try:
            url = json.loads(direct.read_text()).get('url')
        except ValueError:
            continue
        if url not in uris:
            continue
        dist = direct.parent
        with (dist / 'RECORD').open(newline='') as f:
            names = [row[0] for row in csv.reader(f) if row]
        for name in names:
            path = (site / name).resolve()
            if path.is_relative_to(site.resolve()) and not path.is_relative_to(dist.resolve()) and path.is_file():
                path.unlink()
                parent = path.parent
                while parent != site.resolve() and not any(parent.iterdir()):
                    parent.rmdir()
                    parent = parent.parent
        removed.append(dist.name)
    return removed


def install_task(snapshot: Path, plan: list[list[str]], place: Path, *, python: str, cache: Path,
                 timeout: float = INSTALL_SECONDS,
                 pip_options: tuple[str, ...] = ()) -> tuple[list[str], str | None, list[dict]]:
    """Install a task's plan into a venv of its own under place; return the directories for the sandbox path, or
    an error text, and the commands dropped for a missing requirements file.

    The snapshot is unpacked into place/copy and every command runs there, without a shell, with install_env, and
    within timeout seconds for the whole task. The venv sees the kernel's packages, so pip fetches only what is
    missing; python is the interpreter that runs pip (the kernel's) and pip installs into the venv by --python.
    The copy is deleted afterwards, so the sandbox can only import the project from its own workspace."""
    deadline = time.monotonic() + timeout
    copy, home, tmp, env_dir = place / 'copy', place / 'home', place / 'tmp', place / 'venv'
    try:
        for folder in (copy, home, tmp, cache):
            folder.mkdir(parents=True, exist_ok=True)
        with tarfile.open(snapshot) as tar:
            tar.extractall(copy, filter='tar')
        venv.EnvBuilder(system_site_packages=True, with_pip=False, symlinks=True).create(env_dir)
        site = next(env_dir.glob('lib/python*/site-packages'))
    except (OSError, tarfile.TarError, StopIteration) as exc:
        return [], f'setup: {type(exc).__name__}: {exc}'[:1000], []
    plan, dropped = drop_missing(plan, copy.resolve())
    if not plan:
        files = ', '.join(d['file'] for d in dropped)
        return [], f'no command left: requirements files not in the repository: {files}'[:1000], dropped
    problem = plan_problem(plan, copy.resolve())
    if problem:
        return [], problem, dropped
    env = install_env(home, tmp, cache, env_dir / 'bin')
    for number, command in enumerate(plan, 1):
        left = deadline - time.monotonic()
        if left <= 0:
            return [], f'time limit of {timeout:g} s reached before command {number}', dropped
        argv = [python, '-m', 'pip', '--python', str(env_dir / 'bin' / 'python'), *command[1:], *pip_options]
        code, out = run_limited(argv, copy, env, left)
        if code is None:
            return [], f'time limit of {timeout:g} s reached in command {number}: {out[-1000:]}', dropped
        if code != 0:
            return [], f'command {number} exited {code}: {out[-1000:]}', dropped
    neutralise_project(site, copy)
    shutil.rmtree(copy, ignore_errors=True)
    return [str(site)], None, dropped


def install_retried(snapshot: Path, plan: list[list[str]], place: Path, *, keep: bool,
                    **options) -> tuple[list[str], str | None, list[dict], int]:
    """install_task tried once more after pip failed, from a fresh place, since a download can fail once; the place
    of an install that failed for good is deleted at once (keep is the debug flag). The last value is the tries."""
    for attempt in (1, 2):
        shutil.rmtree(place, ignore_errors=True)
        dirs, error, dropped = install_task(snapshot, plan, place, **options)
        if error is None:
            return dirs, None, dropped, attempt
        if not PIP_FAILURE.match(error):
            break
    drop_place(place, keep)
    return dirs, error, dropped, attempt


def drop_place(place: Path, keep: bool) -> None:
    """Delete a task's install place once the task is done; keep is the debug flag of a run."""
    if not keep:
        shutil.rmtree(place, ignore_errors=True)
# <<< devset:deps

if 'DEVOBOT_TMP' in os.environ:
    # Sandboxes and patch files then stay under the given directory; on Kaggle the default stays.
    TMP.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(TMP)

if any(WHEELHOUSE_DIR.glob('*.whl')):
    for pth_pattern in ('/usr/local/lib/python*/dist-packages/*cutlass*.pth',
                        '/usr/local/lib/python*/site-packages/*cutlass*.pth'):
        for pth in glob.glob(pth_pattern):
            try:
                os.unlink(pth)
            except OSError:
                pass
    tmp_whl = TMP / 'wheelhouse'
    tmp_whl.mkdir(parents=True, exist_ok=True)
    for w in WHEELHOUSE_DIR.glob('*.whl'):
        if 'cutlass' in w.name.lower():
            continue
        # Kaggle dataset uploads strip the '+cu128' local version tag from wheel names.
        target_name = w.name.replace('cu128', '+cu128') if ('cu128' in w.name and '+' not in w.name) else w.name
        target = tmp_whl / target_name
        if not target.exists():
            try:
                os.symlink(w, target)
            except OSError:
                shutil.copyfile(w, target)
    wheels = sorted(str(w) for w in tmp_whl.glob('*.whl'))
    log(f'installing {len(wheels)} wheels')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall', *wheels],
                   check=True)
    importlib.invalidate_caches()
    log('wheelhouse installed')

from adk_submission import ModelRegistry  # noqa: E402
from swegemma.config import EvalConfig  # noqa: E402
from swegemma.harness.container_setup import (  # noqa: E402
    apply_patch_in_container,
    extract_snapshot,
    install_editable_package,
    install_test_dependencies,
    setup_baseline_commit,
    setup_container_wheels,
    setup_git_exclude,
    setup_workspace_test_config,
)
from swegemma.harness.verification import strip_protected_files_from_patch, verify_task  # noqa: E402
from swegemma.models import load_tasks  # noqa: E402
from swegemma.sandbox import SubprocessManager, sandbox_exec, sandbox_start, sandbox_stop  # noqa: E402

LOGS = WORKING / 'logs'
LOGS.mkdir(parents=True, exist_ok=True)
OUT = WORKING / 'soundness.jsonl'


def dataset_mounts(name: str) -> list[Path]:
    """Every directory of a mounted dataset: Kaggle mounts one under datasets/<owner>/ or under the input root."""
    mounts = sorted(INPUT.glob(f'datasets/*/{name}'))
    if (INPUT / name).is_dir():
        mounts.append(INPUT / name)
    return mounts


def mounted_source() -> tuple[dict, dict | None, dict[str, str] | None]:
    """The task source, the set's manifest and its gold patches; no manifest and no gold for the competition."""
    mounts = {data: dataset_mounts(data) for data, _ in SOURCE_SETS}
    try:
        pair = mounted_set({data for data, dirs in mounts.items() if dirs})
    except ValueError as exc:
        sys.exit(str(exc))
    if pair is None:
        return resolve_source(None, DATA_DIR, None, FRESH_WORK), None, None
    data, gold_name = pair
    fresh_dirs = mounts[data]
    if len(fresh_dirs) > 1:
        sys.exit(f'more than one {data} dataset mounted: {", ".join(map(str, fresh_dirs))}')
    gold_files = [d / 'gold.jsonl' for d in dataset_mounts(gold_name) if (d / 'gold.jsonl').is_file()]
    if len(gold_files) != 1:
        sys.exit(f'{data} is mounted, so exactly one {gold_name} dataset with gold.jsonl must be, '
                 f'found {len(gold_files)}')
    # Both sets share the file layout of the fresh source; the name says which set the rows came from.
    source = resolve_source('fresh-pr', DATA_DIR, fresh_dirs[0], FRESH_WORK)
    name = data.removeprefix('devobot-') + '-pr'
    manifest = json.loads((fresh_dirs[0] / 'manifest.json').read_text())
    gold = {row['instance_id']: row['patch'] for row in map(json.loads, gold_files[0].read_text().splitlines())}
    return ({**source, 'name': name, 'fresh_dir': fresh_dirs[0], 'gold_file': gold_files[0], 'gold_dataset': gold_name},
            manifest, gold)


SOURCE, MANIFEST, GOLD = mounted_source()
config = EvalConfig(
    tasks_path=SOURCE['tasks_path'],
    snapshots_dir=SOURCE['snapshots_dir'],
    results_dir=LOGS,
    submission_dir=DATA_DIR / 'sample_submission',
    models=ModelRegistry(),
    sandbox='subprocess',
    wheels_dir=DATA_DIR / 'wheels',
    graph_dir=str(DATA_DIR / 'graphs'),
    embeddings_dir=str(DATA_DIR / 'embeddings'),
    timeout_seconds=VERIFY_TIMEOUT,
    verification_timeout_seconds=VERIFY_TIMEOUT,
    display_mode='quiet',
)


def arm_manager(arm: str, extra_dirs: tuple[str, ...] = ()) -> SubprocessManager:
    """A manager of the arm; deps gets the workspace src directory and the task's install directories."""
    manager = SubprocessManager(timeout_seconds=VERIFY_TIMEOUT)
    if arm in ('paths', 'deps'):
        add_workspace_paths(manager, extra_dirs)
    return manager


def sandbox_probe(manager: SubprocessManager) -> dict:
    """What a bare command in one sandbox of this manager sees."""
    sandbox_id = manager.start()
    try:
        return {key: manager.exec(sandbox_id, command).stdout.strip() for key, command in PROBE_COMMANDS.items()}
    finally:
        manager.stop(sandbox_id)


def sandbox_git_version(manager: SubprocessManager) -> str:
    sandbox_id = manager.start()
    try:
        return (manager.exec(sandbox_id, 'git --version').stdout.splitlines() or [''])[0]
    finally:
        manager.stop(sandbox_id)


async def collect_patch(manager: SubprocessManager, task, gold_patch: str, snapshot: Path) -> tuple[str, str]:
    """The gold patch as an agent run would submit it, and an error text that is empty when that worked.

    The setup calls are those of swegemma's run_agent_sandbox before the first model call, in its order.
    """
    sandbox_id = await sandbox_start(manager)
    try:
        await asyncio.to_thread(setup_container_wheels, manager, sandbox_id, config)
        await asyncio.to_thread(extract_snapshot, manager, sandbox_id, snapshot)
        await asyncio.to_thread(setup_git_exclude, manager, sandbox_id)
        await asyncio.to_thread(install_editable_package, manager, sandbox_id)
        await asyncio.to_thread(install_test_dependencies, manager, sandbox_id, task.repo, config=config)
        await asyncio.to_thread(setup_workspace_test_config, manager, sandbox_id, repo=task.repo)
        await asyncio.to_thread(setup_baseline_commit, manager, sandbox_id, 'baseline')
        parent = await sandbox_exec(manager, sandbox_id, 'cd /workspace && git rev-parse _swegemma_baseline^')
        found = parent.stdout.strip() or (parent.stderr or '').strip()[-300:]
        if parent.exit_code != 0:
            return '', f'_swegemma_baseline has no parent: {found!r}'
        # Only our builder keeps the upstream commit ids; the organizers rebuild their snapshots by fast-export.
        if MANIFEST is not None and found != task.base_commit:
            return '', f'parent of _swegemma_baseline is {found!r}, expected base commit {task.base_commit}'
        with tempfile.NamedTemporaryFile('w', suffix='.patch', delete=False) as f:
            f.write(gold_patch if gold_patch.endswith('\n') else gold_patch + '\n')
            patch_host_path = Path(f.name)
        try:
            await asyncio.to_thread(manager.copy_to, sandbox_id, patch_host_path, '/tmp/')
            exit_code, stdout, stderr = await asyncio.to_thread(
                apply_patch_in_container, manager, sandbox_id, f'/tmp/{patch_host_path.name}')
        finally:
            patch_host_path.unlink(missing_ok=True)
        if exit_code != 0:
            return '', f'gold patch does not apply (exit {exit_code}): {(stderr or stdout)[-300:]}'
        await sandbox_exec(manager, sandbox_id, 'cd /workspace && git add -N .')
        diff_res = await sandbox_exec(manager, sandbox_id, DIFF_COMMAND)
        if diff_res.exit_code != 0:
            return '', f'git diff exit {diff_res.exit_code}: {(diff_res.stderr or "")[-300:]}'
        diff = strip_protected_files_from_patch(diff_res.stdout or '',
                                                extra_protected_paths=list(task.test_files or ()))
        return (diff, '') if diff.strip() else ('', 'collected diff is empty')
    finally:
        await sandbox_stop(manager, sandbox_id)


def unverified_row(task, arm: str, collect_error: str, seconds: float) -> dict:
    """The row of a pair whose gold was never verified: no diff collected, or no install for arm deps."""
    return {'instance_id': task.instance_id, 'repo': task.repo, 'arm': arm, 'collected': False,
            'collect_error': collect_error, 'gold_resolved': False, 'gold_error': None, 'gold_exit': None,
            'gold_seconds': 0, 'missing': [], 'gold_tail': '', 'base_resolved': None, 'base_exit': None,
            'sound': False, 'seconds': round(seconds, 1)}


async def check_task(manager: SubprocessManager, arm: str, task, gold_patch: str, snapshot: Path) -> dict:
    t0 = time.perf_counter()
    collected, collect_error = await collect_patch(manager, task, gold_patch, snapshot)
    if collect_error:
        # An agent run could submit nothing here, and a test run of the base state would only fill the gold
        # fields with failures that read like missing packages.
        return unverified_row(task, arm, collect_error, time.perf_counter() - t0)
    row = {
        'instance_id': task.instance_id,
        'repo': task.repo,
        'arm': arm,
        'collected': True,
        'collect_error': '',
    }
    gold_t0 = time.perf_counter()
    gold = await verify_task(manager, config, task, snapshot, agent_patch=collected)
    gold_seconds = time.perf_counter() - gold_t0
    gold_output = gold.test_output or ''
    (LOGS / f'{task.instance_id}.{arm}.gold.log').write_text(gold_output[-20000:])
    row.update({
        'gold_resolved': gold.resolved,
        'gold_error': gold.error,
        'gold_exit': gold.test_exit_code,
        'gold_seconds': round(gold_seconds, 1),
        'missing': classify_failure(gold_output),
    })
    if not gold.resolved:
        row['gold_tail'] = gold_output[-1500:]
        row['base_resolved'] = None
    else:
        base = await verify_task(manager, config, task, snapshot, agent_patch='')
        row['base_resolved'] = base.resolved
        row['base_exit'] = base.test_exit_code
        if base.resolved:
            (LOGS / f'{task.instance_id}.{arm}.base.log').write_text((base.test_output or '')[-20000:])
    row['sound'] = bool(row['collected'] and gold.resolved and not row['base_resolved'])
    row['seconds'] = round(time.perf_counter() - t0, 1)
    return row


def install_plans(ids: list[str]) -> tuple[dict[str, list[list[str]]], dict[str, int]]:
    """The install plan of each task that has one, and how many tasks have none for each reason."""
    path = SOURCE['fresh_dir'] / 'install.jsonl'
    if not path.is_file():
        sys.exit(f'arm deps needs install.jsonl in {SOURCE["fresh_dir"]}; upload a version of the set that has it')
    listed = MANIFEST['files'].get('install.jsonl', {}).get('sha256')
    if file_sha256(path) != listed:
        sys.exit(f'{path} differs from the sha256 {listed} that manifest.json lists for it')
    rows = {r['instance_id']: r for r in map(json.loads, path.read_text().splitlines())}
    plans, reasons = {}, {}
    for task_id in ids:
        plan, reason = task_plan(rows.get(task_id, {'install': []}))
        if plan is None:
            reasons[reason] = reasons.get(reason, 0) + 1
        else:
            plans[task_id] = plan
    return plans, dict(sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0])))


def load_source() -> tuple[dict, dict[str, str], list[tuple[str, str]], dict, dict]:
    """Tasks by id, gold patch by id, the sweep plan, the install plans and the reasons for none; for the fresh
    source the snapshots are unpacked first."""
    unknown = sorted(set(ARMS) - {'plain', 'paths', 'deps'})
    if unknown:
        sys.exit(f'unknown arms in the run options: {", ".join(unknown)}')
    tasks = {t.instance_id: t for t in load_tasks(SOURCE['tasks_path'])}
    wanted = OPTIONS.get('task_ids')
    if wanted is not None:
        missing = [i for i in wanted if i not in tasks]
        if missing:
            sys.exit(f'task ids of the run options not in {SOURCE["tasks_path"].name}: {", ".join(missing)}')
        tasks = {i: tasks[i] for i in wanted}
    if MANIFEST is None:
        if 'deps' in ARMS:
            sys.exit('arm deps needs the training set, whose install.jsonl carries the install lines')
        return tasks, {i: t.patch for i, t in tasks.items()}, sweep_plan(list(tasks), None, ARMS), {}, {}
    problem = missing_gold(list(tasks), GOLD, SOURCE['gold_dataset'])
    if problem:
        sys.exit(problem)
    plans, reasons = install_plans(list(tasks)) if 'deps' in ARMS else ({}, {})
    count = unpack_snapshots(SOURCE['fresh_dir'], FRESH_WORK, wanted=list(tasks))
    log(f'{count} snapshots unpacked into {SOURCE["snapshots_dir"]}')
    return tasks, GOLD, sweep_plan(list(tasks), MANIFEST, ARMS, plans), plans, reasons


def pip_version() -> str | None:
    try:
        out = subprocess.run([PIP_PYTHON, '-m', 'pip', '--version'], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def write_environment(managers: dict[str, SubprocessManager], plans: dict, reasons: dict) -> None:
    report = environment_report()
    report['source'] = SOURCE['name']
    report['options'] = OPTIONS
    # The launcher sets internet in the options and in the kernel metadata from the same arms.
    report['internet'] = bool(OPTIONS.get('internet', False))
    report['fresh_dir'] = str(SOURCE['fresh_dir']) if MANIFEST is not None else None
    report['gold_file'] = str(SOURCE['gold_file']) if MANIFEST is not None else None
    report['sandbox_probe'] = {arm: sandbox_probe(manager) for arm, manager in managers.items()}
    report['git_version'] = sandbox_git_version(arm_manager('plain'))
    if 'deps' in managers:
        report['install'] = {'pip': pip_version(), 'planned': len(plans), 'no_plan': reasons,
                             'concurrency': INSTALL_CONCURRENCY, 'seconds_per_task': INSTALL_SECONDS}
    report['bundle_sha256'] = None if MANIFEST is None else MANIFEST['bundle']['sha256']
    report['tasks_sha256'] = file_sha256(SOURCE['tasks_path'])
    (WORKING / 'environment.json').write_text(json.dumps(report, indent=1) + '\n')


async def main() -> None:
    tasks, gold_patches, plan, plans, reasons = load_source()
    arms = [arm for arm in ARMS if any(a == arm for a, _ in plan)]
    managers = {arm: arm_manager(arm) for arm in arms}
    write_environment(managers, plans, reasons)
    log(f'source {SOURCE["name"]} from {SOURCE.get("fresh_dir", DATA_DIR)}: {len(tasks)} tasks, '
        + ', '.join(f'{sum(a == arm for a, _ in plan)} pairs in arm {arm}' for arm in arms))
    if 'deps' in ARMS:
        log(f'arm deps: {len(plans)} of {len(tasks)} tasks have an install plan; none for '
            + ', '.join(f'{n} ({reason})' for reason, n in reasons.items()))
    # Each install holds a worker thread for minutes; the checks must still find threads for their sandbox calls.
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(INSTALL_CONCURRENCY + CONCURRENCY + 4))
    sem = asyncio.Semaphore(CONCURRENCY)
    install_sem = asyncio.Semaphore(INSTALL_CONCURRENCY)
    # Bounds the install folders on disk: a task holds one from its install to the end of its check.
    deps_slots = asyncio.Semaphore(INSTALL_CONCURRENCY + CONCURRENCY)
    lock = asyncio.Lock()
    rows: list[dict] = []

    async def install(task) -> tuple[tuple[str, ...], dict]:
        snapshot = SOURCE['snapshots_dir'] / f'{task.instance_id}.tgz'
        t0 = time.perf_counter()
        async with install_sem:
            dirs, error, dropped = await asyncio.to_thread(
                install_task, snapshot, plans[task.instance_id], INSTALL_ROOT / task.instance_id,
                python=PIP_PYTHON, cache=PIP_CACHE, pip_options=PIP_OPTIONS)
        seconds = round(time.perf_counter() - t0, 1)
        log(f'install {task.instance_id}: {"failed" if error else "done"} in {seconds}s'
            + (f', {len(dropped)} commands dropped' if dropped else ''))
        return tuple(dirs), {'install_seconds': seconds, 'install_error': error,
                             'install_commands': len(plans[task.instance_id]), 'dropped_commands': dropped}

    async def check(arm: str, task) -> dict:
        snapshot = SOURCE['snapshots_dir'] / f'{task.instance_id}.tgz'
        if arm != 'deps':
            async with sem:
                return await check_task(managers[arm], arm, task, gold_patches[task.instance_id], snapshot)
        async with deps_slots:
            try:
                dirs, facts = await install(task)
                if facts['install_error']:
                    return {**unverified_row(task, arm, 'not run: the install failed', facts['install_seconds']),
                            **facts}
                async with sem:
                    row = await check_task(arm_manager(arm, dirs), arm, task, gold_patches[task.instance_id],
                                           snapshot)
                return {**row, **facts}
            finally:
                drop_place(INSTALL_ROOT / task.instance_id, KEEP_INSTALLS)

    async def worker(arm: str, task) -> None:
        try:
            row = await check(arm, task)
        except Exception as exc:  # keep the sweep alive; the row records the failure
            row = {'instance_id': task.instance_id, 'repo': task.repo, 'arm': arm, 'sound': False,
                   'gold_resolved': False, 'base_resolved': None, 'gold_error': f'exception: {exc}'}
        async with lock:
            rows.append(row)
            with OUT.open('a') as f:
                f.write(json.dumps(row) + '\n')
        log(f"{'SOUND  ' if row['sound'] else 'UNSOUND'} {arm:5} {task.instance_id} "
            f"collected={row.get('collected')} gold={row['gold_resolved']} base={row['base_resolved']} "
            f"{row.get('seconds', '?')}s")

    await asyncio.gather(*(worker(arm, tasks[task_id]) for arm, task_id in plan))
    per_repo: dict[tuple[str, str], list[int]] = {}
    for row in rows:
        counts = per_repo.setdefault((row['arm'], row['repo']), [0, 0])
        counts[1] += 1
        counts[0] += bool(row['sound'])
    for (arm, repo), (sound, total) in sorted(per_repo.items()):
        log(f'{arm} {repo}: {sound} / {total} sound')
    for arm in arms:
        arm_rows = [r for r in rows if r['arm'] == arm]
        log(f"total {arm}: {sum(bool(r['sound']) for r in arm_rows)} / {len(arm_rows)} sound")


asyncio.run(main())
log('done')
