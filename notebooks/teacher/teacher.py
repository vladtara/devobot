"""Kaggle CPU kernel: teacher sessions through the competition harness against a hosted model.

Each arm of run.json is a hosted model behind an OpenAI-style router. The kernel registers it under the model name
the submission declares, runs the harness's Evaluator on training tasks of the mounted devobot-train dataset, and
records every model call: the request in delta form (each request once, a compaction as what it is), the tool
declarations once per hash, the sampling fields, the response, usage, latency and dollars. Every call carries the
arm's pins (one provider without fallbacks, its quantization, the reasoning setting, no data collection). Dollars
come from the router's cost field, else from the arm's prices, and the fallbacks are counted; a call is priced
before it is recorded, so a call whose record fails still counts. Each arm has an equal share of budget_usd. Before
each session the budget guard asks whether the arm's dollars, its running sessions and twice its mean session still
fit its share, and the run's dollars still fit budget_usd; once it refuses, the arm stops before its next session.
The mean starts from the previous arm's sessions; the first session of the first arm runs alone, so the guard has a
mean before sessions run side by side. A session whose last model call raised or answered without a choice is
marked with model_error; the failed calls a session recovered from (the harness retries a 429, a 5xx, a timeout)
are counted in transient_model_errors instead.

Inputs: the run dataset devobot-teacher-runs (run.json, submission.zip), devobot-train (manifest.json,
tasks_pr.jsonl, the snapshot bundle), the competition data and the wheelhouse. A gold dataset must not be mounted,
since the agent's commands could read it. The key is the Kaggle secret TEACHER_API_KEY, else key.txt of a mounted
devobot-teacher-key dataset; the log shows its source and length, and no file or log line shows the key. Every
request goes out with the key withheld from its messages (an agent command can print key.txt), and the harness
writes under the temporary root: its files reach the working folder only with the key withheld, after each arm,
so a kill of the kernel never publishes a file that holds the key.
Outputs under the working folder, per arm: calls.jsonl, sessions.jsonl, tools/<sha256>.json, unrecorded.jsonl
(calls priced but not recorded), results/s<sample>/ (the harness output with task_results.jsonl) and
summary.json; run_meta.json and results.tar.gz at the top.
The roots come from DEVOBOT_KAGGLE_INPUT, DEVOBOT_KAGGLE_WORKING and DEVOBOT_TMP, and DEVOBOT_TEACHER_API_BASE
sends every arm to another endpoint, so the tests can run the kernel against a local stand-in for the model.
"""

import asyncio
import contextvars
import glob
import importlib
import io
import json
import logging
import os
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from importlib import metadata as importlib_metadata
from pathlib import Path

T_START = time.time()


class RedactingStream(io.TextIOBase):
    """A stream that writes the key as a placeholder, so no print or log line of any library can show it."""

    def __init__(self, stream):
        self.stream = stream
        self.secret = None

    def write(self, text):
        if self.secret:
            text = text.replace(self.secret, '[key withheld]')
        return self.stream.write(text)

    def flush(self):
        self.stream.flush()

    def fileno(self):
        return self.stream.fileno()

    @property
    def encoding(self):
        return getattr(self.stream, 'encoding', 'utf-8')


sys.stdout = RedactingStream(sys.stdout)
sys.stderr = RedactingStream(sys.stderr)

os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
os.environ['LITELLM_TELEMETRY'] = 'False'
os.environ['LITELLM_LOG'] = 'WARNING'
os.environ['OTEL_SDK_DISABLED'] = 'true'
os.environ['OTEL_PYTHON_DISABLED'] = 'true'
for name in ('LiteLLM', 'LiteLLM Router', 'LiteLLM Proxy', 'litellm', 'httpx', 'httpcore',
             'openai', 'urllib3', 'opentelemetry', 'opentelemetry.context'):
    lg = logging.getLogger(name)
    lg.setLevel(logging.WARNING)
    if 'litellm' in name.lower():
        lg.propagate = False
        lg.handlers.clear()

assert sys.version_info[:2] == (3, 12), (
    f'kernel runs Python {sys.version.split()[0]}; the docker_image pin in kernel-metadata.json was not applied')

INPUT = Path(os.environ.get('DEVOBOT_KAGGLE_INPUT', '/kaggle/input'))
WORKING = Path(os.environ.get('DEVOBOT_KAGGLE_WORKING', '/kaggle/working'))
TMP = Path(os.environ.get('DEVOBOT_TMP', '/tmp'))
API_BASE = os.environ.get('DEVOBOT_TEACHER_API_BASE')
FRESH_WORK = TMP / 'fresh'
AGENT_DIR = TMP / 'submission'
WHEELHOUSE_DIR = INPUT / 'datasets' / 'metric' / 'gemma-4-developer-agent-wheelhouse'
DATA_DIR = INPUT / 'competitions' / 'gemma-4-developer-agent'
LABEL = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*')
GOLD_DATASETS = ('devobot-train-gold', 'devobot-fresh-gold')
USAGE_KEYS = ('prompt_tokens', 'completion_tokens', 'total_tokens', 'cost')
HARNESS_DIR = TMP / 'harness'


def log(msg: str) -> None:
    print(f'[{time.time() - T_START:7.0f}s] {msg}', flush=True)


# >>> devset:shared
import hashlib
import json
import re
import shutil
import tarfile
from collections.abc import Container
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

# >>> devset:teacher
import hashlib
import json
import re
import shlex

ARM_KEYS = ('name', 'model', 'price_in', 'price_out', 'provider', 'quantization', 'reasoning')
ARM_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*')
NETWORK_PROGRAMS = frozenset({'curl', 'wget', 'ssh', 'scp', 'sftp', 'rsync', 'ftp', 'telnet', 'nc', 'ncat',
                              'aria2c', 'http', 'https', 'pipx', 'uvx', 'easy_install'})
# Subcommands that reach a package index or a remote; any other subcommand of these programs stays local.
NETWORK_SUBCOMMANDS = {
    'pip': {'install', 'download', 'wheel', 'index', 'search'},
    'uv': {'add', 'sync', 'lock', 'tool'},
    'poetry': {'add', 'install', 'update', 'lock'},
    'conda': {'install', 'create', 'update'},
    'mamba': {'install', 'create', 'update'},
    'npm': {'install', 'i', 'ci', 'add'},
    'yarn': {'install', 'add'},
    'pnpm': {'install', 'i', 'add'},
    'apt': {'install', 'update'},
    'apt-get': {'install', 'update'},
    'git': {'clone', 'fetch', 'pull', 'push', 'ls-remote'},
}
# Subcommands whose own subcommand decides, as in 'uv pip install' or 'git submodule update'.
NESTED_SUBCOMMANDS = {('uv', 'pip'): NETWORK_SUBCOMMANDS['pip'], ('git', 'submodule'): {'update', 'add'}}
PREFIX_WORDS = frozenset({'sudo', 'env', 'time', 'nohup', 'exec', 'command'})
OPTIONS_WITH_VALUE = {'git': {'-C', '-c'}}
PYTHON = re.compile(r'python(\d+(\.\d+)?)?')
SHELLS = frozenset({'sh', 'bash', 'zsh', 'dash'})
# Fields of a model call that say how the model was asked; credentials and endpoints are never among them.
REQUEST_PARAMS = ('temperature', 'top_p', 'top_k', 'max_tokens', 'max_completion_tokens', 'seed', 'stop',
                  'reasoning_effort', 'tool_choice', 'parallel_tool_calls', 'response_format', 'extra_body')
ROUTER_COST_HEADER = 'llm_provider-x-litellm-response-cost'
WITHHELD = '[key withheld]'
# ADK's compaction summarizer sends one user message that opens with this sentence, as the eval kernel reads it
# (google/adk/apps/llm_event_summarizer.py, _DEFAULT_PROMPT_TEMPLATE).
SUMMARY_OPENING = 'The following is a conversation history between a user and an AI agent.'


def command_words(command: str) -> list[list[str]]:
    """The words of each simple command of a shell line, split at pipes, separators and subshells."""
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        tokens = re.split(r'\s+|([;&|()])', command)
    commands, current = [], []
    for token in tokens:
        if not token:
            continue
        if set(token) <= set('();<>|&'):
            commands.append(current)
            current = []
        else:
            current.append(token)
    return [words for words in commands + [current] if words]


def simple_uses_network(words: list[str]) -> bool:
    while words and (words[0] in PREFIX_WORDS or re.fullmatch(r'\w+=.*', words[0])):
        words = words[1:]
    if not words:
        return False
    program, rest = words[0].rsplit('/', 1)[-1], words[1:]
    if program in SHELLS and '-c' in rest and rest.index('-c') + 1 < len(rest):
        return uses_network(rest[rest.index('-c') + 1])
    if PYTHON.fullmatch(program) and rest[:1] == ['-m'] and len(rest) > 1:
        program, rest = rest[1], rest[2:]
    if program == 'pip3' or program.startswith('pip3.'):
        program = 'pip'
    if program in NETWORK_PROGRAMS:
        return True
    if program not in NETWORK_SUBCOMMANDS:
        return False
    skip = OPTIONS_WITH_VALUE.get(program, set())
    subcommands, i = [], 0
    while i < len(rest):
        if rest[i] in skip:
            i += 2
        elif rest[i].startswith('-'):
            i += 1
        else:
            subcommands.append(rest[i])
            i += 1
    nested = NESTED_SUBCOMMANDS.get((program, subcommands[0] if subcommands else None))
    if nested is not None:
        return len(subcommands) > 1 and subcommands[1] in nested
    return bool(subcommands) and subcommands[0] in NETWORK_SUBCOMMANDS[program]


def uses_network(command: str) -> bool:
    """Whether a shell command reaches a package index or a remote host; the sandbox has no network."""
    return any(simple_uses_network(words) for words in command_words(command))


def call_kind(messages: list) -> str:
    """compaction for the summarizer's one-message request, agent for every other call."""
    if len(messages) != 1 or not isinstance(messages[0], dict):
        return 'agent'
    content = messages[0].get('content')
    if isinstance(content, list):
        content = ''.join(str(p.get('text', '')) for p in content if isinstance(p, dict))
    return 'compaction' if isinstance(content, str) and content.startswith(SUMMARY_OPENING) else 'agent'


def request_delta(previous: list | None, current: list) -> dict:
    """The messages a request adds after the prefix it shares with the previous request of its chain."""
    shared = 0
    for before, now in zip(previous or [], current):
        if before != now:
            break
        shared += 1
    return {'shared': shared, 'messages': current[shared:]}


def rebuild_requests(deltas: list[dict]) -> list[list]:
    requests, previous = [], []
    for delta in deltas:
        request = previous[:delta['shared']] + delta['messages']
        requests.append(request)
        previous = request
    return requests


def call_cost(usage: dict, price_in: float, price_out: float) -> float:
    """Dollars of one call from its token counts and the prices per million tokens."""
    return ((usage.get('prompt_tokens') or 0) * price_in + (usage.get('completion_tokens') or 0) * price_out) / 1e6


def call_dollars(usage: dict, hidden: dict | None, price_in: float, price_out: float) -> tuple[float, str]:
    """Dollars of one call and where they came from: the router's cost field, else the listed prices, else
    none when the response gives no token counts either (priced at 0, and counted as a fallback)."""
    usage = usage or {}
    headers = (hidden or {}).get('additional_headers') or {}
    for value in (usage.get('cost'), headers.get(ROUTER_COST_HEADER)):
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
            return float(value), 'router'
    if usage.get('prompt_tokens') is None and usage.get('completion_tokens') is None:
        return 0.0, 'none'
    return call_cost(usage, price_in, price_out), 'prices'


def response_record(message: dict, finish_reason: str | None = None) -> dict:
    """What the model returned: thought text, text and tool calls, and why it stopped."""
    reasoning = (message.get('reasoning_content') or message.get('reasoning')
                 or (message.get('provider_specific_fields') or {}).get('reasoning') or None)
    calls = [{'name': (c.get('function') or {}).get('name'), 'arguments': (c.get('function') or {}).get('arguments')}
             for c in message.get('tool_calls') or []]
    return {'reasoning': reasoning, 'content': message.get('content') or '', 'tool_calls': calls,
            'finish_reason': finish_reason}


def tools_sha256(tools) -> str | None:
    if not tools:
        return None
    return hashlib.sha256(json.dumps(tools, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def request_params(kwargs: dict) -> dict:
    return {k: kwargs[k] for k in REQUEST_PARAMS if kwargs.get(k) is not None}


def arm_problems(arm: dict) -> list[str]:
    """Why an arm of run.json cannot run: a missing pin, a name unfit for a folder, a price that is no price."""
    missing = [k for k in ARM_KEYS if arm.get(k) in (None, '')]
    if missing:
        return [f'arm {arm.get("name")!r} lacks {", ".join(missing)}']
    problems = []
    if not ARM_NAME.fullmatch(str(arm['name'])):
        problems.append(f'arm name {arm["name"]!r}: use letters, digits, dot, underscore, hyphen')
    for key in ('price_in', 'price_out'):
        # A price of 0 would make every call priced by fallback look free.
        if not isinstance(arm[key], (int, float)) or isinstance(arm[key], bool) or arm[key] <= 0:
            problems.append(f'arm {arm["name"]}: {key} must be dollars per million tokens, not {arm[key]!r}')
    if not isinstance(arm['reasoning'], dict):
        problems.append(f'arm {arm["name"]}: reasoning must be the object sent with every call')
    return problems


def arm_extra_body(arm: dict) -> dict:
    """The pins sent with every call: one provider without fallbacks, its quantization, the reasoning setting,
    no data collection, and the router's cost field in the usage."""
    return {'provider': {'order': [arm['provider']], 'allow_fallbacks': False, 'quantizations': [arm['quantization']],
                         'data_collection': 'deny'},
            'reasoning': arm['reasoning'], 'usage': {'include': True}}


def budget_allows(spent: float, mean: float, cap: float, running: int = 0) -> bool:
    """Whether one more session may start: the running sessions and twice the mean must still fit the cap."""
    return spent < cap and spent + (running + 2) * mean <= cap


def arm_cap(budget: float, arms: int) -> float:
    """Each arm's share of the run budget, so that an expensive arm cannot starve the arms after it."""
    return budget / arms


def session_allowed(arm_spent: float, run_spent: float, mean: float, arm_cap: float, run_cap: float,
                    running: int = 0) -> bool:
    """The guard before a session: the arm's share holds its own dollars, the run budget holds the sum, since an
    earlier arm can end a little past its share."""
    return budget_allows(arm_spent, mean, arm_cap, running) and budget_allows(run_spent, mean, run_cap, running)


def guard_mean(own: list[float], earlier: list[list[float]]) -> float | None:
    """The mean session the guard expects: the arm's own finished sessions, else those of the most recent earlier
    arm; None before any session is known. A session that cost nothing (a sandbox error before any call) says
    nothing about the price of a session and is left out."""
    for dollars in (own, *reversed(earlier)):
        priced = [d for d in dollars if d > 0]
        if priced:
            return sum(priced) / len(priced)
    return None


def note_model_call(session: dict, error: str | None) -> None:
    """Keep model_error for how the session ended: a failed call sets it, a later call answered with a choice
    clears it. The harness retries a 429, a 5xx, a timeout or a lost connection and the session goes on; the
    failed calls a session recovered from count in transient_model_errors."""
    if error is not None:
        session['model_error'] = error
        session['unanswered_calls'] = session.get('unanswered_calls', 0) + 1
        return
    session['transient_model_errors'] = session.get('transient_model_errors', 0) + session.get('unanswered_calls', 0)
    session['unanswered_calls'] = 0
    session['model_error'] = None


def withhold(obj, secret: str, placeholder: str = WITHHELD):
    """obj with the secret replaced in every string; obj itself when no string holds it, so a clean request goes
    out untouched. Objects with model_dump (LiteLLM's message types) are read as their dicts."""
    if isinstance(obj, str):
        return obj.replace(secret, placeholder) if secret in obj else obj
    if isinstance(obj, dict):
        items = {k: withhold(v, secret, placeholder) for k, v in obj.items()}
        return obj if all(items[k] is v for k, v in obj.items()) else items
    if isinstance(obj, (list, tuple)):
        items = [withhold(v, secret, placeholder) for v in obj]
        return obj if all(a is b for a, b in zip(items, obj)) else items
    if hasattr(obj, 'model_dump'):
        dumped = obj.model_dump()
        cleaned = withhold(dumped, secret, placeholder)
        return obj if cleaned is dumped else cleaned
    return obj
# <<< devset:teacher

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

import litellm  # noqa: E402
import yaml  # noqa: E402
from adk_submission import ModelRegistry, discover_adapters  # noqa: E402
from adk_submission.discovery import discover_declared_models  # noqa: E402
from google.adk.agents.context_cache_config import ContextCacheConfig  # noqa: E402
from google.adk.apps._configs import EventsCompactionConfig  # noqa: E402
from google.adk.models.lite_llm import LiteLlm, LiteLLMClient  # noqa: E402
from litellm.integrations.custom_logger import CustomLogger  # noqa: E402
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS, EvalConfig, build_submission_limits  # noqa: E402
from swegemma.evaluate import Evaluator  # noqa: E402
from swegemma.models import TaskResult, load_tasks  # noqa: E402

litellm.drop_params = True


def _version(pkg: str) -> str:
    try:
        return importlib_metadata.version(pkg)
    except Exception:
        return 'missing'


VERSIONS = {p: _version(p) for p in ('swegemma', 'adk-submission', 'adk-eval-core', 'google-adk', 'litellm')}
log(f'python {sys.version.split()[0]}; ' + ', '.join(f'{k} {v}' for k, v in VERSIONS.items()))


def refuse(reason: str) -> None:
    log(f'run refused, nothing run: {reason}')
    sys.exit(1)


def dataset_mounts(name: str) -> list[Path]:
    """Every directory of a mounted dataset: Kaggle mounts one under datasets/<owner>/ or under the input root."""
    mounts = sorted(INPUT.glob(f'datasets/*/{name}'))
    if (INPUT / name).is_dir():
        mounts.append(INPUT / name)
    return mounts


def one_mount(name: str) -> Path:
    mounts = dataset_mounts(name)
    if len(mounts) != 1:
        refuse(f'expected one mounted {name} dataset, found {len(mounts)}: {", ".join(map(str, mounts))}')
    return mounts[0]


def checked_run(cfg: dict) -> dict:
    """run.json with every key the kernel relies on checked; refuses the run on the first problem."""
    problems = []
    if not isinstance(cfg.get('label'), str) or not LABEL.fullmatch(cfg['label']):
        problems.append(f'label {cfg.get("label")!r}: use letters, digits, dot, underscore, hyphen')
    arms = cfg.get('arms')
    if not isinstance(arms, list) or not arms or not all(isinstance(a, dict) for a in arms):
        problems.append('arms must be a non-empty list of objects')
    else:
        problems += [p for arm in arms for p in arm_problems(arm)]
        names = [a.get('name') for a in arms]
        if len(set(names)) != len(names):
            problems.append(f'two arms share a name: {names}')
    ids = cfg.get('task_ids')
    if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids) or len(set(ids)) != len(ids):
        problems.append('task_ids must be a non-empty list of distinct ids')
    for key in ('samples', 'concurrency'):
        if not isinstance(cfg.get(key), int) or isinstance(cfg.get(key), bool) or cfg[key] < 1:
            problems.append(f'{key} must be a whole number of at least 1, not {cfg.get(key)!r}')
    budget = cfg.get('budget_usd')
    if not isinstance(budget, (int, float)) or isinstance(budget, bool) or budget <= 0:
        problems.append(f'budget_usd must be a positive number of dollars, not {budget!r}')
    minutes = cfg.get('max_time_minutes')
    if minutes is not None and (not isinstance(minutes, (int, float)) or minutes <= 0):
        problems.append(f'max_time_minutes must be positive, not {minutes!r}')
    if problems:
        refuse('; '.join(problems))
    return cfg


def unpack_submission(run_dir: Path, dest: Path) -> None:
    # Kaggle unpacks an uploaded zip into a folder named after it, so the submission can arrive either way.
    if dest.exists():
        shutil.rmtree(dest)
    unpacked = next((d for d in (run_dir / 'submission', run_dir / 'submission.zip')
                     if d.is_dir() and (d / 'agent.yaml').exists()), None)
    if (run_dir / 'submission.zip').is_file():
        with zipfile.ZipFile(run_dir / 'submission.zip') as zf:
            zf.extractall(dest)
    elif unpacked is not None:
        shutil.copytree(unpacked, dest)
    if not (dest / 'agent.yaml').exists():
        refuse(f'no submission with agent.yaml in {run_dir}')


def read_budgets(cfg: dict, agent_dir: Path) -> tuple:
    """The submission's eval_config.yaml, then the run's max_time_minutes."""
    eval_file = next((c for n in ('eval_config.yaml', 'eval_config.yml') if (c := agent_dir / n).is_file()), None)
    raw = yaml.safe_load(eval_file.read_text()) if eval_file else {}
    section = (raw or {}).get('evaluation', raw or {})
    if cfg.get('max_time_minutes') is not None:
        section['max_time_minutes'] = cfg['max_time_minutes']
    return (int(section.get('timeout_seconds', 300)), int(section.get('max_tool_calls', 100)),
            float(section.get('max_time_minutes', 60.0)),
            int(section['max_turns']) if section.get('max_turns') is not None else None)


def read_key() -> tuple[str, str]:
    """The key and where it came from; neither the key nor an error that could hold it is logged."""
    try:
        from kaggle_secrets import UserSecretsClient

        key = (UserSecretsClient().get_secret('TEACHER_API_KEY') or '').strip()
        if key:
            return key, 'the Kaggle secret TEACHER_API_KEY'
    except Exception as e:
        log(f'secret TEACHER_API_KEY not read: {type(e).__name__}')
    for mount in dataset_mounts('devobot-teacher-key'):
        if (mount / 'key.txt').is_file():
            key = (mount / 'key.txt').read_text().strip()
            if key:
                return key, 'the devobot-teacher-key dataset'
    refuse('no key: attach the secret TEACHER_API_KEY to this kernel or mount devobot-teacher-key with key.txt')


for gold in GOLD_DATASETS:
    if dataset_mounts(gold):
        refuse(f'{gold} is mounted; the agent\'s commands could read the gold patches')
RUN_DIR = one_mount('devobot-teacher-runs')
TRAIN_DIR = one_mount('devobot-train')
run_cfg = checked_run(json.loads((RUN_DIR / 'run.json').read_text()))
label = run_cfg['label']
ARMS = run_cfg['arms']
BUDGET = float(run_cfg['budget_usd'])
ARM_CAP = arm_cap(BUDGET, len(ARMS))
log(f'run config: {json.dumps(run_cfg)}')

SOURCE = resolve_source('fresh-pr', DATA_DIR, TRAIN_DIR, FRESH_WORK)
try:
    mounted = {'bundle_sha256': json.loads((TRAIN_DIR / 'manifest.json').read_text())['bundle']['sha256'],
               'tasks_sha256': file_sha256(SOURCE['tasks_path'])}
except Exception as e:
    refuse(f'cannot read the mounted devobot-train dataset: {type(e).__name__}: {e}')
differ = {k: (run_cfg.get(k), v) for k, v in mounted.items() if run_cfg.get(k) != v}
if differ:
    refuse(f'run.json and the mounted devobot-train dataset differ in {differ}')
TASKS = {t.instance_id: t for t in load_tasks(SOURCE['tasks_path'])}
missing = [i for i in run_cfg['task_ids'] if i not in TASKS]
if missing:
    refuse(f'task ids not in {SOURCE["tasks_path"].name}: {", ".join(missing)}')
try:
    log(f'snapshots ready: {unpack_snapshots(TRAIN_DIR, FRESH_WORK, wanted=run_cfg["task_ids"])}')
except Exception as e:
    refuse(f'snapshots: {type(e).__name__}: {e}')

unpack_submission(RUN_DIR, AGENT_DIR)
declared = discover_declared_models(AGENT_DIR)
if len(declared) != 1:
    refuse(f'the submission declares {len(declared)} models, expected one: {sorted(declared)}')
DECLARED_MODEL = next(iter(declared))
ADAPTERS = discover_adapters(str(AGENT_DIR), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
if getattr(ADAPTERS, 'adapters', None):
    refuse(f'the submission carries adapters, which a hosted model cannot load: {sorted(ADAPTERS.adapters)}')
TIMEOUT_SECONDS, MAX_TOOL_CALLS, MAX_TIME_MINUTES, MAX_TURNS = read_budgets(run_cfg, AGENT_DIR)
log(f'submission model {DECLARED_MODEL}; budgets: {TIMEOUT_SECONDS}s cmd, {MAX_TOOL_CALLS} calls, '
    f'{MAX_TIME_MINUTES} min, {MAX_TURNS} turns')

KEY, KEY_SOURCE = read_key()
if len(KEY) < 8:
    refuse(f'the key from {KEY_SOURCE} has {len(KEY)} characters, too few for a key')
sys.stdout.secret = sys.stderr.secret = KEY
log(f'key from {KEY_SOURCE}, length {len(KEY)}')
if API_BASE:
    log(f'every arm is sent to {API_BASE}')

# The session a model call belongs to: (arm, task id, sample). Set around each session, read by the client.
CURRENT: contextvars.ContextVar = contextvars.ContextVar('teacher_session', default=None)
SESSIONS: dict[tuple, dict] = {}
SPENT = {'dollars': 0.0}
STATS = {arm['name']: dict.fromkeys(('calls', 'agent_calls', 'compaction_calls', 'thought_calls', 'cost_fallback_calls',
                                     'unrecorded_calls', 'prompt_tokens', 'completion_tokens'), 0)
         | {'latency_s': 0.0, 'dollars': 0.0} for arm in ARMS}
TOOLS_WRITTEN: set[tuple[str, str]] = set()
WITHHELD_COUNTS = {'records': 0, 'requests': 0}


def plain(obj):
    if hasattr(obj, 'model_dump'):
        return obj.model_dump()
    return str(obj)


def jsonable(obj):
    return json.loads(json.dumps(obj, default=plain))


def safe_text(text: str) -> str:
    if KEY in text:
        WITHHELD_COUNTS['records'] += 1
        return text.replace(KEY, WITHHELD)
    return text


def append_line(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(safe_text(json.dumps(obj, default=str)) + '\n')


def new_session() -> dict:
    return {'calls': 0, 'dollars': 0.0, 'chains': {}, 'done': False, 'model_error': None, 'unanswered_calls': 0,
            'transient_model_errors': 0}


def call_session(arm: dict) -> tuple[tuple, dict]:
    key = CURRENT.get() or (arm['name'], None, None)
    return key, SESSIONS.setdefault(key, new_session())


# LiteLLM sends the request it builds, not the harness's messages (it drops a null content, for one), and runs
# the call in a copied context, so the tap fills a holder that the waiting call set beforehand.
WIRE: contextvars.ContextVar = contextvars.ContextVar('teacher_wire', default=None)


class WireTap(CustomLogger):
    """Keeps the messages and tools of the request body as LiteLLM sends it, for the call that waits on it."""

    def log_pre_api_call(self, model, messages, kwargs):
        holder = WIRE.get()
        if holder is None:
            return
        try:
            body = (kwargs.get('additional_args') or {}).get('complete_input_dict')
            if isinstance(body, dict):
                holder['body'] = jsonable({k: body.get(k) for k in ('messages', 'tools')})
        except Exception as e:
            holder['error'] = type(e).__name__


litellm.input_callback.append(WireTap())


def price_call(arm: dict, response, started: float, ended: float) -> dict:
    """Price an answered call and add its dollars to the session, the arm and the run, before anything that
    builds its record can raise."""
    (_, task_id, sample), session = call_session(arm)
    try:
        usage = jsonable(getattr(response, 'usage', None) or {})
    except Exception:
        usage = {}
    usage = usage if isinstance(usage, dict) else {}
    hidden = getattr(response, '_hidden_params', None)
    dollars, source = call_dollars(usage, hidden if isinstance(hidden, dict) else {}, arm['price_in'], arm['price_out'])
    charge = {'task': task_id, 'sample': sample, 'call': session['calls'], 'usage': usage, 'dollars': dollars,
              'cost_source': source}
    session['calls'] += 1
    session['dollars'] += dollars
    SPENT['dollars'] += dollars
    stats = STATS[arm['name']]
    stats['calls'] += 1
    stats['dollars'] += dollars
    stats['cost_fallback_calls'] += source != 'router'
    stats['prompt_tokens'] += usage.get('prompt_tokens') or 0
    stats['completion_tokens'] += usage.get('completion_tokens') or 0
    stats['latency_s'] += ended - started
    return charge


def record_call(arm: dict, out: Path, messages, tools, kwargs: dict, response, started: float, ended: float,
                wire: dict, charge: dict) -> None:
    (arm_name, task_id, sample), session = call_session(arm)
    body = wire.get('body')
    request = body['messages'] if body and isinstance(body.get('messages'), list) else jsonable(messages)
    kind = call_kind(request)
    delta = request_delta(session['chains'].get(kind), request)
    session['chains'][kind] = request
    declared_tools = (body.get('tools') if body else jsonable(tools)) or None
    sha = tools_sha256(declared_tools)
    if sha and (arm_name, sha) not in TOOLS_WRITTEN:
        (out / 'tools').mkdir(parents=True, exist_ok=True)
        (out / 'tools' / f'{sha}.json').write_text(safe_text(json.dumps(declared_tools)))
        TOOLS_WRITTEN.add((arm_name, sha))
    choice = response.choices[0]
    record = response_record(jsonable(choice.message), getattr(choice, 'finish_reason', None))
    usage = charge['usage']
    row = {'task': task_id, 'sample': sample, 'call': charge['call'], 'kind': kind, 'shared': delta['shared'],
           'messages': delta['messages'], 'tools_sha256': sha, 'params': jsonable(request_params(kwargs)),
           'response_record': record,
           'usage': {**{k: usage.get(k) for k in USAGE_KEYS},
                     'reasoning_tokens': (usage.get('completion_tokens_details') or {}).get('reasoning_tokens'),
                     'cached_tokens': (usage.get('prompt_tokens_details') or {}).get('cached_tokens')},
           'latency_s': round(ended - started, 3), 'end_ts': round(ended, 3), 'dollars': charge['dollars'],
           'cost_source': charge['cost_source'], 'model': kwargs.get('model'),
           'request_source': 'sent' if body else 'harness'}
    append_line(out / 'calls.jsonl', row)
    stats = STATS[arm_name]
    stats[f'{kind}_calls'] += 1
    stats['thought_calls'] += bool((record['reasoning'] or '').strip())


class RecordingClient(LiteLLMClient):
    """The harness's LiteLLM client, with the arm's pins on every call and a record of every answered call."""

    def __init__(self, arm: dict, out: Path):
        super().__init__()
        self.arm, self.out, self.pins = arm, out, arm_extra_body(arm)

    async def acompletion(self, model, messages, tools, **kwargs):
        kwargs['extra_body'] = {**(kwargs.get('extra_body') or {}), **self.pins}
        # An agent command can print key.txt, and a model can echo what it read; neither goes back out.
        clean = withhold(messages, KEY)
        if clean is not messages:
            WITHHELD_COUNTS['requests'] += 1
            messages = clean
        wire = {}
        token = WIRE.set(wire)
        started = time.time()
        try:
            response = await super().acompletion(model=model, messages=messages, tools=tools, **kwargs)
        except Exception as e:
            note_model_call(call_session(self.arm)[1], type(e).__name__)
            raise
        finally:
            WIRE.reset(token)
        ended = time.time()
        charge = price_call(self.arm, response, started, ended)
        note_model_call(call_session(self.arm)[1],
                        None if getattr(response, 'choices', None) else 'no choice in the response')
        try:
            record_call(self.arm, self.out, messages, tools, {**kwargs, 'model': model}, response, started,
                        ended, wire, charge)
        except Exception as e:
            # A record that fails must not cost the session; its dollars are already counted.
            STATS[self.arm['name']]['unrecorded_calls'] += 1
            append_line(self.out / 'unrecorded.jsonl', {**{k: charge[k] for k in ('task', 'sample', 'call', 'dollars',
                                                                                 'cost_source')},
                                                        'error': type(e).__name__})
            log(f'{self.arm["name"]}: call not recorded: {type(e).__name__}: {safe_text(str(e))[:300]}')
        return response


class TeacherEvaluator(Evaluator):
    """The harness Evaluator with the budget guard before each session and a row per session."""

    def __init__(self, config, arm: dict, sample: int, out: Path):
        super().__init__(config)
        self.arm, self.sample, self.out = arm, sample, out
        self.running = 0

    def expected_mean(self) -> float | None:
        def finished(name: str) -> list[float]:
            return [s['dollars'] for (arm, _, _), s in SESSIONS.items() if arm == name and s['done']]
        earlier = [finished(a['name']) for a in ARMS[:next(i for i, a in enumerate(ARMS) if a is self.arm)]]
        return guard_mean(finished(self.arm['name']), earlier)

    def session_row(self, task, session: dict, **fields) -> dict:
        return {'task': task.instance_id, 'sample': self.sample, 'repo': task.repo,
                'base_commit': getattr(task, 'base_commit', None), 'dollars': round(session['dollars'], 6),
                'calls': session['calls'], 'transient_model_errors': session['transient_model_errors'], **fields}

    async def evaluate_task(self, task, *args, **kwargs):
        name = self.arm['name']
        session = SESSIONS.setdefault((name, task.instance_id, self.sample), new_session())
        while self.expected_mean() is None and self.running > 0:
            await asyncio.sleep(2)
        mean = self.expected_mean() or 0.0
        arm_spent = STATS[name]['dollars']
        if self.arm.get('stopped') is None and not session_allowed(arm_spent, SPENT['dollars'], mean, ARM_CAP, BUDGET,
                                                                   self.running):
            self.arm['stopped'] = (f'budget: {arm_spent:.4f} dollars spent of the arm\'s {ARM_CAP:g} '
                                   f'({SPENT["dollars"]:.4f} of the run\'s {BUDGET:g}), {self.running} sessions '
                                   f'running and a mean session of {mean:.4f} leave no room')
            log(f'{name}: stops before {task.instance_id}, {self.arm["stopped"]}')
        if self.arm.get('stopped') is not None:
            append_line(self.out / 'sessions.jsonl', self.session_row(task, session, resolved=None, skipped='budget'))
            return TaskResult(instance_id=task.instance_id, repo=task.repo, resolved=False, agent_patch='',
                              test_output='', test_exit_code=-1, duration_seconds=0.0,
                              error=f'not run: {self.arm["stopped"]}')
        token = CURRENT.set((name, task.instance_id, self.sample))
        self.running += 1
        started, result = time.time(), None
        try:
            result = await super().evaluate_task(task, *args, **kwargs)
            return result
        finally:
            self.running -= 1
            CURRENT.reset(token)
            session['done'] = True
            error = getattr(result, 'error', None) if result is not None else 'raised'
            append_line(self.out / 'sessions.jsonl', self.session_row(
                task, session, resolved=bool(getattr(result, 'resolved', False)), skipped=None,
                error=str(error)[:300] if error else None, model_error=session['model_error'],
                seconds=round(time.time() - started, 1)))
            log(f'{name} s{self.sample} {task.instance_id}: resolved {getattr(result, "resolved", None)}, '
                f'{session["calls"]} calls, {session["dollars"]:.4f} dollars, run total {SPENT["dollars"]:.4f}')


def arm_registry(arm: dict, out: Path) -> ModelRegistry:
    extra = {'api_base': API_BASE} if API_BASE else {}
    models = ModelRegistry()
    models.register(DECLARED_MODEL, LiteLlm(model=arm['model'], api_key=KEY, num_retries=5,
                                            llm_client=RecordingClient(arm, out), **extra))
    return models


def run_arm_sample(arm: dict, sample: int, out: Path, models: ModelRegistry) -> None:
    limits, gen_constraints = build_submission_limits()
    config = EvalConfig(
        tasks_path=SOURCE['tasks_path'],
        snapshots_dir=SOURCE['snapshots_dir'],
        results_dir=HARNESS_DIR / arm['name'] / f's{sample}',
        submission_dir=AGENT_DIR,
        models=models,
        sandbox='subprocess',
        timeout_seconds=TIMEOUT_SECONDS,
        verification_timeout_seconds=300,
        max_time_minutes=MAX_TIME_MINUTES,
        max_tool_calls=MAX_TOOL_CALLS,
        max_turns=MAX_TURNS,
        task_ids=run_cfg['task_ids'],
        limits=limits,
        generation_constraints=gen_constraints,
        adapter_manifest=ADAPTERS,
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2,
                                                        token_threshold=14336, event_retention_size=5),
        graph_dir=str(DATA_DIR / 'graphs'),
        embeddings_dir=str(DATA_DIR / 'embeddings'),
        wheels_dir=DATA_DIR / 'wheels',
        concurrency=int(run_cfg['concurrency']),
        display_mode='quiet',
        verbose=False,
    )
    result = asyncio.run(TeacherEvaluator(config, arm, sample, out).run())
    log(f'{arm["name"]} sample {sample}: resolved {sum(1 for r in result.task_results if r.resolved)}'
        f'/{len(result.task_results)}')


def arm_summary(arm: dict, wall_s: float, failure: str | None) -> dict:
    sessions = [s for (name, _, _), s in SESSIONS.items() if name == arm['name']]
    rows = []
    sessions_file = WORKING / arm['name'] / 'sessions.jsonl'
    if sessions_file.is_file():
        rows = [json.loads(line) for line in sessions_file.read_text().splitlines() if line.strip()]
    ran = [r for r in rows if not r.get('skipped')]
    stats = STATS[arm['name']]
    return {'arm': arm['name'], 'model': arm['model'], 'provider': arm['provider'],
            'quantization': arm['quantization'], 'reasoning': arm['reasoning'], 'cap_usd': round(ARM_CAP, 6),
            'sessions': len(ran), 'skipped_sessions': len(rows) - len(ran),
            'failed_sessions': sum(1 for r in ran if r.get('model_error')),
            'transient_model_errors': sum(r.get('transient_model_errors') or 0 for r in ran),
            'resolved': sum(1 for r in ran if r.get('resolved')), **stats, 'dollars': round(stats['dollars'], 6),
            'latency_s': round(stats['latency_s'], 1),
            'output_tps': round(stats['completion_tokens'] / stats['latency_s'], 2) if stats['latency_s'] else None,
            'median_session_dollars': round(statistics.median(s['dollars'] for s in sessions if s['done']), 6)
            if any(s['done'] for s in sessions) else None,
            'stopped': arm.get('stopped'), 'failure': failure, 'wall_s': round(wall_s, 1)}


def publish_results(src: Path, dest: Path) -> int:
    """Copy the harness's files into the working folder with the key withheld; return how many held it."""
    secret, count = KEY.encode(), 0
    for path in sorted(src.rglob('*')) if src.is_dir() else []:
        if path.is_file() and not path.is_symlink():
            data = path.read_bytes()
            if secret in data:
                data = data.replace(secret, WITHHELD.encode())
                count += 1
            target = dest / path.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    return count


def scrub_outputs(root: Path) -> int:
    """Replace the key in any file under root; nothing written there should hold it, this is the last check."""
    secret, count = KEY.encode(), 0
    for path in root.rglob('*'):
        if path.is_file() and not path.is_symlink():
            data = path.read_bytes()
            if secret in data:
                path.write_bytes(data.replace(secret, WITHHELD.encode()))
                count += 1
    return count


def write_tarball(names: list[str]) -> None:
    with tarfile.open(WORKING / 'results.tar.gz', 'w:gz') as tar:
        for name in names:
            if (WORKING / name).exists():
                tar.add(WORKING / name, arcname=name)


WORKING.mkdir(parents=True, exist_ok=True)
summaries, harness_files = [], 0
for arm in ARMS:
    out = WORKING / arm['name']
    for folder in (out, HARNESS_DIR / arm['name']):
        if folder.exists():
            shutil.rmtree(folder)
    out.mkdir(parents=True)
    arm['stopped'] = None
    started, failure = time.time(), None
    try:
        models = arm_registry(arm, out)
        for sample in range(run_cfg['samples']):
            run_arm_sample(arm, sample, out, models)
    except Exception as e:
        # One arm's failure must not cost the arms after it.
        failure = f'{type(e).__name__}: {safe_text(str(e))[:500]}'
        log(f'{arm["name"]}: failed: {failure}')
    finally:
        try:
            harness_files += publish_results(HARNESS_DIR / arm['name'], out / 'results')
        except Exception as e:
            # A publish that fails (a full disk) must not cost the arms after it or run_meta.json either.
            note = f'publish: {type(e).__name__}: {safe_text(str(e))[:300]}'
            failure = f'{failure}; {note}' if failure else note
            log(f'{arm["name"]}: {note}')
    summary = arm_summary(arm, time.time() - started, failure)
    (out / 'summary.json').write_text(safe_text(json.dumps(summary, indent=1)))
    summaries.append(summary)
    log(f'{arm["name"]}: {summary["resolved"]}/{summary["sessions"]} resolved, {summary["skipped_sessions"]} '
        f'not run, {summary["failed_sessions"]} failed on a model call ({summary["transient_model_errors"]} '
        f'transient model errors recovered), {summary["calls"]} calls '
        f'({summary["thought_calls"]} with thought text, {summary["unrecorded_calls"]} not recorded), '
        f'{summary["dollars"]:.4f} of {ARM_CAP:g} dollars ({summary["cost_fallback_calls"]} calls priced by '
        f'fallback)')

meta = {'label': label, 'run_cfg': run_cfg, 'versions': VERSIONS, 'model': DECLARED_MODEL, 'key_source': KEY_SOURCE,
        'api_base': API_BASE, 'dollars': round(SPENT['dollars'], 6), 'arms': summaries,
        'wall_s': round(time.time() - T_START, 1)}
(WORKING / 'run_meta.json').write_text(safe_text(json.dumps(meta, indent=1)))
scrubbed = scrub_outputs(WORKING)
if scrubbed:
    log(f'{scrubbed} files of the working folder held the key at the end; it is withheld from them now')
if harness_files or any(WITHHELD_COUNTS.values()):
    log(f'the key was withheld from {WITHHELD_COUNTS["requests"]} requests, {WITHHELD_COUNTS["records"]} records '
        f'and {harness_files} harness files')
write_tarball([arm['name'] for arm in ARMS] + ['run_meta.json'])
log(f'done: {SPENT["dollars"]:.4f} dollars in all')
