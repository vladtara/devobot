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
With sweep_arm deps in run.json, each task's install lines (install.jsonl of devobot-train, under the allow-list of
tools/devset_kernel.py) are installed once, before its first session, into a venv of its own whose environment holds
no credential; every session of the task gets that venv and the workspace src directory on its sandbox path, as the
sweep's arm deps checked it. A failed install is tried once more; if it fails again, the task's sessions are
skipped with the reason (skipped "install", apart from the budget guard's skips) and cost no model call.
Outputs under the working folder, per arm: calls.jsonl, sessions.jsonl, tools/<sha256>.json, unrecorded.jsonl
(calls priced but not recorded), results/s<sample>/ (the harness output with task_results.jsonl) and
summary.json; run_meta.json and results.tar.gz at the top.
The roots come from DEVOBOT_KAGGLE_INPUT, DEVOBOT_KAGGLE_WORKING and DEVOBOT_TMP, and DEVOBOT_TEACHER_API_BASE
sends every arm to another endpoint, so the tests can run the kernel against a local stand-in for the model.

A served run (run.json has "served": {base, model}) sends its one arm to a vLLM server the controller started on a
rented card, as the scorer's harness sends its calls to its own server: model openai/<id>, the server's base and
token, no router pins, no budget guard. The token is served_token.txt of the run dataset, whose sha256 the push tool
writes into EXPECTED_TOKEN_SHA256; it takes the key's place everywhere the key is withheld. A served run never reads
TEACHER_API_KEY and refuses a mounted devobot-teacher-key. Before any session GET <base>/models must list the id. Each
call row also holds sent_params, the parameters LiteLLM sent, in the form of the eval kernel's request records, and
each session row the agent loop's own ending (agent: its error and whether submit_patch ran), which verification
would otherwise overwrite.

With start_patches in run.json ({<task_id>.s<sample>: sha256}), each session has a start patch: its text in
start_patches.json of the run dataset, checked against that sha256. The patch is applied to the session's workspace
right after the harness's baseline commit and stays uncommitted, so the agent starts on it and the final patch, which
the harness takes as the diff against that commit, holds it. A patch that does not apply ends its session before any
model call (skipped "start_patch", with start_patch_error); a session that ended before its patch was tried (a
snapshot, a sandbox) is skipped "setup", with setup_error. A verify-only run (verify_only true, the one arm
verify-only) starts no agent: each start patch goes to verification as the session's patch; it reads no key, builds
no model and contacts no server. Its row has no_verdict true, the reason and resolved null when verification ended
before the test command ran, so that such a row does not read as a failed test run. Each row of a session with a
start patch holds start_patch_sha256 and start_patch_chars. A run with start patches is refused unless the installed
swegemma is the build this was written against, since it leans on that build's baseline step, patch application and
verification reports.

With clues in run.json ({<task_id>: sha256}), each task has a clue: its text in clues.json of the run dataset,
checked against that sha256. The kernel hands the task to the harness with a statement that ends with two newlines
and the clue, so the prompt and the session state of every session of the task hold it as the end of the task's own
text, from the first model call on. Each session row of such a run holds clue_sha256 and clue_chars. A verify-only
run has no clues: no model call would read them.
"""

import asyncio
import contextvars
import dataclasses
import glob
import http.client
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
import urllib.error
import urllib.request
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
INSTALL_ROOT = TMP / 'installs'
PIP_CACHE = TMP / 'pip-cache'
# pip runs from the kernel's interpreter; the tests name one that has pip and add offline options.
PIP_PYTHON = os.environ.get('DEVOBOT_PIP_PYTHON', sys.executable)
PIP_OPTIONS = tuple(json.loads(os.environ.get('DEVOBOT_PIP_OPTIONS', '[]')))
KEEP_INSTALLS = os.environ.get('DEVOBOT_KEEP_INSTALLS') == '1'
# tools/kaggle_teacher.py writes the sha256 of the uploaded run.json here in the copy it pushes.
EXPECTED_RUN_SHA256 = ''
# And, for a served run, the sha256 of the uploaded served_token.txt.
EXPECTED_TOKEN_SHA256 = ''
SERVED_TOKEN_FILE = 'served_token.txt'
START_PATCHES_FILE = 'start_patches.json'
CLUES_FILE = 'clues.json'
# The harness build whose names and report texts a run with start patches leans on.
START_PATCH_HARNESS = '0.2.11'
# How verify_task reports a patch that it could not apply (swegemma/harness/verification.py).
PATCH_NOT_APPLIED = 'Failed to apply agent patch'
# How the test output of verify_task's result starts once the test command ran; every earlier return leaves it
# empty or puts an error text there.
TESTS_RAN = 'STDOUT:'
SERVED_BASE = re.compile(r'http://[A-Za-z0-9.-]+:[0-9]{1,5}/v1'
                         r'|https://[A-Za-z0-9.-]+(:[0-9]{1,5})?(/[A-Za-z0-9._~-]+)*/v1')
SERVED_MODEL = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}')
# The statuses the harness's retry plugin retries (adk_eval_core/plugins/retry_plugin.py) and its delays.
SERVED_RETRY_STATUSES = (429, 500, 502, 503, 504)
SERVED_RETRY_SECONDS = (3, 6, 12, 24, 48)
# LiteLLM's optional params as the eval kernel records them, without what is not a sampling field.
SENT_PARAMS_SKIP = ('tools', 'api_key', 'headers', 'extra_headers')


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

import litellm  # noqa: E402
import yaml  # noqa: E402
from adk_eval_core.tracing import SessionTrace  # noqa: E402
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


def served_arm(model_id: str) -> dict:
    """The one arm of a served run, as tools/kaggle_teacher.py builds it: no router pins, no prices."""
    return {'name': f'served-{model_id}', 'model': f'openai/{model_id}', 'price_in': 0, 'price_out': 0}


def served_problems(cfg: dict) -> list[str]:
    served = cfg['served']
    if not isinstance(served, dict) or set(served) != {'base', 'model'}:
        return ['served must be {"base": ..., "model": ...}']
    problems = []
    if not isinstance(served['base'], str) or not SERVED_BASE.fullmatch(served['base']):
        problems.append(f'served base {served["base"]!r}: expected http://HOST:PORT/v1 or https://.../v1')
    if not isinstance(served['model'], str) or not SERVED_MODEL.fullmatch(served['model']):
        problems.append(f'served model {served["model"]!r}: use letters, digits, dot, underscore, hyphen')
    elif cfg.get('arms') != [served_arm(served['model'])]:
        problems.append(f'a served run has exactly the arm {served_arm(served["model"])}')
    if 'budget_usd' in cfg:
        problems.append('a served run has no budget_usd: no dollar guard stops it')
    return problems


def verify_only_arm() -> dict:
    """The one arm of a verify-only run, as tools/kaggle_teacher.py builds it: an output folder, no model."""
    return {'name': 'verify-only', 'model': 'none', 'price_in': 0, 'price_out': 0}


def verify_only_problems(cfg: dict) -> list[str]:
    problems = []
    if cfg['verify_only'] is not True:
        problems.append('verify_only, when present, must be true')
    if 'start_patches' not in cfg:
        problems.append('a verify-only run needs start_patches')
    if cfg.get('arms') != [verify_only_arm()]:
        problems.append(f'a verify-only run has exactly the arm {verify_only_arm()}')
    extra = [k for k in ('served', 'budget_usd', 'max_time_minutes', 'clues') if k in cfg]
    if extra:
        problems.append(f'a verify-only run has no {", ".join(extra)}: it makes no model call')
    return problems


def checked_run(cfg: dict) -> dict:
    """run.json with every key the kernel relies on checked; refuses the run on the first problem."""
    problems = []
    if not isinstance(cfg.get('label'), str) or not LABEL.fullmatch(cfg['label']):
        problems.append(f'label {cfg.get("label")!r}: use letters, digits, dot, underscore, hyphen')
    arms = cfg.get('arms')
    if 'verify_only' in cfg:
        problems += verify_only_problems(cfg)
    elif 'served' in cfg:
        problems += served_problems(cfg)
    elif not isinstance(arms, list) or not arms or not all(isinstance(a, dict) for a in arms):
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
    if 'start_patches' in cfg:
        patches = cfg['start_patches']
        if not isinstance(patches, dict) or not all(isinstance(sha, str) for sha in patches.values()):
            problems.append(f'start_patches must be an object of sha256 by session, not {type(patches).__name__}')
        elif not problems and set(patches) != {f'{i}.s{n}' for i in ids for n in range(cfg['samples'])}:
            problems.append('start_patches must name exactly the sessions <task_id>.s<sample> of the run')
    if 'clues' in cfg:
        clues = cfg['clues']
        if not isinstance(clues, dict) or not all(isinstance(sha, str) for sha in clues.values()):
            problems.append(f'clues must be an object of sha256 by task id, not {type(clues).__name__}')
        elif not problems and set(clues) != set(ids):
            problems.append('clues must name exactly the tasks of the run')
    budget = cfg.get('budget_usd')
    if 'served' not in cfg and 'verify_only' not in cfg and (
            not isinstance(budget, (int, float)) or isinstance(budget, bool) or budget <= 0):
        problems.append(f'budget_usd must be a positive number of dollars, not {budget!r}')
    minutes = cfg.get('max_time_minutes')
    if minutes is not None and (not isinstance(minutes, (int, float)) or minutes <= 0):
        problems.append(f'max_time_minutes must be positive, not {minutes!r}')
    if cfg.get('sweep_arm', 'plain') not in ('plain', 'deps'):
        problems.append(f'sweep_arm must be plain or deps, not {cfg.get("sweep_arm")!r}')
    if problems:
        refuse('; '.join(problems))
    return cfg


def read_start_patches(path: Path, cfg: dict) -> dict[tuple, str]:
    """The start patch of each session, by (task id, sample): the texts of start_patches.json of the run dataset,
    each checked against the sha256 that run.json names, since a mount can hold this file of an earlier run."""
    try:
        texts = json.loads(path.read_bytes())
    except (OSError, ValueError) as e:
        refuse(f'cannot read {path.name}: {type(e).__name__}')
    stale = sorted(name for name, sha in cfg['start_patches'].items()
                   if not isinstance(texts, dict) or not isinstance(texts.get(name), str)
                   or hashlib.sha256(texts[name].encode()).hexdigest() != sha)
    if stale:
        refuse(f'{path.name} does not hold the start patch that run.json names for {", ".join(stale)}')
    return {(i, n): texts[f'{i}.s{n}'] for i in cfg['task_ids'] for n in range(cfg['samples'])}


def read_clues(path: Path, cfg: dict) -> dict[str, str]:
    """The clue of each task, by task id: the texts of clues.json of the run dataset, each checked against the
    sha256 that run.json names, since a mount can hold this file of an earlier run."""
    try:
        texts = json.loads(path.read_bytes())
    except (OSError, ValueError) as e:
        refuse(f'cannot read {path.name}: {type(e).__name__}')
    stale = sorted(task_id for task_id, sha in cfg['clues'].items()
                   if not isinstance(texts, dict) or not isinstance(texts.get(task_id), str)
                   or hashlib.sha256(texts[task_id].encode()).hexdigest() != sha)
    if stale:
        refuse(f'{path.name} does not hold the clue that run.json names for {", ".join(stale)}')
    return {task_id: texts[task_id] for task_id in cfg['task_ids']}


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


def served_token(path: Path) -> str:
    """The token of the rented server: the one line of served_token.txt. No message shows any of it."""
    try:
        lines = path.read_text().strip().splitlines()
    except (OSError, UnicodeDecodeError) as e:
        refuse(f'cannot read {path.name}: {type(e).__name__}')
    if len(lines) != 1 or not lines[0].strip() or any(c.isspace() for c in lines[0].strip()):
        refuse(f'{path.name} must hold one line without spaces')
    return lines[0].strip()


def served_check(base: str, model_id: str, token: str) -> None:
    """GET <base>/models with the token before any session: the served id must be listed. A status or a lost
    connection that the harness's retry plugin retries is tried again after its delays; anything else refuses."""
    url = base.rstrip('/') + '/models'
    request = urllib.request.Request(url, headers={'Authorization': f'Bearer {token}'})
    for attempt, delay in enumerate((*SERVED_RETRY_SECONDS, None)):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                listing = json.loads(response.read())
            break
        except urllib.error.HTTPError as e:
            if e.code not in SERVED_RETRY_STATUSES or delay is None:
                refuse(f'GET {url} answered {e.code}')
            why = f'answered {e.code}'
        except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
            if delay is None:
                refuse(f'GET {url} failed: {type(e).__name__}: {getattr(e, "reason", e)}')
            why = f'failed: {type(e).__name__}'
        except ValueError:
            refuse(f'GET {url} answered with a body that is not JSON')
        log(f'served check: GET {url} {why}; try {attempt + 2} in {delay} s')
        time.sleep(delay)
    data = listing.get('data') if isinstance(listing, dict) else None
    ids = [m.get('id') for m in data if isinstance(m, dict)] if isinstance(data, list) else []
    if model_id not in ids:
        refuse(f'GET {url} does not list the served model {model_id!r}; it lists {ids}')
    log(f'served check: {url} lists {model_id!r} among {ids}')


for gold in GOLD_DATASETS:
    if dataset_mounts(gold):
        refuse(f'{gold} is mounted; the agent\'s commands could read the gold patches')
RUN_DIR = one_mount('devobot-teacher-runs')
# A stale mount of the run dataset would spend the budget on an earlier run.
guard_run_file(RUN_DIR / 'run.json', EXPECTED_RUN_SHA256, log, refuse)
TRAIN_DIR = one_mount('devobot-train')
run_cfg = checked_run(json.loads((RUN_DIR / 'run.json').read_text()))
label = run_cfg['label']
ARMS = run_cfg['arms']
SERVED = run_cfg.get('served')
VERIFY_ONLY = 'verify_only' in run_cfg
START_PATCHES = {}
if 'start_patches' in run_cfg:
    if VERSIONS['swegemma'] != START_PATCH_HARNESS:
        refuse(f'a run with start patches needs swegemma {START_PATCH_HARNESS}, whose baseline step, patch '
               f'application and verification reports it leans on; installed: {VERSIONS["swegemma"]}')
    try:
        # A verify-only run starts no agent, so it needs neither name.
        if not VERIFY_ONLY:
            import swegemma.harness.agent_runner as agent_runner  # noqa: E402
            from swegemma.harness.container_setup import apply_patch_in_container  # noqa: E402

            HARNESS_BASELINE = agent_runner.setup_baseline_commit
    except (ImportError, AttributeError) as e:
        refuse(f'this harness build lacks a name that a run with start patches needs: {type(e).__name__}: {e}')
    START_PATCHES = read_start_patches(RUN_DIR / START_PATCHES_FILE, run_cfg)
CLUES = read_clues(RUN_DIR / CLUES_FILE, run_cfg) if 'clues' in run_cfg else {}
if SERVED:
    # The teacher's key must never reach the rented server, so it is not even mounted beside the token.
    if dataset_mounts('devobot-teacher-key'):
        refuse('devobot-teacher-key is mounted in a served run; push the served run without --key-dataset')
    guard_run_file(RUN_DIR / SERVED_TOKEN_FILE, EXPECTED_TOKEN_SHA256, log, refuse)
    BUDGET = ARM_CAP = None
elif VERIFY_ONLY:
    BUDGET = ARM_CAP = None
else:
    BUDGET = float(run_cfg['budget_usd'])
    ARM_CAP = arm_cap(BUDGET, len(ARMS))
log(f'run config: {json.dumps(run_cfg)}')

SWEEP_ARM = run_cfg.get('sweep_arm', 'plain')
SOURCE = resolve_source('fresh-pr', DATA_DIR, TRAIN_DIR, FRESH_WORK)
try:
    mounted = {'bundle_sha256': json.loads((TRAIN_DIR / 'manifest.json').read_text())['bundle']['sha256'],
               'tasks_sha256': file_sha256(SOURCE['tasks_path'])}
    if SWEEP_ARM == 'deps':
        mounted['install_sha256'] = file_sha256(TRAIN_DIR / 'install.jsonl')
except Exception as e:
    refuse(f'cannot read the mounted devobot-train dataset: {type(e).__name__}: {e}')
differ = {k: (run_cfg.get(k), v) for k, v in mounted.items() if run_cfg.get(k) != v}
if differ:
    refuse(f'run.json and the mounted devobot-train dataset differ in {differ}')
TASKS = {t.instance_id: t for t in load_tasks(SOURCE['tasks_path'])}
missing = [i for i in run_cfg['task_ids'] if i not in TASKS]
if missing:
    refuse(f'task ids not in {SOURCE["tasks_path"].name}: {", ".join(missing)}')
PLANS: dict[str, tuple] = {}
if SWEEP_ARM == 'deps':
    install_rows = {r['instance_id']: r for r in map(json.loads, (TRAIN_DIR / 'install.jsonl').read_text().splitlines())}
    PLANS = {i: task_plan(install_rows.get(i, {'install': []})) for i in run_cfg['task_ids']}
    log(f'sweep arm deps: {sum(p is not None for p, _ in PLANS.values())} of {len(PLANS)} tasks have an install plan')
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

if SERVED:
    # The token takes the key's place, so every request, record and log line withholds it as it would the key.
    KEY, KEY_SOURCE = served_token(RUN_DIR / SERVED_TOKEN_FILE), f'{SERVED_TOKEN_FILE} of the run dataset'
elif VERIFY_ONLY:
    # No model is called, so no key is read and there is nothing to withhold.
    KEY, KEY_SOURCE = '', 'no key: a verify-only run calls no model'
else:
    KEY, KEY_SOURCE = read_key()
if len(KEY) < 8 and not VERIFY_ONLY:
    refuse(f'the key from {KEY_SOURCE} has {len(KEY)} characters, too few for a key')
sys.stdout.secret = sys.stderr.secret = KEY
log(f'key from {KEY_SOURCE}, length {len(KEY)}' if KEY else KEY_SOURCE)
if SERVED:
    from adk_submission.resolvers.generation import install_litellm_reasoning_patch  # noqa: E402

    # The scorer's registry installs it before it builds its models (adk_submission/server.py).
    install_litellm_reasoning_patch()
    if API_BASE:
        log('DEVOBOT_TEACHER_API_BASE is not used in a served run')
    log(f'the arm is sent to {SERVED["base"]}, model {SERVED["model"]}')
    served_check(SERVED['base'], SERVED['model'], KEY)
elif API_BASE and not VERIFY_ONLY:
    log(f'every arm is sent to {API_BASE}')

# The session a model call belongs to: (arm, task id, sample). Set around each session, read by the client.
CURRENT: contextvars.ContextVar = contextvars.ContextVar('teacher_session', default=None)
# The install directories of the session; the sandbox start runs in a thread that copies the context.
SESSION_DIRS: contextvars.ContextVar = contextvars.ContextVar('teacher_install_dirs', default=())
INSTALLS: dict[str, dict] = {}


class SessionDirs:
    """The install directories of the current session, read by add_workspace_paths at each sandbox start."""

    def __iter__(self):
        return iter(SESSION_DIRS.get())


async def task_install(task_id: str) -> dict:
    """The install of a task, run before its first session and reused by every later session of the task; a
    failed one is tried once more, and its place is deleted when the failure is recorded."""
    if task_id not in INSTALLS:
        plan, reason = PLANS.get(task_id, (None, 'not in install.jsonl'))
        place, started = INSTALL_ROOT / task_id, time.time()
        if plan is None:
            dirs, error, dropped, tries = [], f'no install plan: {reason}', [], 0
        else:
            dirs, error, dropped, tries = await asyncio.to_thread(
                install_retried, SOURCE['snapshots_dir'] / f'{task_id}.tgz', plan, place, keep=KEEP_INSTALLS,
                python=PIP_PYTHON, cache=PIP_CACHE, pip_options=PIP_OPTIONS)
        INSTALLS[task_id] = {'dirs': tuple(dirs), 'error': error, 'seconds': round(time.time() - started, 1),
                             'place': place, 'tries': tries, 'dropped': dropped}
        log(f'install {task_id}: {"failed" if error else "done"} in {INSTALLS[task_id]["seconds"]}s, {tries} tries'
            + (f', {len(dropped)} commands dropped' if dropped else ''))
    return INSTALLS[task_id]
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
    if KEY and KEY in text:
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
            if SERVED and isinstance(kwargs.get('optional_params'), dict):
                holder['params'] = jsonable({k: v for k, v in kwargs['optional_params'].items()
                                             if k not in SENT_PARAMS_SKIP})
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
    if SERVED:
        # What LiteLLM sent, in the form of the eval kernel's request records, to compare with the scorer's call.
        row['sent_params'] = wire.get('params')
    append_line(out / 'calls.jsonl', row)
    stats = STATS[arm_name]
    stats[f'{kind}_calls'] += 1
    stats['thought_calls'] += bool((record['reasoning'] or '').strip())


class RecordingClient(LiteLLMClient):
    """The harness's LiteLLM client, with the arm's pins on every call and a record of every answered call."""

    def __init__(self, arm: dict, out: Path):
        super().__init__()
        # A served call goes as the scorer's goes: no router pins.
        self.arm, self.out, self.pins = arm, out, {} if SERVED else arm_extra_body(arm)

    async def acompletion(self, model, messages, tools, **kwargs):
        if self.pins:
            kwargs['extra_body'] = {**(kwargs.get('extra_body') or {}), **self.pins}
        key, session = call_session(self.arm)
        if key[1:] in START_PATCHES and not session.get('start_patch_applied'):
            # Should a harness build reach its agent without the baseline step, no session runs unpatched.
            session['start_patch_error'] = 'the harness reached a model call without the start patch applied'
            raise RuntimeError(session['start_patch_error'])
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


def baseline_then_start_patch(docker, sandbox_id, *args, **kwargs) -> None:
    """The harness's baseline commit of a session's workspace, then the session's start patch on top of it,
    uncommitted. submit_patch and the fallback of run_agent_sandbox both take the final patch as git diff against the
    tag of that commit, so it holds the start patch when the agent changes nothing. The patch is applied as
    verification applies a final patch; one that does not apply raises, which ends the session before its agent."""
    HARNESS_BASELINE(docker, sandbox_id, *args, **kwargs)
    key = CURRENT.get()
    text = START_PATCHES.get(key[1:]) if key else None
    if text is None:
        return
    with tempfile.NamedTemporaryFile('wb', suffix='.patch', delete=False) as f:
        f.write((text if text.endswith('\n') else text + '\n').encode())
    host_file = Path(f.name)
    try:
        docker.copy_to(sandbox_id, host_file, '/tmp/')
        code, out, err = apply_patch_in_container(docker, sandbox_id, f'/tmp/{host_file.name}')
    finally:
        host_file.unlink(missing_ok=True)
    if code != 0:
        SESSIONS[key]['start_patch_error'] = (err or out).strip() or f'exit code {code}'
        raise RuntimeError('the start patch does not apply')
    SESSIONS[key]['start_patch_applied'] = True


if START_PATCHES and not VERIFY_ONLY:
    # run_agent_sandbox calls the name in its own module, between the repository setup and the agent.
    agent_runner.setup_baseline_commit = baseline_then_start_patch


class TeacherEvaluator(Evaluator):
    """The harness Evaluator with the budget guard before each session and a row per session."""

    def __init__(self, config, arm: dict, sample: int, out: Path):
        super().__init__(config)
        self.arm, self.sample, self.out = arm, sample, out
        self.running = 0
        if SWEEP_ARM == 'deps':
            add_workspace_paths(self.sandbox, SessionDirs())

    def expected_mean(self) -> float | None:
        def finished(name: str) -> list[float]:
            return [s['dollars'] for (arm, _, _), s in SESSIONS.items() if arm == name and s['done']]
        earlier = [finished(a['name']) for a in ARMS[:next(i for i, a in enumerate(ARMS) if a is self.arm)]]
        return guard_mean(finished(self.arm['name']), earlier)

    async def _run_agent_sandbox(self, *args, **kwargs):
        if VERIFY_ONLY:
            # No agent and no sandbox for one: the start patch is the session's patch, and verification applies it.
            return START_PATCHES[CURRENT.get()[1:]], None, SessionTrace()
        patch, agent_error, trace = await super()._run_agent_sandbox(*args, **kwargs)
        # Verification overwrites TaskResult.error whenever the session left a patch, so how the agent loop ended
        # (its time cap, call limit, turn limit, an exception, or none) is kept from here for served-report.
        session = SESSIONS.get(CURRENT.get())
        if session is not None:
            session['agent'] = {'error': str(agent_error)[:300] if agent_error else None,
                                'patch_submitted': bool(getattr(kwargs.get('context'), 'patch_submitted', False))}
        return patch, agent_error, trace

    def session_row(self, task, session: dict, **fields) -> dict:
        start = START_PATCHES.get((task.instance_id, self.sample))
        # What a later reader needs to pair the verdict with the patch that was given.
        given = {} if start is None else {'start_patch_sha256': hashlib.sha256(start.encode()).hexdigest(),
                                          'start_patch_chars': len(start)}
        if VERIFY_ONLY:
            given['verify_only'] = True
        clue = CLUES.get(task.instance_id)
        if clue is not None:
            given.update(clue_sha256=hashlib.sha256(clue.encode()).hexdigest(), clue_chars=len(clue))
        return {'task': task.instance_id, 'sample': self.sample, 'repo': task.repo,
                'base_commit': getattr(task, 'base_commit', None), 'dollars': round(session['dollars'], 6),
                'calls': session['calls'], 'transient_model_errors': session['transient_model_errors'], **given,
                **fields}

    def start_patch_skip(self, task, session: dict, error) -> tuple[str, str] | None:
        """How a session that did not run on its start patch is skipped, and why; None when it ran on it or has
        none. "start_patch" is a patch that was tried and did not apply: a verify-only session reads that from
        verification, which applies the patch. "setup" is a session that ended before its patch was tried."""
        if (task.instance_id, self.sample) not in START_PATCHES:
            return None
        if VERIFY_ONLY:
            return ('start_patch', str(error)) if str(error or '').startswith(PATCH_NOT_APPLIED) else None
        if session.get('start_patch_applied'):
            return None
        if session.get('start_patch_error'):
            return 'start_patch', session['start_patch_error']
        return 'setup', str(error)

    async def evaluate_task(self, task, *args, **kwargs):
        name = self.arm['name']
        session = SESSIONS.setdefault((name, task.instance_id, self.sample), new_session())
        # A run without a budget (served, verify-only) costs nothing here; waiting for a mean of priced sessions
        # would run its sessions one by one.
        while BUDGET is not None and self.expected_mean() is None and self.running > 0:
            await asyncio.sleep(2)
        mean = self.expected_mean() or 0.0
        arm_spent = STATS[name]['dollars']
        if BUDGET is not None and self.arm.get('stopped') is None and not session_allowed(
                arm_spent, SPENT['dollars'], mean, ARM_CAP, BUDGET, self.running):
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
        started, result, install, dirs_token = time.time(), None, None, None
        try:
            if SWEEP_ARM == 'deps':
                install = await task_install(task.instance_id)
                if install['error']:
                    result = TaskResult(instance_id=task.instance_id, repo=task.repo, resolved=False, agent_patch='',
                                        test_output='', test_exit_code=-1, duration_seconds=0.0,
                                        error='not run: the install failed')
                    return result
                dirs_token = SESSION_DIRS.set(install['dirs'])
            if task.instance_id in CLUES:
                # The harness builds a session's prompt and session state from the task it is handed below.
                task = dataclasses.replace(
                    task, problem_statement=f'{task.problem_statement}\n\n{CLUES[task.instance_id]}')
            result = await super().evaluate_task(task, *args, **kwargs)
            return result
        finally:
            self.running -= 1
            if dirs_token is not None:
                SESSION_DIRS.reset(dirs_token)
            CURRENT.reset(token)
            session['done'] = True
            error = getattr(result, 'error', None) if result is not None else 'raised'
            raised = sys.exc_info()[1]
            # The reason fields of the rows below name the exception; the error field stays as it was.
            detail = error if result is not None else f'raised {type(raised).__name__}: {raised}'
            if install is not None and install['error']:
                append_line(self.out / 'sessions.jsonl', self.session_row(
                    task, session, resolved=None, skipped='install', install_error=install['error'][:1000]))
                log(f'{name} s{self.sample} {task.instance_id}: not run, the install failed')
            elif (skip := self.start_patch_skip(task, session, detail)) is not None:
                append_line(self.out / 'sessions.jsonl', self.session_row(
                    task, session, resolved=None, skipped=skip[0], **{f'{skip[0]}_error': skip[1][:1000]}))
                log(f'{name} s{self.sample} {task.instance_id}: not run, '
                    + ('the start patch did not apply' if skip[0] == 'start_patch'
                       else 'it ended before its start patch was tried'))
            else:
                extra = {'install_seconds': install['seconds']} if install is not None else {}
                # A verification that ended before the test command is no verdict on the patch.
                no_verdict = VERIFY_ONLY and not str(getattr(result, 'test_output', None) or '').startswith(TESTS_RAN)
                if no_verdict:
                    extra.update(no_verdict=True, no_verdict_reason=str(detail)[:1000])
                if SERVED or START_PATCHES:
                    # The harness's own counts and the patch, for how the session ended (served-report) and for
                    # what the final patch holds beside a start patch.
                    extra.update(tool_calls=getattr(result, 'tool_calls', None),
                                 llm_calls=getattr(result, 'total_llm_calls', None),
                                 patch_chars=len(getattr(result, 'agent_patch', None) or '')
                                 if result is not None else None, agent=session.get('agent'))
                append_line(self.out / 'sessions.jsonl', self.session_row(
                    task, session, resolved=None if no_verdict else bool(getattr(result, 'resolved', False)),
                    skipped=None,
                    error=str(error)[:300] if error else None, model_error=session['model_error'],
                    seconds=round(time.time() - started, 1), **extra))
                verdict = 'no verdict' if no_verdict else f'resolved {getattr(result, "resolved", None)}'
                log(f'{name} s{self.sample} {task.instance_id}: {verdict}, '
                    f'{session["calls"]} calls, {session["dollars"]:.4f} dollars, run total {SPENT["dollars"]:.4f}')
            # The last session of a task is that of the last arm's last sample; the folder is not needed after it.
            if install is not None and self.arm is ARMS[-1] and self.sample == run_cfg['samples'] - 1:
                drop_place(install['place'], KEEP_INSTALLS)


def arm_registry(arm: dict, out: Path) -> ModelRegistry:
    models = ModelRegistry()
    if VERIFY_ONLY:
        # Nothing is registered, so no session of this run can reach a model.
        return models
    if SERVED:
        # The arguments the scorer's registry gives LiteLlm for its own vLLM server (create_model_registry of
        # adk_submission/server.py); the client only records, it adds nothing to a request.
        models.register(DECLARED_MODEL, LiteLlm(model=arm['model'], api_base=SERVED['base'], api_key=KEY,
                                                llm_client=RecordingClient(arm, out)))
        return models
    extra = {'api_base': API_BASE} if API_BASE else {}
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
    return {'arm': arm['name'], 'model': arm['model'], 'provider': arm.get('provider'),
            'quantization': arm.get('quantization'), 'reasoning': arm.get('reasoning'),
            'cap_usd': None if ARM_CAP is None else round(ARM_CAP, 6),
            'sessions': len(ran),
            'skipped_sessions': sum(1 for r in rows if r.get('skipped')
                                    and r.get('skipped') not in ('install', 'start_patch', 'setup')),
            'install_skipped': sum(1 for r in rows if r.get('skipped') == 'install'),
            'start_patch_skipped': sum(1 for r in rows if r.get('skipped') == 'start_patch'),
            'setup_skipped': sum(1 for r in rows if r.get('skipped') == 'setup'),
            'no_verdict_sessions': sum(1 for r in ran if r.get('no_verdict')),
            'install_failed_tasks': sorted({r['task'] for r in rows if r.get('skipped') == 'install'}),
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
            if secret and secret in data:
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
            if secret and secret in data:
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
        f'not run by the budget guard, {summary["install_skipped"]} for a failed install, '
        f'{summary["start_patch_skipped"]} for a start patch that did not apply, {summary["setup_skipped"]} ended '
        f'before their start patch was tried, {summary["no_verdict_sessions"]} verified without a verdict, '
        f'{summary["failed_sessions"]} failed on a model call ({summary["transient_model_errors"]} '
        f'transient model errors recovered), {summary["calls"]} calls '
        f'({summary["thought_calls"]} with thought text, {summary["unrecorded_calls"]} not recorded), '
        f'{summary["dollars"]:.4f} {"dollars, no cap" if ARM_CAP is None else f"of {ARM_CAP:g} dollars"} '
        f'({summary["cost_fallback_calls"]} calls priced by fallback)')

for install in INSTALLS.values():
    drop_place(install['place'], KEEP_INSTALLS)
meta = {'label': label, 'run_cfg': run_cfg, 'versions': VERSIONS, 'model': DECLARED_MODEL, 'key_source': KEY_SOURCE,
        'api_base': API_BASE, 'dollars': round(SPENT['dollars'], 6), 'arms': summaries, 'sweep_arm': SWEEP_ARM,
        'installs': {i: {'seconds': v['seconds'], 'error': (v['error'] or '')[:300] or None, 'tries': v['tries'],
                         'dropped_commands': v['dropped']} for i, v in INSTALLS.items()},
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
