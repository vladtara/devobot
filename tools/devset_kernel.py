"""Canonical text of the code blocks that the Kaggle kernels share for the fresh dev set.

The kernel scripts run on Kaggle as single files, so they cannot import this module. Each one carries a
copy of the blocks it needs, between the marker lines '# >>> devset:<name>' and '# <<< devset:<name>'.
The blocks are tested here; 'sync' rewrites the copies from this file and 'check' exits 1 when a copy
differs. Both exit 1 without writing when a kernel misses a block it must carry or carries a block twice.
Blocks use the standard library only and do nothing at import.

  shared: task source paths, checked unpacking of the snapshot bundle, the workspace path wrapper
  sweep:  the task sets a sweep can mount, the soundness sweep plan, failure labels, the environment report
  probe:  the vLLM build and log facts, the adapter probe of gate G0, the model's small files, one raw turn
  teacher: network commands, the delta form of requests, dollars of a call, the record of a response, the arm
           pins, the budget guard and the model errors of a teacher run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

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


def sweep_plan(ids: list[str], manifest: dict | None) -> list[tuple[str, str]]:
    """Every task in the plain arm, then the tasks with a top-level src directory in the paths arm."""
    plan = [('plain', i) for i in ids]
    if manifest is not None:
        plan += [('paths', i) for i in ids if manifest['tasks'].get(i, {}).get('has_src_dir')]
    return plan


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

# >>> devset:probe
import hashlib
import json
import re
import shutil
import statistics
import time
import urllib.request
from pathlib import Path

# The log lines as vLLM's source prints them (serving contract, section 5, finding 8).
KV_CACHE = re.compile(r'GPU KV cache size: ([\d,]+) tokens')
MAX_CONCURRENCY = re.compile(r'Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x')
LOG_LINE = re.compile(r'KV cache|Maximum concurrency|LoRA|lora')
PROBE_PROMPTS = (
    'List the first ten prime numbers.',
    'Write a Python function that reverses a string.',
    'Explain in two sentences what a unit test is.',
    'What does the git command "rebase" do?',
    'Name three sorting algorithms and their average time complexity.',
)
PREFILL_FILLER = 'The quick brown fox jumps over the lazy dog. ' * 1200
MODEL_FILES = ('chat_template.jinja', 'tokenizer_config.json', 'generation_config.json', 'config.json')
RAW_TURN_MESSAGES = [
    {'role': 'system', 'content': 'You fix bugs in a Python repository. Use the tool to inspect files.'},
    {'role': 'user', 'content': 'Show the first lines of setup.py.'},
]
RAW_TURN_TOOL = {'type': 'function', 'function': {
    'name': 'run_command', 'description': 'Run a shell command in the repository and return its output.',
    'parameters': {'type': 'object', 'properties': {'command': {'type': 'string'}}, 'required': ['command']}}}


def file_has(path: Path, needles: tuple[str, ...]) -> bool | None:
    try:
        text = path.read_text(errors='replace')
    except OSError:
        return None
    return any(n in text for n in needles)


def vllm_build_facts(root: Path) -> dict:
    """Which LoRA code the installed vLLM carries, read from its files without importing it."""
    models = root / 'model_executor' / 'models'
    return {'mm_class_supports_lora': file_has(models / 'gemma4_mm.py', ('SupportsLoRA',)),
            'text_class_supports_lora': file_has(models / 'gemma4.py', ('SupportsLoRA',)),
            # vLLM main names its guard wrapped_by_id; the organizers' build keeps a set loaded_modules
            # (candidates/adapter-probe.notes.md).
            'manager_skips_second_names': file_has(root / 'lora' / 'model_manager.py',
                                                   ('wrapped_by_id', 'loaded_modules'))}


def server_log_facts(text: str) -> dict:
    """KV cache size, concurrency line and the lines that mention LoRA, from the vLLM log."""
    kv, conc = KV_CACHE.search(text), MAX_CONCURRENCY.search(text)
    return {'kv_cache_tokens': int(kv.group(1).replace(',', '')) if kv else None,
            'max_concurrency': float(conc.group(2)) if conc else None,
            'lines': [line[-300:] for line in text.splitlines() if LOG_LINE.search(line)][:60]}


def logprob_table(resp: dict) -> list:
    """(chosen token, {candidate: log probability}) for each position of a chat response."""
    return [(p['token'], {t['token']: t['logprob'] for t in p['top_logprobs']})
            for p in resp['choices'][0]['logprobs']['content']]


def logprob_shift(a: list, b: list) -> float:
    """Largest log-probability difference over shared candidate tokens, up to the first differing choice."""
    worst = 0.0
    for (tok_a, top_a), (tok_b, top_b) in zip(a, b):
        worst = max([worst, *(abs(top_a[t] - top_b[t]) for t in top_a.keys() & top_b.keys())])
        # After the chosen tokens differ the two runs no longer continue the same text.
        if tok_a != tok_b:
            break
    return round(worst, 4)


def first_position(table: list) -> tuple:
    return table[0] if table else (None, {})


def canary_row(prompt: str, base_runs: list, adapter_runs: dict) -> dict:
    """Noise of the base and, per adapter, effect, own noise, first token and shared first candidates."""
    base = base_runs[0]
    row = {'prompt': prompt, 'noise_base': logprob_shift(base_runs[0], base_runs[1]), 'adapters': {}}
    for name, runs in adapter_runs.items():
        (tok_b, top_b), (tok_a, top_a) = first_position(base), first_position(runs[0])
        row['adapters'][name] = {
            'effect': logprob_shift(base, runs[0]), 'noise_adapter': logprob_shift(runs[0], runs[1]),
            'same_tokens': [t for t, _ in base] == [t for t, _ in runs[0]],
            # A garbling adapter shares few candidates, and the shift over shared ones then reads near zero.
            'same_first': tok_b == tok_a, 'shared_first': len(top_b.keys() & top_a.keys()),
            'listed_first': min(len(top_b), len(top_a))}
    return row


def speed_summary(rows: list) -> dict:
    """Per model the median decode tokens per second and prefill seconds over the rounds."""
    out = {}
    for model in dict.fromkeys(r['model'] for r in rows):
        mine = [r for r in rows if r['model'] == model]
        out[model] = {'decode_tps': round(statistics.median(r['decode_tokens'] / r['decode_s'] for r in mine), 2),
                      'prefill_s': round(statistics.median(r['prefill_s'] for r in mine), 2)}
    return out


def http_call(base_url: str, path: str, body: dict | None = None) -> tuple:
    """(JSON, seconds) of one request; a GET without a body."""
    req = urllib.request.Request(base_url.rstrip('/') + path,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as resp:
        data = json.loads(resp.read())
    return data, time.perf_counter() - t0


def chat_body(model: str, content: str, **extra) -> dict:
    return {'model': model, 'messages': [{'role': 'user', 'content': content}], 'temperature': 0, 'seed': 0,
            'chat_template_kwargs': {'enable_thinking': False}, **extra}


def adapter_probe(call, rounds: int = 3) -> dict:
    """Canary log probabilities and speed of the base and every adapter the server lists (gate G0)."""
    cards = call('/models', None)[0]['data']
    base = next(c['id'] for c in cards if not c.get('parent'))
    adapters = [c['id'] for c in cards if c.get('parent')]
    canary = []
    for prompt in PROBE_PROMPTS:
        runs = {name: [logprob_table(call('/chat/completions', chat_body(
            name, prompt, max_tokens=16, logprobs=True, top_logprobs=20))[0]) for _ in range(2)]
                for name in (base, *adapters)}
        canary.append(canary_row(prompt, runs[base], {name: runs[name] for name in adapters}))
    speed_rows = []
    for rnd in range(rounds):
        for name in (base, *adapters):
            dec, dec_s = call('/chat/completions', chat_body(
                name, f'Round {rnd}. Count upward from 1, one number per line.',
                max_tokens=400, min_tokens=400, ignore_eos=True))
            # A first line seen by no earlier request, so the prefix cache cannot shorten the prefill.
            pre, pre_s = call('/chat/completions', chat_body(
                name, f'Round {rnd}, {name}, {time.time()}.\n{PREFILL_FILLER}Reply with OK.', max_tokens=1))
            speed_rows.append({'model': name, 'round': rnd,
                               'decode_tokens': dec['usage']['completion_tokens'], 'decode_s': round(dec_s, 3),
                               'prefill_tokens': pre['usage']['prompt_tokens'], 'prefill_s': round(pre_s, 3)})
    return {'models': [{k: c.get(k) for k in ('id', 'parent', 'root')} for c in cards], 'base': base,
            'adapters': adapters, 'canary': canary, 'speed_rows': speed_rows, 'speed': speed_summary(speed_rows)}


def copy_model_files(model_dir: Path, out_dir: Path) -> dict:
    """Copy the model's small configuration files that are present; name to sha256 of each copied."""
    copied = {}
    for name in MODEL_FILES:
        src = model_dir / name
        if src.is_file() and src.stat().st_size < 1 << 20:
            out_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, out_dir / name)
            copied[name] = hashlib.sha256(src.read_bytes()).hexdigest()
    return copied


def raw_turn(call, root_call, model: str) -> dict:
    """One tool step as the model emits it, special tokens included, for a fixed request with one tool."""
    tok = root_call('/tokenize', {'messages': RAW_TURN_MESSAGES, 'tools': [RAW_TURN_TOOL],
                                  'add_generation_prompt': True})[0]
    prompt = root_call('/detokenize', {'tokens': tok['tokens']})[0].get('prompt', '')
    # skip_special_tokens and add_special_tokens are vLLM's request fields, written from memory, not run.
    out, seconds = call('/completions', {'model': model, 'prompt': prompt, 'max_tokens': 400, 'temperature': 0,
                                         'skip_special_tokens': False, 'add_special_tokens': False})
    choice = out['choices'][0]
    return {'model': model, 'prompt_tokens': tok.get('count'), 'prompt': prompt, 'text': choice.get('text'),
            'finish_reason': choice.get('finish_reason'), 'seconds': round(seconds, 2)}
# <<< devset:probe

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

REPO_ROOT = Path(__file__).resolve().parent.parent
# Each kernel with the blocks it must carry; any block a kernel carries, it carries exactly once.
# eval.py carries probe too (tests/test_devset_kernel.py checks it); requiring it here would refuse the
# minimal kernel roots that the sync tests build.
KERNELS = {'notebooks/eval/eval.py': ('shared',), 'notebooks/soundness/soundness.py': ('shared', 'sweep'),
           'notebooks/teacher/teacher.py': ('shared', 'teacher')}
BLOCKS = ('shared', 'sweep', 'probe', 'teacher')


def block_span(lines: list[str], name: str) -> tuple[int, int] | None:
    """Indexes of the start and end marker lines of a block, or None when the text has no such block."""
    start_marker, end_marker = f'# >>> devset:{name}', f'# <<< devset:{name}'
    stripped = [line.rstrip() for line in lines]
    if start_marker not in stripped:
        return None
    start = stripped.index(start_marker)
    if end_marker not in stripped[start + 1:]:
        raise ValueError(f'block {name} has no end marker {end_marker!r}')
    return start, stripped.index(end_marker, start + 1)


def block_of(text: str, name: str) -> str | None:
    """The lines between the markers of a block, or None when the text does not carry it."""
    lines = text.splitlines(keepends=True)
    span = block_span(lines, name)
    return None if span is None else ''.join(lines[span[0] + 1:span[1]])


def with_block(text: str, name: str, body: str) -> str:
    lines = text.splitlines(keepends=True)
    start, end = block_span(lines, name)
    return ''.join(lines[:start + 1]) + body + ''.join(lines[end:])


def marker_problems(root: Path) -> list[str]:
    """Kernels that miss a block they must carry or carry a block more than once, as '<kernel>: block ...'."""
    problems = []
    for kernel, required in KERNELS.items():
        lines = [line.rstrip() for line in (root / kernel).read_text().splitlines()]
        for name in BLOCKS:
            starts, ends = (lines.count(f'# {mark} devset:{name}') for mark in ('>>>', '<<<'))
            expected = (1,) if name in required else (0, 1)
            if starts != ends or starts not in expected:
                problems.append(f'{kernel}: block {name} has {starts} start and {ends} end markers, '
                                f'expected {" or ".join(map(str, expected))} of each')
    return problems


def stale_blocks(root: Path, write: bool) -> list[str]:
    """Carried blocks that differ from this file, as '<kernel>: <block>'; with write, rewrite them."""
    canonical = Path(__file__).read_text()
    stale = []
    for kernel in KERNELS:
        path = root / kernel
        text = path.read_text()
        updated = text
        for name in BLOCKS:
            copy = block_of(updated, name)
            if copy is not None and copy != block_of(canonical, name):
                stale.append(f'{kernel}: {name}')
                updated = with_block(updated, name, block_of(canonical, name))
        if write and updated != text:
            path.write_text(updated)
    return stale


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('sync', 'check'),
                        help='sync rewrites the carried blocks; check exits 1 when one differs or is missing')
    parser.add_argument('--root', type=Path, default=REPO_ROOT, help='repository root that holds the kernels')
    args = parser.parse_args(argv)
    problems = marker_problems(args.root)
    if problems:
        print('\n'.join(problems))
        return 1
    stale = stale_blocks(args.root, write=args.command == 'sync')
    for entry in stale:
        print(f'{"rewrote" if args.command == "sync" else "differs"} {entry}')
    if args.command == 'check' and stale:
        print('run: python tools/devset_kernel.py sync', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
