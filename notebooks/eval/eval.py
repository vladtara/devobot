"""Kaggle runner: evaluate a submission zip on competition dev tasks with the official harness.

Inputs (attached to the kernel):
  competition data   /kaggle/input/competitions/gemma-4-developer-agent
  wheelhouse         /kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse
  model weights      /kaggle/input/models/google/gemma-4/other/<model>/2
  run dataset        /kaggle/input/datasets/<owner>/devobot-runs  (submission.zip + run.json)
  fresh dev set      /kaggle/input/datasets/<owner>/devobot-fresh  (only for a run with a source key)

run.json keys: task_ids (list) or repos (list) or "all", concurrency, label,
optional overrides max_time_minutes, max_tool_calls, max_turns, timeout_seconds.
Optional source (fresh-pr or fresh-issue) takes tasks and snapshots from devobot-fresh instead of the
competition data; then bundle_sha256 and tasks_sha256 must equal the mounted dataset's, arm records the
sandbox arm, and workspace_paths (true for arm paths) adds the workspace src directory to every sandbox.
Outputs land in /kaggle/working/results and a results.tar.gz for easy download.

The vLLM log, its facts and the adapter probe of gate G0 land in /kaggle/working/probe and in every
results.tar.gz under results/probe. Optional probe (false skips the probe; the log is kept in any case) and
probe_only (true stops after the probe, with no task run). When the run dataset holds canary.json (written by
tools/kaggle_eval.py run --canary), the probe also sends each of its request bodies to the base and every adapter
and adds the first-position tables to adapter_probe.json under canary_requests (gate G3); run.json key
canary_sha256 names the file that must be there.

Optional key concurrency_speed (true): after the probe the base model answers the same request with 1, 2, 3 and 4
requests in flight; tokens per second per stream land in probe/concurrency_speed.json and in the log.

Optional key runs: a list of {label, submission (zip name in the run dataset), and any of the keys
above}. The model server starts once and the entries run in order; a key an entry lacks comes from
the top level. Each entry writes what a single run writes, under /kaggle/working/<label>/.

A session whose mounted run.json does not have the sha256 in EXPECTED_RUN_SHA256 is refused before the install.
"""

import asyncio
import contextvars
import glob
import hashlib
import importlib
import importlib.util
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from importlib import metadata as importlib_metadata
from pathlib import Path

T_START = time.time()

os.environ['TRANSFORMERS_NO_TF'] = '1'
os.environ['TRANSFORMERS_NO_FLAX'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['VLLM_NO_USAGE_STATS'] = '1'
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
os.environ['VLLM_ENGINE_READY_TIMEOUT_S'] = '1200'
os.environ['VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS'] = '1'
os.environ['NCCL_DEBUG'] = 'WARN'
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
os.environ['LITELLM_TELEMETRY'] = 'False'
os.environ['LITELLM_LOG'] = 'WARNING'
os.environ['OPENAI_API_KEY'] = os.environ.get('OPENAI_API_KEY', 'EMPTY')
os.environ['LOCAL_API_KEY'] = os.environ.get('LOCAL_API_KEY', 'EMPTY')
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['OTEL_SDK_DISABLED'] = 'true'
os.environ['OTEL_PYTHON_DISABLED'] = 'true'

for name in ('LiteLLM', 'LiteLLM Router', 'LiteLLM Proxy', 'litellm', 'httpx', 'httpcore',
             'openai', 'urllib3', 'opentelemetry', 'opentelemetry.context'):
    lg = logging.getLogger(name)
    lg.setLevel(logging.WARNING)
    if 'litellm' in name.lower():
        lg.propagate = False
        lg.handlers.clear()

WHEELHOUSE_DIR = Path('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse')
DATA_DIR = Path('/kaggle/input/competitions/gemma-4-developer-agent')
WORKING = Path('/kaggle/working')
RUN_DIRS = sorted(Path('/kaggle/input/datasets').glob('*/devobot-runs'))
assert RUN_DIRS, 'run dataset devobot-runs is not attached'
RUN_DIR = RUN_DIRS[0]
# Kaggle mounts a dataset under datasets/<owner>/ or right under the input root.
FRESH_DIRS = [*sorted(Path('/kaggle/input/datasets').glob('*/devobot-fresh')),
              *sorted(Path('/kaggle/input').glob('devobot-fresh'))]
FRESH_DIR = FRESH_DIRS[0] if FRESH_DIRS else None
FRESH_WORK = Path('/tmp/fresh')
# tools/kaggle_eval.py writes the sha256 of the uploaded run.json here in the copy it pushes.
EXPECTED_RUN_SHA256 = ''


def log(msg: str) -> None:
    print(f'[{time.time() - T_START:7.0f}s] {msg}', flush=True)


def refuse_session(reason: str) -> None:
    log(f'session refused, nothing run: {reason}')
    sys.exit(1)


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

# >>> devset:probe
import hashlib
import json
import re
import shutil
import statistics
import threading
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
TOP_LOGPROBS = 20
TOKEN_ID = 'token_id:'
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


def first_table(resp: dict) -> dict[int, float]:
    """The first position's top log-probabilities by token id, from a response asked with return_tokens_as_token_ids."""
    table = {}
    for t in resp['choices'][0]['logprobs']['content'][0]['top_logprobs']:
        # A server that ignores the field writes token text, which no comparison with PEFT's ids can use.
        if not t['token'].startswith(TOKEN_ID):
            raise ValueError(f'token {t["token"]!r} is not written {TOKEN_ID}N')
        table[int(t['token'][len(TOKEN_ID):])] = t['logprob']
    return table


def canary_tables(call, models: list[str], bodies: list[dict], repeats: int = 2) -> list[dict]:
    """One row per body and model with the first-position tables of the repeats and the prompt's token count; a
    request that fails gives its row an error instead, so one failure costs only that row."""
    rows = []
    for index, body in enumerate(bodies):
        for model in models:
            row = {'body': index, 'model': model}
            try:
                tables, prompt_tokens = [], None
                for _ in range(repeats):
                    resp = call('/chat/completions', {
                        **body, 'model': model, 'max_tokens': 1, 'temperature': 0, 'seed': 0, 'logprobs': True,
                        'top_logprobs': TOP_LOGPROBS, 'return_tokens_as_token_ids': True})[0]
                    tables.append(first_table(resp))
                    prompt_tokens = (resp.get('usage') or {}).get('prompt_tokens')
                row.update(tables=tables, prompt_tokens=prompt_tokens)
            except Exception as e:
                row['error'] = f'{type(e).__name__}: {e}'[:500]
            rows.append(row)
    return rows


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


def concurrency_speed(call, model: str, levels: tuple = (1, 2, 3, 4), repeats: int = 3, tokens: int = 600) -> dict:
    """Tokens per second of one stream with 1 to 4 requests in flight, for a short prompt ('decode') and for a
    fresh prompt of about 6,000 tokens ('mixed'). The share of the single-stream speed that a stream keeps decides
    whether sub-agents that call the server at the same time pay for themselves (plan section 5a, smoke S1)."""
    def one(shape: str, tag: str, rows: list, start: threading.Barrier) -> None:
        # A first line seen by no earlier request, so the prefix cache cannot shorten the prefill.
        filler = PREFILL_FILLER[:len(PREFILL_FILLER) // 2] if shape == 'mixed' else ''
        body = chat_body(model, f'{tag} {time.time()}\n{filler}Count upward from 1, one number per line.',
                         max_tokens=tokens, min_tokens=tokens, ignore_eos=True)
        row = {'shape': shape, 'tag': tag}
        try:
            start.wait(60)
            out, seconds = call('/chat/completions', body)
            row.update(tokens=out['usage']['completion_tokens'], prompt_tokens=out['usage']['prompt_tokens'],
                       seconds=round(seconds, 3))
        except Exception as e:
            row['error'] = f'{type(e).__name__}: {e}'[:300]
        rows.append(row)

    rows, summary = [], []
    for shape in ('decode', 'mixed'):
        single = None
        for level in levels:
            mine = []
            for rep in range(repeats):
                batch, start = [], threading.Barrier(level)
                threads = [threading.Thread(target=one, args=(shape, f'{shape} {level} {rep} {i}', batch, start))
                           for i in range(level)]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join()
                mine.extend({**r, 'in_flight': level, 'repeat': rep} for r in batch)
            rows.extend(mine)
            rates = [r['tokens'] / r['seconds'] for r in mine if 'error' not in r and r['seconds'] > 0]
            per = round(statistics.median(rates), 2) if rates else None
            if level == 1:
                single = per
            summary.append({'shape': shape, 'in_flight': level, 'tps_per_stream': per,
                            'tps_total': None if per is None else round(per * level, 2),
                            'share_of_single': round(per / single, 3) if per and single else None,
                            'errors': sum('error' in r for r in mine)})
    return {'model': model, 'tokens': tokens, 'rows': rows, 'summary': summary}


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


def raw_turn(call, root_call, model: str, thinking: bool) -> dict:
    """One tool step as the model emits it, special tokens included, for a fixed request with one tool."""
    tok = root_call('/tokenize', {'messages': RAW_TURN_MESSAGES, 'tools': [RAW_TURN_TOOL],
                                  'add_generation_prompt': True,
                                  'chat_template_kwargs': {'enable_thinking': thinking}})[0]
    prompt = root_call('/detokenize', {'tokens': tok['tokens']})[0].get('prompt', '')
    # skip_special_tokens and add_special_tokens are vLLM's request fields, written from memory, not run.
    out, seconds = call('/completions', {'model': model, 'prompt': prompt, 'max_tokens': 400, 'temperature': 0,
                                         'skip_special_tokens': False, 'add_special_tokens': False})
    choice = out['choices'][0]
    return {'model': model, 'thinking': thinking, 'prompt_tokens': tok.get('count'), 'prompt': prompt,
            'text': choice.get('text'), 'finish_reason': choice.get('finish_reason'), 'seconds': round(seconds, 2)}


def raw_turns(call, root_call, models: list[str]) -> list[dict]:
    """raw_turn of every model with thinking off and on; a turn that fails is a row with its error, so the others
    are kept."""
    turns = []
    for model in models:
        for thinking in (False, True):
            try:
                turns.append(raw_turn(call, root_call, model, thinking))
            except Exception as e:
                turns.append({'model': model, 'thinking': thinking, 'error': f'{type(e).__name__}: {e}'[:500]})
    return turns


def adapter_settings(files: dict) -> dict:
    """Per served adapter the r and lora_alpha of the adapter_config.json beside its weights file, which g3 holds
    against the PEFT canary's; a file without a readable config gives an error instead."""
    out = {}
    for name, path in files.items():
        config_file = Path(path).parent / 'adapter_config.json'
        try:
            config = json.loads(config_file.read_text())
            out[name] = {'r': config.get('r'), 'lora_alpha': config.get('lora_alpha')}
        except Exception as e:
            out[name] = {'error': f'{config_file.name}: {type(e).__name__}: {e}'[:300]}
    return out
# <<< devset:probe

# A stale mount of the run dataset costs seconds here, before the install and the model load.
guard_run_file(RUN_DIR / 'run.json', EXPECTED_RUN_SHA256, log, refuse_session)

# The wheelhouse is built for CPython 3.12. A kernel that lost the starter's image pin
# runs a newer Python and would only fail later, inside pip.
assert sys.version_info[:2] == (3, 12), (
    f'kernel runs Python {sys.version.split()[0]}; the docker_image pin in kernel-metadata.json was not applied')

# 1. Harness wheelhouse (same pins as the scorer).
for pth_pattern in ('/usr/local/lib/python*/dist-packages/*cutlass*.pth',
                    '/usr/local/lib/python*/site-packages/*cutlass*.pth'):
    for pth in glob.glob(pth_pattern):
        try:
            os.unlink(pth)
        except OSError:
            pass
tmp_whl = Path('/tmp/wheelhouse')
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
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall', *wheels], check=True)
importlib.invalidate_caches()
log('wheelhouse installed')

import litellm  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from adk_submission import VllmConfig, VllmServer, discover_adapters  # noqa: E402
from adk_submission.discovery import discover_declared_models  # noqa: E402
from google.adk.agents.context_cache_config import ContextCacheConfig  # noqa: E402
from google.adk.apps._configs import EventsCompactionConfig  # noqa: E402
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS, EvalConfig, build_submission_limits  # noqa: E402
from swegemma.evaluate import Evaluator  # noqa: E402
from swegemma.harness import verification as harness_verification  # noqa: E402
from swegemma.models import load_tasks  # noqa: E402

litellm.drop_params = True


def _version(pkg: str) -> str:
    try:
        return importlib_metadata.version(pkg)
    except Exception:
        return 'missing'


VERSIONS = {p: _version(p) for p in ('swegemma', 'adk-submission', 'adk-eval-core', 'google-adk',
                                     'vllm', 'litellm', 'transformers', 'torch')}
log(f'python {sys.version.split()[0]}; ' + ', '.join(f'{k} {v}' for k, v in VERSIONS.items()))

# Per-task records for run_meta.json and tools/report.py. The harness keeps the agent error, its agent
# timer and the paths it strips from patches on objects it never returns (agent_runner.py:1045-1120,
# context.py:436-445, tools/execution.py:103-112), so they are read on the way out of each agent run.
# Recording must never raise into the harness.
CURRENT_TASK: contextvars.ContextVar = contextvars.ContextVar('devobot_task', default=None)
AGENT_RUNS: dict[str, dict] = {}
DIFF_HEADER = re.compile(r'^diff --git "?a/(.*?)"? "?b/(.*?)"?$', re.MULTILINE)


def _diff_paths(patch) -> set:
    return {p for pair in DIFF_HEADER.findall(patch or '') for p in pair}


def _note_agent_run(task_id: str, context, entered: float, out, raised) -> None:
    try:
        run = AGENT_RUNS.setdefault(task_id, {})
        now = time.perf_counter()
        run['window_ts'] = [round(entered, 3), round(time.time(), 3)]
        if context is not None:
            started = context.agent_start_time
            if started is not None:
                run['agent_s'] = round(float(context.agent_elapsed_seconds), 1)
                run['setup_s'] = round(started - context.task_start_time, 1)
            run['pre_verify_s'] = now - context.task_start_time
            run['patch_submitted'] = bool(context.patch_submitted)
        if raised is not None:
            run['raised'] = type(raised).__name__
        if out is not None:
            run['agent_error'] = out[1]
            run['patch_chars'] = len(out[0] or '')
        run['recorded'] = True
    except Exception as e:
        # This runs in the harness's finally path, so even the report of a failure must not raise.
        try:
            AGENT_RUNS.setdefault(task_id, {})['record_error'] = repr(e)
            log(f'agent record {task_id}: {e!r}')
        except Exception:
            pass
    # One line per finished task, so a run whose tasks give no usable patch shows it while it runs.
    try:
        error = str(run.get('agent_error') or run.get('raised') or 'none')[:200]
        log(f'{label} {task_id}: patch_chars {run.get("patch_chars")}, agent_error {error}, '
            f'agent_s {run.get("agent_s")}')
    except Exception:
        pass


class RecordingEvaluator(Evaluator):
    """The harness Evaluator, plus a record of each task's agent run; results are unchanged."""

    async def _run_agent_sandbox(self, task, *args, **kwargs):
        token = CURRENT_TASK.set(task.instance_id)
        AGENT_RUNS[task.instance_id] = {'stripped': set()}
        entered = time.time()
        out = raised = None
        try:
            out = await super()._run_agent_sandbox(task, *args, **kwargs)
            return out
        except BaseException as e:
            raised = e
            raise
        finally:
            try:
                CURRENT_TASK.reset(token)
            except Exception:
                pass
            _note_agent_run(task.instance_id, kwargs.get('context'), entered, out, raised)


_strip_protected = harness_verification.strip_protected_files_from_patch


def _strip_and_record(*args, **kwargs):
    kept = _strip_protected(*args, **kwargs)
    run = None
    try:
        run = AGENT_RUNS.get(CURRENT_TASK.get())
        if run is not None:
            before = args[0] if args else kwargs.get('patch_text', '')
            run['stripped'].update(_diff_paths(before) - _diff_paths(kept))
    except Exception as e:
        try:
            if run is not None and 'strip_error' not in run:
                run['strip_error'] = repr(e)
                log(f'strip record {CURRENT_TASK.get()}: {e!r}')
        except Exception:
            pass
    return kept


# Every caller looks the name up at call time (tools/execution.py:104, agent_runner.py:1065 and 1099,
# verification.py:436), so each strip made during an agent run is recorded.
harness_verification.strip_protected_files_from_patch = _strip_and_record

# Request tap: prompt tokens per model call and a few full requests, to see what the chat
# template does with tool declarations, history and kept thoughts. It must never break a run,
# so every step is guarded.
REQ_DIR = WORKING / 'requests'
LLM_CALLS: list[dict] = []
_seen_calls: set = set()
_DUMP_AT = (1, 12, 30)  # message counts at which one full request is saved
_dump_at = list(_DUMP_AT)
# Set per entry of a session: litellm can deliver a callback of the previous entry late, and its call
# record would land in this entry's llm_calls.json.
ENTRY_START = None


def _seconds(start, end):
    try:
        delta = end - start
        return round(delta.total_seconds() if hasattr(delta, 'total_seconds') else float(delta), 2)
    except Exception:
        return None


def _epoch(moment):
    try:
        return round(moment.timestamp() if hasattr(moment, 'timestamp') else float(moment), 3)
    except Exception:
        return None


def _finish_reason(response_obj):
    try:
        reason = response_obj.choices[0].finish_reason
        return None if reason is None else str(reason)
    except Exception:
        return None


# ADK's compaction summarizer sends one user message that opens with this sentence
# (google/adk/apps/llm_event_summarizer.py, _DEFAULT_PROMPT_TEMPLATE).
SUMMARY_OPENING = 'The following is a conversation history between a user and an AI agent.'


def _call_kind(messages) -> str:
    try:
        if len(messages) != 1:
            return 'agent'
        first = messages[0]
        content = first.get('content') if isinstance(first, dict) else getattr(first, 'content', None)
        if isinstance(content, list):
            content = ''.join(str(p.get('text', '')) for p in content if isinstance(p, dict))
        return 'compaction' if isinstance(content, str) and content.startswith(SUMMARY_OPENING) else 'agent'
    except Exception:
        return 'agent'


def _tap(kwargs, response_obj, start_time, end_time) -> None:
    try:
        # Sync and async hooks can both fire for one call.
        call_id = kwargs.get('litellm_call_id')
        if call_id is not None:
            if call_id in _seen_calls:
                return
            _seen_calls.add(call_id)
        if ENTRY_START is not None and (_epoch(end_time) or 0) < ENTRY_START:
            return
        usage = getattr(response_obj, 'usage', None)
        messages = kwargs.get('messages') or []
        n = len(LLM_CALLS)
        LLM_CALLS.append({
            'n': n,
            't': round(time.time() - T_START, 1),
            'latency_s': _seconds(start_time, end_time),
            'prompt_tokens': getattr(usage, 'prompt_tokens', None),
            'completion_tokens': getattr(usage, 'completion_tokens', None),
            'messages': len(messages),
            # tools/report.py attributes calls by end_ts inside each task's window_ts; 'task' is the
            # fallback when windows overlap and depends on litellm carrying the caller's context.
            'task': CURRENT_TASK.get(),
            'end_ts': _epoch(end_time),
            'finish_reason': _finish_reason(response_obj),
            'kind': _call_kind(messages),
            'model': kwargs.get('model'),
        })
        if _dump_at and len(messages) >= _dump_at[0]:
            _dump_at.pop(0)
            params = dict(kwargs.get('optional_params') or {})
            tools = params.pop('tools', None) or kwargs.get('tools')
            REQ_DIR.mkdir(parents=True, exist_ok=True)
            (REQ_DIR / f'request_{n:04d}.json').write_text(json.dumps(
                {'call': n, 'model': kwargs.get('model'), 'messages': messages, 'tools': tools, 'params': params},
                indent=1, default=str))
    except Exception:
        pass


TAP_INSTALLED = False
try:
    from litellm.integrations.custom_logger import CustomLogger

    class _Tap(CustomLogger):
        def log_success_event(self, kwargs, response_obj, start_time, end_time):
            _tap(kwargs, response_obj, start_time, end_time)

        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            _tap(kwargs, response_obj, start_time, end_time)

    litellm.callbacks = [_Tap()]
    TAP_INSTALLED = True
except Exception as e:
    log(f'request tap not installed: {e}')

# 2. Run configuration and submission.
run_cfg = json.loads((RUN_DIR / 'run.json').read_text())
label = run_cfg.get('label', 'run')
log(f'run config: {run_cfg}')
SESSION = run_cfg.get('runs')
AGENT_DIR = WORKING / 'submission'
if AGENT_DIR.exists():
    shutil.rmtree(AGENT_DIR)
run_files = sorted(str(p.relative_to(RUN_DIR)) for p in RUN_DIR.rglob('*') if p.is_file())
log('run dataset files: ' + ', '.join(run_files[:30]))


def unpack_submission(zip_name: str, dest: Path) -> None:
    # Kaggle unpacks an uploaded zip into a folder named after it, so the submission
    # can arrive as a zip file, as a folder, or flattened next to run.json.
    unpacked = next((d for d in (RUN_DIR / Path(zip_name).stem, RUN_DIR / zip_name)
                     if d.is_dir() and (d / 'agent.yaml').exists()), None)
    if (RUN_DIR / zip_name).is_file():
        with zipfile.ZipFile(RUN_DIR / zip_name) as zf:
            zf.extractall(dest)
    elif unpacked is not None:
        shutil.copytree(unpacked, dest)
    elif not SESSION and (RUN_DIR / 'agent.yaml').exists():
        shutil.copytree(RUN_DIR, dest,
                        ignore=shutil.ignore_patterns('run.json', 'dataset-metadata.json', 'canary.json'))
    assert (dest / 'agent.yaml').exists(), 'agent.yaml not found in the run dataset'


def adapters_digest(agent_dir: Path) -> str:
    """Content hash of adapters/, so two entries only share a server when their weights are the same bytes."""
    root = agent_dir / 'adapters'
    digest = hashlib.sha256()
    for f in sorted(p for p in root.rglob('*') if p.is_file()) if root.is_dir() else []:
        digest.update(str(f.relative_to(root)).encode() + b'\0')
        with f.open('rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                digest.update(chunk)
    return digest.hexdigest()


def read_budgets(cfg: dict, agent_dir: Path) -> tuple:
    """Submission eval_config.yaml, then run.json overrides."""
    eval_file = next((c for n in ('eval_config.yaml', 'eval_config.yml') if (c := agent_dir / n).is_file()), None)
    raw = yaml.safe_load(eval_file.read_text()) if eval_file else {}
    section = (raw or {}).get('evaluation', raw or {})
    for k in ('timeout_seconds', 'max_tool_calls', 'max_time_minutes', 'max_turns'):
        if k in cfg:
            section[k] = cfg[k]
    return (int(section.get('timeout_seconds', 300)), int(section.get('max_tool_calls', 100)),
            float(section.get('max_time_minutes', 60.0)),
            int(section['max_turns']) if section.get('max_turns') is not None else None)


def entry_source(cfg: dict) -> dict:
    try:
        return resolve_source(cfg.get('source'), DATA_DIR, FRESH_DIR, FRESH_WORK)
    except Exception as e:
        refuse_session(f'{cfg.get("label", "run")}: {type(e).__name__}: {e}')


def select_tasks(cfg: dict) -> list:
    source = entry_source(cfg)
    tasks = load_tasks(source['tasks_path'])
    sel = cfg.get('task_ids')
    if sel and sel != 'all':
        wanted = set(sel)
        tasks = [t for t in tasks if t.instance_id in wanted]
    elif cfg.get('repos'):
        wanted = set(cfg['repos'])
        tasks = [t for t in tasks if t.repo in wanted]
    if source['fresh'] and (not isinstance(sel, list) or len(tasks) != len(set(sel))):
        refuse_session(f'{cfg.get("label", "run")}: a fresh run needs a list of task ids that are all in the task file')
    if sel and sel != 'all' and not tasks:
        # An empty task_ids is no filter to the harness (swegemma/evaluate.py:399): it would run every task.
        refuse_session(f'{cfg.get("label", "run")}: no id of the task list is in the task file of source {source["name"]}')
    if cfg.get('limit'):
        tasks = tasks[: int(cfg['limit'])]
    ids = [t.instance_id for t in tasks]
    log(f'{len(ids)} tasks selected' + (f' for {cfg["label"]}' if SESSION else ''))
    return ids


OUT_ROOT = WORKING
if not SESSION:
    ENTRIES = [run_cfg]
    unpack_submission('submission.zip', AGENT_DIR)
else:
    # A key an entry lacks comes from the top level.
    ENTRIES = [{**{k: v for k, v in run_cfg.items() if k != 'runs'}, **entry} for entry in SESSION]
    labels = [c.get('label') for c in ENTRIES]
    if not all(isinstance(n, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', n) for n in labels):
        refuse_session(f'every entry needs a label of letters, digits, dot, underscore, hyphen: {labels}')
    if len(set(labels)) != len(labels):
        refuse_session(f'two entries share a label: {labels}')
    signatures = {}
    for cfg in ENTRIES:
        if not isinstance(cfg.get('submission'), str):
            refuse_session(f'{cfg["label"]} has no submission file name')
        dest = WORKING / cfg['label'] / 'submission'
        if dest.exists():
            shutil.rmtree(dest)
        unpack_submission(cfg['submission'], dest)
        try:
            read_budgets(cfg, dest)
            int(cfg.get('concurrency', 1))
        except Exception as e:
            refuse_session(f'{cfg["label"]}: unreadable budgets or concurrency: {e!r}')
        found = discover_adapters(str(dest), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
        signatures[cfg['label']] = (sorted(discover_declared_models(dest)), sorted(getattr(found, 'adapters', None) or {}),
                                    adapters_digest(dest))
    if len({repr(v) for v in signatures.values()}) != 1:
        refuse_session(f'entries differ in model or adapters: {signatures}')
    AGENT_DIR = WORKING / labels[0] / 'submission'
    log(f'session of {len(ENTRIES)} runs: {", ".join(labels)}')

ENTRY_TASK_IDS = [select_tasks(cfg) for cfg in ENTRIES]
if SESSION:
    # An empty list means no filter to the harness (swegemma/evaluate.py:399), so it would run every task.
    for cfg, ids in zip(ENTRIES, ENTRY_TASK_IDS):
        if not ids or cfg.get('task_ids') == []:
            refuse_session(f'{cfg["label"]} selects no tasks')

FRESH_HASHES = {}
for cfg, ids in zip(ENTRIES, ENTRY_TASK_IDS):
    source = entry_source(cfg)
    if cfg.get('workspace_paths') and not source['fresh']:
        refuse_session(f'{cfg.get("label", "run")}: workspace_paths is for fresh sources only')
    if source['fresh']:
        log(f'{cfg.get("label", "run")}: task source {source["name"]} from {FRESH_DIR}')
        try:
            # The launcher checked the task list against the dataset version these hashes name.
            mounted = {'bundle_sha256': json.loads((FRESH_DIR / 'manifest.json').read_text())['bundle']['sha256'],
                       'tasks_sha256': file_sha256(source['tasks_path'])}
            differ = {k: (cfg.get(k), v) for k, v in mounted.items() if cfg.get(k) != v}
            if differ:
                refuse_session(f'{cfg.get("label", "run")}: run.json and the mounted dataset differ in {differ}')
            log(f'fresh snapshots ready: {unpack_snapshots(FRESH_DIR, FRESH_WORK, wanted=ids)}')
        except Exception as e:
            refuse_session(f'{cfg.get("label", "run")}: {type(e).__name__}: {e}')
        FRESH_HASHES[cfg.get('label', 'run')] = mounted

gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
log(f'GPUs: {gpu_count} ' + ', '.join(torch.cuda.get_device_name(i) for i in range(gpu_count)))

# 3. Model, adapters, vLLM server (mirrors the scorer's setup_vllm_server).
ALLOWED_MODEL_NAMES = frozenset({
    'gemma-4-31b-it-qat-w4a16-ct', 'gemma-4-12b-it-qat-w4a16-ct',
    'gemma-4-e4b-it-qat-w4a16-ct', 'gemma-4-e2b-it-qat-w4a16-ct',
})
MODEL_VLLM_EXTRA_ARGS = {
    'gemma-4-12b-it-qat-w4a16-ct': ('--hf-overrides', '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}'),
}
declared = discover_declared_models(AGENT_DIR)
assert len(declared) == 1, f'expected one model, got {sorted(declared)}'
declared_model = next(iter(declared))
assert declared_model in ALLOWED_MODEL_NAMES, declared_model
MODEL_PATH = Path(f'/kaggle/input/models/google/gemma-4/other/{declared_model}/2')
assert MODEL_PATH.exists(), f'model input not attached: {MODEL_PATH}'

adapters = discover_adapters(str(AGENT_DIR), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
adapter_map = getattr(adapters, 'adapters', None) or {}
assert all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', n) for n in adapter_map), 'unsafe adapter name'
detected_ranks = [r for info in adapter_map.values() if (r := getattr(info, 'rank', None)) is not None and r > 0]
tp_size = 4 if gpu_count >= 4 else (2 if gpu_count >= 2 else 1)

vllm_cfg = VllmConfig(
    model=str(MODEL_PATH),
    port=8000,
    host='127.0.0.1',
    tool_call_parser='gemma4',
    reasoning_parser='gemma4',
    max_model_len=32768,
    dtype='bfloat16' if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else 'auto',
    gpu_memory_utilization=0.90,
    enable_auto_tool_choice=True,
    enable_lora=bool(adapter_map),
    max_loras=max(1, len(adapter_map)),
    max_lora_rank=max(detected_ranks) if detected_ranks else 128,
    scheduler_reserve_full_isl=False,
    tensor_parallel_size=tp_size,
    startup_timeout=60 * 20,
    extra_args=MODEL_VLLM_EXTRA_ARGS.get(declared_model, ()),
)
PROBE_DIR = WORKING / 'probe'
try:
    VLLM_ROOT = Path(importlib.util.find_spec('vllm').submodule_search_locations[0])
except Exception as e:
    # Only the build facts read it, and they report None for files that are not there.
    log(f'vllm package not found: {e!r}')
    VLLM_ROOT = PROBE_DIR / 'no-vllm'


def write_server_log(text: str) -> None:
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    (PROBE_DIR / 'vllm_server.log').write_text(text)
    (PROBE_DIR / 'vllm_server_facts.json').write_text(json.dumps(server_log_facts(text), indent=1))


def save_server_log() -> None:
    """server.stop() deletes the log (adk_submission/server.py:393-395), so it is copied first."""
    try:
        write_server_log(server._read_captured_output())
    except Exception as e:
        log(f'server log: {e!r}')


log(f'vllm build: {vllm_build_facts(VLLM_ROOT)}')
t_vllm = time.time()
server = VllmServer(vllm_cfg, adapter_manifest=adapters)
try:
    server.start()
except Exception as e:
    # start() has stopped the server and deleted its log; the exception carries what was captured.
    text = getattr(e, 'output', None) or str(e)
    write_server_log(text)
    log('vLLM did not start: ' + text[-6000:])
    raise
vllm_startup_s = time.time() - t_vllm
log(f'vLLM up at {server.base_url} (tp={tp_size}, lora={bool(adapter_map)}) after {vllm_startup_s:.0f}s')
save_server_log()
try:
    for line in json.loads((PROBE_DIR / 'vllm_server_facts.json').read_text())['lines']:
        log('vllm: ' + line)
except Exception as e:
    log(f'server log lines: {e!r}')
if run_cfg.get('probe', True):
    try:
        report = adapter_probe(lambda path, body: http_call(server.base_url, path, body))
        report['build'] = vllm_build_facts(VLLM_ROOT)
        report['model_files'] = copy_model_files(MODEL_PATH, PROBE_DIR)
        # The canary's PEFT side encodes its prompts with our copy of the tokenizer, so the served one is named.
        tokenizer_file = MODEL_PATH / 'tokenizer.json'
        report['tokenizer_sha256'] = file_sha256(tokenizer_file) if tokenizer_file.is_file() else None
        report['adapter_settings'] = adapter_settings({name: info.path for name, info in adapter_map.items()})
        (PROBE_DIR / 'adapter_probe.json').write_text(json.dumps(report, indent=1))
        log(f'adapter probe: {json.dumps(report["canary"])[:1500]}')
        canary_file = RUN_DIR / 'canary.json'
        if canary_file.is_file() or run_cfg.get('canary_sha256'):
            try:
                found = file_sha256(canary_file)
                if run_cfg.get('canary_sha256') not in (None, found):
                    raise ValueError(f'canary.json has sha256 {found[:12]}, run.json names '
                                     f'{run_cfg["canary_sha256"][:12]}')
                canary_rows = json.loads(canary_file.read_text())
                report['canary_names'] = [row.get('name') for row in canary_rows]
                report['canary_requests'] = canary_tables(
                    lambda path, body: http_call(server.base_url, path, body), [report['base'], *report['adapters']],
                    [row['body'] for row in canary_rows])
            except Exception as e:
                report['canary_requests'] = [{'error': f'{type(e).__name__}: {e}'[:500]}]
            (PROBE_DIR / 'adapter_probe.json').write_text(json.dumps(report, indent=1))
            log(f'canary requests: {sum("error" in r for r in report["canary_requests"])} errors in '
                f'{len(report["canary_requests"])} rows')
    except Exception as e:
        log(f'adapter probe failed: {e!r}')
    try:
        server_root = server.base_url.rstrip('/').removesuffix('/v1')
        cards = http_call(server.base_url, '/models')[0]['data']
        turns = raw_turns(lambda path, body: http_call(server.base_url, path, body),
                          lambda path, body: http_call(server_root, path, body), [c['id'] for c in cards])
        (PROBE_DIR / 'raw_turn.json').write_text(json.dumps(turns, indent=1))
    except Exception as e:
        log(f'raw turn failed: {e!r}')
if run_cfg.get('concurrency_speed'):
    try:
        base_id = next(c['id'] for c in http_call(server.base_url, '/models')[0]['data'] if not c.get('parent'))
        speed = concurrency_speed(lambda path, body: http_call(server.base_url, path, body), base_id)
        (PROBE_DIR / 'concurrency_speed.json').write_text(json.dumps(speed, indent=1))
        log(f'concurrency speed: {json.dumps(speed["summary"])}')
    except Exception as e:
        log(f'concurrency speed failed: {e!r}')
models = server.create_model_registry(aliases=[declared_model], model_prefix='openai/',
                                      api_key=os.environ.get('LOCAL_API_KEY', 'EMPTY'))

RESULTS = WORKING / 'results'


def _field(obj, *names, default=None):
    for name in names:
        value = getattr(obj, name, None)
        if value is not None:
            return value
    return default


def _count(value):
    return len(value) if isinstance(value, (list, tuple, dict)) else value


def render_requests() -> None:
    """Ask the server for the exact prompt text and token ids of each saved request."""
    import urllib.request

    root = server.base_url.rstrip('/')
    root = root[:-3] if root.endswith('/v1') else root

    def post(path: str, body: dict) -> dict:
        req = urllib.request.Request(root + path, data=json.dumps(body, default=str).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read())

    # The glob also matches the token-id files this function writes.
    for f in sorted(p for p in REQ_DIR.glob('request_*.json') if re.fullmatch(r'request_\d+\.json', p.name)):
        try:
            saved = json.loads(f.read_text())
            body = {'messages': saved['messages'], 'add_generation_prompt': True}
            if saved.get('tools'):
                body['tools'] = saved['tools']
            extra = (saved.get('params') or {}).get('extra_body') or {}
            if extra.get('chat_template_kwargs'):
                body['chat_template_kwargs'] = extra['chat_template_kwargs']
            tok = post('/tokenize', body)
            text = post('/detokenize', {'tokens': tok['tokens']}).get('prompt', '')
            f.with_suffix('.rendered.txt').write_text(f"# {tok.get('count')} tokens\n{text}")
            f.with_suffix('.tokens.json').write_text(json.dumps(tok['tokens']))
        except Exception as e:
            log(f'render {f.name}: {e}')


def task_fields(r) -> dict:
    """Per-task keys that this script's records add to run_meta.json."""
    run = AGENT_RUNS.get(_field(r, 'task_id', 'instance_id'), {})
    # Always present: null means the agent loop never started.
    fields = {'agent_s': run.get('agent_s')}
    for key in ('setup_s', 'agent_error', 'raised', 'patch_submitted', 'window_ts', 'record_error'):
        if key in run:
            fields[key] = run[key]
    if fields.get('agent_error'):
        fields['agent_error'] = str(fields['agent_error'])[:500]
    # Verification runs unless the agent errored with no patch (evaluate.py:324); duration_seconds
    # covers setup, agent and verification (evaluate.py:233, verification.py:685).
    if 'pre_verify_s' in run and 'agent_error' in run and not (run['agent_error'] and not run.get('patch_chars', 0)):
        duration = float(_field(r, 'duration_seconds', default=0.0))
        fields['verify_s'] = round(max(0.0, duration - run['pre_verify_s']), 1)
    if 'stripped' in run and 'strip_error' not in run:
        fields['stripped_paths'] = sorted(run['stripped'])
    return fields


def write_run_meta(result, eval_s: float, resolved: int) -> None:
    prompt_tokens = [c['prompt_tokens'] for c in LLM_CALLS if c.get('prompt_tokens')]
    meta = {
        'label': label,
        'run_cfg': run_cfg,
        'model': declared_model,
        'adapters': sorted(adapter_map),
        'gpus': gpu_count,
        'python': sys.version.split()[0],
        'versions': VERSIONS,
        'vllm_startup_s': round(vllm_startup_s, 1),
        'eval_wall_s': round(eval_s, 1),
        'tasks': len(result.task_results),
        'resolved': resolved,
        'llm_calls': len(LLM_CALLS),
        'prompt_tokens_max': max(prompt_tokens) if prompt_tokens else None,
        'per_task': [
            {'id': _field(r, 'task_id', 'instance_id'), 'repo': _field(r, 'repo'),
             'resolved': bool(r.resolved), 'status': str(_field(r, 'status', default='')),
             'duration_s': round(float(_field(r, 'duration_seconds', default=0.0)), 1),
             'tool_calls': _count(_field(r, 'tool_calls')), 'llm_calls': _field(r, 'total_llm_calls'),
             'total_tokens': _field(r, 'total_tokens'),
             'patch_chars': len(_field(r, 'agent_patch', default='') or ''),
             'error': str(_field(r, 'error_message', 'error', default='') or '')[:300]}
            for r in result.task_results
        ],
    }
    # Each added key and each task's fields have their own guard, so one failure costs only that part.
    run_fields = {
        'budgets': lambda: {'timeout_seconds': eval_config.harness.command_timeout_seconds,
                            'max_tool_calls': eval_config.budget.tool_calls,
                            'max_time_minutes': eval_config.budget.time_minutes,
                            'max_turns': eval_config.budget.turns},
        'pre_vllm_s': lambda: round(t_vllm - T_START, 1),
        'recording': lambda: {'agent_hook': any(run.get('recorded') for run in AGENT_RUNS.values()),
                              'llm_tap': TAP_INSTALLED, 'strip_hook': True},
    }
    if run_cfg.get('source'):
        run_fields['task_source'] = lambda: run_cfg['source']
        run_fields['bundle_sha256'] = lambda: FRESH_HASHES[label]['bundle_sha256']
        run_fields['tasks_sha256'] = lambda: FRESH_HASHES[label]['tasks_sha256']
    if SESSION:
        run_fields['session_labels'] = lambda: [c['label'] for c in ENTRIES]
        run_fields['session_index'] = lambda: session_index
        run_fields['session_size'] = lambda: len(ENTRIES)
    for key, build in run_fields.items():
        try:
            meta[key] = build()
        except Exception as e:
            log(f'run_meta: {key} left out: {e!r}')
    rows = []
    for row, r in zip(meta['per_task'], result.task_results):
        try:
            row = {**row, **task_fields(r)}
        except Exception as e:
            log(f'run_meta: recorded fields for {row.get("id")} left out: {e!r}')
        rows.append(row)
    meta['per_task'] = rows
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / 'run_meta.json').write_text(json.dumps(meta, indent=1, default=str))
    try:
        timed = sum(1 for row in rows if row.get('agent_s') is not None)
        reasons = sum(1 for c in LLM_CALLS if c.get('finish_reason'))
        log(f'run_meta: agent_s for {timed}/{len(rows)} tasks, finish_reason for {reasons}/{len(LLM_CALLS)} calls')
    except Exception as e:
        log(f'run_meta summary: {e!r}')


def write_tarball() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    with tarfile.open(OUT_ROOT / 'results.tar.gz', 'w:gz') as tar:
        tar.add(RESULTS, arcname='results')
        if REQ_DIR.exists():
            tar.add(REQ_DIR, arcname='results/requests')
        if PROBE_DIR.exists():
            tar.add(PROBE_DIR, arcname='results/probe')


def stop_server() -> None:
    save_server_log()
    try:
        server.stop()
    except Exception as e:  # the kernel is ending anyway
        log(f'server stop: {e}')


if run_cfg.get('probe_only'):
    RESULTS.mkdir(parents=True, exist_ok=True)
    # The keys show_run of tools/kaggle_eval.py reads, so that pull works as for a run.
    (RESULTS / 'run_meta.json').write_text(json.dumps({
        'label': label, 'probe_only': True, 'model': declared_model, 'adapters': sorted(adapter_map),
        'versions': VERSIONS, 'vllm_startup_s': round(vllm_startup_s, 1), 'pre_vllm_s': round(t_vllm - T_START, 1),
        'resolved': 0, 'tasks': 0, 'eval_wall_s': 0.0, 'per_task': []}, indent=1))
    (RESULTS / 'llm_calls.json').write_text('[]')
    # Stopped first, so the tarball holds the log with the probe's requests.
    stop_server()
    write_tarball()
    log('probe only: done')
    sys.exit(0)

for session_index, run_cfg in enumerate(ENTRIES):
    if SESSION:
        label = run_cfg['label']
        OUT_ROOT = WORKING / label
        AGENT_DIR = OUT_ROOT / 'submission'
        RESULTS = OUT_ROOT / 'results'
        REQ_DIR = OUT_ROOT / 'requests'
        task_ids = ENTRY_TASK_IDS[session_index]
        # Nothing recorded for one entry may reach the next one's files.
        AGENT_RUNS.clear()
        LLM_CALLS.clear()
        _seen_calls.clear()
        _dump_at[:] = _DUMP_AT
        ENTRY_START = time.time()
        log(f'run {session_index + 1}/{len(ENTRIES)}: {label}; run config: {run_cfg}')
    else:
        task_ids = ENTRY_TASK_IDS[0]
    # 4. Budgets.
    timeout_seconds, max_tool_calls, max_time_minutes, max_turns = read_budgets(run_cfg, AGENT_DIR)
    log(f'budgets: {timeout_seconds}s cmd, {max_tool_calls} calls, {max_time_minutes} min, {max_turns} turns')

    limits, gen_constraints = build_submission_limits()
    source = entry_source(run_cfg)
    eval_config = EvalConfig(
        tasks_path=source['tasks_path'],
        snapshots_dir=source['snapshots_dir'],
        results_dir=RESULTS,
        submission_dir=AGENT_DIR,
        models=models,
        sandbox='subprocess',
        timeout_seconds=timeout_seconds,
        verification_timeout_seconds=300,
        max_time_minutes=max_time_minutes,
        max_tool_calls=max_tool_calls,
        max_turns=max_turns,
        task_ids=task_ids,
        limits=limits,
        generation_constraints=gen_constraints,
        adapter_manifest=adapters,
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2,
                                                        token_threshold=14336, event_retention_size=5),
        graph_dir=str(DATA_DIR / 'graphs'),
        embeddings_dir=str(DATA_DIR / 'embeddings'),
        wheels_dir=DATA_DIR / 'wheels',
        concurrency=int(run_cfg.get('concurrency', 1)),
        display_mode='quiet',
        verbose=False,
    )

    # 5. Run. Whatever fails after the evaluation starts, the harness output still reaches results.tar.gz.
    t_eval = time.time()
    try:
        evaluator = RecordingEvaluator(eval_config)
        if run_cfg.get('workspace_paths'):
            add_workspace_paths(evaluator.sandbox)
        result = asyncio.run(evaluator.run())
        eval_s = time.time() - t_eval
        resolved = sum(1 for r in result.task_results if r.resolved)
        log(f'resolved {resolved}/{len(result.task_results)} in {eval_s:.0f}s wall '
            f'({eval_s / max(1, len(result.task_results)):.0f}s per task at concurrency {eval_config.concurrency})')
        try:
            render_requests()
        except Exception as e:
            log(f'render requests: {e}')
        try:
            write_run_meta(result, eval_s, resolved)
        except Exception as e:
            log(f'run_meta.json: {e!r}')
    except Exception as e:
        # One entry's harness failure must not cost the entries after it.
        if not SESSION:
            raise
        log(f'{label}: evaluation failed: {e!r}')
        try:
            OUT_ROOT.mkdir(parents=True, exist_ok=True)
            (OUT_ROOT / 'failure.json').write_text(json.dumps({'label': label, 'error': repr(e)}))
        except Exception as e2:
            log(f'failure.json: {e2!r}')
    finally:
        if not SESSION:
            stop_server()
        # Written here so the model-call record survives an evaluation that raised.
        try:
            RESULTS.mkdir(parents=True, exist_ok=True)
            (RESULTS / 'llm_calls.json').write_text(json.dumps(LLM_CALLS, default=str))
        except Exception as e:
            log(f'llm_calls.json: {e!r}')
        try:
            write_tarball()
        except Exception as e:
            log(f'results.tar.gz: {e!r}')
if SESSION:
    stop_server()
log('done')
