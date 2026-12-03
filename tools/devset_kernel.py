"""Canonical text of the code blocks that the Kaggle kernels share for the fresh dev set.

The kernel scripts run on Kaggle as single files, so they cannot import this module. Each one carries a
copy of the blocks it needs, between the marker lines '# >>> devset:<name>' and '# <<< devset:<name>'.
The blocks are tested here; 'sync' rewrites the copies from this file and 'check' exits 1 when a copy
differs. Both exit 1 without writing when a kernel misses a block it must carry or carries a block twice.
Blocks use the standard library only and do nothing at import.

  shared: task source paths, checked unpacking of the snapshot bundle, the workspace path wrapper,
          the guard against a stale mount of the run file
  sweep:  the task sets a sweep can mount, the soundness sweep plan, failure labels, the environment report
  probe:  the vLLM build and log facts, the adapter probe of gate G0, the canary requests of gate G3, the model's
          small files, one raw turn per thinking setting
  teacher: network commands, the delta form of requests, dollars of a call, the record of a response, the arm
           pins, the budget guard and the model errors of a teacher run
  deps:   the allow-list of a task's install lines and the install step of arm deps (sweep and teacher)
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

REPO_ROOT = Path(__file__).resolve().parent.parent
# Each kernel with the blocks it must carry; any block a kernel carries, it carries exactly once.
# eval.py carries probe too (tests/test_devset_kernel.py checks it); requiring it here would refuse the
# minimal kernel roots that the sync tests build.
KERNELS = {'notebooks/eval/eval.py': ('shared',), 'notebooks/soundness/soundness.py': ('shared', 'sweep', 'deps'),
           'notebooks/teacher/teacher.py': ('shared', 'teacher', 'deps')}
BLOCKS = ('shared', 'sweep', 'probe', 'teacher', 'deps')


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
