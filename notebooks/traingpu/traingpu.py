"""Kaggle GPU session of the trainer: load the served Gemma 4 weights dequantized, measure a training pass at the
lengths of the run, train, export, check the export, run the PEFT canary and the held-out loss.

Inputs (attached to the kernel):
  code dataset    /kaggle/input/datasets/<owner>/devobot-train-code  (train_lora.py, adapter_probe.py,
                  train_requirements.txt)
  run dataset     /kaggle/input/datasets/<owner>/devobot-train-set  (run.json, train.jsonl, canary.jsonl,
                  [heldout.jsonl], expected.json, sample_adapter_config.json), written by tools/kaggle_train.py
  model weights   /kaggle/input/models/google/gemma-4/other/<model>/2
  wheels          the output of the kernel devobot-train-wheels (a folder of *.whl somewhere under /kaggle/input).
                  The 4 L4 machine needs the competition attached and Kaggle refuses such a kernel with internet
                  on, so the pins install from these files with no index.

tools/kaggle_train.py pushes a copy whose EXPECTED_RUN_SHA256 holds the sha256 of the uploaded run.json, and a
session whose mounted run.json differs is refused before the install. Every stage prints lines prefixed 'traingpu:';
a failed stage is printed, an out-of-memory error frees the cache, and the later stages run where they can. A stage
that would start past the run's session_minutes is skipped with the reason. traingpu.json and steps.jsonl are
written to /kaggle/working after every stage and step, the newest checkpoint after every checkpoint, so a cut session
leaves a usable adapter; the verdict line always prints. When run.json has "offload_table", the load moves the
per-layer token table and the towers of a small model to the second card (tl.offload_unused) before the adapter is
attached.
"""

import gc
import hashlib
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

WORKING = Path('/kaggle/working')
SCRATCH = Path('/tmp/traingpu')
CODE = SCRATCH / 'code'
RUN = SCRATCH / 'run'
ADAPTER = SCRATCH / 'adapter'
INPUT = Path('/kaggle/input')
MODEL_ROOT = INPUT / 'models' / 'google' / 'gemma-4' / 'other'
CODE_DATASET = 'devobot-train-code'
RUN_DATASET = 'devobot-train-set'
CODE_FILES = ('train_lora.py', 'adapter_probe.py', 'train_requirements.txt')
# The settings of run.json that tl.train reads; the rest of DEFAULTS comes from train_lora.py.
TRAIN_KEYS = ('lr', 'epochs', 'accum', 'warmup', 'max_token_passes', 'steps', 'chunk', 'crop', 'save_every', 'seed')
MODEL_STAGES = ('load', 'targets', 'measure', 'export', 'compare', 'canary')
# tools/kaggle_train.py writes the sha256 of the uploaded run.json here in the copy it pushes.
EXPECTED_RUN_SHA256 = ''

CHECKS: dict[str, bool] = {}
REASONS: dict[str, str] = {}
RECORD: dict = {}
T_START = time.time()


class Refused(Exception):
    """The session must not go on: nothing after the refusal runs."""


def say(text: str) -> None:
    print(f'traingpu: {text}', flush=True)


def minutes() -> float:
    return (time.time() - T_START) / 60


def keep_outputs(finished: bool = False) -> None:
    """traingpu.json and steps.jsonl in the working folder, which Kaggle keeps when it cancels a kernel. Never raises:
    losing a copy must not stop the session."""
    try:
        RECORD['checks'] = dict(CHECKS)
        RECORD['reasons'] = dict(REASONS)
        RECORD['finished'] = finished
        RECORD['minutes'] = round(minutes(), 2)
        (WORKING / 'traingpu.json').write_text(json.dumps(RECORD, indent=1, default=str) + '\n')
        if (RUN / 'steps.jsonl').exists():
            shutil.copy2(RUN / 'steps.jsonl', WORKING / 'steps.jsonl')
    except OSError as exc:
        say(f'outputs not kept: {exc}')


def free_cuda() -> None:
    gc.collect()
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def guarded(name: str, fn, *args):
    """Run one stage; an exception is printed, marks the check failed with its type, and returns None. The cache is
    freed only after the except clause, once the traceback no longer holds the stage's tensors."""
    failed = False
    try:
        return fn(*args)
    except Refused:
        raise
    except Exception as exc:
        failed = True
        CHECKS[name] = False
        REASONS.setdefault(name, f'{type(exc).__name__}: {str(exc)[:120]}')
        say(f'{name} ERROR {type(exc).__name__}: {str(exc)[:300]}')
        traceback.print_exc()
        return None
    finally:
        if failed:
            free_cuda()
        keep_outputs()


def stage(ctx: dict, name: str, fn, *args):
    """guarded, unless the session is past its session_minutes: then the stage is skipped with the reason."""
    limit = ctx['run']['session_minutes']
    if minutes() > limit:
        CHECKS[name] = False
        REASONS[name] = f'skipped at minute {minutes():.1f}, past the session guard of {limit:g} minutes'
        say(f'{name} {REASONS[name]}')
        keep_outputs()
        return None
    return guarded(name, fn, *args)


def verdict_line(checks: dict[str, bool], reasons: dict[str, str] | None = None) -> str:
    reasons = REASONS if reasons is None else reasons
    failed = [f'{name} ({reasons[name]})' if name in reasons else name for name, ok in checks.items() if not ok]
    return 'verdict PASS' if checks and not failed else 'verdict FAIL ' + ' '.join(failed or ['nothing ran'])


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def find_dataset(name: str) -> Path:
    found = [*sorted((INPUT / 'datasets').glob(f'*/{name}')), *sorted(INPUT.glob(name))]
    assert found, f'dataset {name} is not attached'
    return found[0]


def refuse(reason: str) -> None:
    CHECKS['run_file'] = False
    REASONS['run_file'] = reason
    say(f'session refused, nothing run: {reason}')
    raise Refused(reason)


def guard_run_file(path: Path, expected: str, log, refuse) -> None:
    """Refuse a session whose mounted run file is not the one the push tool hashed into the kernel text (a copy of
    the guard of notebooks/eval/eval.py). An empty expected is a kernel pushed by hand."""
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


def read_run(run_dir: Path) -> dict:
    """The run config after the stale mount guard, with every data file it names at the sha256 it names."""
    RECORD['run_sha256_expected'] = EXPECTED_RUN_SHA256
    guard_run_file(run_dir / 'run.json', EXPECTED_RUN_SHA256, say, refuse)
    run = json.loads((run_dir / 'run.json').read_text())
    RECORD['label'], RECORD['run'] = run.get('label'), run
    for name, want in sorted(run.get('files', {}).items()):
        path = run_dir / name
        got = file_sha256(path) if path.is_file() else 'missing'
        if got != want:
            refuse(f'{name} has sha256 {got[:12]}, run.json names {want[:12]}')
    for key in ('model', 'mode', 'device', 'session_minutes', 'train_minutes', 'measure_lengths', 'rank', 'alpha'):
        if key not in run:
            refuse(f'run.json has no {key}')
    CHECKS['run_file'] = True
    say(f'run label={run.get("label")} model={run["model"]} mode={run["mode"]} device={run["device"]} '
        f'session_minutes={run["session_minutes"]} train_minutes={run["train_minutes"]}')
    return run


def installed_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def drop_torchao() -> None:
    """peft 0.21.1 raises ImportError when it creates a LoRA module beside a torchao older than 0.16, and Kaggle's
    image holds 0.10.0. Nothing here uses torchao, and it must go before anything imports peft."""
    version = installed_version('torchao')
    if version is None:
        say('torchao absent')
        return
    subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=True)
    importlib.invalidate_caches()
    left = installed_version('torchao')
    assert left is None, f'torchao {left} is still installed after pip uninstall'
    say(f'torchao {version} was present and is uninstalled')


def wheel_dir() -> Path | None:
    """The mounted folder that holds the peft wheel, wherever Kaggle mounts a kernel's output."""
    found = sorted(INPUT.rglob('peft-*.whl'))
    return found[0].parent if found else None


def install(run: dict) -> bool:
    """The code files at the sha256 the push named (a stale code dataset is refused before the pins install), the
    pins, torchao dropped, and the versions."""
    code = find_dataset(CODE_DATASET)
    for name, want in sorted(run.get('code_sha256', {}).items()):
        got = file_sha256(code / name) if (code / name).is_file() else 'missing'
        assert got == want, (f'{name} of {CODE_DATASET} has sha256 {got[:12]}, the push named {want[:12]}; version '
                             f'{CODE_DATASET} from the pushed tree first')
    RECORD['code_sha256'] = {name: file_sha256(code / name) for name in CODE_FILES}
    wheels = wheel_dir()
    RECORD['wheels'] = str(wheels) if wheels else None
    say(f'pins from {wheels} with no index' if wheels else 'pins from the index (no wheels are mounted)')
    offline = ['--no-index', '--find-links', str(wheels)] if wheels else []
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *offline, '-r',
                    str(code / 'train_requirements.txt')], check=True)
    drop_torchao()
    CODE.mkdir(parents=True, exist_ok=True)
    for name in CODE_FILES:
        shutil.copy2(code / name, CODE / name)
    sys.path.insert(0, str(CODE))
    import torch
    got = {'python': sys.version.split()[0], 'torch': torch.__version__}
    for package in ('transformers', 'peft', 'compressed-tensors', 'accelerate', 'safetensors'):
        got[package.replace('-', '_')] = metadata.version(package)
    RECORD['versions'] = got
    say('versions ' + ' '.join(f'{k}={v}' for k, v in got.items()))
    CHECKS['install'] = True
    return True


def nvidia_smi() -> list[dict]:
    """The visible cards by nvidia-smi; none when the command is missing or fails."""
    try:
        done = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used',
                               '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        say(f'nvidia-smi did not run: {type(exc).__name__}: {exc}')
        return []
    cards = []
    for line in done.stdout.splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) == 4 and parts[0].isdigit():
            cards.append({'index': int(parts[0]), 'name': parts[1], 'total_mib': float(parts[2]),
                          'used_mib': float(parts[3])})
    return cards


def check_cards() -> bool:
    cards = nvidia_smi()
    RECORD['cards'] = cards
    for card in cards:
        say(f'card {card["index"]} {card["name"]} total_gib={card["total_mib"] / 1024:.1f} '
            f'used_gib={card["used_mib"] / 1024:.1f}')
    CHECKS['cards'] = bool(cards)
    if not cards:
        REASONS['cards'] = 'no card visible'
    say(f'cards={len(cards)} {"ok" if cards else "FAIL: no further stage"}')
    return bool(cards)


def card_memory() -> str:
    torch = sys.modules.get('torch')
    if torch is None or not torch.cuda.is_available():
        return 'cards=none'
    return 'allocated_gib=' + ','.join(f'{torch.cuda.memory_allocated(i) / 2**30:.1f}'
                                       for i in range(torch.cuda.device_count()))


def find_model(name: str) -> Path:
    exact = MODEL_ROOT / name / '2'
    if (exact / 'config.json').exists():
        return exact
    for config in sorted(INPUT.glob(f'**/{name}/*/config.json')):
        return config.parent
    raise FileNotFoundError(f'{name} is not mounted under {INPUT}')


def weights_gb(model) -> dict[str, float]:
    sizes: dict[str, float] = {}
    for p in model.parameters():
        sizes[str(p.dtype)] = sizes.get(str(p.dtype), 0.0) + p.numel() * p.element_size() / 2**30
    return {k: round(v, 2) for k, v in sorted(sizes.items())}


def load(tl, run: dict, expected: dict):
    model_dir = find_model(run['model'])
    template, tokenizer = (file_sha256(model_dir / n) if (model_dir / n).exists() else 'missing'
                           for n in ('chat_template.jinja', 'tokenizer.json'))
    RECORD['hashes'] = {'chat_template': template, 'tokenizer': tokenizer,
                        'chat_template_public': template == expected.get('chat_template_sha256'),
                        'tokenizer_public': tokenizer == expected.get('tokenizer_sha256')}
    began = time.time()
    model = tl.load_base(model_dir, run['device'], max_memory_gb=run.get('max_memory_gb', tl.MAX_MEMORY_GB))
    seconds, sizes = time.time() - began, weights_gb(model)
    placed: dict[str, int] = {}
    for card in getattr(model, 'hf_device_map', {}).values():
        placed[str(card)] = placed.get(str(card), 0) + 1
    RECORD['load'] = {'dir': str(model_dir), 'seconds': round(seconds, 1), 'weights_gb': sizes,
                      'modules_per_device': placed, 'memory': card_memory()}
    say(f'load {run["model"]} seconds={seconds:.0f} weights_gb={sizes} modules_per_device={placed} {card_memory()}')
    say(f'chat_template public={RECORD["hashes"]["chat_template_public"]} '
        f'tokenizer public={RECORD["hashes"]["tokenizer_public"]}')
    if run.get('offload_table'):
        import torch
        moved = tl.offload_unused(model, 'cuda:1' if torch.cuda.device_count() > 1 else 'cpu')
        RECORD['load']['moved'] = moved
        say(f'offload device={moved["device"]} total_gib={moved["total_gib"]} moved_gib={moved["moved_gib"]}'
            f'{" " + moved["note"] if "note" in moved else ""} {card_memory()}')
    CHECKS['load'] = True
    return model, model_dir


def targets(tl, model, model_dir: Path, run: dict):
    """The modules of cmd_train, refused when they differ from config.json; the adapter attached with the seed."""
    import torch
    names = tl.target_modules(model, model.config.get_text_config())
    differences = tl.shape_differences(model, names, json.loads((model_dir / 'config.json').read_text()))
    if differences:
        CHECKS['targets'] = False
        REASONS['targets'] = f'{len(differences)} differences between the modules and the config'
        say(f'targets FAIL: {" | ".join(differences[:5])}')
        return None
    shapes = tl.module_shapes_of(model, names)
    # LoRA A starts random, so the seed has to reach torch before attach for two runs to start alike.
    torch.manual_seed(run.get('seed', 0))
    peft_model = tl.attach(model, names, run['rank'], run['alpha'])
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    RECORD['targets'] = {'modules': len(names), 'trainable': trainable}
    say(f'targets modules={len(names)} trainable={trainable} rank={run["rank"]} alpha={run["alpha"]} '
        f'{card_memory()}')
    CHECKS['targets'] = True
    return peft_model, shapes


def measure_length(tl, peft_model, windows: list[dict], length: int, chunk: int) -> dict:
    """One row of tl.measure, or the length with its error; an out-of-memory error frees the cache after the except
    clause has dropped the traceback."""
    error = None
    try:
        return tl.measure(peft_model, windows, [length], chunk)[0]
    except Exception as exc:
        error = {'length': length, 'error': f'{type(exc).__name__}: {str(exc)[:300]}'}
        traceback.print_exc()
    free_cuda()
    return error


def measure(tl, peft_model, windows: list[dict], run: dict) -> None:
    chunk = run.get('chunk') or tl.DEFAULTS['chunk']
    rows = RECORD['measure'] = []
    for length in run['measure_lengths']:
        row = measure_length(tl, peft_model, windows, int(length), chunk)
        rows.append(row)
        if 'error' in row:
            say(f'measure length={length} ERROR {row["error"]} {card_memory()}')
        else:
            say(f'measure length={length} seconds={row["seconds"]} tokens_per_s={row["tokens_per_s"]} '
                f'peak_gb={row["peak_gb"]} peak_gb_cards={row.get("peak_gb_cards", [row["peak_gb"]])} '
                f'cut={row.get("cut")} labelled={row.get("labelled")} {card_memory()}')
        keep_outputs()
    failed = [f'length {r["length"]}: {r["error"].split(":")[0]}' for r in rows if 'error' in r]
    if failed:
        REASONS['measure'] = '; '.join(failed)
    CHECKS['measure'] = bool(rows) and not failed


def planned_steps(tl, windows: list[dict], settings: dict) -> int:
    """The length of tl.train's plan, from the same crop and filter."""
    s = {**tl.DEFAULTS, **settings}
    if s['crop']:
        windows = [w for w in (tl.crop_window(w, int(s['crop'])) for w in windows) if w]
    windows = [w for w in windows if len(tl.label_positions(w['spans'], len(w['input_ids']))[1])]
    return len(tl.plan_steps(windows, s))


def keep_checkpoint() -> None:
    """The newest checkpoint as /kaggle/working/checkpoint, one at a time: the copy is renamed into place, and the
    previous one is renamed aside first, so a cut at any moment leaves one whole copy. Never raises."""
    try:
        found = sorted((RUN / 'checkpoints').glob('step-*'), key=lambda p: int(p.name.split('-')[1]))
        if not found or RECORD.get('checkpoint', {}).get('step') == int(found[-1].name.split('-')[1]):
            return
        newest = found[-1]
        fresh, kept, old = WORKING / 'checkpoint.new', WORKING / 'checkpoint', WORKING / 'checkpoint.old'
        for leftover in (fresh, old):
            shutil.rmtree(leftover, ignore_errors=True)
        shutil.copytree(newest, fresh)
        if kept.exists():
            os.rename(kept, old)
        os.rename(fresh, kept)
        shutil.rmtree(old, ignore_errors=True)
        RECORD['checkpoint'] = {'step': int(newest.name.split('-')[1])}
        say(f'checkpoint step {RECORD["checkpoint"]["step"]} kept in {kept}')
    except OSError as exc:
        say(f'checkpoint not kept: {exc}')


def train_guard(planned: int, deadline: float):
    """on_step for tl.train: keep the step log and the newest checkpoint, print the step, and stop before a step that
    would end past DEADLINE, judged by the time of the step just done. The last step always ends the plan itself."""

    def on_step(row: dict) -> bool:
        keep_checkpoint()
        keep_outputs()
        say(f'step {row["step"]}/{planned} loss={row["loss"]:.4f} tokens={row["tokens"]} labelled={row["labelled"]} '
            f'seconds={row["seconds"]:.1f} peak_gb={row["peak_gb"]} '
            f'peak_gb_cards={row.get("peak_gb_cards", [row["peak_gb"]])} {card_memory()}')
        return row['step'] < planned and time.time() + row['seconds'] > deadline

    return on_step


def run_training(tl, peft_model, windows: list[dict], shapes: dict, run: dict) -> None:
    settings = {**{k: run[k] for k in TRAIN_KEYS if k in run}, 'base_name': run['base_name'],
                'time_limit_hours': None}
    planned = planned_steps(tl, windows, settings)
    began = time.time()
    deadline = min(began + run['train_minutes'] * 60, T_START + run['session_minutes'] * 60)
    CHECKS['train'] = False
    say(f'train windows={len(windows)} planned_steps={planned} train_minutes={run["train_minutes"]} '
        f'settings={settings}')
    try:
        RECORD['train'] = tl.train(peft_model, windows, settings, RUN, shapes, on_step=train_guard(planned, deadline))
    except BaseException:
        # What the steps so far trained is exported by the next stage; the partial gradients only take memory.
        peft_model.zero_grad(set_to_none=True)
        raise
    finally:
        keep_checkpoint()
        rows = read_jsonl(RUN / 'steps.jsonl') if (RUN / 'steps.jsonl').exists() else []
        RECORD['train_steps'] = len(rows)
        keep_outputs()
    losses = [r['loss'] for r in rows]
    if RECORD['train']['stop'] == 'hook':
        REASONS['train'] = f'time guard stopped it after {len(rows)} of {planned} steps'
    if losses:
        RECORD['train_loss'] = {'first': losses[0], 'last': losses[-1]}
    say(f'train stop={RECORD["train"]["stop"]} steps={len(rows)}/{planned} '
        f'loss first={losses[0] if losses else None} last={losses[-1] if losses else None}'
        f'{" " + REASONS["train"] if "train" in REASONS else ""} {card_memory()}')
    CHECKS['train'] = RECORD['train']['stop'] == 'plan' and bool(losses) and all(math.isfinite(x) for x in losses)


def export(tl, peft_model, shapes: dict, run: dict, sample: dict) -> None:
    """The checked export, compared with the organizers' sample, copied to /kaggle/working/adapter; then the trained
    weights are rounded to the exported values, so the canary and the held-out loss measure the export."""
    stats = tl.checked_export(peft_model, ADAPTER, run['base_name'], run['rank'], run['alpha'], shapes)
    RECORD['export'] = stats
    kept = WORKING / 'adapter'
    kept.mkdir(parents=True, exist_ok=True)
    for name in ('adapter_config.json', 'adapter_model.safetensors'):
        shutil.copy2(ADAPTER / name, kept / name)
    for name in ('adapter_keys.json', 'module_shapes.json'):
        shutil.copy2(ADAPTER / name, WORKING / name)
    trainable = RECORD.get('targets', {}).get('trainable')
    CHECKS['export'] = stats['parameters'] == trainable
    say(f'export tensors={stats["tensors"]} parameters={stats["parameters"]} bytes={stats["bytes"]} '
        f'sha256={stats["sha256"]} {"ok" if CHECKS["export"] else "FAIL"}')
    problems = tl.adapter_problems(ADAPTER, shapes, sample)
    RECORD['problems'] = problems
    CHECKS['compare'] = not problems
    if problems:
        REASONS['compare'] = f'{len(problems)} problems against the sample'
    say('compare problems=0 ok' if not problems else f'compare problems={len(problems)}: ' + ' | '.join(problems[:3]))
    tl.round_adapter(peft_model)


def canary(tl, peft_model, prompts: list[dict]) -> None:
    """canary_peft.json as train_lora.py canary writes it, with r and lora_alpha of the exported config, which
    adapter_gate.py g3 holds against the served adapter."""
    config = json.loads((WORKING / 'adapter' / 'adapter_config.json').read_text())
    settings = {'r': config.get('r'), 'lora_alpha': config.get('lora_alpha')}
    rows = [{**row, **settings} for row in tl.canary(peft_model, prompts)]
    (WORKING / 'canary_peft.json').write_text(json.dumps(rows, indent=1) + '\n')
    for r in rows:
        say(f'canary {r["name"]} tokens={r.get("tokens")} base_top1={r["base"]["ids"][0]} '
            f'adapter_top1={r["adapter"]["ids"][0]} shift_max={r["shift_max"]:.4f}')
    CHECKS['canary'] = bool(rows) and len(rows) == len(prompts)


def heldout(tl, peft_model, windows: list[dict], run: dict) -> None:
    crop = run.get('crop')
    cropped = [w for w in (tl.crop_window(w, int(crop)) for w in windows) if w] if crop else windows
    result = tl.heldout_loss(peft_model, cropped, run.get('chunk') or tl.DEFAULTS['chunk'])
    RECORD['heldout'] = {**result, 'windows': len(cropped)}
    say(f'heldout base={result["base"]:.4f} adapter={result["adapter"]:.4f} windows={len(cropped)} {card_memory()}')
    CHECKS['heldout'] = math.isfinite(result['base']) and math.isfinite(result['adapter'])


def setup() -> dict:
    run_dir = find_dataset(RUN_DATASET)
    run = read_run(run_dir)
    ctx = {'run': run, 'run_dir': run_dir, 'train': read_jsonl(run_dir / 'train.jsonl'),
           'prompts': read_jsonl(run_dir / 'canary.jsonl'),
           'heldout': read_jsonl(run_dir / 'heldout.jsonl') if (run_dir / 'heldout.jsonl').exists() else None,
           'expected': json.loads((run_dir / 'expected.json').read_text()),
           'sample': json.loads((run_dir / 'sample_adapter_config.json').read_text())}
    say(f'windows train={len(ctx["train"])} heldout={len(ctx["heldout"] or [])} canary={len(ctx["prompts"])}')
    return ctx


def session(ctx: dict) -> None:
    run = ctx['run']
    if not stage(ctx, 'install', install, run):
        return
    if not stage(ctx, 'cards', check_cards):
        return
    tl = stage(ctx, 'load', importlib.import_module, 'train_lora')
    loaded = stage(ctx, 'load', load, tl, run, ctx['expected']) if tl else None
    if loaded is None:
        return
    model, model_dir = loaded
    attached = stage(ctx, 'targets', targets, tl, model, model_dir, run)
    if attached is None:
        return
    peft_model, shapes = attached
    stage(ctx, 'measure', measure, tl, peft_model, ctx['train'], run)
    if run['mode'] == 'train':
        stage(ctx, 'train', run_training, tl, peft_model, ctx['train'], shapes, run)
    stage(ctx, 'export', export, tl, peft_model, shapes, run, ctx['sample'])
    stage(ctx, 'canary', canary, tl, peft_model, ctx['prompts'])
    if ctx['heldout'] is not None:
        stage(ctx, 'heldout', heldout, tl, peft_model, ctx['heldout'], run)


def finish(ctx: dict | None) -> None:
    """Mark every stage the run expected and never reached, record, and print the verdict line."""
    if ctx is not None and CHECKS.get('run_file'):
        expected = ['install', 'cards', *MODEL_STAGES]
        if ctx['run']['mode'] == 'train':
            expected.insert(expected.index('export'), 'train')
        if ctx['heldout'] is not None:
            expected.append('heldout')
        for name in expected:
            if name not in CHECKS:
                CHECKS[name] = False
                REASONS.setdefault(name, 'did not run')
    RECORD['verdict'] = verdict_line(CHECKS)
    keep_outputs(finished=True)
    say(f'{RECORD["verdict"]} minutes={minutes():.1f} {card_memory()}')


def main() -> int:
    global T_START
    T_START = time.time()
    WORKING.mkdir(parents=True, exist_ok=True)
    ctx = None
    try:
        ctx = guarded('run_file', setup)
        if ctx is not None:
            session(ctx)
    except Refused:
        return 1
    finally:
        finish(ctx)
    return 0


if __name__ == '__main__':
    sys.exit(main())
