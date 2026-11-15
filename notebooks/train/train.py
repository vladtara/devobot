"""Kaggle rehearsal of the trainer on a free CPU (amendment A8): load the served E2B weights dequantized, put the
text model in float32, attach a rank 16 adapter, train STEPS steps on one window, export, check the export, run the
canary and the held-out loss, reload the export with PEFT, run the PEFT tests, and delete the weights.

Inputs (attached to the kernel):
  code dataset    /kaggle/input/datasets/<owner>/devobot-train-code  (train_lora.py, adapter_probe.py,
                  test_train_lora.py, train_requirements.txt, windows.jsonl, canary.jsonl,
                  sample_adapter_config.json, expected.json)
  model weights   /kaggle/input/models/google/gemma-4/other/<model>/2

The windows are validation text, so the adapter and the checkpoints are written under /tmp, never under
/kaggle/working, and deleted at the end; the output holds only configs, key lists, hashes and numbers. Every step
prints one or more lines prefixed 'rehearsal:', and a failed step is printed and the verdict line still comes.
rehearsal.json and steps.jsonl are written to /kaggle/working after every stage and step, so a cut kernel leaves them.
"""

import ctypes
import gc
import hashlib
import importlib
import importlib.util
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

WORKING = Path('/kaggle/working')
CODE = WORKING / 'code'
MODEL_FILES = WORKING / 'model_files'
SCRATCH = Path('/tmp/rehearsal')
ADAPTER = SCRATCH / 'adapter'
RUN = SCRATCH / 'run'
MODEL_ROOT = Path('/kaggle/input/models/google/gemma-4/other')
# The first mounted model is used, with its crop. E4B is not listed: with its text model in float32 its weights
# alone take 23.4 GiB, past MEMORY_CEILING_GB.
MODELS = {'gemma-4-e2b-it-qat-w4a16-ct': 128}
CODE_FILES = ('train_lora.py', 'adapter_probe.py', 'test_train_lora.py', 'train_requirements.txt')
STEPS = 10
LR = 1e-3
LOSS_CHECK_TOKENS = 256
LOSS_TOLERANCE = 1e-3
LOSS_RATIO = 0.8
# Both sides hold the same bf16-rounded adapter in float32, so only float32 noise is left.
RELOAD_TOLERANCE = 1e-3
HELDOUT = 2
SAVE_EVERY = 5
SEED = 0
# The first request (2,310 tokens) would cost two forward passes of about nine times the loss check's each.
CANARY_TOKENS = 256
# Training stops before a step that would end past this share of the run; the later stages still run.
TRAIN_SHARE_MINUTES = 30
MEMORY_CEILING_GB = 24
PYTEST_PIN = 'pytest==9.2.0'

CHECKS: dict[str, bool] = {}
REASONS: dict[str, str] = {}
RECORD: dict = {}


def say(text: str) -> None:
    print(f'rehearsal: {text}', flush=True)


def keep_outputs(finished: bool = False) -> None:
    """rehearsal.json and steps.jsonl in the working folder, which Kaggle keeps when it cancels a kernel. Never
    raises: losing a copy must not stop the rehearsal."""
    try:
        RECORD['checks'] = dict(CHECKS)
        RECORD['finished'] = finished
        (WORKING / 'rehearsal.json').write_text(json.dumps(RECORD, indent=1, default=str) + '\n')
        if (RUN / 'steps.jsonl').exists():
            shutil.copy2(RUN / 'steps.jsonl', WORKING / 'steps.jsonl')
    except OSError as exc:
        say(f'outputs not kept: {exc}')


def guarded(name: str, fn, *args):
    """Run one step; an exception is printed, marks the check failed, and returns None."""
    try:
        return fn(*args)
    except Exception as exc:
        CHECKS[name] = False
        say(f'{name} ERROR {type(exc).__name__}: {str(exc)[:300]}')
        traceback.print_exc()
        return None
    finally:
        keep_outputs()


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float('nan')


def loss_trend(losses: list[float]) -> tuple[float, float, float, bool]:
    """Means of the first four and the last five steps, their ratio, and whether the run passes the rule of STEPS
    finite losses with the late mean below LOSS_RATIO times the early one."""
    first, last = mean(losses[:4]), mean(losses[-5:])
    ratio = last / first if first else float('nan')
    ok = len(losses) == STEPS and all(math.isfinite(x) for x in losses) and ratio < LOSS_RATIO
    return first, last, ratio, ok


def pytest_ok(returncode: int, summary: str) -> bool:
    """Every test passed and none skipped: here PEFT is installed, so a skip means the PEFT test did not run."""
    return returncode == 0 and 'passed' in summary and 'skipped' not in summary and 'failed' not in summary


def verdict_line(checks: dict[str, bool], reasons: dict[str, str] | None = None) -> str:
    reasons = REASONS if reasons is None else reasons
    failed = [f'{name} ({reasons[name]})' if name in reasons else name for name, ok in checks.items() if not ok]
    return 'verdict PASS' if checks and not failed else 'verdict FAIL ' + ' '.join(failed or ['nothing ran'])


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rss_gb() -> float:
    pages = int(Path('/proc/self/statm').read_text().split()[1])
    return pages * os.sysconf('SC_PAGE_SIZE') / 2**30


def memory() -> str:
    """Resident and peak memory, for the end of every stage's line."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    return f'rss_gb={rss_gb():.1f} peak_gb={peak:.1f}'


def free_memory() -> None:
    """Collect, then hand freed heap pages back to the system, so the next load starts from a low resident size."""
    gc.collect()
    try:
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except (OSError, AttributeError):
        pass


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def find_dataset() -> Path:
    found = [*sorted(Path('/kaggle/input/datasets').glob('*/devobot-train-code')),
             *sorted(Path('/kaggle/input').glob('devobot-train-code'))]
    assert found, 'dataset devobot-train-code is not attached'
    return found[0]


def find_model() -> tuple[str, Path]:
    for name in MODELS:
        exact = MODEL_ROOT / name / '2'
        if (exact / 'config.json').exists():
            return name, exact
        for config in sorted(Path('/kaggle/input').glob(f'**/{name}/*/config.json')):
            return name, config.parent
    raise FileNotFoundError(f'none of {list(MODELS)} is mounted under /kaggle/input')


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


def install(data: Path) -> None:
    packages = ['-r', str(data / 'train_requirements.txt')]
    if importlib.util.find_spec('pytest') is None:
        packages.append(PYTEST_PIN)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *packages], check=True)
    drop_torchao()
    CODE.mkdir(parents=True, exist_ok=True)
    for name in CODE_FILES:
        shutil.copy2(data / name, CODE / name)
    sys.path.insert(0, str(CODE))


def versions() -> None:
    import torch
    got = {'python': sys.version.split()[0], 'torch': torch.__version__}
    for package in ('transformers', 'peft', 'compressed-tensors', 'accelerate', 'safetensors'):
        got[package.replace('-', '_')] = metadata.version(package)
    RECORD['versions'] = got
    say('versions ' + ' '.join(f'{k}={v}' for k, v in got.items()))


def model_files(model_dir: Path, expected: dict) -> None:
    files = sorted(p for p in model_dir.rglob('*') if p.is_file())
    say(f'model dir={model_dir} files={len(files)}')
    for p in files:
        print(f'  {p.relative_to(model_dir)} {p.stat().st_size}')
    template, tokenizer, config = (sha256(model_dir / name) if (model_dir / name).exists() else 'missing'
                                   for name in ('chat_template.jinja', 'tokenizer.json', 'config.json'))
    want_t, want_k = expected['chat_template_sha256'], expected['tokenizer_sha256']
    say(f'chat_template sha256={template} public={want_t[:8]}... {"equal" if template == want_t else "differs"}; '
        f'tokenizer sha256={tokenizer} {"equal" if tokenizer == want_k else "differs"}; config sha256={config}')
    RECORD['hashes'] = {'chat_template': template, 'tokenizer': tokenizer, 'config': config}
    MODEL_FILES.mkdir(parents=True, exist_ok=True)
    for p in files:
        if p.suffix != '.safetensors' and p.stat().st_size < 100 * 2**20:
            shutil.copy2(p, MODEL_FILES / p.name)


def load_cpu(tl, model_dir: Path):
    """The served weights dequantized in bf16, then the text model in float32: a bf16 backward pass on a CPU is
    about 100 times slower."""
    model = tl.load_base(model_dir, 'cpu')
    tl.upcast_for_cpu(model)
    # The bf16 copies the cast replaced can stay resident until the heap is trimmed, and the reload's memory
    # check reads the resident size after the first load.
    free_memory()
    return model


def weights_gb(model) -> dict[str, float]:
    sizes: dict[str, float] = {}
    for p in model.parameters():
        sizes[str(p.dtype)] = sizes.get(str(p.dtype), 0.0) + p.numel() * p.element_size() / 2**30
    return {k: round(v, 2) for k, v in sorted(sizes.items())}


def load(tl, model_dir: Path):
    began = time.time()
    model = load_cpu(tl, model_dir)
    packed = sum('weight_packed' in n for n, _ in model.named_parameters())
    seconds, rss, sizes = time.time() - began, rss_gb(), weights_gb(model)
    RECORD['load'] = {'seconds': round(seconds, 1), 'rss_gb': round(rss, 2), 'weights_gb': sizes}
    say(f'load seconds={seconds:.0f} packed_left={packed} weights_gb={sizes} {memory()}')
    CHECKS['load'] = packed == 0
    return model


def targets(tl, model, expected: dict):
    import torch
    names = tl.target_modules(model, model.config.get_text_config())
    shapes = tl.module_shapes_of(model, names)
    # LoRA A starts random; seeding first makes two rehearsals start from the same adapter.
    torch.manual_seed(SEED)
    peft_model = tl.attach(model, names, rank=16, alpha=16)
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    ok = len(names) == expected['modules'] and trainable == expected['trainable']
    RECORD['targets'] = {'modules': len(names), 'trainable': trainable}
    say(f'targets modules={len(names)} trainable={trainable} expected={expected["modules"]}/{expected["trainable"]} '
        f'{"ok" if ok else "FAIL"} {memory()}')
    CHECKS['targets'] = ok
    return peft_model, shapes


def loss_check(tl, peft_model, windows: list[dict]) -> None:
    import torch
    cropped = tl.crop_window(windows[0], LOSS_CHECK_TOKENS)
    ids = torch.tensor(cropped['input_ids'])
    _, targets_ = tl.label_positions(cropped['spans'], len(ids))
    labels = torch.full_like(ids, -100)
    labels[targets_] = ids[targets_]
    peft_model.eval()
    head = peft_model.get_base_model().lm_head
    with torch.no_grad():
        total, count = tl.window_loss(peft_model, ids, cropped['spans'])
        chunked = (total / count).item()
        model = peft_model(input_ids=ids[None], labels=labels[None]).loss.item()
        model_bf16 = None
        if head.weight.dtype == torch.bfloat16:
            # In bf16 the model's own soft cap alone moves a loss on the real vocabulary by 1e-3 to 1e-2, so the
            # reference takes float32 logits from lm_head and caps them in float32, as chunked_loss does.
            model_bf16 = model
            hook = head.register_forward_hook(lambda module, args, out: out.float())
            try:
                model = peft_model(input_ids=ids[None], labels=labels[None]).loss.item()
            finally:
                hook.remove()
    diff = abs(chunked - model)
    RECORD['loss_check'] = {'chunked': chunked, 'model': model, 'model_bf16': model_bf16, 'labelled': count,
                            'head_dtype': str(head.weight.dtype)}
    CHECKS['loss_check'] = diff < LOSS_TOLERANCE
    say(f'loss check chunked={chunked:.6f} model={model:.6f} diff={diff:.2e} model_bf16={model_bf16} '
        f'head={head.weight.dtype} labelled={count} {"ok" if CHECKS["loss_check"] else "FAIL"} {memory()}')


def pick_window(tl, windows: list[dict], crop: int) -> dict:
    """The training window with the most labelled tokens in its last CROP tokens. Every step repeats it, so a
    working trainer's loss falls and the loss rule reads FAIL for one whose loss does not."""
    cropped = [w for w in (tl.crop_window(w, crop) for w in windows) if w]
    assert cropped, f'none of the {len(windows)} training windows has a label in its last {crop} tokens'
    return max(cropped, key=lambda w: w['labelled'])


def time_guard(began: float):
    """on_step for tl.train: keep the step log, print the step, and stop before a step that would end past
    TRAIN_SHARE_MINUTES, judged by the time of the step just done. The last step always ends the plan itself."""

    def on_step(row: dict) -> bool:
        keep_outputs()
        say(f'step {row["step"]}/{STEPS} loss={row["loss"]:.4f} tokens={row["tokens"]} labelled={row["labelled"]} '
            f'seconds={row["seconds"]:.1f} {memory()}')
        return row['step'] < STEPS and time.time() - began + row['seconds'] > TRAIN_SHARE_MINUTES * 60

    return on_step


def run_training(tl, peft_model, windows: list[dict], crop: int) -> None:
    window = pick_window(tl, windows, crop)
    settings = {'steps': STEPS, 'epochs': STEPS, 'accum': 1, 'lr': LR, 'crop': crop, 'warmup': 0.0,
                'time_limit_hours': None, 'save_every': SAVE_EVERY, 'seed': SEED}
    CHECKS['train'] = False
    say(f'train window tokens={window["tokens"]} labelled={window["labelled"]} steps={STEPS} '
        f'share_minutes={TRAIN_SHARE_MINUTES}')
    try:
        RECORD['train'] = tl.train(peft_model, [window], settings, RUN, on_step=time_guard(time.time()))
    finally:
        keep_outputs()
    rows = read_jsonl(RUN / 'steps.jsonl') if (RUN / 'steps.jsonl').exists() else []
    kept = sorted(p.name for p in (RUN / 'checkpoints').glob('step-*'))
    first, last, ratio, ok = loss_trend([r['loss'] for r in rows])
    if RECORD['train'].get('stop') == 'hook':
        REASONS['train'] = f'time guard stopped it after {len(rows)} of {STEPS} steps'
    RECORD['checkpoints_kept'] = kept
    say(f'loss first4={first:.4f} last5={last:.4f} ratio={ratio:.3f} {"ok" if ok else "FAIL"} checkpoints={kept}'
        f'{" " + REASONS["train"] if "train" in REASONS else ""} {memory()}')
    CHECKS['train'] = ok


def export(tl, peft_model, model_name: str, shapes: dict, sample: dict, expected: dict) -> None:
    stats = tl.export_adapter(peft_model, ADAPTER, f'google/{model_name}', 16, 16)
    RECORD['export'] = stats
    trainable = RECORD.get('targets', {}).get('trainable')
    CHECKS['export'] = stats['tensors'] == expected['tensors'] and stats['parameters'] == trainable
    say(f'export tensors={stats["tensors"]} parameters={stats["parameters"]} bytes={stats["bytes"]} '
        f'sha256={stats["sha256"]} {"ok" if CHECKS["export"] else "FAIL"} {memory()}')
    kept = WORKING / 'adapter'
    kept.mkdir(parents=True, exist_ok=True)
    for name in ('adapter_config.json', 'adapter_keys.json', 'module_shapes.json'):
        shutil.copy2(ADAPTER / name, kept / name)
    shutil.copy2(ADAPTER / 'adapter_keys.json', WORKING / 'adapter_keys.json')
    problems = tl.adapter_problems(ADAPTER, shapes, sample)
    RECORD['problems'] = problems
    CHECKS['compare'] = not problems
    say(('compare problems=0 ok' if not problems else f'compare problems={len(problems)}: '
         + ' | '.join(problems[:3])) + f' {memory()}')


def reload_reference(tl, peft_model, windows: list[dict], crop: int) -> dict:
    """The trained model's last log-probabilities before it is freed: as trained, and with its adapter rounded to the
    bf16 values the export holds. The rounding stays, as this is the model's last use."""
    ids = tl.crop_window(windows[0], crop)['input_ids']
    trained = tl.last_logprobs(peft_model, ids)
    tl.round_adapter(peft_model)
    rounded = tl.last_logprobs(peft_model, ids)
    rounding = (trained - rounded).abs().max().item()
    say(f'reload reference tokens={len(ids)} rounding_diff={rounding:.5f} {memory()}')
    return {'ids': ids, 'rounded': rounded, 'rounding': rounding}


def reload(tl, model_dir: Path, reference: dict) -> None:
    """The export reloaded by PEFT on a second base, loaded only once the trained model is freed."""
    free_memory()
    freed, base = rss_gb(), RECORD['load']['rss_gb']
    say(f'reload trained model freed {memory()}')
    assert freed + base < MEMORY_CEILING_GB, (f'{freed:.1f} GiB still resident after freeing the trained model; a '
                                              f'second base of {base} GiB would pass {MEMORY_CEILING_GB} GiB')
    theirs = tl.reloaded_logprobs(ADAPTER, lambda: load_cpu(tl, model_dir), reference['ids'])
    diff = (reference['rounded'] - theirs).abs().max().item()
    RECORD['reload'] = {'max_logprob_diff': diff, 'rounding_diff': reference['rounding'],
                        'tokens': len(reference['ids']), 'rss_gb_freed': round(freed, 2)}
    CHECKS['reload'] = diff < RELOAD_TOLERANCE
    say(f'reload max_logprob_diff={diff:.2e} tolerance={RELOAD_TOLERANCE} tokens={len(reference["ids"])} '
        f'{"ok" if CHECKS["reload"] else "FAIL"} {memory()}')
    free_memory()


def canary(tl, peft_model, prompts: list[dict]) -> None:
    kept = [p for p in prompts if len(p['input_ids']) <= CANARY_TOKENS]
    RECORD['canary_skipped'] = [p.get('name') for p in prompts if len(p['input_ids']) > CANARY_TOKENS]
    rows = tl.canary(peft_model, kept)
    (WORKING / 'canary_peft.json').write_text(json.dumps(rows, indent=1) + '\n')
    for r in rows:
        say(f'canary {r["name"]} base_top1={r["base"]["ids"][0]} adapter_top1={r["adapter"]["ids"][0]} '
            f'shift_max={r["shift_max"]:.4f}')
    say(f'canary prompts={len(rows)} skipped={RECORD["canary_skipped"]} (over {CANARY_TOKENS} tokens) {memory()}')
    CHECKS['canary'] = bool(kept) and len(rows) == len(kept)


def heldout(tl, peft_model, windows: list[dict], crop: int) -> None:
    cropped = [w for w in (tl.crop_window(w, crop) for w in windows) if w]
    result = tl.heldout_loss(peft_model, cropped)
    RECORD['heldout'] = {**result, 'windows': len(cropped)}
    say(f'heldout base={result["base"]:.4f} adapter={result["adapter"]:.4f} windows={len(cropped)} {memory()}')
    CHECKS['heldout'] = math.isfinite(result['base']) and math.isfinite(result['adapter'])


def run_pytest() -> None:
    done = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'test_train_lora.py'],
                          cwd=CODE, capture_output=True, text=True)
    print(done.stdout[-4000:], done.stderr[-2000:])
    lines = [line for line in done.stdout.splitlines() if line.strip()]
    summary = lines[-1] if lines else f'no output, exit {done.returncode}'
    RECORD['pytest'] = summary
    CHECKS['pytest'] = pytest_ok(done.returncode, summary)
    say(f'pytest {summary} {memory()}')


def delete_weights() -> None:
    shutil.rmtree(SCRATCH, ignore_errors=True)
    left = sorted(str(p) for p in WORKING.rglob('*.safetensors')) + ([str(SCRATCH)] if SCRATCH.exists() else [])
    CHECKS['delete'] = not left
    say('weights deleted' if not left else f'weights left: {left[:3]}')


def split_windows(windows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Training windows and the last HELDOUT ones; the steps after setup take both sets as given."""
    assert len(windows) > HELDOUT, f'windows.jsonl holds {len(windows)} windows, more than {HELDOUT} are needed'
    return windows[:-HELDOUT], windows[-HELDOUT:]


def setup() -> dict:
    data = find_dataset()
    install(data)
    model_name, model_dir = find_model()
    windows = read_jsonl(data / 'windows.jsonl')
    train, held = split_windows(windows)
    ctx = {'data': data, 'model_name': model_name, 'model_dir': model_dir, 'crop': MODELS[model_name],
           'windows': windows, 'train': train, 'held': held,
           'expected': json.loads((data / 'expected.json').read_text()),
           'sample': json.loads((data / 'sample_adapter_config.json').read_text()),
           'prompts': read_jsonl(data / 'canary.jsonl')}
    RECORD['model'] = {'name': model_name, 'dir': str(model_dir), 'crop': ctx['crop']}
    say(f'windows train={len(ctx["train"])} heldout={len(ctx["held"])} crop={ctx["crop"]} model={model_name}')
    return ctx


def rehearse(ctx: dict) -> None:
    guarded('versions', versions)
    guarded('model_files', model_files, ctx['model_dir'], ctx['expected'])
    tl = guarded('load', importlib.import_module, 'train_lora')
    model = guarded('load', load, tl, ctx['model_dir']) if tl else None
    attached = guarded('targets', targets, tl, model, ctx['expected']) if model is not None else None
    if attached is None:
        return
    peft_model, shapes = attached
    crop = ctx['crop']
    guarded('loss_check', loss_check, tl, peft_model, ctx['windows'])
    guarded('train', run_training, tl, peft_model, ctx['train'], crop)
    guarded('export', export, tl, peft_model, ctx['model_name'], shapes, ctx['sample'], ctx['expected'])
    guarded('canary', canary, tl, peft_model, ctx['prompts'])
    guarded('heldout', heldout, tl, peft_model, ctx['held'], crop)
    # The reload loads a second base, so it runs last and only after every reference to the trained model is gone:
    # two float32 text models do not fit in memory.
    reference = None
    if (ADAPTER / 'adapter_model.safetensors').exists():
        reference = guarded('reload', reload_reference, tl, peft_model, ctx['windows'], crop)
    del model, attached, peft_model
    if reference is not None:
        guarded('reload', reload, tl, ctx['model_dir'], reference)


def main() -> None:
    ctx = guarded('setup', setup)
    if ctx:
        rehearse(ctx)
        guarded('pytest', run_pytest)
    guarded('delete', delete_weights)
    for name in ('load', 'targets', 'loss_check', 'train', 'export', 'compare', 'reload', 'canary', 'heldout',
                 'pytest'):
        CHECKS.setdefault(name, False)
    RECORD['reasons'] = REASONS
    RECORD['verdict'] = verdict_line(CHECKS)
    keep_outputs(finished=True)
    say(f'{RECORD["verdict"]} {memory()}')


if __name__ == '__main__':
    main()
