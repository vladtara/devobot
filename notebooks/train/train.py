"""Kaggle rehearsal of the trainer on a free CPU (amendment A8): load the served E2B weights dequantized, attach a
rank 16 adapter, train 20 steps, export, check the export, run the canary and the held-out loss, reload the export
with PEFT, run the PEFT tests, and delete the weights.

Inputs (attached to the kernel):
  code dataset    /kaggle/input/datasets/<owner>/devobot-train-code  (train_lora.py, adapter_probe.py,
                  test_train_lora.py, train_requirements.txt, windows.jsonl, canary.jsonl,
                  sample_adapter_config.json, expected.json)
  model weights   /kaggle/input/models/google/gemma-4/other/<model>/2

The windows are validation text, so the adapter and the checkpoints are written under /tmp, never under
/kaggle/working, and deleted at the end; the output holds only configs, key lists, hashes and numbers. Every step
prints one or more lines prefixed 'rehearsal:', and a failed step is printed and the verdict line still comes.
"""

import gc
import hashlib
import importlib
import importlib.util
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
CODE = WORKING / 'code'
MODEL_FILES = WORKING / 'model_files'
SCRATCH = Path('/tmp/rehearsal')
ADAPTER = SCRATCH / 'adapter'
RUN = SCRATCH / 'run'
MODEL_ROOT = Path('/kaggle/input/models/google/gemma-4/other')
# The first mounted model is used; the fallback E4B trains on shorter crops to keep the CPU time alike.
MODELS = {'gemma-4-e2b-it-qat-w4a16-ct': 1024, 'gemma-4-e4b-it-qat-w4a16-ct': 512}
CODE_FILES = ('train_lora.py', 'adapter_probe.py', 'test_train_lora.py', 'train_requirements.txt')
STEPS = 20
LR = 1e-3
LOSS_CHECK_TOKENS = 256
LOSS_TOLERANCE = 1e-3
LOSS_RATIO = 0.8
RELOAD_TOLERANCE = 0.05
HELDOUT = 2
SAVE_EVERY = 5
SEED = 0
PYTEST_PIN = 'pytest==9.2.0'

CHECKS: dict[str, bool] = {}
RECORD: dict = {}


def say(text: str) -> None:
    print(f'rehearsal: {text}', flush=True)


def guarded(name: str, fn, *args):
    """Run one step; an exception is printed, marks the check failed, and returns None."""
    try:
        return fn(*args)
    except Exception as exc:
        CHECKS[name] = False
        say(f'{name} ERROR {type(exc).__name__}: {str(exc)[:300]}')
        traceback.print_exc()
        return None


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float('nan')


def loss_trend(losses: list[float]) -> tuple[float, float, float, bool]:
    """Means of steps 1 to 4 and 16 to 20, their ratio, and whether the run passes the rule of STEPS finite
    losses with the late mean below LOSS_RATIO times the early one."""
    first, last = mean(losses[:4]), mean(losses[15:20])
    ratio = last / first if first else float('nan')
    ok = len(losses) == STEPS and all(math.isfinite(x) for x in losses) and ratio < LOSS_RATIO
    return first, last, ratio, ok


def pytest_ok(returncode: int, summary: str) -> bool:
    """Every test passed and none skipped: here PEFT is installed, so a skip means the PEFT test did not run."""
    return returncode == 0 and 'passed' in summary and 'skipped' not in summary and 'failed' not in summary


def verdict_line(checks: dict[str, bool]) -> str:
    failed = [name for name, ok in checks.items() if not ok]
    return 'verdict PASS' if checks and not failed else 'verdict FAIL ' + ' '.join(failed or ['nothing ran'])


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rss_gb() -> float:
    pages = int(Path('/proc/self/statm').read_text().split()[1])
    return pages * os.sysconf('SC_PAGE_SIZE') / 2**30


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


def load(tl, model_dir: Path):
    began = time.time()
    model = tl.load_base(model_dir, 'cpu')
    packed = sum('weight_packed' in n for n, _ in model.named_parameters())
    seconds, rss = time.time() - began, rss_gb()
    RECORD['load'] = {'seconds': round(seconds, 1), 'rss_gb': round(rss, 2), 'dtype': str(model.dtype)}
    say(f'load seconds={seconds:.0f} rss_gb={rss:.1f} packed_left={packed} dtype={model.dtype}')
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
        f'{"ok" if ok else "FAIL"}')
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
    with torch.no_grad():
        total, count = tl.window_loss(peft_model, ids, cropped['spans'])
        chunked = (total / count).item()
        model_bf16 = peft_model(input_ids=ids[None], labels=labels[None]).loss.item()
        # In bf16 the model's own soft cap alone moves a loss on the real vocabulary by 1e-3 to 1e-2, so the
        # reference takes float32 logits from lm_head and caps them in float32, as chunked_loss does.
        hook = peft_model.get_base_model().lm_head.register_forward_hook(lambda module, args, out: out.float())
        try:
            model = peft_model(input_ids=ids[None], labels=labels[None]).loss.item()
        finally:
            hook.remove()
    diff = abs(chunked - model)
    RECORD['loss_check'] = {'chunked': chunked, 'model': model, 'model_bf16': model_bf16, 'labelled': count}
    CHECKS['loss_check'] = diff < LOSS_TOLERANCE
    say(f'loss check chunked={chunked:.6f} model={model:.6f} diff={diff:.2e} model_bf16={model_bf16:.6f} '
        f'labelled={count} {"ok" if CHECKS["loss_check"] else "FAIL"}')


def run_training(tl, peft_model, windows: list[dict], crop: int) -> None:
    settings = {'steps': STEPS, 'epochs': STEPS, 'accum': 1, 'lr': LR, 'crop': crop, 'warmup': 0.0,
                'time_limit_hours': 9, 'save_every': SAVE_EVERY, 'seed': SEED}
    CHECKS['train'] = False
    try:
        RECORD['train'] = tl.train(peft_model, windows, settings, RUN)
    finally:
        rows = read_jsonl(RUN / 'steps.jsonl') if (RUN / 'steps.jsonl').exists() else []
        for r in rows:
            say(f'step {r["step"]}/{STEPS} loss={r["loss"]:.4f} tokens={r["tokens"]} labelled={r["labelled"]} '
                f'seconds={r["seconds"]:.1f} rss_gb={r["peak_gb"]}')
        if (RUN / 'steps.jsonl').exists():
            shutil.copy2(RUN / 'steps.jsonl', WORKING / 'steps.jsonl')
    kept = sorted(p.name for p in (RUN / 'checkpoints').glob('step-*'))
    first, last, ratio, ok = loss_trend([r['loss'] for r in rows])
    RECORD['checkpoints_kept'] = kept
    say(f'loss first4={first:.4f} last5={last:.4f} ratio={ratio:.3f} {"ok" if ok else "FAIL"} checkpoints={kept}')
    CHECKS['train'] = ok


def export(tl, peft_model, model_name: str, shapes: dict, sample: dict, expected: dict) -> None:
    stats = tl.export_adapter(peft_model, ADAPTER, f'google/{model_name}', 16, 16)
    RECORD['export'] = stats
    trainable = RECORD.get('targets', {}).get('trainable')
    CHECKS['export'] = stats['tensors'] == expected['tensors'] and stats['parameters'] == trainable
    say(f'export tensors={stats["tensors"]} parameters={stats["parameters"]} bytes={stats["bytes"]} '
        f'sha256={stats["sha256"]} {"ok" if CHECKS["export"] else "FAIL"}')
    kept = WORKING / 'adapter'
    kept.mkdir(parents=True, exist_ok=True)
    for name in ('adapter_config.json', 'adapter_keys.json', 'module_shapes.json'):
        shutil.copy2(ADAPTER / name, kept / name)
    shutil.copy2(ADAPTER / 'adapter_keys.json', WORKING / 'adapter_keys.json')
    problems = tl.adapter_problems(ADAPTER, shapes, sample)
    RECORD['problems'] = problems
    CHECKS['compare'] = not problems
    say('compare problems=0 ok' if not problems else f'compare problems={len(problems)}: ' + ' | '.join(problems[:3]))


def reload(tl, peft_model, model_dir: Path, windows: list[dict], crop: int) -> None:
    gc.collect()
    ids = tl.crop_window(windows[0], crop)['input_ids']
    diff = tl.reload_difference(peft_model, ADAPTER, lambda: tl.load_base(model_dir, 'cpu'), ids)
    RECORD['reload'] = {'max_logprob_diff': diff, 'tokens': len(ids), 'rss_gb': round(rss_gb(), 2)}
    CHECKS['reload'] = diff < RELOAD_TOLERANCE
    say(f'reload max_logprob_diff={diff:.5f} tokens={len(ids)} {"ok" if CHECKS["reload"] else "FAIL"}')
    gc.collect()


def canary(tl, peft_model, prompts: list[dict]) -> None:
    rows = tl.canary(peft_model, prompts)
    (WORKING / 'canary_peft.json').write_text(json.dumps(rows, indent=1) + '\n')
    for r in rows:
        say(f'canary {r["name"]} base_top1={r["base"]["ids"][0]} adapter_top1={r["adapter"]["ids"][0]} '
            f'shift_max={r["shift_max"]:.4f}')
    CHECKS['canary'] = len(rows) == len(prompts)


def heldout(tl, peft_model, windows: list[dict], crop: int) -> None:
    cropped = [w for w in (tl.crop_window(w, crop) for w in windows) if w]
    result = tl.heldout_loss(peft_model, cropped)
    RECORD['heldout'] = {**result, 'windows': len(cropped)}
    say(f'heldout base={result["base"]:.4f} adapter={result["adapter"]:.4f} windows={len(cropped)}')
    CHECKS['heldout'] = math.isfinite(result['base']) and math.isfinite(result['adapter'])


def run_pytest() -> None:
    done = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'test_train_lora.py'],
                          cwd=CODE, capture_output=True, text=True)
    print(done.stdout[-4000:], done.stderr[-2000:])
    lines = [line for line in done.stdout.splitlines() if line.strip()]
    summary = lines[-1] if lines else f'no output, exit {done.returncode}'
    RECORD['pytest'] = summary
    CHECKS['pytest'] = pytest_ok(done.returncode, summary)
    say(f'pytest {summary}')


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
    # The reload holds a second dequantized model in memory, so it runs last: a kill there loses the least.
    if (ADAPTER / 'adapter_model.safetensors').exists():
        guarded('reload', reload, tl, peft_model, ctx['model_dir'], ctx['windows'], crop)


def main() -> None:
    ctx = guarded('setup', setup)
    if ctx:
        rehearse(ctx)
        guarded('pytest', run_pytest)
    guarded('delete', delete_weights)
    for name in ('load', 'targets', 'loss_check', 'train', 'export', 'compare', 'reload', 'canary', 'heldout',
                 'pytest'):
        CHECKS.setdefault(name, False)
    RECORD['checks'] = CHECKS
    RECORD['verdict'] = verdict_line(CHECKS)
    (WORKING / 'rehearsal.json').write_text(json.dumps(RECORD, indent=1, default=str) + '\n')
    say(RECORD['verdict'])


if __name__ == '__main__':
    main()
