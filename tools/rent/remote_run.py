"""The trainer on a rented GPU machine: the probe hour of gate G3 or the full run, from the upload folder that
tools/rent_gpu.py bundle builds (train_lora.py, adapter_probe.py and the data files beside this script, the model
that remote_setup.sh downloaded in ./model).

  remote_run.py probe --out DIR [--lengths 8000,16000,30000] [--warmup-tokens 1024] [--token-passes 10e6]
                      [--sessions 20] [--steps 100] [--lr 1e-4] [--crop 4096] [--time-limit-minutes M]
  remote_run.py train --out DIR [--epochs 2] [--accum 8] [--max-token-passes 15e6] [--crop N] [--save-every 200]
                      [--train-minutes T] [--time-limit-minutes M] [--eval-every N [--eval-windows M]]

probe: load the served weights dequantized on one card, check the targets against config.json, attach rank 16 alpha
16, measure a training pass at each length after one unrecorded warm-up pass, then overfit the windows of the first
sessions in a fixed number of steps (pass: the mean loss of the last 10 steps is below half the mean of the first
10), export, compare with the organizers' sample and run the canary. After the measure stage two lines tell whether
the full run fits the budget: 'rate: <length>=<tokens per second> ...' and 'projected hours for <N> token passes:
<h>'.
train: the full run with the recipe's settings, a checkpoint every --save-every steps, no step that would end past
--train-minutes; then export, compare, canary and the held-out loss with the adapter off and on. With --eval-every N,
also the held-out loss of the base before the first step and with the adapter at every Nth step and the last one,
each beside a kept checkpoint; when the lowest point is not the last step, its adapter goes to OUT/adapter_best with
its own compare and canary_peft_best.json.

Every stage prints lines prefixed 'rent:'; a failed stage is recorded, an out-of-memory error frees the cache, and the
later stages run where they can. No stage starts past --time-limit-minutes. OUT/rent.json is rewritten after every
stage, OUT/steps.jsonl after every step; the verdict line always prints.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib
import json
import math
import shutil
import subprocess
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBE_LENGTHS = '8000,16000,30000'
# Crop of the overfit windows: 100 steps of at most 4,096 tokens take at most 16 minutes at 440 tokens per second,
# which keeps the probe inside its hour.
PROBE_CROP = 4096
OVERFIT_WINDOW = 10
TRAIN_KEYS = ('lr', 'epochs', 'accum', 'warmup', 'max_token_passes', 'steps', 'chunk', 'crop', 'save_every', 'seed')
PACKAGES = ('transformers', 'peft', 'compressed-tensors', 'accelerate', 'safetensors')

CHECKS: dict[str, bool] = {}
REASONS: dict[str, str] = {}
RECORD: dict = {}
T_START = time.time()
OUT = HERE / 'out'
LIMIT_MINUTES: float | None = None


def say(text: str) -> None:
    print(f'rent: {text}', flush=True)


def minutes() -> float:
    return (time.time() - T_START) / 60


def keep_record(finished: bool = False) -> None:
    """OUT/rent.json; never raises, so a lost copy does not stop the run."""
    try:
        RECORD.update(checks=dict(CHECKS), reasons=dict(REASONS), finished=finished, minutes=round(minutes(), 2))
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / 'rent.json').write_text(json.dumps(RECORD, indent=1, default=str) + '\n')
    except OSError as exc:
        say(f'record not kept: {exc}')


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
        keep_record()


def stage(name: str, fn, *args):
    """guarded, unless the run is past its time limit: then the stage is skipped with the reason."""
    if LIMIT_MINUTES is not None and minutes() > LIMIT_MINUTES:
        CHECKS[name] = False
        REASONS[name] = f'skipped at minute {minutes():.1f}, past the time limit of {LIMIT_MINUTES:g} minutes'
        say(f'{name} {REASONS[name]}')
        keep_record()
        return None
    return guarded(name, fn, *args)


def verdict_line(checks: dict[str, bool], reasons: dict[str, str]) -> str:
    failed = [f'{name} ({reasons[name]})' if name in reasons else name for name, ok in checks.items() if not ok]
    return 'verdict PASS' if checks and not failed else 'verdict FAIL ' + ' '.join(failed or ['nothing ran'])


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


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
    return bool(cards)


def card_memory() -> str:
    torch = sys.modules.get('torch')
    if torch is None or not torch.cuda.is_available():
        return 'cards=none'
    return 'allocated_gib=' + ','.join(f'{torch.cuda.memory_allocated(i) / 2**30:.1f}'
                                       for i in range(torch.cuda.device_count()))


def load(tl, args, expected: dict):
    import torch
    versions = {'python': sys.version.split()[0], 'torch': torch.__version__}
    for package in PACKAGES:
        versions[package.replace('-', '_')] = metadata.version(package)
    RECORD['versions'] = versions
    say('versions ' + ' '.join(f'{k}={v}' for k, v in versions.items()))
    model_dir = Path(args.model)
    template, tokenizer = (file_sha256(model_dir / n) if (model_dir / n).exists() else 'missing'
                           for n in ('chat_template.jinja', 'tokenizer.json'))
    RECORD['hashes'] = {'chat_template': template, 'tokenizer': tokenizer,
                        'chat_template_public': template == expected.get('chat_template_sha256'),
                        'tokenizer_public': tokenizer == expected.get('tokenizer_sha256')}
    say(f'chat_template public={RECORD["hashes"]["chat_template_public"]} '
        f'tokenizer public={RECORD["hashes"]["tokenizer_public"]}')
    began = time.time()
    model = tl.load_base(model_dir, args.device)
    seconds = time.time() - began
    sizes: dict[str, float] = {}
    for p in model.parameters():
        sizes[str(p.dtype)] = sizes.get(str(p.dtype), 0.0) + p.numel() * p.element_size() / 2**30
    RECORD['load'] = {'dir': str(model_dir), 'seconds': round(seconds, 1),
                      'weights_gb': {k: round(v, 2) for k, v in sorted(sizes.items())}, 'memory': card_memory()}
    say(f'load seconds={seconds:.0f} weights_gb={RECORD["load"]["weights_gb"]} {card_memory()}')
    CHECKS['load'] = True
    return model, model_dir


def targets(tl, model, model_dir: Path, args):
    """The modules of train_lora.py train, refused when they differ from config.json; the adapter attached with the
    seed."""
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
    torch.manual_seed(args.seed)
    peft_model = tl.attach(model, names, args.rank, args.alpha)
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    RECORD['targets'] = {'modules': len(names), 'trainable': trainable}
    say(f'targets modules={len(names)} trainable={trainable} rank={args.rank} alpha={args.alpha} {card_memory()}')
    CHECKS['targets'] = True
    return peft_model, shapes


def projected_hours(passes: float, rows: list[dict]) -> float | None:
    """Hours for PASSES token passes at the slowest measured rate; None when no length was measured."""
    rates = [r['tokens_per_s'] for r in rows if 'error' not in r and r.get('tokens_per_s')]
    return passes / min(rates) / 3600 if rates else None


def measure_length(tl, peft_model, windows: list[dict], length: int, chunk: int) -> dict:
    """One row of tl.measure, or the length with its error; the cache is freed after the except clause has dropped
    the traceback."""
    error = None
    try:
        return tl.measure(peft_model, windows, [length], chunk)[0]
    except Exception as exc:
        error = {'length': length, 'error': f'{type(exc).__name__}: {str(exc)[:300]}'}
        traceback.print_exc()
    free_cuda()
    return error


def measure(tl, peft_model, windows: list[dict], args) -> None:
    # The first pass pays the start-up of CUDA, cuBLAS and the attention kernels; counted, it would slow the first
    # length and, through the slowest rate, inflate the projection.
    if args.warmup_tokens:
        warm = RECORD['measure_warmup'] = measure_length(tl, peft_model, windows, args.warmup_tokens, args.chunk)
        say(f'measure warm-up length={args.warmup_tokens} '
            + (f'ERROR {warm["error"]}' if 'error' in warm else f'seconds={warm["seconds"]}') + ' (not counted)')
    rows = RECORD['measure'] = []
    for length in args.lengths:
        row = measure_length(tl, peft_model, windows, length, args.chunk)
        rows.append(row)
        if 'error' in row:
            say(f'measure length={length} ERROR {row["error"]} {card_memory()}')
        else:
            say(f'measure length={length} seconds={row["seconds"]} tokens_per_s={row["tokens_per_s"]} '
                f'peak_gb={row["peak_gb"]}')
        keep_record()
    RECORD['rate'] = {str(r['length']): r['error'].split(':')[0] if 'error' in r else r['tokens_per_s']
                      for r in rows}
    print('rate: ' + ' '.join(f'{k}={v}' for k, v in RECORD['rate'].items()), flush=True)
    hours = RECORD['projected_hours'] = projected_hours(args.token_passes, rows)
    measured = [r for r in rows if 'error' not in r]
    if hours is None:
        print(f'projected hours for {args.token_passes:.0f} token passes: unknown (no length measured)', flush=True)
    else:
        slowest = min(measured, key=lambda r: r['tokens_per_s'])
        failed = [str(r['length']) for r in rows if 'error' in r]
        print(f'projected hours for {args.token_passes:.0f} token passes: {hours:.2f} (slowest rate '
              f'{slowest["tokens_per_s"]} tokens/s at length {slowest["length"]}'
              f'{"; failed at " + ", ".join(failed) if failed else ""})', flush=True)
    failed = [f'length {r["length"]}: {r["error"].split(":")[0]}' for r in rows if 'error' in r]
    if failed:
        REASONS['measure'] = '; '.join(failed)
    CHECKS['measure'] = bool(rows) and not failed


def first_sessions(windows: list[dict], count: int) -> list[dict]:
    """Every window of the first COUNT sessions, in file order. train_select.py names a window's session in
    'session', train_render.py its request file in 'source'; a window with neither is a session of its own."""
    seen, picked = set(), []
    for i, window in enumerate(windows):
        key = window.get('session', window.get('source', f'#{i}'))
        if key not in seen:
            if len(seen) == count:
                continue
            seen.add(key)
        picked.append(window)
    return picked


def overfit_rule(losses: list[float]) -> tuple[bool, str]:
    """Pass when the mean loss of the last 10 steps is below half the mean of the first 10."""
    n = OVERFIT_WINDOW
    if len(losses) < 2 * n:
        return False, f'{len(losses)} steps, the rule needs {2 * n}'
    first, last = sum(losses[:n]) / n, sum(losses[-n:]) / n
    ok = math.isfinite(first) and math.isfinite(last) and last < first / 2
    return ok, f'last {n} mean {last:.4f} {"below" if ok else "not below"} half the first {n} mean {first:.4f}'


def planned_steps(tl, windows: list[dict], settings: dict) -> int:
    """The length of tl.train's plan, from the same crop and filter."""
    s = {**tl.DEFAULTS, **settings}
    if s['crop']:
        windows = [w for w in (tl.crop_window(w, int(s['crop'])) for w in windows) if w]
    windows = [w for w in windows if len(tl.label_positions(w['spans'], len(w['input_ids']))[1])]
    return len(tl.plan_steps(windows, s))


def deadline_of(args) -> float:
    """The time no training step may end after: --train-minutes from now and the time limit, the earlier."""
    ends = [math.inf]
    if args.train_minutes:
        ends.append(time.time() + args.train_minutes * 60)
    if LIMIT_MINUTES is not None:
        ends.append(T_START + LIMIT_MINUTES * 60)
    return min(ends)


def train_guard(planned: int, deadline: float, curve: HeldoutCurve | None = None):
    """on_step for tl.train: keep the record, and stop before a step that would end past DEADLINE, judged by the
    time of the step just done. The last step always ends the plan itself. With CURVE, the evaluation of this step
    runs first, so its time is spent before the clock is read, and the next step must leave room for one more
    evaluation, since any step may turn out to be the last and the last is always evaluated."""

    def on_step(row: dict) -> bool:
        keep_record()
        if curve is None:
            return row['step'] < planned and time.time() + row['seconds'] > deadline
        curve.after_step(row['step'])
        return row['step'] < planned and time.time() + row['seconds'] + curve.reserve() > deadline

    return on_step


def fmt(value: float | None) -> str:
    return 'none' if value is None else f'{value:.4f}'


def timed(fn, *args):
    """(value, error, seconds) of FN; the cache is freed after the except clause has dropped the traceback."""
    began, value, error = time.time(), None, None
    try:
        value = fn(*args)
    except Exception as exc:
        error = f'{type(exc).__name__}: {str(exc)[:300]}'
        traceback.print_exc()
    if error is not None:
        free_cuda()
    return value, error, time.time() - began


def heldout_mean(tl, model, windows: list[dict], chunk: int, adapter: bool = True) -> float:
    """Mean loss per labelled token of WINDOWS, adapter on or off, between two training steps: every module's mode,
    every requires_grad and the random state are put back as they were, also when it raises, so the training that
    follows runs as it would have without it."""
    import torch
    modes = [(m, m.training) for m in model.modules()]
    wants = [(p, p.requires_grad) for p in model.parameters()]
    cpu_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    # A model without PEFT has no adapter to switch off; only the tests build one.
    off = getattr(model, 'disable_adapter', None)
    total, count = 0.0, 0
    model.eval()
    try:
        with torch.no_grad(), (contextlib.nullcontext() if adapter or off is None else off()):
            for w in windows:
                loss, n = tl.window_loss(model, w['input_ids'], w['spans'], chunk)
                total, count = total + loss.item(), count + n
    finally:
        for module, mode in modes:
            module.training = mode
        for p, wanted in wants:
            p.requires_grad_(wanted)
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
    if not count:
        raise ValueError(f'the {len(windows)} held-out windows hold no labelled token')
    if not math.isfinite(total / count):
        raise ValueError(f'the held-out loss is {total / count}')
    return total / count


def best_row(rows: list[dict]) -> dict | None:
    """The evaluated step of the lowest held-out loss with the adapter; ties go to the earlier step."""
    done = [r for r in rows if r['step'] > 0 and 'error' not in r and 'loss' in r]
    return min(done, key=lambda r: (r['loss'], r['step'])) if done else None


class HeldoutCurve:
    """--eval-every N: the held-out loss of the base once before the first step, then with the adapter at every Nth
    step and at the last one, each beside a checkpoint that is kept; the trainable weights of the lowest point stay in
    memory for adapter_best/. The --save-every checkpoints are written here too, since train_lora's rotation would
    delete the evaluation ones. Nothing here raises into the training: an error is a row and the run goes on."""

    def __init__(self, tl, model, heldout: list[dict], shapes: dict, args):
        self.tl, self.model, self.shapes, self.args = tl, model, shapes, args
        picked = heldout[:args.eval_windows] if args.eval_windows else heldout
        if args.crop:
            picked = [w for w in (tl.crop_window(w, int(args.crop)) for w in picked) if w]
        self.windows = picked
        self.base = None
        self.done: set[int] = set()
        self.costs: list[float] = []
        self.saved: list[int] = []
        self.best_weights, self.best_step = None, None
        self.rows = RECORD['heldout_curve'] = []
        RECORD.update(eval_every=args.eval_every, eval_windows=len(picked),
                      eval_tokens=sum(len(w['input_ids']) for w in picked))

    def measure_base(self) -> None:
        loss, error, seconds = timed(heldout_mean, self.tl, self.model, self.windows, self.args.chunk, False)
        if error is None:
            self.base = loss
            self.costs.append(seconds)
            RECORD['heldout_base'] = {'step': 0, 'loss': loss, 'seconds': round(seconds, 1)}
            say(f'heldout step=0 loss={loss:.4f} seconds={seconds:.1f}')
        else:
            RECORD['heldout_base'] = {'step': 0, 'error': error, 'seconds': round(seconds, 1)}
            say(f'heldout step=0 ERROR {error} seconds={seconds:.1f}')
        keep_record()

    def checkpoint(self, step: int) -> dict:
        """The adapter of STEP under checkpoints/step-STEP by the checked export; the fields of its row."""
        a = self.args
        stats, error, seconds = timed(self.tl.checked_export, self.model, OUT / 'checkpoints' / f'step-{step}',
                                      a.base_name, a.rank, a.alpha, self.shapes)
        if error is not None:
            RECORD.setdefault('checkpoint_errors', []).append({'step': step, 'error': error})
            say(f'checkpoint step={step} ERROR {error}')
            return {'checkpoint_error': error}
        return {'checkpoint': f'checkpoints/step-{step}', 'checkpoint_sha256': stats['sha256'],
                'checkpoint_seconds': round(seconds, 1)}

    def evaluate(self, step: int) -> None:
        if step in self.done:
            return
        self.done.add(step)
        if step in self.saved:
            self.saved.remove(step)
        began = time.time()
        row = {'step': step, **self.checkpoint(step)}
        loss, error, seconds = timed(heldout_mean, self.tl, self.model, self.windows, self.args.chunk)
        if error is not None:
            row.update(error=error, seconds=round(seconds, 1))
            say(f'heldout step={step} ERROR {error} seconds={seconds:.1f}')
        else:
            ratio = loss / self.base if self.base else None
            row.update(loss=loss, base=self.base, ratio=ratio, seconds=round(seconds, 1))
            say(f'heldout step={step} loss={loss:.4f} base={fmt(self.base)} ratio={fmt(ratio)} seconds={seconds:.1f}')
            best = best_row(self.rows)
            if best is None or loss < best['loss']:
                weights, error, _ = timed(self.trainable_copy)
                if error is None:
                    self.best_weights, self.best_step = weights, step
                else:
                    row['error'] = f'weights not kept: {error}'
                    say(f'heldout step={step} ERROR weights not kept: {error}')
            self.costs.append(time.time() - began)
        self.rows.append(row)
        keep_record()

    def trainable_copy(self) -> dict:
        return {n: p.detach().to('cpu', copy=True) for n, p in self.model.named_parameters() if p.requires_grad}

    def save(self, step: int) -> None:
        """A --save-every checkpoint: the latest two that are no evaluation's are kept, as train_lora keeps its own."""
        if 'checkpoint' not in self.checkpoint(step):
            return
        self.saved.append(step)
        keep = getattr(self.tl, 'KEEP_CHECKPOINTS', 2)
        for old in self.saved[:-keep]:
            shutil.rmtree(OUT / 'checkpoints' / f'step-{old}', ignore_errors=True)
        self.saved = self.saved[-keep:]

    def after_step(self, step: int, last: bool = False) -> None:
        try:
            if last or step % self.args.eval_every == 0:
                self.evaluate(step)
            elif self.args.save_every and step % self.args.save_every == 0:
                self.save(step)
        except Exception as exc:
            say(f'heldout step={step} ERROR {type(exc).__name__}: {str(exc)[:300]}')
            traceback.print_exc()

    def reserve(self) -> float:
        """Seconds kept free for one more evaluation: the quickest one so far, so a single slow one does not stop
        the training early."""
        return min(self.costs) if self.costs else 0.0

    def finish(self, last_step: int) -> None:
        """Evaluate the last step if no Nth step did, pick the lowest point, and judge the curve. It also runs while a
        training error is on its way up, so it must not raise in its place."""
        if last_step:
            self.after_step(last_step, last=True)
        try:
            self.judge(last_step)
        except Exception as exc:
            CHECKS['heldout_curve'] = False
            REASONS['heldout_curve'] = f'{type(exc).__name__}: {str(exc)[:120]}'
            say(f'heldout_curve ERROR {type(exc).__name__}: {str(exc)[:300]}')
            traceback.print_exc()
            keep_record()

    def judge(self, last_step: int) -> None:
        best = best_row(self.rows)
        RECORD['heldout_best'] = best and {'step': best['step'], 'loss': best['loss'], 'ratio': best['ratio']}
        base = RECORD.get('heldout_base', {})
        failed = [f'step 0: {base["error"][:120]}'] if 'error' in base else []
        failed += [f'step {r["step"]}: {r["error"][:120]}' for r in self.rows if 'error' in r]
        if not any('loss' in r and 'error' not in r for r in self.rows):
            failed.append('no evaluation with the adapter succeeded')
        CHECKS['heldout_curve'] = not failed
        if failed:
            REASONS['heldout_curve'] = '; '.join(failed)
        errors = RECORD.get('checkpoint_errors', [])
        CHECKS['checkpoints'] = not errors
        if errors:
            REASONS['checkpoints'] = '; '.join(f'step {e["step"]}: {e["error"][:120]}' for e in errors)
        kept = sorted((p for p in (OUT / 'checkpoints').glob('step-*') if p.name[5:].isdigit()),
                      key=lambda p: int(p.name[5:]))
        RECORD['folders'] = {'adapter': last_step, **{f'checkpoints/{p.name}': int(p.name[5:]) for p in kept}}
        if best is None:
            say('best none (no held-out evaluation with the adapter succeeded)')
        else:
            say(f'best step={best["step"]} loss={best["loss"]:.4f} ratio={fmt(best["ratio"])}')
        keep_record()

    def restore_best(self, step: int) -> None:
        """Put the weights of STEP, the lowest point, back into the model, for the export to adapter_best/."""
        import torch
        if self.best_weights is None or self.best_step != step:
            raise RuntimeError(f'the weights of step {step} were not kept (kept: step {self.best_step})')
        params = dict(self.model.named_parameters())
        missing = sorted(set(self.best_weights) - set(params))
        if missing:
            raise RuntimeError(f'{len(missing)} kept weights have no parameter, first {missing[0]}')
        with torch.no_grad():
            for name, weight in self.best_weights.items():
                params[name].copy_(weight.to(params[name].device))


def train_steps(name: str, tl, peft_model, windows: list[dict], shapes: dict, settings: dict, args,
                deadline: float | None = None, curve: HeldoutCurve | None = None) -> list[dict]:
    """tl.train under the time guard; the rows of steps.jsonl. A stop by the guard is the reason of NAME."""
    planned = planned_steps(tl, windows, settings)
    say(f'{name} windows={len(windows)} planned_steps={planned} settings={settings}')
    if curve is not None:
        settings = {**settings, 'save_every': 0}
    try:
        RECORD[name] = tl.train(peft_model, windows, settings, OUT, shapes,
                                on_step=train_guard(planned, deadline_of(args) if deadline is None else deadline,
                                                    curve))
    except BaseException:
        # The next stage exports what the steps so far trained; the partial gradients only take memory.
        peft_model.zero_grad(set_to_none=True)
        raise
    finally:
        rows = read_jsonl(OUT / 'steps.jsonl') if (OUT / 'steps.jsonl').exists() else []
        RECORD[f'{name}_steps'] = len(rows)
        keep_record()
    if RECORD[name]['stop'] == 'hook':
        REASONS[name] = f'time guard stopped it after {len(rows)} of {planned} steps'
    losses = [r['loss'] for r in rows]
    say(f'{name} stop={RECORD[name]["stop"]} steps={len(rows)}/{planned} '
        f'loss first={losses[0] if losses else None} last={losses[-1] if losses else None} {card_memory()}')
    return rows


def overfit(tl, peft_model, windows: list[dict], shapes: dict, args) -> None:
    picked = first_sessions(windows, args.sessions)
    # epochs only bounds the plan; the step count cuts it.
    settings = {'lr': args.lr, 'steps': args.steps, 'epochs': args.steps, 'accum': args.accum,
                'warmup': args.warmup, 'max_token_passes': None, 'chunk': args.chunk, 'crop': args.crop,
                'save_every': 0, 'seed': args.seed, 'base_name': args.base_name, 'time_limit_hours': None}
    rows = train_steps('overfit', tl, peft_model, picked, shapes, settings, args)
    losses = [r['loss'] for r in rows]
    ok, reason = overfit_rule(losses)
    n = OVERFIT_WINDOW
    first = sum(losses[:n]) / n if len(losses) >= n else None
    last = sum(losses[-n:]) / n if len(losses) >= n else None
    RECORD['overfit'] = {**RECORD['overfit'], 'sessions': args.sessions, 'windows': len(picked), 'first10': first,
                         'last10': last, 'rule': reason}
    if not ok:
        REASONS.setdefault('overfit', reason)
    say(f'overfit steps={len(rows)} first10={first if first is None else f"{first:.4f}"} '
        f'last10={last if last is None else f"{last:.4f}"} {"PASS" if ok else "FAIL"}')
    CHECKS['overfit'] = ok


def run_training(tl, peft_model, windows: list[dict], shapes: dict, args, curve: HeldoutCurve | None = None) -> None:
    settings = {**{k: getattr(args, k) for k in TRAIN_KEYS}, 'base_name': args.base_name, 'time_limit_hours': None}
    # Taken before the base evaluation, so that its time counts toward --train-minutes too.
    deadline = deadline_of(args)
    if curve is not None:
        curve.measure_base()
    try:
        rows = train_steps('train', tl, peft_model, windows, shapes, settings, args, deadline, curve)
    except Exception:
        if curve is not None:
            curve.finish(RECORD.get('train_steps', 0))
        raise
    if curve is not None:
        curve.finish(RECORD.get('train_steps', 0))
    losses = [r['loss'] for r in rows]
    CHECKS['train'] = RECORD['train']['stop'] == 'plan' and bool(losses) and all(math.isfinite(x) for x in losses)


def export(tl, peft_model, shapes: dict, args, sample: dict, folder: str = 'adapter') -> None:
    """The checked export to OUT/FOLDER, compared with the organizers' sample; then the trained weights are rounded
    to the exported values, so the canary and the held-out loss measure the export. The names of the checks, the
    record and the lines end in _best for adapter_best."""
    end = '' if folder == 'adapter' else '_best'
    adapter = OUT / folder
    stats = tl.checked_export(peft_model, adapter, args.base_name, args.rank, args.alpha, shapes)
    RECORD[f'export{end}'] = stats
    CHECKS[f'export{end}'] = stats['parameters'] == RECORD.get('targets', {}).get('trainable')
    say(f'export{end} tensors={stats["tensors"]} parameters={stats["parameters"]} bytes={stats["bytes"]} '
        f'sha256={stats["sha256"]} {"ok" if CHECKS[f"export{end}"] else "FAIL"}')
    problems = tl.adapter_problems(adapter, shapes, sample)
    RECORD[f'problems{end}'] = problems
    CHECKS[f'compare{end}'] = not problems
    if problems:
        REASONS[f'compare{end}'] = f'{len(problems)} problems against the sample'
    say(f'compare{end} problems=0 ok' if not problems
        else f'compare{end} problems={len(problems)}: ' + ' | '.join(problems[:3]))
    tl.round_adapter(peft_model)


def canary(tl, peft_model, prompts: list[dict], folder: str = 'adapter') -> None:
    """canary_peft.json as train_lora.py canary writes it, with r and lora_alpha of the exported config, which
    adapter_gate.py g3 holds against the served adapter; canary_peft_best.json for adapter_best."""
    end = '' if folder == 'adapter' else '_best'
    config = json.loads((OUT / folder / 'adapter_config.json').read_text())
    settings = {'r': config.get('r'), 'lora_alpha': config.get('lora_alpha')}
    rows = [{**row, **settings} for row in tl.canary(peft_model, prompts)]
    (OUT / f'canary_peft{end}.json').write_text(json.dumps(rows, indent=1) + '\n')
    for r in rows:
        say(f'canary{end} {r["name"]} tokens={r.get("tokens")} base_top1={r["base"]["ids"][0]} '
            f'adapter_top1={r["adapter"]["ids"][0]} shift_max={r["shift_max"]:.4f}')
    CHECKS[f'canary{end}'] = bool(rows) and len(rows) == len(prompts)


def export_best(tl, peft_model, curve: HeldoutCurve, shapes: dict, args, sample: dict) -> bool:
    """The adapter of the lowest held-out point to OUT/adapter_best when that is not the last step; True when the
    folder was written. Its export must equal the checkpoint of the same step byte for byte."""
    best, last = RECORD.get('heldout_best'), RECORD.get('train_steps')
    if best is None:
        CHECKS['best'] = False
        REASONS['best'] = 'no held-out evaluation with the adapter succeeded'
        return False
    if best['step'] == last:
        say(f'best step={last} is the last step: adapter/ holds it, no adapter_best/')
        CHECKS['best'] = True
        return False
    curve.restore_best(best['step'])
    export(tl, peft_model, shapes, args, sample, 'adapter_best')
    RECORD.setdefault('folders', {})['adapter_best'] = best['step']
    row = next(r for r in curve.rows if r['step'] == best['step'])
    if 'checkpoint_sha256' in row:
        same = row['checkpoint_sha256'] == RECORD['export_best']['sha256']
        say(f'best adapter_best/ holds step {best["step"]}: sha256 '
            f'{"equal to" if same else "DIFFERENT from"} {row["checkpoint"]}')
        if not same:
            CHECKS['export_best'] = False
            REASONS['export_best'] = f'sha256 differs from {row["checkpoint"]}'
    else:
        say(f'best adapter_best/ holds step {best["step"]}: no checkpoint of it to compare with')
    CHECKS['best'] = True
    return True


def heldout(tl, peft_model, windows: list[dict], args) -> None:
    cropped = [w for w in (tl.crop_window(w, int(args.crop)) for w in windows) if w] if args.crop else windows
    result = tl.heldout_loss(peft_model, cropped, args.chunk)
    RECORD['heldout'] = {**result, 'windows': len(cropped)}
    say(f'heldout base={result["base"]:.4f} adapter={result["adapter"]:.4f} windows={len(cropped)} {card_memory()}')
    CHECKS['heldout'] = math.isfinite(result['base']) and math.isfinite(result['adapter'])


def read_inputs(args) -> dict:
    heldout_path = None if args.no_heldout else Path(args.heldout)
    if heldout_path is not None and not heldout_path.exists():
        if args.heldout_given:
            raise FileNotFoundError(f'--heldout {heldout_path} does not exist')
        heldout_path = None
    paths = {'train': Path(args.train), 'canary': Path(args.canary), 'sample': Path(args.sample)}
    if Path(args.expected).exists():
        paths['expected'] = Path(args.expected)
    if heldout_path is not None:
        paths['heldout'] = heldout_path
    RECORD['inputs'] = {k: {'path': str(p), 'sha256': file_sha256(p)} for k, p in paths.items()}
    ctx = {'train': read_jsonl(paths['train']), 'prompts': read_jsonl(paths['canary']),
           'heldout': read_jsonl(heldout_path) if heldout_path else None,
           'expected': json.loads(paths['expected'].read_text()) if 'expected' in paths else {},
           'sample': json.loads(paths['sample'].read_text())}
    say(f'mode={args.mode} windows train={len(ctx["train"])} heldout={len(ctx["heldout"] or [])} '
        f'canary={len(ctx["prompts"])} out={OUT} time_limit_minutes={LIMIT_MINUTES}')
    CHECKS['inputs'] = True
    return ctx


def expected_stages(args, ctx: dict | None) -> list[str]:
    names = ['inputs']
    if args.device.startswith('cuda'):
        names.append('cards')
    names += ['load', 'targets']
    if args.lengths:
        names.append('measure')
    names += ['overfit' if args.mode == 'probe' else 'train', 'export', 'compare', 'canary']
    if ctx is not None and ctx['heldout'] is not None:
        names.append('heldout')
    if getattr(args, 'eval_every', 0):
        names += ['heldout_curve', 'best']
    return names


def session(args, ctx: dict) -> None:
    if args.device.startswith('cuda') and not stage('cards', check_cards):
        return
    tl = stage('load', importlib.import_module, 'train_lora')
    if args.base_name is None and tl is not None:
        args.base_name = tl.DEFAULTS['base_name']
    loaded = stage('load', load, tl, args, ctx['expected']) if tl else None
    if loaded is None:
        return
    model, model_dir = loaded
    attached = stage('targets', targets, tl, model, model_dir, args)
    if attached is None:
        return
    peft_model, shapes = attached
    if args.lengths:
        stage('measure', measure, tl, peft_model, ctx['train'], args)
    curve = None
    if args.mode == 'probe':
        stage('overfit', overfit, tl, peft_model, ctx['train'], shapes, args)
    else:
        if args.eval_every:
            curve = guarded('heldout_curve', HeldoutCurve, tl, peft_model, ctx['heldout'], shapes, args)
        stage('train', run_training, tl, peft_model, ctx['train'], shapes, args, curve)
    stage('export', export, tl, peft_model, shapes, args, ctx['sample'])
    stage('canary', canary, tl, peft_model, ctx['prompts'])
    if ctx['heldout'] is not None:
        stage('heldout', heldout, tl, peft_model, ctx['heldout'], args)
    # After the stages that measure the last step, since this loads the weights of the best one into the model.
    if curve is not None and stage('best', export_best, tl, peft_model, curve, shapes, args, ctx['sample']):
        stage('canary_best', canary, tl, peft_model, ctx['prompts'], 'adapter_best')


def finish(args, ctx: dict | None) -> str:
    """Mark every stage the run expected and never reached, record, and print the verdict line."""
    for name in expected_stages(args, ctx):
        if name not in CHECKS:
            CHECKS[name] = False
            REASONS.setdefault(name, 'did not run')
    RECORD['verdict'] = verdict_line(CHECKS, REASONS)
    keep_record(finished=True)
    best = ''
    if getattr(args, 'eval_every', 0):
        best = f' best={RECORD["heldout_best"]["step"] if RECORD.get("heldout_best") else "none"}'
    say(f'{RECORD["verdict"]}{best} minutes={minutes():.1f} {card_memory()}')
    return RECORD['verdict']


def used(out: Path) -> list[str]:
    """What an earlier run left in OUT: its record would be overwritten and its steps mixed with these."""
    return [p.name for p in (out / 'rent.json', out / 'steps.jsonl', out / 'checkpoints') if p.exists()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--out', required=True, help='new folder for rent.json, steps.jsonl, adapter/ and the rest')
    common.add_argument('--model', default=str(HERE / 'model'))
    common.add_argument('--train', default=str(HERE / 'train.jsonl'))
    common.add_argument('--heldout', default=None, help='default: heldout.jsonl beside this script, if there')
    common.add_argument('--no-heldout', action='store_true')
    common.add_argument('--canary', default=str(HERE / 'canary.jsonl'))
    common.add_argument('--sample', default=str(HERE / 'sample_adapter_config.json'))
    common.add_argument('--expected', default=str(HERE / 'expected.json'))
    common.add_argument('--device', default='cuda:0')
    common.add_argument('--base-name', default=None, help='default: the base name of train_lora.py')
    common.add_argument('--rank', type=int, default=16)
    common.add_argument('--alpha', type=int, default=16)
    common.add_argument('--lr', type=float, default=1e-4)
    common.add_argument('--warmup', type=float, default=0.04)
    common.add_argument('--chunk', type=int, default=1024)
    common.add_argument('--seed', type=int, default=0)
    common.add_argument('--lengths', default=None, help='token counts of the measure stage, comma separated')
    common.add_argument('--warmup-tokens', type=int, default=1024,
                        help='length of an unrecorded pass before the measured ones; 0 skips it')
    common.add_argument('--token-passes', type=float, default=10e6, help='N of the projected-hours line')
    common.add_argument('--train-minutes', type=float, default=None,
                        help='no training step starts that would end past this many minutes of training')
    common.add_argument('--time-limit-minutes', type=float, default=None,
                        help='no stage starts past this minute of the run')
    p = sub.add_parser('probe', parents=[common], help='load, measure, overfit, export, canary')
    p.add_argument('--sessions', type=int, default=20)
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--accum', type=int, default=1)
    p.add_argument('--crop', type=int, default=PROBE_CROP, help='keep the last N tokens of each overfit window')
    t = sub.add_parser('train', parents=[common], help='the full run, export, canary, held-out loss')
    t.add_argument('--epochs', type=int, default=2)
    t.add_argument('--accum', type=int, default=8)
    t.add_argument('--max-token-passes', type=float, default=15e6)
    t.add_argument('--steps', type=int, default=None)
    t.add_argument('--crop', type=int, default=None, help='keep the last N tokens of each window')
    t.add_argument('--save-every', type=int, default=200)
    t.add_argument('--eval-every', type=int, default=0,
                   help='held-out loss and a kept checkpoint every N optimizer steps and at the last; 0: only at the '
                        'end, as before')
    t.add_argument('--eval-windows', type=int, default=None,
                   help='the first M held-out windows in file order for --eval-every (default: all)')
    args = ap.parse_args(argv)
    if args.mode == 'train':
        if args.eval_every < 0:
            ap.error(f'--eval-every {args.eval_every}: expected 0 or a positive step count')
        if args.eval_windows is not None and (args.eval_windows < 1 or not args.eval_every):
            ap.error(f'--eval-windows {args.eval_windows}: expected a positive count, with --eval-every')
    args.heldout_given = args.heldout is not None
    if args.heldout is None:
        args.heldout = str(HERE / 'heldout.jsonl')
    lengths = args.lengths if args.lengths is not None else (PROBE_LENGTHS if args.mode == 'probe' else '')
    try:
        args.lengths = [int(x) for x in lengths.split(',') if x.strip()]
    except ValueError:
        ap.error(f'--lengths {lengths!r}: expected token counts separated by commas')
    if any(n <= 0 for n in args.lengths):
        ap.error(f'--lengths {lengths!r}: expected positive token counts')
    return args


def main(argv: list[str] | None = None) -> int:
    global T_START, OUT, LIMIT_MINUTES
    args = parse_args(argv)
    T_START = time.time()
    OUT, LIMIT_MINUTES = Path(args.out), args.time_limit_minutes
    left = used(OUT)
    if left:
        say(f'verdict FAIL out ({OUT} already holds {" and ".join(left)} of an earlier run; give a new --out)')
        return 1
    if getattr(args, 'eval_every', 0) and (args.no_heldout or not Path(args.heldout).exists()):
        why = '--no-heldout is given' if args.no_heldout else f'{args.heldout} does not exist'
        say(f'verdict FAIL eval_every (--eval-every {args.eval_every} measures the held-out loss, and {why})')
        return 1
    ctx = None
    try:
        ctx = guarded('inputs', read_inputs, args)
        if ctx is not None:
            session(args, ctx)
    finally:
        verdict = finish(args, ctx)
    return 0 if verdict == 'verdict PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
