"""Train a LoRA adapter on rendered windows with the served Gemma 4 weights dequantized, export it in the layout the
harness and the organizers' vLLM accept, and check it.

Windows come from train_render.py (JSON lines with `input_ids` and `spans`, token ranges [start, end) the model
wrote). Only labelled positions reach lm_head, one chunk at a time, so a long window never builds its full logits.
The adapter is exported with adapter_probe.write_adapter, under the key names and config keys of the G0 probe
adapter. peft and compressed_tensors are imported inside the functions that need them, so the rest runs where they
are not installed.

  train_lora.py train --model DIR --train FILE [--heldout FILE] --out DIR [--base-name NAME] [--rank 16]
                      [--alpha 16] [--lr 1e-4] [--epochs 2] [--accum 8] [--warmup 0.04] [--max-token-passes 15e6]
                      [--steps N] [--chunk 1024] [--crop N] [--save-every 200] [--time-limit-hours H]
                      [--device cuda|auto] [--seed 0]   (auto spreads the model over the visible cards)
  train_lora.py measure --model DIR --train FILE --lengths 8000,16000,30000
  train_lora.py canary --model DIR --adapter DIR --prompts CANARY.jsonl --out FILE
  train_lora.py check ADAPTER_DIR --sample DIR [--shapes module_shapes.json | --config CONFIG_JSON]
  train_lora.py rescale ADAPTER_DIR --alpha N   (rewrites lora_alpha only: the one retry of gate G3)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import re
import resource
import shutil
import struct
import sys
import time
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint
from transformers import CompressedTensorsConfig, Gemma4Config, Gemma4ForConditionalGeneration

import adapter_probe as ap

PROJECTIONS = ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
               'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')
LAYER = re.compile(r'^model\.language_model\.layers\.(\d+)\.(.+)$')
KEY = re.compile(rf'^{re.escape(ap.PREFIX)}\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)'
                 r'\.lora_[AB]\.weight$')
MODULE_PREFIX = 'model.language_model.layers'
DEFAULTS = {'lr': 1e-4, 'epochs': 2, 'accum': 8, 'warmup': 0.04, 'max_token_passes': 15e6, 'steps': None,
            'chunk': 1024, 'crop': None, 'save_every': 200, 'time_limit_hours': None, 'seed': 0,
            'base_name': ap.BASE_MODEL}
KEEP_CHECKPOINTS = 2
TOP = 20
# Config values that change how PEFT and vLLM scale or place the adapter; each must equal the sample's.
SAME_AS_SAMPLE = ('use_rslora', 'use_dora', 'layers_pattern', 'rank_pattern', 'alpha_pattern', 'fan_in_fan_out',
                  'modules_to_save')
CRASH_DIR = 'adapter-crash'
KEEP_DTYPE = ('embed_tokens_per_layer', 'vision_tower', 'audio_tower', 'embed_vision', 'embed_audio')
TABLE = 'embed_tokens_per_layer'
NO_LABEL = 'no labelled token in the cut'
# Weights per card when the model is spread over the cards (device 'auto'). The 31B text model is 57.7 GiB in bf16,
# 14.4 per card on four L4 cards of 22.5 GiB; a cap of 17 keeps 5.5 GiB per card for activations, the LoRA weights
# and their optimizer state, and four cards still hold 68 GiB, room for layers that do not split evenly.
MAX_MEMORY_GB = 17.0


def target_modules(model: torch.nn.Module, text_cfg) -> list[str]:
    """The projections an adapter may train: every one transformers built, minus the attention of layers whose
    value is the key (vLLM packs q, k and v there and would apply a key delta to the key only)."""
    k_eq_v = bool(getattr(text_cfg, 'attention_k_eq_v', False))
    names = []
    for name, module in model.named_modules():
        match = LAYER.match(name)
        if not match or match.group(2) not in PROJECTIONS or not isinstance(module, torch.nn.Linear):
            continue
        global_layer = text_cfg.layer_types[int(match.group(1))] == 'full_attention'
        if k_eq_v and global_layer and match.group(2).startswith('self_attn.'):
            continue
        names.append(name)
    return names


def module_shapes_of(model: torch.nn.Module, names: list[str]) -> dict[str, tuple[int, int]]:
    """(out, in) of each named module; a PEFT-wrapped module is read through its base layer."""
    shapes = {}
    for name in names:
        module = model.get_submodule(name)
        module = getattr(module, 'base_layer', module)
        shapes[name] = (module.out_features, module.in_features)
    return shapes


def config_shapes(config: dict) -> dict[str, tuple[int, int]]:
    """Module shapes from config.json as a dict, the whole file or its text_config, by the rules of target_modules
    and transformers' Gemma 4 layers."""
    text_cfg = config.get('text_config', config)
    # transformers reads a missing global_head_dim as 512 and a null num_global_key_value_heads as the plain count.
    text_cfg = {**text_cfg, 'global_head_dim': text_cfg.get('global_head_dim', 512),
                'num_global_key_value_heads': text_cfg.get('num_global_key_value_heads')
                or text_cfg['num_key_value_heads']}
    count = text_cfg['num_hidden_layers']
    first_shared = count - (text_cfg.get('num_kv_shared_layers') or 0)
    shapes = {}
    for i in range(count):
        for name, (out_f, in_f) in ap.module_shapes(text_cfg, i).items():
            global_layer = text_cfg['layer_types'][i] == 'full_attention'
            if name.startswith('self_attn.') and global_layer and text_cfg.get('attention_k_eq_v'):
                continue
            if i >= first_shared and name in ('self_attn.k_proj', 'self_attn.v_proj'):
                continue
            if i >= first_shared and text_cfg.get('use_double_wide_mlp') and name.startswith('mlp.'):
                out_f, in_f = (out_f * 2, in_f) if name != 'mlp.down_proj' else (out_f, in_f * 2)
            shapes[f'{MODULE_PREFIX}.{i}.{name}'] = (out_f, in_f)
    return shapes


def shape_differences(model: torch.nn.Module, names: list[str], config: dict) -> list[str]:
    """Where the modules picked for training differ from those the config implies, by name or shape."""
    got, want = module_shapes_of(model, names), config_shapes(config)
    differences = [f'module {n} is picked but the config implies no such module' for n in sorted(set(got) - set(want))]
    differences += [f'module {n} is implied by the config but not picked' for n in sorted(set(want) - set(got))]
    differences += [f'module {n} has shape {list(got[n])}, the config implies {list(want[n])}'
                    for n in sorted(set(got) & set(want)) if tuple(got[n]) != tuple(want[n])]
    return differences


def projection_problems(model: torch.nn.Module) -> list[str]:
    """Every layer projection that is not an nn.Linear with a floating weight. target_modules skips such a module,
    so only a walk over all of them notices one that dequantizing left in another type."""
    problems = []
    for name, module in model.named_modules():
        match = LAYER.match(name)
        if not match or match.group(2) not in PROJECTIONS:
            continue
        weight = getattr(module, 'weight', None)
        if not isinstance(module, torch.nn.Linear) or not isinstance(weight, torch.Tensor) \
                or not weight.is_floating_point():
            problems.append(f'{name} is {type(module).__name__} with {getattr(weight, "dtype", None)} weight')
    return problems


def spread_device_map(config, cards: int, max_memory_gb: float = MAX_MEMORY_GB, dtype=torch.bfloat16) -> dict:
    """A device map over CARDS cards sized on the dequantized weights. transformers sizes device_map='auto' on the
    packed int4 layout the quantizer builds before the weights load, a quarter of a dequantized layer, so its map would
    overfill a card. Each card takes an even share plus two of the largest unsplit modules, at most MAX_MEMORY_GB;
    ValueError when the weights do not fit."""
    from transformers.integrations.accelerate import compute_module_sizes, infer_auto_device_map
    if cards < 1:
        raise ValueError('device auto needs at least one visible card')
    # A shared layer reads the keys and values an earlier layer stored, and the device hooks do not move them.
    if config.get_text_config().num_kv_shared_layers:
        raise ValueError('device auto cannot spread a model whose layers share keys and values (E2B, E4B); '
                         'it fits one card: use cuda:0')
    with torch.device('meta'):
        model = Gemma4ForConditionalGeneration(config)
    model = model.to(dtype)
    model.tie_weights()
    no_split = sorted(model._no_split_modules or [])
    sizes, leaves = compute_module_sizes(model)
    largest = max([sizes[n] for n, m in model.named_modules() if type(m).__name__ in no_split] + [*leaves.values()])
    share = min(int(max_memory_gb * 2**30), -(-sizes[''] // cards) + 2 * largest)
    device_map = infer_auto_device_map(model, max_memory=dict.fromkeys(range(cards), share),
                                       no_split_module_classes=no_split)
    left = [name for name, card in device_map.items() if not isinstance(card, int)]
    if left:
        raise ValueError(f'the dequantized weights ({sizes[""] / 2**30:.1f} GiB) do not fit {cards} cards of '
                         f'{share / 2**30:.1f} GiB: {len(left)} modules left over, first {left[0]}')
    return dict(device_map)


def load_kwargs(device: str, dtype=torch.bfloat16, config=None, cards: int | None = None,
                max_memory_gb: float = MAX_MEMORY_GB) -> dict:
    """The keyword arguments of load_base's from_pretrained. A plain 'sdpa' reaches every sub-config, and the audio
    tower of E2B and E4B refuses it, so sdpa is asked for the text model only; the towers keep transformers' choice
    (sdpa where the tower supports it, eager otherwise). Device 'auto' spreads the model over the visible cards (or
    CARDS) by spread_device_map of CONFIG."""
    if device == 'auto':
        if config is None:
            raise ValueError('device auto needs the model config to place the modules')
        device_map = spread_device_map(config, torch.cuda.device_count() if cards is None else cards, max_memory_gb,
                                       dtype)
    else:
        device_map = {'': device}
    return {'quantization_config': CompressedTensorsConfig(dequantize=True), 'dtype': dtype,
            'attn_implementation': {'text_config': 'sdpa'}, 'device_map': device_map}


def load_base(model_dir: Path, device: str, dtype=torch.bfloat16,
              max_memory_gb: float = MAX_MEMORY_GB) -> Gemma4ForConditionalGeneration:
    config = Gemma4Config.from_pretrained(model_dir) if device == 'auto' else None
    model = Gemma4ForConditionalGeneration.from_pretrained(
        model_dir, **load_kwargs(device, dtype, config, max_memory_gb=max_memory_gb))
    packed = [n for n, _ in [*model.named_parameters(), *model.named_buffers()] if 'weight_packed' in n]
    assert not packed, f'{len(packed)} packed weights left after dequantizing, first {packed[0]}'
    problems = projection_problems(model)
    assert not problems, f'{len(problems)} projections not dequantized to nn.Linear, first {problems[0]}'
    model.config.use_cache = False
    model.config.get_text_config().use_cache = False
    return model


def upcast_for_cpu(model: torch.nn.Module) -> None:
    """Float32 for every weight a training step multiplies by, before attach. On a CPU the backward pass in bf16 is
    about 100 times slower than in float32. The per-layer lookup table is only read, and the towers are unused, so
    they keep their dtype: on E2B they are 2.8 of 5.1 billion weights."""
    for name, tensor in [*model.named_parameters(), *model.named_buffers()]:
        if tensor.is_floating_point() and not set(name.split('.')) & set(KEEP_DTYPE):
            tensor.data = tensor.data.float()


class RemoteLookup(torch.nn.Module):
    """A lookup table kept on another device than the ids: the ids go to the table and the rows come back to the
    device the ids came from, so the model around it runs unchanged."""

    def __init__(self, table: torch.nn.Module):
        super().__init__()
        self.table = table

    @property
    def weight(self) -> torch.Tensor:
        return self.table.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.table(input_ids.to(self.weight.device)).to(input_ids.device)


def _gib(module: torch.nn.Module) -> float:
    return sum(t.numel() * t.element_size() for t in [*module.parameters(), *module.buffers()]) / 2**30


def offload_unused(model: torch.nn.Module, device: str) -> dict:
    """For a small model trained on one card, before attach: the per-layer token table goes to DEVICE behind a
    RemoteLookup, and the vision and audio towers with their embedders, which text never calls, go to DEVICE as
    they are. On E4B the table is about a third of the weights. Returns the GiB moved per module; a model without
    the table (31B) is left alone, which the note says."""
    found = [(n, m) for n, m in model.named_modules() if n.rsplit('.', 1)[-1] in KEEP_DTYPE]
    if not any(n.rsplit('.', 1)[-1] == TABLE for n, _ in found):
        return {'device': str(device), 'moved_gib': {}, 'total_gib': 0.0, 'note': f'no {TABLE}: nothing moved'}
    moved = {}
    for name, module in found:
        moved[name] = round(_gib(module), 2)
        module.to(device)
        if name.rsplit('.', 1)[-1] == TABLE and not isinstance(module, RemoteLookup):
            parent, _, child = name.rpartition('.')
            setattr(model.get_submodule(parent), child, RemoteLookup(module))
    return {'device': str(device), 'moved_gib': moved, 'total_gib': round(sum(moved.values()), 2)}


def attach(model: torch.nn.Module, names: list[str], rank: int = 16, alpha: int = 16):
    from peft import LoraConfig, get_peft_model
    config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, bias='none', target_modules=names,
                        use_dora=False, use_rslora=False, init_lora_weights=True, task_type='CAUSAL_LM')
    peft_model = get_peft_model(model, config)
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return peft_model


def label_positions(spans: list, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions whose next token is labelled, and those tokens' indices."""
    targets = [t for start, end in spans for t in range(max(start, 1), min(end, n))]
    targets = torch.tensor(sorted(set(targets)), dtype=torch.long)
    return targets - 1, targets


def chunked_loss(hidden: torch.Tensor, weight: torch.Tensor, positions: torch.Tensor, targets: torch.Tensor,
                 softcap: float | None, chunk: int = 1024) -> torch.Tensor:
    """Summed cross-entropy over the labelled positions only; the logits of one chunk exist at a time."""

    def piece(h, y):
        logits = (h @ weight.T).float()
        if softcap:
            logits = torch.tanh(logits / softcap) * softcap
        return torch.nn.functional.cross_entropy(logits, y, reduction='sum')

    # The last layer of a spread model can sit on another card than lm_head.
    hidden = hidden.to(weight.device)
    positions, targets = positions.to(hidden.device), targets.to(hidden.device)
    total = hidden.new_zeros((), dtype=torch.float32)
    for at in range(0, len(positions), chunk):
        total = total + checkpoint(piece, hidden[positions[at:at + chunk]], targets[at:at + chunk],
                                   use_reentrant=False)
    return total


def _inner(model: torch.nn.Module) -> torch.nn.Module:
    return model.get_base_model() if hasattr(model, 'get_base_model') else model


def _device(model: torch.nn.Module) -> torch.device:
    """Where lm_head is, and so where the loss is computed."""
    return _inner(model).lm_head.weight.device


def _input_device(model: torch.nn.Module) -> torch.device:
    return _inner(model).get_input_embeddings().weight.device


def cards_of(model: torch.nn.Module) -> list[torch.device]:
    """The devices that hold the model's weights, in index order: one unless the model is spread."""
    return sorted({p.device for p in model.parameters()}, key=lambda d: (d.type, -1 if d.index is None else d.index))


def window_loss(model: torch.nn.Module, input_ids, spans: list, chunk: int = 1024) -> tuple[torch.Tensor, int]:
    """Summed loss over the labelled tokens of one window, and their count."""
    inner = _inner(model)
    ids = torch.as_tensor(input_ids, dtype=torch.long).to(_input_device(model))
    positions, targets = label_positions(spans, len(ids))
    hidden = inner.model(input_ids=ids[None], use_cache=False).last_hidden_state[0]
    softcap = inner.config.get_text_config().final_logit_softcapping
    return chunked_loss(hidden, inner.lm_head.weight, positions, ids[targets.to(ids.device)], softcap, chunk), \
        len(targets)


def lr_at(step: int, total: int, warmup: int, peak: float, floor: float = 0.1) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor * peak + (peak - floor * peak) * 0.5 * (1 + math.cos(math.pi * progress))


def crop_window(window: dict, n: int) -> dict | None:
    """The last N tokens of a window and the parts of its spans inside them; None when no label is left."""
    ids = window['input_ids']
    cut = max(0, len(ids) - n)
    spans = [[max(a, cut) - cut, b - cut] for a, b in window['spans'] if b > cut]
    out = {**window, 'input_ids': ids[cut:], 'spans': spans, 'tokens': len(ids) - cut}
    out['labelled'] = len(label_positions(spans, out['tokens'])[1])
    return out if out['labelled'] else None


def plan_steps(windows: list[dict], s: dict) -> list[list[int]]:
    """Groups of window indices, one per optimizer step: shuffled per epoch with the seed, cut at the first of
    epochs, steps and max_token_passes."""
    rng = random.Random(s['seed'])
    plan, tokens = [], 0
    for _ in range(int(s['epochs'])):
        order = list(range(len(windows)))
        rng.shuffle(order)
        for at in range(0, len(order), int(s['accum'])):
            if s['steps'] is not None and len(plan) >= s['steps']:
                return plan
            if s['max_token_passes'] and tokens >= s['max_token_passes']:
                return plan
            group = order[at:at + int(s['accum'])]
            plan.append(group)
            tokens += sum(len(windows[i]['input_ids']) for i in group)
    return plan


def peak_gb(device: torch.device) -> float:
    if device.type == 'cuda':
        return torch.cuda.max_memory_allocated(device) / 2**30
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def reset_peaks(devices: list[torch.device]) -> None:
    for card in (d for d in devices if d.type == 'cuda'):
        torch.cuda.synchronize(card)
        torch.cuda.reset_peak_memory_stats(card)


def peak_fields(devices: list[torch.device]) -> dict:
    """peak_gb of the one device, as before; for several, peak_gb is the sum and peak_gb_cards the peak of each.
    Beside a card the CPU is left out: its figure is the resident size of the process, not memory of a card."""
    devices = [d for d in devices if d.type == 'cuda'] or devices
    peaks = [round(peak_gb(d), 2) for d in devices]
    if len(peaks) == 1:
        return {'peak_gb': peaks[0]}
    return {'peak_gb': round(sum(peaks), 2), 'peak_gb_cards': peaks}


def _adapter_settings(model: torch.nn.Module) -> tuple[int, int]:
    config = model.peft_config['default']
    return int(config.r), int(config.lora_alpha)


def _save_checkpoint(model: torch.nn.Module, out_dir: Path, step: int, base_name: str,
                     shapes: dict | None = None) -> None:
    rank, alpha = _adapter_settings(model)
    root = out_dir / 'checkpoints'
    if shapes is None:
        export_adapter(model, root / f'step-{step}', base_name, rank, alpha)
    else:
        checked_export(model, root / f'step-{step}', base_name, rank, alpha, shapes)
    kept = sorted(root.glob('step-*'), key=lambda p: int(p.name.split('-')[1]))
    for old in kept[:-KEEP_CHECKPOINTS]:
        shutil.rmtree(old)


def refuse_used_out(out_dir: Path) -> None:
    """An earlier run's log would mix with this one, and its checkpoints would upset the rotation."""
    out_dir = Path(out_dir)
    used = [p.name for p in (out_dir / 'steps.jsonl', out_dir / 'checkpoints') if p.exists()]
    if used:
        raise ValueError(f'{out_dir} already holds {" and ".join(used)} of an earlier run; give a new output folder')


def train(model: torch.nn.Module, windows: list[dict], settings: dict, out_dir: Path,
          shapes: dict | None = None, on_step=None) -> dict:
    """AdamW over the LoRA parameters; one line per optimizer step in out_dir/steps.jsonl. With SHAPES, each
    checkpoint export is checked against them. ON_STEP gets each logged row, after its checkpoint; a true answer
    stops the training (stop 'hook')."""
    refuse_used_out(out_dir)
    s = {**DEFAULTS, **settings}
    if s['crop']:
        windows = [w for w in (crop_window(w, int(s['crop'])) for w in windows) if w]
    windows = [w for w in windows if len(label_positions(w['spans'], len(w['input_ids']))[1])]
    if not windows:
        raise ValueError('no window has a labelled token')
    plan = plan_steps(windows, s)
    warmup = round(s['warmup'] * len(plan))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    devices = cards_of(model)
    # A measure before this leaves the peak at its longest length, which would stand in every step row.
    reset_peaks(devices)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=s['lr'], weight_decay=0.0)
    model.train()
    start, stop, totals = time.time(), 'plan', {'steps': 0, 'tokens': 0, 'labelled': 0}
    log = (out_dir / 'steps.jsonl').open('w')
    try:
        for step, group in enumerate(plan):
            began = time.time()
            lr = lr_at(step, len(plan), warmup, s['lr'])
            for g in optimizer.param_groups:
                g['lr'] = lr
            counts = [len(label_positions(windows[i]['spans'], len(windows[i]['input_ids']))[1]) for i in group]
            labelled, tokens, summed = sum(counts), sum(len(windows[i]['input_ids']) for i in group), 0.0
            for i in group:
                loss, _ = window_loss(model, windows[i]['input_ids'], windows[i]['spans'], s['chunk'])
                (loss / labelled).backward()
                summed += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            seconds = time.time() - began
            row = {'step': step + 1, 'loss': summed / labelled, 'tokens': tokens, 'labelled': labelled, 'lr': lr,
                   'seconds': round(seconds, 3), 'tokens_per_s': round(tokens / seconds, 1), **peak_fields(devices)}
            log.write(json.dumps(row) + '\n')
            log.flush()
            print(f'step {row["step"]}/{len(plan)} loss={row["loss"]:.4f} tokens={tokens} labelled={labelled} '
                  f'seconds={seconds:.1f} peak_gb={row["peak_gb"]}', flush=True)
            totals['steps'] = step + 1
            totals['tokens'] += tokens
            totals['labelled'] += labelled
            if s['save_every'] and row['step'] % s['save_every'] == 0:
                _save_checkpoint(model, out_dir, row['step'], s['base_name'], shapes)
            if on_step is not None and on_step(row):
                stop = 'hook'
                break
            if s['time_limit_hours'] and time.time() - start > s['time_limit_hours'] * 3600:
                stop = 'time'
                break
    finally:
        log.close()
        model.eval()
    return {'planned': len(plan), 'stop': stop, 'windows': len(windows),
            'seconds': round(time.time() - start, 1), **totals}


def heldout_loss(model: torch.nn.Module, windows: list[dict], chunk: int = 1024) -> dict:
    """Mean loss per labelled token, adapter off (base) and on."""

    def mean() -> float:
        total, count = 0.0, 0
        for w in windows:
            loss, n = window_loss(model, w['input_ids'], w['spans'], chunk)
            total, count = total + loss.item(), count + n
        return total / count if count else float('nan')

    model.eval()
    with torch.no_grad():
        adapter = mean()
        with model.disable_adapter():
            base = mean()
    return {'base': base, 'adapter': adapter}


def export_tensors(state: dict) -> dict:
    """PEFT's adapter state dict in the served layout, bf16 and contiguous; ValueError on any other key."""
    bad = [k for k in state if not KEY.match(k)]
    if bad:
        raise ValueError(f'{len(bad)} keys outside the served layout, first {bad[0]}')
    return {k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in state.items()}


def safetensors_header(path: Path) -> dict:
    with path.open('rb') as f:
        size = struct.unpack('<Q', f.read(8))[0]
        return json.loads(f.read(size))


def module_of(key: str) -> str:
    return MODULE_PREFIX + key[len(ap.PREFIX):].rsplit('.lora_', 1)[0]


def export_adapter(model: torch.nn.Module, out_dir: Path, base_name: str, rank: int, alpha: int) -> dict:
    """adapter_model.safetensors and adapter_config.json in the served layout, with module_shapes.json and
    adapter_keys.json (the header without offsets, so check still reads the dir once the weights are deleted)."""
    from peft import get_peft_model_state_dict
    out_dir = Path(out_dir)
    tensors = export_tensors(get_peft_model_state_dict(model))
    config = {**ap.adapter_config(rank, alpha, None), 'base_model_name_or_path': base_name}
    stats = ap.write_adapter(out_dir, tensors, config)
    weights = out_dir / 'adapter_model.safetensors'
    stats['sha256'] = hashlib.sha256(weights.read_bytes()).hexdigest()
    names = sorted({module_of(k) for k in tensors})
    shapes = module_shapes_of(_inner(model), names)
    (out_dir / 'module_shapes.json').write_text(json.dumps({k: list(v) for k, v in shapes.items()}, indent=1) + '\n')
    header = {k: {f: v for f, v in entry.items() if f != 'data_offsets'} if k != '__metadata__' else entry
              for k, entry in safetensors_header(weights).items()}
    (out_dir / 'adapter_keys.json').write_text(json.dumps(header, indent=1, sort_keys=True) + '\n')
    return stats


def checked_export(model: torch.nn.Module, out_dir: Path, base_name: str, rank: int, alpha: int,
                   shapes: dict) -> dict:
    """export_adapter, then adapter_problems against SHAPES and the probe config; RuntimeError on any problem."""
    stats = export_adapter(model, out_dir, base_name, rank, alpha)
    problems = adapter_problems(out_dir, shapes, ap.adapter_config(rank, alpha, None))
    if problems:
        raise RuntimeError(f'{out_dir}: {len(problems)} problems in the export: ' + ' | '.join(problems[:5]))
    return stats


def _config_problems(config: dict, reference: dict) -> list[str]:
    problems = [f'config key {k} missing' for k in sorted(set(reference) - set(config))]
    problems += [f'config key {k} not in the sample' for k in sorted(set(config) - set(reference))]
    for key in ('r', 'lora_alpha'):
        if not isinstance(config.get(key), int) or isinstance(config.get(key), bool):
            problems.append(f'config {key} is {config.get(key)!r}, not an integer')
    if config.get('use_dora') is not False:
        problems.append(f'config use_dora is {config.get("use_dora")!r}, not false')
    if config.get('modules_to_save') is not None:
        problems.append(f'config modules_to_save is {config.get("modules_to_save")!r}, not null')
    if config.get('bias') != 'none':
        problems.append(f'config bias is {config.get("bias")!r}, not none')
    targets = config.get('target_modules')
    if not isinstance(targets, list) or not set(targets) <= set(ap.TARGETS):
        problems.append(f'config target_modules {targets!r} not inside {ap.TARGETS}')
    for key in SAME_AS_SAMPLE:
        named = any(p.startswith(f'config {key} ') for p in problems)
        if key in reference and key in config and config[key] != reference[key] and not named:
            problems.append(f'config {key} is {config[key]!r}, the sample has {reference[key]!r}')
    return problems


def adapter_problems(adapter_dir: Path, shapes: dict, reference_config: dict) -> list[str]:
    """Everything the served build would refuse or silently skip; an empty list means pass."""
    adapter_dir = Path(adapter_dir)
    weights, keys = adapter_dir / 'adapter_model.safetensors', adapter_dir / 'adapter_keys.json'
    config_path = adapter_dir / 'adapter_config.json'
    if not config_path.exists():
        return [f'{config_path} missing']
    if weights.exists():
        header = safetensors_header(weights)
    elif keys.exists():
        header = json.loads(keys.read_text())
    else:
        return [f'{weights} missing']
    config = json.loads(config_path.read_text())
    problems = _config_problems(config, reference_config)
    if '__metadata__' in header:
        problems.append('safetensors header has __metadata__')
    found: dict[str, dict[str, list[int]]] = {}
    for key, entry in header.items():
        if key == '__metadata__':
            continue
        if not KEY.match(key):
            problems.append(f'key {key} outside the served layout')
            continue
        if entry['dtype'] != 'BF16':
            problems.append(f'key {key} has dtype {entry["dtype"]}, not BF16')
        found.setdefault(module_of(key), {})[key.rsplit('.', 2)[1]] = entry['shape']
    rank = config.get('r')
    for module in sorted(set(found) - set(shapes)):
        problems.append(f'module {module} is not in the model shapes')
    for module in sorted(set(shapes) - set(found)):
        problems.append(f'module {module} missing from the adapter')
    for module in sorted(set(found) & set(shapes)):
        out_f, in_f = shapes[module]
        for factor, want in (('lora_A', [rank, in_f]), ('lora_B', [out_f, rank])):
            got = found[module].get(factor)
            if got is None:
                problems.append(f'module {module} lacks {factor}')
            elif list(got) != want:
                problems.append(f'module {module} {factor} shape {list(got)}, expected {want}')
    # The sample's own list names its toy layers, so the list is checked against the adapter's layers instead.
    layers = config.get('layers_to_transform')
    if layers is not None:
        held = {int(m[len(MODULE_PREFIX) + 1:].split('.')[0]) for m in found}
        outside = sorted(held - set(layers if isinstance(layers, list) else [layers]))
        if outside:
            problems.append(f'config layers_to_transform {layers!r} leaves out adapter layers {outside}')
    return problems


def _last_logprobs(model: torch.nn.Module, ids: torch.Tensor) -> torch.Tensor:
    logits = model(input_ids=ids[None].to(_input_device(model)), logits_to_keep=1).logits[0, -1]
    return torch.log_softmax(logits.float(), dim=-1)


def load_exported(base: torch.nn.Module, adapter_dir: Path):
    """PEFT model of an exported adapter on exactly the modules its keys name. The served config's short target
    names would also match the projections of the vision and audio towers, which are not nn.Linear and which PEFT
    refuses to wrap."""
    from peft import LoraConfig, PeftModel
    config = LoraConfig.from_pretrained(str(adapter_dir))
    keys = safetensors_header(Path(adapter_dir) / 'adapter_model.safetensors')
    config.target_modules = sorted({module_of(k) for k in keys if k != '__metadata__'})
    return PeftModel.from_pretrained(base, str(adapter_dir), config=config)


def last_logprobs(model: torch.nn.Module, input_ids) -> torch.Tensor:
    """Float32 log-probabilities of the position after INPUT_IDS, on the CPU."""
    model.eval()
    with torch.no_grad():
        return _last_logprobs(model, torch.as_tensor(input_ids, dtype=torch.long)).cpu()


def reloaded_logprobs(adapter_dir: Path, base_factory, input_ids) -> torch.Tensor:
    """last_logprobs of the exported adapter reloaded by PEFT on a new base, freed before this returns. A caller
    short of memory frees its own model first, so the two never coexist."""
    reloaded = load_exported(base_factory(), adapter_dir)
    logprobs = last_logprobs(reloaded, input_ids)
    del reloaded
    gc.collect()
    return logprobs


def reload_difference(model: torch.nn.Module, adapter_dir: Path, base_factory, input_ids) -> float:
    """Largest difference of last-position log-probabilities between MODEL and the adapter reloaded by PEFT."""
    mine = last_logprobs(model, input_ids)
    return (mine - reloaded_logprobs(adapter_dir, base_factory, input_ids)).abs().max().item()


def round_adapter(model: torch.nn.Module, dtype=torch.bfloat16) -> None:
    """Round the trainable weights in place to the values export_tensors writes, keeping their dtype, so a
    comparison with the reloaded export measures the export and the reload, not the rounding."""
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.copy_(p.to(dtype))


def _top(logprobs: torch.Tensor) -> dict:
    values, ids = torch.topk(logprobs, TOP)
    return {'ids': ids.tolist(), 'logprobs': [round(v, 5) for v in values.tolist()]}


def canary(model: torch.nn.Module, prompts: list[dict]) -> list[dict]:
    """Per prompt the top token ids and log-probabilities of the first generated position, adapter off and on."""
    model.eval()
    rows = []
    with torch.no_grad():
        for prompt in prompts:
            ids = torch.as_tensor(prompt['input_ids'], dtype=torch.long)
            on = _last_logprobs(model, ids).cpu()
            with model.disable_adapter():
                off = _last_logprobs(model, ids).cpu()
            rows.append({'name': prompt.get('name'), 'tokens': len(ids), 'base': _top(off), 'adapter': _top(on),
                         'shift_max': (on - off).abs().max().item()})
    return rows


def measure_window(windows: list[dict], length: int) -> dict | None:
    """The window a training pass of LENGTH tokens sees, as crop_window gives it: the end of the longest window when
    it is that long ('longest'), else the end of the windows joined in order, cycled when they are shorter
    ('joined'). None when the cut holds no labelled token."""
    if not any(len(w['input_ids']) for w in windows):
        raise ValueError(f'the {len(windows)} windows hold no token')
    longest = max(windows, key=lambda w: len(w['input_ids']))
    if len(longest['input_ids']) >= length:
        window = crop_window(longest, length)
        return window and {**window, 'cut': 'longest'}
    ids, spans = [], []
    while len(ids) < length:
        for w in windows:
            spans += [[a + len(ids), b + len(ids)] for a, b in w['spans']]
            ids += list(w['input_ids'])
            if len(ids) >= length:
                break
    window = crop_window({'input_ids': ids, 'spans': spans}, length)
    return window and {**window, 'cut': 'joined'}


def measure(model: torch.nn.Module, windows: list[dict], lengths: list[int], chunk: int = 1024) -> list[dict]:
    """One forward and backward pass per length on measure_window's cut: seconds, tokens per second, peak memory.
    A cut without a label is an error row. A raised error leaves no gradient behind, so the caller can free the
    memory and go on."""
    devices = cards_of(model)
    cards = [d for d in devices if d.type == 'cuda']
    model.train()
    rows = []
    try:
        for length in lengths:
            window = measure_window(windows, length)
            if window is None:
                rows.append({'length': length, 'error': NO_LABEL})
                print(json.dumps(rows[-1]), flush=True)
                continue
            reset_peaks(cards)
            began = time.time()
            loss, count = window_loss(model, window['input_ids'], window['spans'], chunk)
            (loss / max(count, 1)).backward()
            for card in cards:
                torch.cuda.synchronize(card)
            seconds = time.time() - began
            model.zero_grad(set_to_none=True)
            rows.append({'length': length, 'cut': window['cut'], 'labelled': count, 'seconds': round(seconds, 2),
                         'tokens_per_s': round(length / seconds, 1), **peak_fields(devices)})
            print(json.dumps(rows[-1]), flush=True)
    finally:
        model.zero_grad(set_to_none=True)
        model.eval()
    return rows


def read_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def crash_export(model: torch.nn.Module, out: Path, base_name: str, rank: int, alpha: int, shapes: dict) -> None:
    """Keep the steps trained since the last checkpoint; never raises, so the training error stays the one seen."""
    crash = out / CRASH_DIR
    try:
        export_adapter(model, crash, base_name, rank, alpha)
        problems = adapter_problems(crash, shapes, ap.adapter_config(rank, alpha, None))
        print(f'training stopped by an error; the adapter as it stood is exported to {crash} '
              f'({len(problems)} problems{": " + " | ".join(problems[:3]) if problems else ""})',
              file=sys.stderr, flush=True)
    except Exception as exc:
        print(f'training stopped by an error, and the crash export to {crash} failed: {type(exc).__name__}: {exc}',
              file=sys.stderr, flush=True)


def cmd_train(args) -> int:
    out = Path(args.out)
    refuse_used_out(out)
    windows = read_jsonl(args.train)
    model = load_base(Path(args.model), args.device)
    text_cfg = model.config.get_text_config()
    names = target_modules(model, text_cfg)
    # The loaded config folds the global head sizes into per_layer_config, so the shapes come from the file.
    raw_cfg = json.loads((Path(args.model) / 'config.json').read_text())
    differences = shape_differences(model, names, raw_cfg)
    if differences:
        print(f'{len(differences)} differences between the modules picked and the config; nothing trained:',
              *differences[:20], sep='\n', file=sys.stderr)
        return 1
    shapes = module_shapes_of(model, names)
    # LoRA A starts random, so the seed has to reach torch before attach for two runs to start alike.
    torch.manual_seed(args.seed)
    peft_model = attach(model, names, args.rank, args.alpha)
    settings = {k: getattr(args, k) for k in DEFAULTS}
    summary = {'settings': {**settings, 'rank': args.rank, 'alpha': args.alpha}, 'modules': len(names),
               'trainable': sum(p.numel() for p in peft_model.parameters() if p.requires_grad)}
    try:
        summary['train'] = train(peft_model, windows, settings, out, shapes)
    except BaseException:
        crash_export(peft_model, out, args.base_name, args.rank, args.alpha, shapes)
        raise
    summary['export'] = checked_export(peft_model, out / 'adapter', args.base_name, args.rank, args.alpha, shapes)
    if args.heldout:
        summary['heldout'] = heldout_loss(peft_model, read_jsonl(args.heldout), args.chunk)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary))
    return 0


def cmd_measure(args) -> int:
    model = load_base(Path(args.model), args.device)
    peft_model = attach(model, target_modules(model, model.config.get_text_config()))
    measure(peft_model, read_jsonl(args.train), [int(x) for x in args.lengths.split(',')], args.chunk)
    return 0


def cmd_canary(args) -> int:
    model = load_exported(load_base(Path(args.model), args.device), Path(args.adapter))
    config = json.loads((Path(args.adapter) / 'adapter_config.json').read_text())
    # g3 holds these against the served adapter's config, so a canary of the adapter before a rescale is refused.
    settings = {'r': config.get('r'), 'lora_alpha': config.get('lora_alpha')}
    rows = [{**row, **settings} for row in canary(model, read_jsonl(args.prompts))]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=1) + '\n')
    for row in rows:
        print(f'{row["name"]} base_top1={row["base"]["ids"][0]} adapter_top1={row["adapter"]["ids"][0]} '
              f'shift_max={row["shift_max"]:.4f}')
    return 0


def cmd_check(args) -> int:
    adapter_dir = Path(args.adapter_dir)
    reference = json.loads((Path(args.sample) / 'adapter_config.json').read_text())
    if args.config:
        shapes = config_shapes(json.loads(Path(args.config).read_text()))
    else:
        path = Path(args.shapes) if args.shapes else adapter_dir / 'module_shapes.json'
        shapes = {k: tuple(v) for k, v in json.loads(path.read_text()).items()}
    problems = adapter_problems(adapter_dir, shapes, reference)
    for problem in problems:
        print(problem)
    print(f'{adapter_dir}: {len(problems)} problems, {len(shapes)} modules expected')
    return 1 if problems else 0


def rescale(adapter_dir: Path, alpha: int) -> int:
    """Set lora_alpha in adapter_config.json, written as write_adapter writes it; the weights stay as they are.
    Returns the alpha it replaced."""
    path = Path(adapter_dir) / 'adapter_config.json'
    config = json.loads(path.read_text())
    before = config['lora_alpha']
    config['lora_alpha'] = alpha
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + '\n')
    return before


def cmd_rescale(args) -> int:
    if args.alpha <= 0:
        raise SystemExit(f'--alpha must be a positive integer, not {args.alpha}')
    before = rescale(Path(args.adapter_dir), args.alpha)
    print(f'{args.adapter_dir}: lora_alpha {before} -> {args.alpha}')
    return 0


def main(argv: list[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap_.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train', help='train, export the adapter to OUT/adapter, and score the held-out windows')
    t.add_argument('--model', required=True)
    t.add_argument('--train', required=True)
    t.add_argument('--heldout')
    t.add_argument('--out', required=True)
    t.add_argument('--base-name', default=DEFAULTS['base_name'])
    t.add_argument('--rank', type=int, default=16)
    t.add_argument('--alpha', type=int, default=16)
    t.add_argument('--lr', type=float, default=DEFAULTS['lr'])
    t.add_argument('--epochs', type=int, default=DEFAULTS['epochs'])
    t.add_argument('--accum', type=int, default=DEFAULTS['accum'])
    t.add_argument('--warmup', type=float, default=DEFAULTS['warmup'], help='share of the planned steps')
    t.add_argument('--max-token-passes', type=float, default=DEFAULTS['max_token_passes'])
    t.add_argument('--steps', type=int, default=DEFAULTS['steps'])
    t.add_argument('--chunk', type=int, default=DEFAULTS['chunk'])
    t.add_argument('--crop', type=int, default=DEFAULTS['crop'], help='keep the last N tokens of each window')
    t.add_argument('--save-every', type=int, default=DEFAULTS['save_every'])
    t.add_argument('--time-limit-hours', type=float, default=DEFAULTS['time_limit_hours'])
    t.add_argument('--device', default='cuda')
    t.add_argument('--seed', type=int, default=DEFAULTS['seed'])
    t.set_defaults(func=cmd_train)
    m = sub.add_parser('measure', help='seconds and peak memory of one training pass per window length')
    m.add_argument('--model', required=True)
    m.add_argument('--train', required=True)
    m.add_argument('--lengths', default='8000,16000,30000')
    m.add_argument('--chunk', type=int, default=DEFAULTS['chunk'])
    m.add_argument('--device', default='cuda')
    m.set_defaults(func=cmd_measure)
    c = sub.add_parser('canary', help='top log-probabilities of the first generated position, adapter off and on')
    c.add_argument('--model', required=True)
    c.add_argument('--adapter', required=True)
    c.add_argument('--prompts', required=True)
    c.add_argument('--out', required=True)
    c.add_argument('--device', default='cuda')
    c.set_defaults(func=cmd_canary)
    k = sub.add_parser('check', help='list what the served build would refuse; exit 1 on any problem')
    k.add_argument('adapter_dir')
    k.add_argument('--sample', required=True, help='directory of the organizers\' sample adapter_config.json')
    shapes = k.add_mutually_exclusive_group()
    shapes.add_argument('--shapes', help='module_shapes.json (default: the one in ADAPTER_DIR)')
    shapes.add_argument('--config', help='config.json of the base model')
    k.set_defaults(func=cmd_check)
    r = sub.add_parser('rescale', help='rewrite lora_alpha in adapter_config.json, nothing else')
    r.add_argument('adapter_dir')
    r.add_argument('--alpha', type=int, required=True)
    r.set_defaults(func=cmd_rescale)
    args = ap_.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
