"""Build a random-weight PEFT LoRA probe adapter for Gemma 4 31B from its config.json alone, with no base weights.

The probe answers one question before any training is paid for: does the serving stack apply an adapter on this
model, and what does it cost in speed (gate G0, candidates/adapter-probe.notes.md). Both LoRA factors are drawn
non-zero, so the adapter changes the output from the first token on. The shapes follow the text config layer by
layer, because the global layers differ from the sliding ones (.docs/research/2026-11-14-adapter/serving-contract.md,
section 4).

  adapter_probe.py build CONFIG_JSON OUT_DIR [--rank 16] [--alpha 16] [--std 0.03]
                         [--layers 0,5,30,58,59 | --layers all] [--seed 0] [--alias-keys]
  adapter_probe.py agent AGENT_YAML NAME     prints the agent file with an adapter line under every model line
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from safetensors.torch import save_file

PREFIX = 'base_model.model.model.language_model.layers'
# vLLM 0.19.1 registers every decoder layer under this second name too (serving contract, section 5, finding 3).
ALIAS_PREFIX = 'base_model.model.model.language_model.self_decoder.decoder_layers'
TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
BASE_MODEL = 'google/gemma-4-31b-it-qat-w4a16-ct'
MODEL_LINE = re.compile(r'(\s*)model:\s*\S')
ADAPTER_LINE = re.compile(r'\s*adapter:')


def module_shapes(text_cfg: dict, layer: int) -> dict[str, tuple[int, int]]:
    """(out_features, in_features) of every linear module of one decoder layer."""
    hidden, inter, heads = text_cfg['hidden_size'], text_cfg['intermediate_size'], text_cfg['num_attention_heads']
    k_eq_v = bool(text_cfg.get('attention_k_eq_v'))
    is_global = text_cfg['layer_types'][layer] == 'full_attention'
    head_dim = text_cfg['global_head_dim'] if is_global else text_cfg['head_dim']
    kv_heads = (text_cfg['num_global_key_value_heads'] if is_global and k_eq_v
                else text_cfg['num_key_value_heads'])
    shapes = {
        'self_attn.q_proj': (heads * head_dim, hidden),
        'self_attn.k_proj': (kv_heads * head_dim, hidden),
        'self_attn.o_proj': (hidden, heads * head_dim),
        'mlp.gate_proj': (inter, hidden),
        'mlp.up_proj': (inter, hidden),
        'mlp.down_proj': (hidden, inter),
    }
    # A global layer with attention_k_eq_v reuses the key projection as the value and has no v_proj.
    if not (is_global and k_eq_v):
        shapes['self_attn.v_proj'] = (kv_heads * head_dim, hidden)
    return shapes


def probe_tensors(text_cfg: dict, layers: list[int], rank: int, std: float, seed: int,
                  alias_keys: bool = False) -> dict[str, torch.Tensor]:
    """lora_A and lora_B of every linear module of the given layers, both drawn from N(0, std^2), in bf16."""
    gen = torch.Generator().manual_seed(seed)
    prefixes = [PREFIX, ALIAS_PREFIX] if alias_keys else [PREFIX]
    tensors: dict[str, torch.Tensor] = {}
    for i in layers:
        for name, (out_f, in_f) in module_shapes(text_cfg, i).items():
            a = (torch.randn(rank, in_f, generator=gen) * std).to(torch.bfloat16)
            b = (torch.randn(out_f, rank, generator=gen) * std).to(torch.bfloat16)
            for prefix in prefixes:
                tensors[f'{prefix}.{i}.{name}.lora_A.weight'] = a
                tensors[f'{prefix}.{i}.{name}.lora_B.weight'] = b
    return tensors


def adapter_config(rank: int, alpha: int, layers: list[int] | None) -> dict:
    """The keys of the organizers' sample adapter_config.json, set for this probe."""
    return {
        'alpha_pattern': {},
        'auto_mapping': None,
        'base_model_name_or_path': BASE_MODEL,
        'bias': 'none',
        'fan_in_fan_out': False,
        'inference_mode': True,
        'init_lora_weights': True,
        'layer_replication': None,
        'layers_pattern': None,
        'layers_to_transform': layers,
        'loftq_config': {},
        'lora_alpha': alpha,
        'lora_dropout': 0.0,
        'megatron_config': None,
        'megatron_core': 'megatron.core',
        'modules_to_save': None,
        'peft_type': 'LORA',
        'r': rank,
        'rank_pattern': {},
        'revision': None,
        'target_modules': list(TARGETS),
        'task_type': 'CAUSAL_LM',
        'use_dora': False,
        'use_rslora': False,
    }


def write_adapter(out_dir: Path, tensors: dict, config: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = out_dir / 'adapter_model.safetensors'
    # save_file refuses tensors that share memory, and the alias keys hold the same tensor twice.
    save_file({k: v.clone() for k, v in tensors.items()}, str(weights))
    (out_dir / 'adapter_config.json').write_text(json.dumps(config, indent=2, sort_keys=True) + '\n')
    return {'tensors': len(tensors), 'parameters': sum(t.numel() for t in tensors.values()),
            'bytes': weights.stat().st_size}


def with_adapter_line(agent_yaml: str, name: str) -> str:
    """The agent file with 'adapter: NAME' after every model line, at that line's indentation."""
    lines = agent_yaml.splitlines(keepends=True)
    if any(ADAPTER_LINE.match(line) for line in lines):
        raise ValueError('the agent file already names an adapter')
    out, found = [], False
    for line in lines:
        match = MODEL_LINE.match(line)
        if match and not line.endswith('\n'):
            line += '\n'
        out.append(line)
        if match:
            found = True
            out.append(f'{match.group(1)}adapter: {name}\n')
    if not found:
        raise ValueError('the agent file has no model line')
    return ''.join(out)


def parse_layers(text: str, count: int) -> list[int] | None:
    """Layer numbers separated by commas; 'all' gives None, which PEFT reads as every layer."""
    if text == 'all':
        return None
    try:
        layers = [int(x) for x in text.split(',') if x.strip()]
    except ValueError:
        raise ValueError(f'--layers takes layer numbers separated by commas or all, got {text!r}')
    bad = [i for i in layers if not 0 <= i < count]
    if bad or not layers:
        raise ValueError(f'--layers must name layers from 0 to {count - 1}, got {text!r}')
    return layers


def build(args: argparse.Namespace) -> None:
    text_cfg = json.loads(Path(args.config).read_text())['text_config']
    count = text_cfg['num_hidden_layers']
    try:
        layers = parse_layers(args.layers, count)
    except ValueError as exc:
        raise SystemExit(str(exc))
    tensors = probe_tensors(text_cfg, list(range(count)) if layers is None else layers, args.rank, args.std,
                            args.seed, args.alias_keys)
    stats = write_adapter(Path(args.out_dir), tensors, adapter_config(args.rank, args.alpha, layers))
    print(f'{stats["tensors"]} tensors, {stats["parameters"]:,} parameters, {stats["bytes"] / 1e6:.1f} MB')


def agent(args: argparse.Namespace) -> None:
    try:
        print(with_adapter_line(Path(args.agent_yaml).read_text(), args.name), end='')
    except ValueError as exc:
        raise SystemExit(f'{args.agent_yaml}: {exc}')


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build', help='write adapter_model.safetensors and adapter_config.json to OUT_DIR')
    b.add_argument('config', help='config.json of the base model')
    b.add_argument('out_dir')
    b.add_argument('--rank', type=int, default=16)
    b.add_argument('--alpha', type=int, default=16)
    b.add_argument('--std', type=float, default=0.03)
    b.add_argument('--layers', default='0,5,30,58,59', help='layer numbers separated by commas, or all')
    b.add_argument('--seed', type=int, default=0)
    b.add_argument('--alias-keys', action='store_true',
                   help='store every tensor a second time under the self_decoder.decoder_layers name')
    b.set_defaults(run=build)
    a = sub.add_parser('agent', help='print AGENT_YAML with an adapter line under every model line')
    a.add_argument('agent_yaml')
    a.add_argument('name')
    a.set_defaults(run=agent)
    args = ap.parse_args(argv)
    args.run(args)


if __name__ == '__main__':
    main()
