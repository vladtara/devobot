"""config_shapes against the modules transformers builds. Kept apart from test_train_lora.py, which the rehearsal
kernel copies alone: these tests read the E2B config fixture."""

import json
from pathlib import Path

import pytest
import torch
from transformers import Gemma4Config, Gemma4ForConditionalGeneration

import adapter_probe as ap
import train_lora as tl

E2B = Path(__file__).resolve().parent / 'fixtures' / 'train' / 'config.e2b.json'


def built_shapes(config: dict) -> dict[str, tuple[int, int]]:
    """The shapes of the modules target_modules picks on the model transformers builds from CONFIG, on the meta
    device so that every dimension stays full size without allocating it."""
    with torch.device('meta'):
        model = Gemma4ForConditionalGeneration(Gemma4Config.from_dict(config))
    return tl.module_shapes_of(model, tl.target_modules(model, model.config.get_text_config()))


def e2b() -> dict:
    return {k: v for k, v in json.loads(E2B.read_text()).items() if k != 'quantization_config'}


def test_config_shapes_of_e2b_equal_the_modules_transformers_builds():
    config = e2b()
    assert config['audio_config'] and config['vision_config']
    assert config['text_config']['num_global_key_value_heads'] is None
    shapes = tl.config_shapes(config)
    assert shapes == built_shapes(config) == tl.config_shapes(config['text_config'])
    assert len(shapes) == 205 and 2 * len(shapes) == 410
    assert sum(16 * (out_f + in_f) for out_f, in_f in shapes.values()) == 24_158_208


TEXT = {'hidden_size': 64, 'intermediate_size': 128, 'num_hidden_layers': 6, 'num_attention_heads': 2,
        'head_dim': 16, 'num_key_value_heads': 2, 'hidden_size_per_layer_input': 0, 'vocab_size': 512,
        'vocab_size_per_layer_input': 512, 'sliding_window': 8, 'num_kv_shared_layers': 0,
        'layer_types': ['sliding_attention', 'sliding_attention', 'full_attention'] * 2}


@pytest.mark.parametrize('k_eq_v', [False, True])
def test_config_shapes_follow_transformers_where_the_global_keys_are_left_out(k_eq_v):
    # transformers reads a missing global_head_dim as 512 and a null num_global_key_value_heads as the plain count.
    text = {**TEXT, 'attention_k_eq_v': k_eq_v, 'num_global_key_value_heads': None}
    config = {'text_config': text, 'vision_config': None, 'audio_config': None}
    shapes = tl.config_shapes(config)
    assert shapes == built_shapes(config)
    if not k_eq_v:
        assert shapes['model.language_model.layers.2.self_attn.k_proj'] == (2 * 512, 64)


def test_check_reads_the_whole_config_file(tmp_path, capsys):
    shapes = tl.config_shapes(e2b())
    header = {}
    for name, (out_f, in_f) in shapes.items():
        key = ap.PREFIX + name[len(tl.MODULE_PREFIX):]
        header[f'{key}.lora_A.weight'] = {'dtype': 'BF16', 'shape': [16, in_f]}
        header[f'{key}.lora_B.weight'] = {'dtype': 'BF16', 'shape': [out_f, 16]}
    adapter, sample = tmp_path / 'adapter', tmp_path / 'sample'
    for folder in (adapter, sample):
        folder.mkdir()
        (folder / 'adapter_config.json').write_text(json.dumps(ap.adapter_config(16, 16, None)))
    (adapter / 'adapter_keys.json').write_text(json.dumps(header))
    assert tl.main(['check', str(adapter), '--sample', str(sample), '--config', str(E2B)]) == 0
    assert '0 problems, 205 modules expected' in capsys.readouterr().out
