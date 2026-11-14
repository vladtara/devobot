import json

import pytest
from adk_submission import VllmConfig, VllmServer, discover_adapters
from safetensors import safe_open

import adapter_probe as ap

# Two sliding layers and one global layer, in the proportions of the 31B text config.
CFG = {'hidden_size': 48, 'intermediate_size': 192, 'num_attention_heads': 4, 'head_dim': 8,
       'num_key_value_heads': 2, 'global_head_dim': 16, 'num_global_key_value_heads': 1,
       'attention_k_eq_v': True, 'num_hidden_layers': 3,
       'layer_types': ['sliding_attention', 'sliding_attention', 'full_attention']}


def test_shapes_of_a_sliding_and_a_global_layer():
    sliding, glob = ap.module_shapes(CFG, 0), ap.module_shapes(CFG, 2)
    assert sliding['self_attn.q_proj'] == (32, 48) and sliding['self_attn.v_proj'] == (16, 48)
    assert glob['self_attn.q_proj'] == (64, 48) and glob['self_attn.k_proj'] == (16, 48)
    assert 'self_attn.v_proj' not in glob and glob['self_attn.o_proj'] == (48, 64)
    assert sliding['mlp.down_proj'] == glob['mlp.down_proj'] == (48, 192)


def test_shapes_of_the_31b_config_match_the_organizers_sample():
    cfg = {'hidden_size': 5376, 'intermediate_size': 21504, 'num_attention_heads': 32, 'head_dim': 256,
           'num_key_value_heads': 16, 'global_head_dim': 512, 'num_global_key_value_heads': 4,
           'attention_k_eq_v': True, 'layer_types': ['sliding_attention'] * 5 + ['full_attention']}
    assert ap.module_shapes(cfg, 0)['self_attn.q_proj'] == (8192, 5376)
    assert ap.module_shapes(cfg, 0)['self_attn.o_proj'] == (5376, 8192)
    assert ap.module_shapes(cfg, 5)['self_attn.q_proj'] == (16384, 5376)
    assert ap.module_shapes(cfg, 5)['self_attn.k_proj'] == (2048, 5376)


def test_both_factors_are_non_zero_and_bf16():
    tensors = ap.probe_tensors(CFG, [0, 2], rank=4, std=0.03, seed=0)
    assert len(tensors) == 2 * (7 + 6)
    assert all(str(t.dtype) == 'torch.bfloat16' and t.float().abs().sum() > 0 for t in tensors.values())
    assert tensors[f'{ap.PREFIX}.0.self_attn.q_proj.lora_A.weight'].shape == (4, 48)
    assert tensors[f'{ap.PREFIX}.0.self_attn.q_proj.lora_B.weight'].shape == (32, 4)
    again = ap.probe_tensors(CFG, [0, 2], rank=4, std=0.03, seed=0)
    assert all((tensors[k].float() == again[k].float()).all() for k in tensors)


def test_alias_keys_store_the_same_tensor_under_both_layer_names():
    tensors = ap.probe_tensors(CFG, [1], rank=4, std=0.03, seed=0, alias_keys=True)
    assert len(tensors) == 2 * 2 * 7
    a = tensors[f'{ap.PREFIX}.1.mlp.up_proj.lora_B.weight']
    b = tensors[f'{ap.ALIAS_PREFIX}.1.mlp.up_proj.lora_B.weight']
    assert (a.float() == b.float()).all()


def test_the_harness_reads_the_rank_and_builds_the_lora_flags(tmp_path):
    sub = tmp_path / 'sub'
    out = sub / 'adapters' / 'probe'
    stats = ap.write_adapter(out, ap.probe_tensors(CFG, [0, 2], 16, 0.03, 0), ap.adapter_config(16, 16, [0, 2]))
    assert stats['tensors'] == 26 and stats['bytes'] == (out / 'adapter_model.safetensors').stat().st_size
    with safe_open(str(out / 'adapter_model.safetensors'), 'pt') as f:
        assert f.metadata() is None and len(list(f.keys())) == 26
    config = json.loads((out / 'adapter_config.json').read_text())
    assert config['r'] == 16 and config['lora_alpha'] == 16 and config['use_dora'] is False
    assert config['modules_to_save'] is None and config['bias'] == 'none' and config['rank_pattern'] == {}
    found = discover_adapters(str(sub), adapter_extensions={'.safetensors'})
    assert sorted(found.adapters) == ['probe'] and found.adapters['probe'].rank == 16
    cmd = VllmServer(VllmConfig(model='m', enable_lora=True, max_loras=1, max_lora_rank=16),
                     adapter_manifest=found).build_cmd()
    at = cmd.index('--enable-lora')
    assert cmd[at:at + 5] == ['--enable-lora', '--max-loras', '1', '--max-lora-rank', '16']
    assert cmd[cmd.index('--lora-modules') + 1].startswith('probe=')


def test_adapter_line_follows_the_model_line():
    text = 'name: coder\nmodel: gemma-4-31b-it-qat-w4a16-ct\ninstruction: x\n'
    assert ap.with_adapter_line(text, 'probe') == ('name: coder\nmodel: gemma-4-31b-it-qat-w4a16-ct\n'
                                                   'adapter: probe\ninstruction: x\n')
    with pytest.raises(ValueError):
        ap.with_adapter_line(text + 'adapter: other\n', 'probe')
    with pytest.raises(ValueError):
        ap.with_adapter_line('name: coder\n', 'probe')


def test_layers_argument():
    assert ap.parse_layers('all', 3) is None and ap.parse_layers('0,2', 3) == [0, 2]
    with pytest.raises(ValueError):
        ap.parse_layers('0,3', 3)
