import json
import math

import pytest
import torch
from transformers import Gemma4Config, Gemma4ForConditionalGeneration

import adapter_probe as ap
import train_lora as tl


def tiny(k_eq_v: bool, shared: int, seed: int = 0) -> Gemma4ForConditionalGeneration:
    text = {'hidden_size': 64, 'intermediate_size': 128, 'num_hidden_layers': 6, 'num_attention_heads': 2,
            'head_dim': 16, 'global_head_dim': 32, 'num_key_value_heads': 1, 'num_global_key_value_heads': 1,
            'attention_k_eq_v': k_eq_v, 'num_kv_shared_layers': shared,
            'hidden_size_per_layer_input': 8 if shared else 0, 'vocab_size': 512,
            'vocab_size_per_layer_input': 512, 'sliding_window': 8,
            'layer_types': ['sliding_attention', 'sliding_attention', 'full_attention'] * 2,
            'final_logit_softcapping': 30.0}
    torch.manual_seed(seed)
    return Gemma4ForConditionalGeneration(Gemma4Config(text_config=text, vision_config=None,
                                                       audio_config=None)).eval()


def test_targets_leave_out_the_attention_of_key_equals_value_layers():
    model = tiny(k_eq_v=True, shared=0)
    names = tl.target_modules(model, model.config.get_text_config())
    assert 'model.language_model.layers.0.self_attn.v_proj' in names
    assert not any(n.startswith('model.language_model.layers.2.self_attn.') for n in names)
    assert 'model.language_model.layers.2.mlp.down_proj' in names and len(names) == 4 * 7 + 2 * 3


def test_targets_of_a_model_with_shared_key_value_layers():
    model = tiny(k_eq_v=False, shared=2)
    names = tl.target_modules(model, model.config.get_text_config())
    assert 'model.language_model.layers.5.self_attn.q_proj' in names
    assert 'model.language_model.layers.5.self_attn.k_proj' not in names
    assert len(names) == 4 * 7 + 2 * 5 and not any('per_layer' in n for n in names)


def test_label_positions_predict_the_labelled_tokens():
    pos, tgt = tl.label_positions([[0, 2], [5, 7]], 6)
    assert tgt.tolist() == [1, 5] and pos.tolist() == [0, 4]


def test_chunked_loss_equals_the_model_loss():
    model = tiny(k_eq_v=True, shared=0)
    ids = torch.randint(5, 500, (1, 40))
    pos, tgt = tl.label_positions([[12, 20], [30, 40]], 40)
    labels = torch.full_like(ids, -100)
    labels[0, tgt] = ids[0, tgt]
    with torch.no_grad():
        reference = model(input_ids=ids, labels=labels).loss
        hidden = model.model(input_ids=ids).last_hidden_state[0]
        mine = tl.chunked_loss(hidden, model.lm_head.weight, pos, ids[0, tgt], 30.0, chunk=5) / len(tgt)
        total, count = tl.window_loss(model, ids[0], [[12, 20], [30, 40]], chunk=7)
    assert torch.allclose(mine, reference, atol=1e-4) and count == len(tgt)
    assert torch.allclose(total / count, reference, atol=1e-4)


def test_learning_rate_warms_up_then_decays_to_the_floor():
    assert tl.lr_at(0, 100, 4, 1e-4) == pytest.approx(2.5e-5)
    assert tl.lr_at(4, 100, 4, 1e-4) == pytest.approx(1e-4)
    assert tl.lr_at(100, 100, 4, 1e-4) == pytest.approx(1e-5)


CFG = {'hidden_size': 48, 'intermediate_size': 192, 'num_attention_heads': 4, 'head_dim': 8,
       'num_key_value_heads': 2, 'global_head_dim': 16, 'num_global_key_value_heads': 1,
       'attention_k_eq_v': True, 'num_hidden_layers': 3,
       'layer_types': ['sliding_attention', 'sliding_attention', 'full_attention']}


def reference_adapter(tmp_path, **config):
    shapes = {f'model.language_model.layers.{i}.{m}': s for i in (0, 1) for m, s in ap.module_shapes(CFG, i).items()}
    out = tmp_path / 'a'
    ap.write_adapter(out, ap.probe_tensors(CFG, [0, 1], 4, 0.03, 0), {**ap.adapter_config(4, 4, None), **config})
    return out, shapes


def test_a_probe_shaped_adapter_has_no_problems(tmp_path):
    out, shapes = reference_adapter(tmp_path)
    assert tl.adapter_problems(out, shapes, ap.adapter_config(4, 4, None)) == []


def test_problems_name_a_missing_module_a_wrong_shape_and_a_config_key(tmp_path):
    out, shapes = reference_adapter(tmp_path, use_dora=True)
    shapes['model.language_model.layers.1.mlp.up_proj'] = (999, 48)
    shapes['model.language_model.layers.2.mlp.up_proj'] = (192, 48)
    problems = ' | '.join(tl.adapter_problems(out, shapes, ap.adapter_config(4, 4, None)))
    assert 'use_dora' in problems and 'layers.1.mlp.up_proj' in problems and 'layers.2.mlp.up_proj' in problems


def test_export_refuses_a_key_outside_the_served_layout():
    good = {f'{ap.PREFIX}.0.self_attn.q_proj.lora_A.weight': torch.zeros(4, 48)}
    assert tl.export_tensors(good)[next(iter(good))].dtype == torch.bfloat16
    with pytest.raises(ValueError):
        tl.export_tensors({'base_model.model.model.language_model.layers.0.per_layer_projection.lora_A.weight':
                           torch.zeros(4, 48)})
    with pytest.raises(ValueError):
        tl.export_tensors({'base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight': torch.zeros(4, 48)})


def test_peft_trains_exports_and_reloads(tmp_path):
    # Skips here, where PEFT is not installed; the rehearsal kernel runs it.
    pytest.importorskip('peft')
    model = tiny(k_eq_v=True, shared=2)
    names = tl.target_modules(model, model.config.get_text_config())
    shapes = tl.module_shapes_of(model, names)
    pm = tl.attach(model, names, rank=4, alpha=4)
    assert sum(p.numel() for p in pm.parameters() if p.requires_grad) == sum(4 * (o + i) for o, i in shapes.values())
    frozen = {n: p.detach().clone() for n, p in pm.named_parameters() if not p.requires_grad}
    windows = [{'input_ids': torch.randint(5, 500, (24,)).tolist(), 'spans': [[10, 24]], 'tokens': 24, 'labelled': 14}]
    tl.train(pm, windows, {'lr': 1e-2, 'epochs': 3, 'accum': 1, 'warmup': 0.0, 'chunk': 8, 'seed': 0}, tmp_path / 'run')
    assert all(torch.equal(p, frozen[n]) for n, p in pm.named_parameters() if not p.requires_grad)
    stats = tl.export_adapter(pm, tmp_path / 'a', 'tiny', rank=4, alpha=4)
    assert stats['tensors'] == 2 * len(names)
    assert tl.adapter_problems(tmp_path / 'a', shapes, {**ap.adapter_config(4, 4, None)}) == []
    ids = torch.tensor(windows[0]['input_ids'])
    assert tl.reload_difference(pm, tmp_path / 'a', lambda: tiny(k_eq_v=True, shared=2), ids) < 0.05
    with pm.disable_adapter():
        base = pm(input_ids=ids[None]).logits
    assert torch.allclose(base, tiny(k_eq_v=True, shared=2)(input_ids=ids[None]).logits, atol=1e-5)


def fake_exporter(calls: list, wrong: str | None = None):
    """A stand-in for export_adapter that writes a probe-shaped adapter for the model's shapes; WRONG names a module
    whose lora_A gets the wrong width."""

    def export(model, out_dir, base_name, rank, alpha):
        calls.append(out_dir)
        shapes = model.fake_shapes
        tensors = {}
        for name, (out_f, in_f) in shapes.items():
            key = ap.PREFIX + name[len(tl.MODULE_PREFIX):]
            tensors[f'{key}.lora_A.weight'] = torch.zeros(rank, in_f + (name == wrong), dtype=torch.bfloat16)
            tensors[f'{key}.lora_B.weight'] = torch.zeros(out_f, rank, dtype=torch.bfloat16)
        return ap.write_adapter(out_dir, tensors, {**ap.adapter_config(rank, alpha, None),
                                                   'base_model_name_or_path': base_name})

    return export


def tiny_text(k_eq_v: bool, shared: int) -> dict:
    """The text config of tiny() as config.json holds it; the loaded config folds the global head sizes into
    per_layer_config, so config_shapes reads the file."""
    return {'hidden_size': 64, 'intermediate_size': 128, 'num_hidden_layers': 6, 'num_attention_heads': 2,
            'head_dim': 16, 'global_head_dim': 32, 'num_key_value_heads': 1, 'num_global_key_value_heads': 1,
            'attention_k_eq_v': k_eq_v, 'num_kv_shared_layers': shared,
            'hidden_size_per_layer_input': 8 if shared else 0, 'vocab_size': 512,
            'vocab_size_per_layer_input': 512, 'sliding_window': 8,
            'layer_types': ['sliding_attention', 'sliding_attention', 'full_attention'] * 2,
            'final_logit_softcapping': 30.0, 'use_double_wide_mlp': False}


def train_args(tmp_path, out='run', seed=0) -> list[str]:
    windows = tmp_path / 'w.jsonl'
    windows.write_text(json.dumps({'input_ids': list(range(5, 29)), 'spans': [[10, 24]]}) + '\n')
    (tmp_path / 'm').mkdir(exist_ok=True)
    (tmp_path / 'm' / 'config.json').write_text(json.dumps({'text_config': tiny_text(True, 2)}))
    return ['train', '--model', str(tmp_path / 'm'), '--train', str(windows), '--out', str(tmp_path / out),
            '--device', 'cpu', '--rank', '4', '--alpha', '4', '--seed', str(seed)]


@pytest.fixture
def no_peft(monkeypatch):
    """cmd_train on a tiny model: attach returns the model itself and records a draw of torch's generator."""
    model = tiny(k_eq_v=True, shared=2)
    names = tl.target_modules(model, model.config.get_text_config())
    model.fake_shapes = tl.module_shapes_of(model, names)
    draws, exports = [], []
    monkeypatch.setattr(tl, 'load_base', lambda *a, **k: model)

    def attach(m, names, rank, alpha):
        draws.append(torch.rand(4))
        return m

    monkeypatch.setattr(tl, 'attach', attach)
    monkeypatch.setattr(tl, 'train', lambda *a, **k: {'steps': 0})
    monkeypatch.setattr(tl, 'export_adapter', fake_exporter(exports))
    return {'model': model, 'names': names, 'draws': draws, 'exports': exports}


def test_projection_problems_name_a_projection_that_is_not_a_linear():
    model = tiny(k_eq_v=True, shared=0)
    assert tl.projection_problems(model) == []
    wrapper = torch.nn.Module()
    wrapper.linear = model.get_submodule('model.language_model.layers.0.self_attn.q_proj')
    model.get_submodule('model.language_model.layers.0.self_attn').q_proj = wrapper
    problems = tl.projection_problems(model)
    assert len(problems) == 1 and 'layers.0.self_attn.q_proj' in problems[0]


@pytest.mark.parametrize('k_eq_v,shared', [(False, 0), (True, 0), (False, 2), (True, 2)])
def test_the_picked_modules_match_the_config_shapes(k_eq_v, shared):
    model = tiny(k_eq_v=k_eq_v, shared=shared)
    names = tl.target_modules(model, model.config.get_text_config())
    assert tl.shape_differences(model, names, tiny_text(k_eq_v, shared)) == []


def test_shape_differences_name_a_module_left_out():
    model = tiny(k_eq_v=True, shared=2)
    names = tl.target_modules(model, model.config.get_text_config())
    differences = tl.shape_differences(model, names[1:], tiny_text(True, 2))
    assert len(differences) == 1 and names[0] in differences[0]


def test_train_command_stops_when_the_modules_differ_from_the_config(tmp_path, monkeypatch, no_peft, capsys):
    monkeypatch.setattr(tl, 'target_modules', lambda model, cfg: no_peft['names'][1:])
    assert tl.main(train_args(tmp_path)) == 1
    assert no_peft['draws'] == [] and no_peft['names'][0] in capsys.readouterr().err


def test_train_command_checks_its_export(tmp_path, monkeypatch, no_peft):
    assert tl.main(train_args(tmp_path, 'good')) == 0
    assert no_peft['exports'] == [tmp_path / 'good' / 'adapter']
    monkeypatch.setattr(tl, 'export_adapter', fake_exporter([], wrong=no_peft['names'][0]))
    with pytest.raises(RuntimeError, match='lora_A shape'):
        tl.main(train_args(tmp_path, 'bad'))


def test_each_checkpoint_export_is_checked(tmp_path, monkeypatch, no_peft):
    model = no_peft['model']
    model.peft_config = {'default': type('C', (), {'r': 4, 'lora_alpha': 4})()}
    tl._save_checkpoint(model, tmp_path, 5, 'tiny', model.fake_shapes)
    assert no_peft['exports'] == [tmp_path / 'checkpoints' / 'step-5']
    monkeypatch.setattr(tl, 'export_adapter', fake_exporter([], wrong=no_peft['names'][0]))
    with pytest.raises(RuntimeError, match='lora_A shape'):
        tl._save_checkpoint(model, tmp_path, 10, 'tiny', model.fake_shapes)


def test_a_crash_in_training_exports_the_adapter_before_it_is_raised(tmp_path, monkeypatch, no_peft, capsys):
    def boom(*args, **kwargs):
        raise RuntimeError('CUDA out of memory')

    monkeypatch.setattr(tl, 'train', boom)
    with pytest.raises(RuntimeError, match='out of memory'):
        tl.main(train_args(tmp_path))
    crash = tmp_path / 'run' / 'adapter-crash'
    assert no_peft['exports'] == [crash] and (crash / 'adapter_model.safetensors').exists()
    assert str(crash) in capsys.readouterr().err


def test_the_seed_fixes_torch_before_the_adapter_is_attached(tmp_path, no_peft):
    tl.main(train_args(tmp_path, 'one', seed=7))
    torch.rand(10)
    tl.main(train_args(tmp_path, 'two', seed=7))
    tl.main(train_args(tmp_path, 'three', seed=8))
    one, two, three = no_peft['draws']
    assert torch.equal(one, two) and not torch.equal(one, three)


def test_two_attaches_with_the_same_seed_start_alike():
    # Skips here, where PEFT is not installed; the rehearsal kernel runs it.
    pytest.importorskip('peft')
    starts = []
    for _ in range(2):
        model = tiny(k_eq_v=True, shared=2)
        torch.manual_seed(3)
        pm = tl.attach(model, tl.target_modules(model, model.config.get_text_config()), rank=4, alpha=4)
        starts.append({n: p.detach().clone() for n, p in pm.named_parameters() if 'lora_A' in n})
    assert starts[0].keys() == starts[1].keys() and starts[0]
    assert all(torch.equal(starts[0][n], starts[1][n]) for n in starts[0])


@pytest.mark.parametrize('leftover', ['steps.jsonl', 'checkpoints'])
def test_train_refuses_an_output_folder_of_an_earlier_run(tmp_path, monkeypatch, leftover):
    out = tmp_path / 'run'
    out.mkdir()
    (out / 'checkpoints').mkdir() if leftover == 'checkpoints' else (out / leftover).write_text('{}\n')
    windows = [{'input_ids': list(range(5, 29)), 'spans': [[10, 24]]}]
    with pytest.raises(ValueError, match=str(out)):
        tl.train(tiny(k_eq_v=True, shared=0), windows, {}, out)
    monkeypatch.setattr(tl, 'load_base', lambda *a, **k: pytest.fail('loaded the model for a used folder'))
    with pytest.raises(ValueError, match=str(out)):
        tl.main(train_args(tmp_path))


def test_measure_window_refuses_windows_without_tokens():
    with pytest.raises(ValueError):
        tl.measure_window([], 8)
    with pytest.raises(ValueError):
        tl.measure_window([{'input_ids': [], 'spans': []}], 8)
    assert len(tl.measure_window([{'input_ids': [1, 2, 3], 'spans': [[1, 3]]}], 8)['input_ids']) == 8


SHORT = {'input_ids': list(range(100, 130)), 'spans': [[10, 30]]}
LONG = {'input_ids': list(range(200, 250)), 'spans': [[20, 50]]}


def test_measure_window_is_the_end_of_the_longest_window_when_it_is_long_enough():
    window = tl.measure_window([SHORT, LONG], 40)
    assert window['input_ids'] == LONG['input_ids'][-40:] and window['spans'] == [[10, 40]]
    assert window['cut'] == 'longest' and window['labelled'] == 30


def test_measure_window_keeps_the_end_of_the_join_when_no_window_is_long_enough():
    window = tl.measure_window([SHORT, LONG], 100)
    joined = SHORT['input_ids'] + LONG['input_ids'] + SHORT['input_ids']
    assert window['input_ids'] == joined[-100:] and window['cut'] == 'joined'
    assert window['spans'] == [[0, 20], [40, 70], [80, 100]]


def test_measure_window_without_a_label_in_the_cut_is_none():
    assert tl.measure_window([{'input_ids': list(range(5, 45)), 'spans': [[2, 10]]}], 16) is None


def test_measure_reports_a_cut_without_a_label_as_an_error_row_and_goes_on(capsys):
    model = tiny(k_eq_v=True, shared=0)
    for name, p in model.named_parameters():
        p.requires_grad_('layers.0.mlp.up_proj' in name)
    windows = [{'input_ids': list(range(5, 45)), 'spans': [[2, 10]]}]
    rows = tl.measure(model, windows, [16, 40], chunk=8)
    assert rows[0] == {'length': 16, 'error': 'no labelled token in the cut'}
    assert rows[1]['length'] == 40 and rows[1]['labelled'] == 8 and rows[1]['cut'] == 'longest'
    assert 'no labelled token in the cut' in capsys.readouterr().out
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize('key,value', [('use_rslora', True), ('fan_in_fan_out', True), ('rank_pattern', {'x': 8}),
                                       ('alpha_pattern', {'x': 8}), ('layers_pattern', 'layers'),
                                       ('use_dora', True), ('modules_to_save', ['lm_head'])])
def test_problems_name_a_config_value_unlike_the_sample(tmp_path, key, value):
    out, shapes = reference_adapter(tmp_path, **{key: value})
    problems = tl.adapter_problems(out, shapes, ap.adapter_config(4, 4, None))
    assert len(problems) == 1 and key in problems[0]


def test_layers_to_transform_must_cover_the_adapter_layers(tmp_path):
    sample = ap.adapter_config(4, 4, [0])
    out, shapes = reference_adapter(tmp_path, layers_to_transform=[0])
    problems = tl.adapter_problems(out, shapes, sample)
    assert len(problems) == 1 and 'layers_to_transform' in problems[0] and '1' in problems[0]
    for layers in (None, [0, 1]):
        out, shapes = reference_adapter(tmp_path, layers_to_transform=layers)
        assert tl.adapter_problems(out, shapes, sample) == []


def test_the_load_arguments_give_the_text_model_sdpa_and_leave_the_towers_alone(tmp_path, monkeypatch):
    # The quantization config needs compressed_tensors, absent here; the stub records what load_base would pass.
    monkeypatch.setattr(tl, 'CompressedTensorsConfig', lambda **k: ('quantization', k))
    kwargs = tl.load_kwargs('cpu')
    assert kwargs.pop('quantization_config') == ('quantization', {'dequantize': True})
    text = {**tiny_text(False, 0), 'num_hidden_layers': 3,
            'layer_types': ['sliding_attention'] * 2 + ['full_attention']}
    audio = {'hidden_size': 32, 'num_hidden_layers': 1, 'num_attention_heads': 2, 'subsampling_conv_channels': [8, 4],
             'output_proj_dims': 64}
    vision = {'hidden_size': 32, 'intermediate_size': 64, 'num_hidden_layers': 1, 'num_attention_heads': 2,
              'num_key_value_heads': 2, 'head_dim': 16, 'position_embedding_size': 64}
    Gemma4ForConditionalGeneration(Gemma4Config(text_config=text, audio_config=audio,
                                                vision_config=vision)).save_pretrained(tmp_path / 'm')
    with pytest.raises(ValueError, match='Gemma4AudioModel'):
        Gemma4ForConditionalGeneration.from_pretrained(tmp_path / 'm', **{**kwargs, 'attn_implementation': 'sdpa'})
    model = Gemma4ForConditionalGeneration.from_pretrained(tmp_path / 'm', **kwargs)
    assert model.model.language_model.config._attn_implementation == 'sdpa'
    assert model.config.get_text_config()._attn_implementation == 'sdpa'
    assert model.model.audio_tower.config._attn_implementation == 'eager'
    assert model.model.vision_tower.config._attn_implementation == 'sdpa'


def tower_config() -> Gemma4Config:
    text = {**tiny_text(False, 0), 'hidden_size_per_layer_input': 8}
    audio = {'hidden_size': 32, 'num_hidden_layers': 1, 'num_attention_heads': 2, 'subsampling_conv_channels': [8, 4],
             'output_proj_dims': 64}
    vision = {'hidden_size': 32, 'intermediate_size': 64, 'num_hidden_layers': 1, 'num_attention_heads': 2,
              'num_key_value_heads': 2, 'head_dim': 16, 'position_embedding_size': 64}
    return Gemma4Config(text_config=text, audio_config=audio, vision_config=vision)


@pytest.mark.parametrize('config', [tiny(k_eq_v=True, shared=0).config, tower_config()], ids=['text', 'towers'])
def test_the_spread_map_puts_every_module_on_a_card_and_the_tied_head_beside_the_embeddings(config):
    device_map = tl.spread_device_map(config, 2)
    assert set(device_map.values()) == {0, 1}
    assert device_map['lm_head'] == device_map['model.language_model.embed_tokens']
    layers = [device_map[f'model.language_model.layers.{i}'] for i in range(6)]
    assert layers == sorted(layers) and 0 in layers and 1 in layers


def test_the_spread_map_refuses_cards_too_small_and_layers_that_share_keys():
    config = tiny(k_eq_v=True, shared=0).config
    with pytest.raises(ValueError, match='do not fit 2 cards'):
        tl.spread_device_map(config, 2, max_memory_gb=100_000 / 2**30)
    with pytest.raises(ValueError, match='at least one visible card'):
        tl.spread_device_map(config, 0)
    with pytest.raises(ValueError, match='share keys and values'):
        tl.spread_device_map(tiny(k_eq_v=True, shared=2).config, 2)


def test_the_load_arguments_of_device_auto_carry_the_spread_map(monkeypatch):
    monkeypatch.setattr(tl, 'CompressedTensorsConfig', lambda **k: ('quantization', k))
    config = tiny(k_eq_v=True, shared=0).config
    kwargs = tl.load_kwargs('auto', config=config, cards=2)
    assert kwargs == {**tl.load_kwargs('cpu'), 'device_map': tl.spread_device_map(config, 2)}
    assert all(isinstance(card, int) for card in kwargs['device_map'].values())
    assert tl.load_kwargs('cuda:0')['device_map'] == {'': 'cuda:0'}
    with pytest.raises(ValueError, match='config'):
        tl.load_kwargs('auto', cards=2)


def spread_on_cpu(model):
    """MODEL dispatched by accelerate's hooks, as from_pretrained dispatches it, along its two-card spread map with
    both cards replaced by the CPU."""
    from accelerate import dispatch_model
    device_map = {name: 'cpu' for name in tl.spread_device_map(model.config, 2)}
    return dispatch_model(model, device_map, skip_keys=model._skip_keys_device_placement, force_hooks=True)


def test_a_model_moved_by_device_hooks_gives_the_plain_loss_and_trains(tmp_path):
    ids = torch.randint(5, 500, (40,))
    with torch.no_grad():
        want, count = tl.window_loss(tiny(k_eq_v=True, shared=0), ids, [[12, 40]], chunk=8)
    model = spread_on_cpu(tiny(k_eq_v=True, shared=0))
    assert any(hasattr(m, '_hf_hook') for m in model.modules())
    with torch.no_grad():
        got, _ = tl.window_loss(model, ids, [[12, 40]], chunk=8)
    assert torch.allclose(got / count, want / count, atol=1e-5)
    for name, p in model.named_parameters():
        p.requires_grad_('layers.5.mlp.up_proj' in name)
    tl.train(model, [{'input_ids': ids.tolist(), 'spans': [[12, 40]]}],
             {'steps': 2, 'epochs': 2, 'accum': 1, 'lr': 1e-2, 'warmup': 0.0, 'chunk': 8}, tmp_path / 'run')
    rows = [json.loads(line) for line in (tmp_path / 'run' / 'steps.jsonl').read_text().splitlines()]
    assert len(rows) == 2 and all(math.isfinite(r['loss']) for r in rows) and 'peak_gb_cards' not in rows[0]
    assert tl.cards_of(model) == [torch.device('cpu')]


def test_peak_memory_keeps_its_key_for_one_device_and_sums_several(monkeypatch):
    cpu = torch.device('cpu')
    assert tl.peak_fields([cpu]) == {'peak_gb': round(tl.peak_gb(cpu), 2)}
    monkeypatch.setattr(tl, 'peak_gb', lambda device: {0: 10.004, 1: 12.5}[device.index])
    cards = [torch.device('cuda', 0), torch.device('cuda', 1)]
    assert tl.peak_fields(cards) == {'peak_gb': 22.5, 'peak_gb_cards': [10.0, 12.5]}


def test_peak_memory_of_a_card_beside_the_cpu_is_the_card_alone(monkeypatch):
    # The per-layer table may sit on the CPU; the resident size of the process is not memory of the card.
    monkeypatch.setattr(tl, 'peak_gb', lambda device: 7.5 if device.type == 'cuda' else 40.0)
    assert tl.peak_fields([torch.device('cpu'), torch.device('cuda', 0)]) == {'peak_gb': 7.5}


def test_training_rows_report_the_training_peak_not_the_measure_peak(tmp_path, monkeypatch):
    """A measure leaves each card's peak at its longest length; train resets it on every card before its first step,
    so the step rows carry what the training itself took."""
    cards = [torch.device('cuda', 0), torch.device('cuda', 1)]
    peaks = {0: 21.9, 1: 20.4}
    events = []

    def reset(card):
        events.append(('reset', card.index))
        peaks[card.index] = 3.0

    monkeypatch.setattr(tl, 'cards_of', lambda model: cards)
    monkeypatch.setattr(tl, 'peak_gb', lambda device: peaks[device.index])
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda card=None: events.append(('sync', card.index)))
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', reset)
    model = tiny(k_eq_v=True, shared=0)
    for name, p in model.named_parameters():
        p.requires_grad_('layers.0.mlp.up_proj' in name)
    window = {'input_ids': list(range(5, 29)), 'spans': [[10, 24]]}
    tl.train(model, [window], {'steps': 1, 'accum': 1, 'warmup': 0.0, 'chunk': 8}, tmp_path / 'run')
    (row,) = [json.loads(line) for line in (tmp_path / 'run' / 'steps.jsonl').read_text().splitlines()]
    assert events == [('sync', 0), ('reset', 0), ('sync', 1), ('reset', 1)]
    assert row['peak_gb_cards'] == [3.0, 3.0] and row['peak_gb'] == 6.0


def test_measure_leaves_no_gradient_when_a_length_fails(monkeypatch):
    model = tiny(k_eq_v=True, shared=0)
    for name, p in model.named_parameters():
        p.requires_grad_('layers.0.mlp.up_proj' in name)
    real = tl.window_loss

    def window_loss(m, input_ids, spans, chunk):
        loss, count = real(m, input_ids, spans, chunk)
        if len(input_ids) > 16:
            loss.backward(retain_graph=True)
            raise RuntimeError('CUDA out of memory')
        return loss, count

    monkeypatch.setattr(tl, 'window_loss', window_loss)
    windows = [{'input_ids': list(range(5, 29)), 'spans': [[10, 24]]}]
    assert [r['length'] for r in tl.measure(model, windows, [16], chunk=8)] == [16]
    with pytest.raises(RuntimeError, match='out of memory'):
        tl.measure(model, windows, [24], chunk=8)
    assert all(p.grad is None for p in model.parameters()) and not model.training


def test_rescale_changes_only_alpha(tmp_path, capsys):
    out, shapes = reference_adapter(tmp_path, lora_alpha=16)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert tl.main(['rescale', str(out), '--alpha', '8']) == 0
    after = {p.name: p.read_bytes() for p in out.iterdir()}
    assert sorted(after) == sorted(before)
    assert all(after[n] == before[n] for n in before if n != 'adapter_config.json')
    config = json.loads(after['adapter_config.json'])
    assert config == {**json.loads(before['adapter_config.json']), 'lora_alpha': 8}
    assert after['adapter_config.json'].decode() == json.dumps(config, indent=2, sort_keys=True) + '\n'
    assert 'lora_alpha 16 -> 8' in capsys.readouterr().out
    assert tl.adapter_problems(out, shapes, ap.adapter_config(4, 8, None)) == []
    for alpha in ('0', '-4'):
        with pytest.raises(SystemExit):
            tl.main(['rescale', str(out), '--alpha', alpha])
    assert json.loads((out / 'adapter_config.json').read_text())['lora_alpha'] == 8


def test_canary_output_names_the_rank_and_alpha_of_the_adapter_it_loaded(tmp_path, monkeypatch):
    out, _ = reference_adapter(tmp_path, lora_alpha=8)
    loaded = []
    monkeypatch.setattr(tl, 'load_base', lambda model_dir, device: 'base')
    monkeypatch.setattr(tl, 'load_exported', lambda base, adapter_dir: loaded.append(adapter_dir) or 'peft')
    monkeypatch.setattr(tl, 'canary', lambda model, prompts: [
        {'name': p['name'], 'tokens': 3, 'base': {'ids': [1]}, 'adapter': {'ids': [2]}, 'shift_max': 0.5}
        for p in prompts])
    prompts = tmp_path / 'prompts.jsonl'
    prompts.write_text(json.dumps({'name': 'first_request', 'input_ids': [2, 3, 4]}) + '\n')
    result = tmp_path / 'canary_peft.json'
    assert tl.main(['canary', '--model', 'm', '--adapter', str(out), '--prompts', str(prompts),
                    '--out', str(result)]) == 0
    (row,) = json.loads(result.read_text())
    assert loaded == [out] and row['name'] == 'first_request' and (row['r'], row['lora_alpha']) == (4, 8)


def bf16_then_upcast(seed: int = 0):
    """tiny() with per-layer inputs, loaded as bf16 is loaded, then upcast for a CPU; and the same rounded weights
    all in float32, the reference."""
    model = tiny(k_eq_v=True, shared=2, seed=seed).to(torch.bfloat16)
    reference = tiny(k_eq_v=True, shared=2, seed=seed).to(torch.bfloat16).float()
    tl.upcast_for_cpu(model)
    return model, reference


def test_upcast_keeps_the_lookup_table_and_computes_the_loss_in_float32():
    model, reference = bf16_then_upcast()
    text = model.model.language_model
    assert text.embed_tokens_per_layer.weight.dtype == torch.bfloat16
    assert model.lm_head.weight.dtype == torch.float32 and text.embed_tokens.weight is model.lm_head.weight
    assert all(p.dtype == torch.float32 for n, p in text.layers.named_parameters())
    ids = torch.randint(5, 500, (40,))
    with torch.no_grad():
        total, count = tl.window_loss(model, ids, [[12, 40]], chunk=8)
        want, _ = tl.window_loss(reference, ids, [[12, 40]], chunk=8)
    assert total.dtype == torch.float32 and torch.allclose(total / count, want / count, atol=1e-3)


def test_an_upcast_model_trains_in_float32(tmp_path):
    model, _ = bf16_then_upcast()
    for name, p in model.named_parameters():
        p.requires_grad_('layers.0.self_attn.q_proj' in name)
    windows = [{'input_ids': list(range(5, 45)), 'spans': [[12, 40]]}]
    result = tl.train(model, windows, {'steps': 2, 'epochs': 2, 'accum': 1, 'lr': 1e-2, 'warmup': 0.0, 'chunk': 8},
                      tmp_path / 'run')
    rows = [json.loads(line) for line in (tmp_path / 'run' / 'steps.jsonl').read_text().splitlines()]
    assert result['steps'] == 2 and all(math.isfinite(r['loss']) for r in rows)


def test_float32_adapter_weights_export_as_bf16_that_the_check_accepts(tmp_path):
    _, shapes = reference_adapter(tmp_path)
    trained = {k: v.float() for k, v in ap.probe_tensors(CFG, [0, 1], 4, 0.03, 0).items()}
    tensors = tl.export_tensors(trained)
    assert {v.dtype for v in tensors.values()} == {torch.bfloat16}
    ap.write_adapter(tmp_path / 'f32', tensors, ap.adapter_config(4, 4, None))
    header = tl.safetensors_header(tmp_path / 'f32' / 'adapter_model.safetensors')
    assert {e['dtype'] for k, e in header.items() if k != '__metadata__'} == {'BF16'}
    assert tl.adapter_problems(tmp_path / 'f32', shapes, ap.adapter_config(4, 4, None)) == []


def test_round_adapter_rounds_the_trained_weights_to_the_exported_values():
    model = tiny(k_eq_v=True, shared=0)
    for name, p in model.named_parameters():
        p.requires_grad_('q_proj' in name)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    tl.round_adapter(model)
    for name, p in model.named_parameters():
        want = before[name].to(torch.bfloat16).float() if p.requires_grad else before[name]
        assert p.dtype == torch.float32 and torch.equal(p, want), name
    assert not torch.equal(before['model.language_model.layers.0.self_attn.q_proj.weight'],
                           model.model.language_model.layers[0].self_attn.q_proj.weight)


def test_a_step_hook_sees_each_step_and_can_stop_the_training(tmp_path):
    model = tiny(k_eq_v=True, shared=0)
    for name, p in model.named_parameters():
        p.requires_grad_('layers.0.mlp.up_proj' in name)
    seen = []

    def hook(row):
        seen.append((row['step'], len((tmp_path / 'run' / 'steps.jsonl').read_text().splitlines())))
        return row['step'] == 2

    windows = [{'input_ids': list(range(5, 29)), 'spans': [[10, 24]]}]
    result = tl.train(model, windows, {'steps': 5, 'epochs': 5, 'accum': 1, 'warmup': 0.0, 'chunk': 8},
                      tmp_path / 'run', on_step=hook)
    assert seen == [(1, 1), (2, 2)] and result['stop'] == 'hook' and result['steps'] == 2
    assert result['planned'] == 5


def test_the_reload_of_a_float32_trained_adapter_equals_its_rounded_weights(tmp_path):
    # Skips here, where PEFT is not installed; the rehearsal kernel runs it.
    pytest.importorskip('peft')
    model = tiny(k_eq_v=True, shared=2)
    names = tl.target_modules(model, model.config.get_text_config())
    pm = tl.attach(model, names, rank=4, alpha=4)
    windows = [{'input_ids': torch.randint(5, 500, (24,)).tolist(), 'spans': [[10, 24]]}]
    tl.train(pm, windows, {'lr': 1e-2, 'steps': 3, 'epochs': 3, 'accum': 1, 'warmup': 0.0, 'chunk': 8},
             tmp_path / 'run')
    tl.export_adapter(pm, tmp_path / 'a', 'tiny', rank=4, alpha=4)
    ids = windows[0]['input_ids']
    trained = tl.last_logprobs(pm, ids)
    tl.round_adapter(pm)
    rounded = tl.last_logprobs(pm, ids)
    theirs = tl.reloaded_logprobs(tmp_path / 'a', lambda: tiny(k_eq_v=True, shared=2), ids)
    assert (rounded - theirs).abs().max().item() < 1e-4
    assert (trained - rounded).abs().max().item() > 0


TABLE = 'model.language_model.embed_tokens_per_layer'


def gib(module) -> float:
    return sum(t.numel() * t.element_size() for t in [*module.parameters(), *module.buffers()]) / 2**30


def test_offload_moves_the_table_and_the_towers_and_names_their_sizes():
    torch.manual_seed(0)
    model = Gemma4ForConditionalGeneration(tower_config()).eval()
    table = model.get_submodule(TABLE)
    towers = ('model.vision_tower', 'model.audio_tower', 'model.embed_vision', 'model.embed_audio')
    want = {name: round(gib(model.get_submodule(name)), 2) for name in (TABLE, *towers)}
    moved = tl.offload_unused(model, 'cpu')
    assert moved['device'] == 'cpu' and moved['moved_gib'] == want
    assert moved['total_gib'] == pytest.approx(sum(want.values()))
    wrapper = model.get_submodule(TABLE)
    assert isinstance(wrapper, tl.RemoteLookup) and wrapper.table is table and wrapper.weight is table.weight
    assert model.get_per_layer_input_embeddings() is wrapper


def test_the_loss_after_the_offload_equals_the_loss_before():
    model = tiny(k_eq_v=True, shared=2)
    ids = torch.randint(5, 500, (40,))
    with torch.no_grad():
        before, count = tl.window_loss(model, ids, [[12, 40]], chunk=8)
        moved = tl.offload_unused(model, 'cpu')
        after, _ = tl.window_loss(model, ids, [[12, 40]], chunk=8)
    assert list(moved['moved_gib']) == [TABLE]
    assert torch.allclose(after / count, before / count, atol=1e-6, rtol=0)


def test_a_model_trains_two_steps_after_the_offload(tmp_path):
    model = tiny(k_eq_v=True, shared=2)
    tl.offload_unused(model, 'cpu')
    for name, p in model.named_parameters():
        p.requires_grad_('layers.5.mlp.up_proj' in name)
    windows = [{'input_ids': list(range(5, 45)), 'spans': [[12, 40]]}]
    result = tl.train(model, windows, {'steps': 2, 'epochs': 2, 'accum': 1, 'lr': 1e-2, 'warmup': 0.0, 'chunk': 8},
                      tmp_path / 'run')
    rows = [json.loads(line) for line in (tmp_path / 'run' / 'steps.jsonl').read_text().splitlines()]
    assert result['steps'] == 2 and len(rows) == 2 and all(math.isfinite(r['loss']) for r in rows)


def test_the_offload_leaves_the_trained_modules_and_renames_only_the_table_key():
    model = tiny(k_eq_v=True, shared=2)
    text_cfg = model.config.get_text_config()
    names = tl.target_modules(model, text_cfg)
    shapes, keys = tl.module_shapes_of(model, names), set(model.state_dict())
    tl.offload_unused(model, 'cpu')
    assert tl.target_modules(model, text_cfg) == names and tl.module_shapes_of(model, names) == shapes
    after = set(model.state_dict())
    assert keys - after == {f'{TABLE}.weight'} and after - keys == {f'{TABLE}.table.weight'}


def test_the_lookup_sends_the_ids_to_the_table_and_the_rows_back():
    seen = []

    class Table(torch.nn.Module):
        weight = torch.empty(4, 3, device='meta')

        def forward(self, ids):
            seen.append(ids.device)
            return torch.ones(*ids.shape, 3)

    rows = tl.RemoteLookup(Table())(torch.tensor([[1, 2]]))
    assert seen == [torch.device('meta')] and rows.device == torch.device('cpu') and rows.shape == (1, 2, 3)


def test_a_model_without_the_table_is_left_alone():
    text = tiny_text(False, 0)
    audio = {'hidden_size': 32, 'num_hidden_layers': 1, 'num_attention_heads': 2, 'subsampling_conv_channels': [8, 4],
             'output_proj_dims': 64}
    model = Gemma4ForConditionalGeneration(Gemma4Config(text_config=text, audio_config=audio, vision_config=None))
    kinds = [(n, type(m)) for n, m in model.named_modules()]
    moved = tl.offload_unused(model, 'cpu')
    assert moved['moved_gib'] == {} and moved['total_gib'] == 0.0 and 'embed_tokens_per_layer' in moved['note']
    assert [(n, type(m)) for n, m in model.named_modules()] == kinds


def test_the_adapter_keys_of_an_export_are_the_same_after_the_offload(tmp_path):
    # Skips here, where PEFT is not installed; the rehearsal kernel runs it.
    pytest.importorskip('peft')
    exported = []
    for offload in (False, True):
        model = tiny(k_eq_v=True, shared=2)
        names = tl.target_modules(model, model.config.get_text_config())
        if offload:
            tl.offload_unused(model, 'cpu')
        torch.manual_seed(3)
        pm = tl.attach(model, names, rank=4, alpha=4)
        out = tmp_path / f'offload-{offload}'
        tl.export_adapter(pm, out, 'tiny', rank=4, alpha=4)
        exported.append(json.loads((out / 'adapter_keys.json').read_text()))
    assert exported[0] == exported[1] and len(exported[0]) == 2 * len(names)
