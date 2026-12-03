import json
import zipfile
from pathlib import Path

import pytest

import adapter_entries as ae
import adapter_probe as ap

ROOT = Path(__file__).resolve().parent.parent
CANDIDATE = ROOT / 'candidates' / 'v19-k40-cap40'
# Two sliding layers and one global layer, in the proportions of the 31B text config.
CFG = {'hidden_size': 48, 'intermediate_size': 192, 'num_attention_heads': 4, 'head_dim': 8,
       'num_key_value_heads': 2, 'global_head_dim': 16, 'num_global_key_value_heads': 1,
       'attention_k_eq_v': True, 'num_hidden_layers': 3,
       'layer_types': ['sliding_attention', 'sliding_attention', 'full_attention']}


def tiny_adapter(root: Path, **config) -> Path:
    """A probe-shaped adapter on layers 0 and 1 with the module_shapes.json the trainer's export writes."""
    out = root / 'trained'
    ap.write_adapter(out, ap.probe_tensors(CFG, [0, 1], 4, 0.03, 0), {**ap.adapter_config(4, 4, [0, 1]), **config})
    shapes = {f'model.language_model.layers.{i}.{m}': list(s)
              for i in (0, 1) for m, s in ap.module_shapes(CFG, i).items()}
    (out / 'module_shapes.json').write_text(json.dumps(shapes))
    return out


def sample(root: Path) -> Path:
    folder = root / 'sample'
    folder.mkdir()
    (folder / 'adapter_config.json').write_text(json.dumps(ap.adapter_config(4, 4, [0])))
    return folder


def build(tmp_path, adapter=None, out=None, extra=()):
    adapter = adapter or tiny_adapter(tmp_path)
    out = out or tmp_path / 'entries'
    code = ae.main(['build', '--candidate', str(CANDIDATE), '--adapter', str(adapter), '--name', 'trained',
                    '--out', str(out), '--sample', str(sample(tmp_path)), *extra])
    return code, out, adapter


def files(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as zf:
        return {n: zf.read(n) for n in zf.namelist()}


def test_build_writes_two_entries_that_differ_only_by_the_adapter_lines(tmp_path, capsys):
    code, out, adapter = build(tmp_path)
    printed = capsys.readouterr().out
    assert code == 0
    base, armed = files(out / 'base' / 'submission.zip'), files(out / 'adapter' / 'submission.zip')
    assert sorted(base) == sorted(armed) and 'adapters/trained/adapter_model.safetensors' in base
    assert all(base[f] == armed[f] for f in base if f != 'agent.yaml')
    assert base['agent.yaml'] == (CANDIDATE / 'agent.yaml').read_bytes()
    assert armed['agent.yaml'].decode() == ap.with_adapter_line((CANDIDATE / 'agent.yaml').read_text(), 'trained')
    assert 'adapter: trained\n' in armed['agent.yaml'].decode()
    assert base['adapters/trained/adapter_config.json'] == (adapter / 'adapter_config.json').read_bytes()
    assert 'module_shapes.json' not in ' '.join(base)
    assert (out / 'base' / 'submission' / 'agent.yaml').is_file() and (out / 'adapter' / 'submission').is_dir()
    for line in (ae.sha256((out / 'base' / 'submission.zip').read_bytes()),
                 ae.sha256((out / 'adapter' / 'submission.zip').read_bytes()),
                 ae.sha256((adapter / 'adapter_model.safetensors').read_bytes())):
        assert line in printed


def test_build_refuses_an_existing_out_dir_and_leaves_it(tmp_path, capsys):
    out = tmp_path / 'entries'
    out.mkdir()
    (out / 'keep.txt').write_text('mine')
    code, _, _ = build(tmp_path, out=out)
    assert code == 1 and 'exists' in capsys.readouterr().out and (out / 'keep.txt').read_text() == 'mine'


def test_build_refuses_an_adapter_the_trainers_check_rejects_and_removes_both_folders(tmp_path, capsys):
    code, out, _ = build(tmp_path, adapter=tiny_adapter(tmp_path, use_dora=True))
    printed = capsys.readouterr().out
    assert code == 1 and 'use_dora' in printed and 'train_lora.py check found problems' in printed
    assert not out.exists()


def test_build_refuses_wrong_shapes_from_the_config_option(tmp_path, capsys):
    config = tmp_path / 'config.json'
    config.write_text(json.dumps({'text_config': {**CFG, 'hidden_size': 64}}))
    code, out, _ = build(tmp_path, extra=('--config', str(config)))
    assert code == 1 and 'shape' in capsys.readouterr().out and not out.exists()


def test_build_refuses_an_adapter_without_module_shapes(tmp_path, capsys):
    adapter = tiny_adapter(tmp_path)
    (adapter / 'module_shapes.json').unlink()
    code, out, _ = build(tmp_path, adapter=adapter)
    assert code == 1 and '--shapes or --config' in capsys.readouterr().out and not out.exists()


@pytest.mark.parametrize('missing', ['adapter_config.json', 'adapter_model.safetensors'])
def test_build_refuses_an_adapter_folder_without_its_two_files(tmp_path, capsys, missing):
    adapter = tiny_adapter(tmp_path)
    (adapter / missing).unlink()
    code, out, _ = build(tmp_path, adapter=adapter)
    assert code == 1 and missing in capsys.readouterr().out and not out.exists()


def test_build_refuses_a_name_that_is_not_a_folder_name(tmp_path, capsys):
    adapter = tiny_adapter(tmp_path)
    code = ae.main(['build', '--candidate', str(CANDIDATE), '--adapter', str(adapter), '--name', '../x',
                    '--out', str(tmp_path / 'entries'), '--sample', str(sample(tmp_path))])
    assert code == 1 and 'plain folder name' in capsys.readouterr().out and not (tmp_path / 'entries').exists()


def test_build_refuses_what_the_packer_refuses_and_removes_both_folders(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(ae.pack, 'check', lambda *a, **k: ['model is not allowed'])
    code, out, _ = build(tmp_path)
    assert code == 1 and 'model is not allowed' in capsys.readouterr().out and not out.exists()


def test_build_refuses_zips_that_differ_in_another_file_and_removes_both_folders(tmp_path, capsys, monkeypatch):
    zip_submission = ae.pack.zip_submission

    def zip_then_add(folder, target):
        zip_submission(folder, target)
        if folder.parent.name == 'adapter':
            with zipfile.ZipFile(target, 'a') as zf:
                zf.writestr('prompts/extra.md', 'more')

    monkeypatch.setattr(ae.pack, 'zip_submission', zip_then_add)
    code, out, _ = build(tmp_path)
    printed = capsys.readouterr().out
    assert code == 1 and 'prompts/extra.md is only in the adapter zip' in printed and not out.exists()


def test_build_does_not_trust_the_writer_of_the_adapter_agent_file(tmp_path, capsys, monkeypatch):
    with_adapter_line = ap.with_adapter_line
    monkeypatch.setattr(ae.ap, 'with_adapter_line',
                        lambda text, name: with_adapter_line(text, name) + '# written by a buggy writer\n')
    code, out, _ = build(tmp_path)
    assert code == 1 and 'more than the adapter lines' in capsys.readouterr().out and not out.exists()


def pair(agent=None, **changes):
    agent = agent or (CANDIDATE / 'agent.yaml').read_bytes()
    adapter_files = {'adapter_config.json': b'{}', 'adapter_model.safetensors': b'weights'}
    base = {'agent.yaml': agent, 'prompts/system.md': b'prompt',
            **{f'adapters/trained/{f}': d for f, d in adapter_files.items()}}
    armed = {**base, 'agent.yaml': ap.with_adapter_line(agent.decode(), 'trained').encode()}
    for key, value in changes.items():
        arm, name = key.split(':')
        target = base if arm == 'base' else armed
        if value is None:
            del target[name]
        else:
            target[name] = value
    return ae.pair_problems(base, armed, agent, adapter_files, 'trained')


def test_pair_problems_are_empty_for_a_correct_pair():
    assert pair() == []


@pytest.mark.parametrize('changes, problem', [
    ({'adapter:prompts/other.md': b'x'}, 'prompts/other.md is only in the adapter zip'),
    ({'adapter:prompts/system.md': None}, 'prompts/system.md is only in the base zip'),
    ({'adapter:prompts/system.md': b'changed'}, 'prompts/system.md differs between the zips'),
    ({'base:adapters/trained/adapter_model.safetensors': b'other',
      'adapter:adapters/trained/adapter_model.safetensors': b'other'},
     'adapter_model.safetensors of the base zip is not the adapter folder'),
    ({'base:agent.yaml': b'name: coder\n'}, 'agent.yaml of the base zip is not the candidate'),
    ({'adapter:agent.yaml': ap.with_adapter_line((CANDIDATE / 'agent.yaml').read_text(), 'trained')
      .replace('read_file', 'grep').encode()}, 'more than the adapter lines'),
    ({'adapter:agent.yaml': (CANDIDATE / 'agent.yaml').read_bytes()}, 'not under every model line'),
    ({'adapter:agent.yaml': (CANDIDATE / 'agent.yaml').read_bytes() + b'adapter: trained\n'},
     'not under every model line'),
], ids=['extra file', 'missing file', 'changed file', 'adapter bytes', 'base agent', 'agent beyond the lines',
        'no adapter line', 'adapter line away from the model line'])
def test_pair_problems_name_each_difference(changes, problem):
    assert any(problem in p for p in pair(**changes))


def test_pair_problems_refuse_the_newline_the_writer_adds_to_a_last_model_line():
    agent = b'name: coder\nmodel: gemma'
    assert ap.with_adapter_line(agent.decode(), 'trained') == 'name: coder\nmodel: gemma\nadapter: trained\n'
    assert any('more than the adapter lines' in p for p in pair(agent=agent))
    assert pair(agent=agent + b'\n') == []
