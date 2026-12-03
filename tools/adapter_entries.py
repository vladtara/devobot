"""Build the two entries of a paired evaluation of an adapter (gate G4): base and adapter, which differ only in the
adapter lines of the agent file.

  adapter_entries.py build --candidate DIR --adapter ADAPTER_DIR --name NAME --out OUT_DIR
                           [--sample DIR] [--shapes module_shapes.json | --config CONFIG_JSON]

Writes OUT_DIR/base/submission/ and OUT_DIR/base/submission.zip, and the same under OUT_DIR/adapter/. Both folders
are the candidate folder with adapters/NAME/ holding adapter_config.json and adapter_model.safetensors of
ADAPTER_DIR; the base keeps the candidate's agent.yaml, the adapter's has 'adapter: NAME' under every model line
(adapter_probe.with_adapter_line). Each folder passes tools/pack.py's checks with the worst-case runtime, as the
probe entries were packed (a dev pair has no timing file of its own), and is zipped by pack.zip_submission.

Then both zips are opened again, and the build is refused unless the file lists are equal, every file but
agent.yaml is byte for byte the same in both and adapters/NAME/ is ADAPTER_DIR's, the base's agent.yaml is the
candidate's and the adapter's is exactly that file with the adapter lines added, and train_lora.py check reports no
problem for adapters/NAME/ out of the adapter zip against the organizers' sample config (--sample) and the module
shapes (--shapes, --config, or else ADAPTER_DIR/module_shapes.json, which the trainer's export writes). A refused
build removes OUT_DIR. An OUT_DIR that exists is refused before anything is written. Prints the sha256 of both zips
and of the adapter file. Exit code 0 when built, 1 when refused.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import adapter_probe as ap
import pack
import train_lora

ADAPTER_FILES = ('adapter_config.json', 'adapter_model.safetensors')
AGENT = 'agent.yaml'
SAMPLE = Path('/home/kreng/data/gemma4/sample_submission/adapters/main_lora')
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*')
ARMS = ('base', 'adapter')
MODEL = re.compile(rb'([ \t]*)model:[ \t]*\S')


class EntryError(Exception):
    pass


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def shape_args(adapter: Path, shapes: str | None, config: str | None) -> list[str]:
    """The shape arguments of train_lora.py check; its default file lives in the adapter folder, not in the zip."""
    if config:
        return ['--config', config]
    path = Path(shapes) if shapes else adapter / 'module_shapes.json'
    if not path.is_file():
        raise EntryError(f'no module shapes: {path} is missing; give --shapes or --config')
    return ['--shapes', str(path)]


def input_problems(candidate: Path, adapter: Path, name: str, out: Path) -> list[str]:
    problems = [f'{out} exists; give a new OUT_DIR'] if out.exists() else []
    if not (candidate / AGENT).is_file():
        problems.append(f'{candidate / AGENT} is missing')
    elif (candidate / 'adapters' / name).exists():
        problems.append(f'{candidate} already has adapters/{name}')
    problems += [f'{adapter / f} is missing' for f in ADAPTER_FILES if not (adapter / f).is_file()]
    if not NAME.fullmatch(name):
        problems.append(f'adapter name {name!r} is not a plain folder name')
    return problems


def write_arm(candidate: Path, adapter: Path, name: str, folder: Path, agent: bytes | None) -> None:
    """The candidate folder with adapters/NAME/; AGENT replaces the agent file when given."""
    shutil.copytree(candidate, folder)
    target = folder / 'adapters' / name
    target.mkdir(parents=True)
    for f in ADAPTER_FILES:
        shutil.copyfile(adapter / f, target / f)
    if agent is not None:
        (folder / AGENT).write_bytes(agent)


def pack_arm(folder: Path, zip_path: Path) -> None:
    problems = pack.check(folder, 120, pack.DEFAULT_SETUP_SECONDS, pack.DEFAULT_STARTUP_MINUTES)
    if problems:
        raise EntryError(f'{folder}: tools/pack.py found ' + '; '.join(problems))
    pack.zip_submission(folder, zip_path)


def zip_files(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as zf:
        return {info.filename: zf.read(info) for info in zf.infolist() if not info.is_dir()}


def pair_problems(base: dict[str, bytes], adapter: dict[str, bytes], candidate_agent: bytes,
                  adapter_files: dict[str, bytes], name: str) -> list[str]:
    """Why two zips' files are not one candidate with and without the adapter lines; empty when they are."""
    problems = [f'{f} is only in the base zip' for f in sorted(set(base) - set(adapter))]
    problems += [f'{f} is only in the adapter zip' for f in sorted(set(adapter) - set(base))]
    problems += [f'{f} differs between the zips' for f in sorted(set(base) & set(adapter))
                 if f != AGENT and base[f] != adapter[f]]
    for f, data in adapter_files.items():
        for arm, files in (('base', base), ('adapter', adapter)):
            if files.get(f'adapters/{name}/{f}') != data:
                problems.append(f'adapters/{name}/{f} of the {arm} zip is not the adapter folder\'s')
    if base.get(AGENT) != candidate_agent:
        problems.append(f'{AGENT} of the base zip is not the candidate\'s')
    return problems + agent_problems(candidate_agent, adapter.get(AGENT, b''), name)


def agent_problems(candidate_agent: bytes, adapter_agent: bytes, name: str) -> list[str]:
    """The adapter's agent file against the candidate's, read without adapter_probe, which wrote it."""
    added = re.compile(rb'([ \t]*)adapter: ' + re.escape(name.encode()) + rb'\n')
    lines = adapter_agent.splitlines(keepends=True)
    marks = [i for i, line in enumerate(lines) if added.fullmatch(line)]
    if b''.join(line for i, line in enumerate(lines) if i not in marks) != candidate_agent:
        return [f'{AGENT} of the adapter zip differs from the candidate\'s in more than the adapter lines']
    models = [line for line in candidate_agent.splitlines(keepends=True) if MODEL.match(line)]
    under = [i for i in marks if i > 0 and (m := MODEL.match(lines[i - 1]))
             and m.group(1) == added.fullmatch(lines[i]).group(1)]
    if not models or len(under) != len(marks) or len(marks) != len(models):
        return [f'{AGENT} of the adapter zip has \'adapter: {name}\' not under every model line']
    return []


def adapter_check(adapter_zip: Path, name: str, sample: Path, shapes: list[str]) -> int:
    """train_lora.py check of adapters/NAME/ as the adapter zip holds it."""
    with tempfile.TemporaryDirectory(prefix='adapter-') as tmp:
        prefix = f'adapters/{name}/'
        for f, data in zip_files(adapter_zip).items():
            if f.startswith(prefix):
                (Path(tmp) / f[len(prefix):]).write_bytes(data)
        try:
            return train_lora.main(['check', tmp, '--sample', str(sample), *shapes])
        except (OSError, ValueError, KeyError) as exc:
            print(f'train_lora.py check did not run: {type(exc).__name__}: {exc}')
            return 1


def build(candidate: Path, adapter: Path, name: str, out: Path, sample: Path, shapes: str | None = None,
          config: str | None = None) -> dict:
    problems = input_problems(candidate, adapter, name, out)
    if problems:
        raise EntryError('; '.join(problems))
    checks = shape_args(adapter, shapes, config)
    candidate_agent = (candidate / AGENT).read_bytes()
    try:
        agents = {'base': None, 'adapter': ap.with_adapter_line(candidate_agent.decode(), name).encode()}
    except ValueError as exc:
        raise EntryError(f'{candidate / AGENT}: {exc}')
    out.mkdir(parents=True)
    try:
        zips = {}
        for arm in ARMS:
            write_arm(candidate, adapter, name, out / arm / 'submission', agents[arm])
            zips[arm] = out / arm / 'submission.zip'
            pack_arm(out / arm / 'submission', zips[arm])
        adapter_files = {f: (adapter / f).read_bytes() for f in ADAPTER_FILES}
        problems = pair_problems(zip_files(zips['base']), zip_files(zips['adapter']), candidate_agent, adapter_files,
                                 name)
        if adapter_check(zips['adapter'], name, sample, checks):
            problems.append(f'train_lora.py check found problems in adapters/{name}/ of the adapter zip')
        if problems:
            raise EntryError('; '.join(problems))
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
    return {'base_zip': sha256(zips['base'].read_bytes()), 'adapter_zip': sha256(zips['adapter'].read_bytes()),
            'adapter_file': sha256(adapter_files['adapter_model.safetensors'])}


def cmd_build(args: argparse.Namespace) -> int:
    out = Path(args.out)
    try:
        hashes = build(Path(args.candidate), Path(args.adapter), args.name, out, Path(args.sample), args.shapes,
                       args.config)
    except EntryError as exc:
        print(f'refused: {exc}')
        return 1
    print(f'base    {out / "base" / "submission.zip"} sha256 {hashes["base_zip"]}')
    print(f'adapter {out / "adapter" / "submission.zip"} sha256 {hashes["adapter_zip"]}')
    print(f'adapters/{args.name}/adapter_model.safetensors sha256 {hashes["adapter_file"]}')
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build', help='write the base and adapter entries of a paired evaluation')
    b.add_argument('--candidate', required=True, help='the armed config folder, for example candidates/v19-k40-cap40')
    b.add_argument('--adapter', required=True, help='folder with adapter_config.json and adapter_model.safetensors')
    b.add_argument('--name', required=True, help='the adapter folder name under adapters/ and in the agent file')
    b.add_argument('--out', required=True, help='a folder that does not exist yet')
    b.add_argument('--sample', default=str(SAMPLE),
                   help='folder of the organizers\' sample adapter_config.json (default %(default)s)')
    shapes = b.add_mutually_exclusive_group()
    shapes.add_argument('--shapes', help='module_shapes.json (default: the one in ADAPTER_DIR)')
    shapes.add_argument('--config', help='config.json of the base model')
    b.set_defaults(fn=cmd_build)
    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
