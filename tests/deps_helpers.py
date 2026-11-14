"""Synthetic projects, wheels and an interpreter with pip for the tests of the install step.

Nothing here is fetched: the wheels are written by hand, the projects build with a small in-tree backend, and pip
comes from the interpreter's own ensurepip.
"""

import atexit
import base64
import functools
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

BACKEND = '''import base64, hashlib, json, os, time, zipfile
from pathlib import Path

NAME, VERSION = {name!r}, '0.1'
REQUIRES = {requires!r}
ENV_FILE = {env_file!r}
SLEEP = {sleep!r}
PID_FILE = {pid_file!r}
ROOT = Path(__file__).resolve().parent.parent


def _write(directory, files):
    dist = f'{{NAME}}-{{VERSION}}.dist-info'
    meta = ['Metadata-Version: 2.1', f'Name: {{NAME}}', f'Version: {{VERSION}}', 'Provides-Extra: test']
    meta += [f'Requires-Dist: {{r}}; extra == "test"' for r in REQUIRES]
    files = {{**files, f'{{dist}}/METADATA': '\\n'.join(meta) + '\\n',
              f'{{dist}}/WHEEL': 'Wheel-Version: 1.0\\nGenerator: test\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n'}}
    record = [f'{{p}},sha256={{base64.urlsafe_b64encode(hashlib.sha256(t.encode()).digest()).rstrip(b"=").decode()}},'
              f'{{len(t.encode())}}' for p, t in files.items()]
    files[f'{{dist}}/RECORD'] = '\\n'.join(record + [f'{{dist}}/RECORD,,']) + '\\n'
    name = f'{{NAME}}-{{VERSION}}-py3-none-any.whl'
    with zipfile.ZipFile(Path(directory) / name, 'w') as zf:
        for path, text in files.items():
            zf.writestr(path, text)
    return name


def _note():
    if ENV_FILE:
        Path(ENV_FILE).write_text(json.dumps({{**os.environ, 'CWD': os.getcwd()}}))
    if PID_FILE:
        Path(PID_FILE).write_text(str(os.getpid()))
    time.sleep(SLEEP)


def get_requires_for_build_wheel(config_settings=None):
    return []


get_requires_for_build_editable = get_requires_for_build_wheel


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    _note()
    src = ROOT / 'src'
    return _write(wheel_directory, {{p.relative_to(src).as_posix(): p.read_text() for p in src.rglob('*.py')}})


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    _note()
    finder = f'__editable___{{NAME}}_0_1_finder'
    return _write(wheel_directory, {{f'__editable__.{{NAME}}-{{VERSION}}.pth': f'{{ROOT / "src"}}\\nimport {{finder}}\\n',
                                    f'{{finder}}.py': 'MAPPING = {{}}\\n'}})
'''


def record_line(path: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()
    return f'{path},sha256={digest},{len(data)}'


def wheel(directory: Path, name: str, version: str) -> Path:
    """A pure wheel of one package whose VERSION is its version."""
    directory.mkdir(parents=True, exist_ok=True)
    dist = f'{name}-{version}.dist-info'
    files = {f'{name}/__init__.py': f"VERSION = '{version}'\n",
             f'{dist}/METADATA': f'Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n',
             f'{dist}/WHEEL': 'Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n'}
    record = [record_line(p, t.encode()) for p, t in files.items()] + [f'{dist}/RECORD,,']
    files[f'{dist}/RECORD'] = '\n'.join(record) + '\n'
    path = directory / f'{name}-{version}-py3-none-any.whl'
    with zipfile.ZipFile(path, 'w') as zf:
        for member, text in files.items():
            zf.writestr(member, text)
    return path


def local_project(root: Path, name: str, extra_requires=(), requirements=None, record_env=None,
                  build_sleep=0, pid_file=None) -> Path:
    """A src-layout project with an extra 'test' and an optional requirements.txt, built by an in-tree backend."""
    (root / 'src' / name).mkdir(parents=True)
    (root / 'src' / name / '__init__.py').write_text("VALUE = 'copy'\n")
    (root / '_backend').mkdir()
    (root / '_backend' / 'devobot_test_backend.py').write_text(BACKEND.format(
        name=name, requires=list(extra_requires), env_file=str(record_env) if record_env else None,
        sleep=build_sleep, pid_file=str(pid_file) if pid_file else None))
    (root / 'pyproject.toml').write_text('[build-system]\nrequires = []\nbuild-backend = "devobot_test_backend"\n'
                                         'backend-path = ["_backend"]\n')
    if requirements is not None:
        (root / 'requirements.txt').write_text(''.join(line + '\n' for line in requirements))
    return root


def make_snapshot(project: Path, dest: Path) -> Path:
    subprocess.run(['tar', '-czf', str(dest), '-C', str(project), '.'], check=True)
    return dest


@functools.cache
def pip_python() -> Path:
    """An interpreter with pip, from ensurepip's bundled wheel; the test interpreter itself has none."""
    root = Path(tempfile.mkdtemp(prefix='devobot-pip-python-'))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    subprocess.run([sys.executable, '-m', 'venv', str(root / 'venv')], check=True, capture_output=True)
    return root / 'venv' / 'bin' / 'python'


def pip_options(wheels: Path) -> tuple[str, ...]:
    return ('--no-index', '--find-links', str(wheels))


def site_listing(python: Path) -> list[str]:
    out = subprocess.run([str(python), '-c', 'import json, site; print(json.dumps(site.getsitepackages()))'],
                         capture_output=True, text=True, check=True).stdout
    return sorted(str(p) for d in json.loads(out) if Path(d).is_dir() for p in Path(d).iterdir())
