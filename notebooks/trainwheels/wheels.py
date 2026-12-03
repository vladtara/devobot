"""Kaggle CPU kernel with internet: the wheels the GPU training kernel installs offline.

The 4 L4 machine is given to kernels attached to the competition, and Kaggle refuses such a kernel with internet on,
so the pins of train_requirements.txt cannot come from the index there. This kernel runs on the same image, asks pip
what the pins would add to it, downloads exactly those wheels to /kaggle/working/wheels, and proves that an install
from that folder alone resolves. The GPU kernel mounts this output.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

INPUT = Path('/kaggle/input')
WORKING = Path('/kaggle/working')
WHEELS = WORKING / 'wheels'
CODE_DATASET = 'devobot-train-code'


def pip(*args: str) -> None:
    subprocess.run([sys.executable, '-m', 'pip', *args], check=True)


def main() -> int:
    found = [*sorted((INPUT / 'datasets').glob(f'*/{CODE_DATASET}')), *sorted(INPUT.glob(CODE_DATASET))]
    assert found, f'dataset {CODE_DATASET} is not attached'
    requirements = found[0] / 'train_requirements.txt'
    report = WORKING / 'report.json'
    pip('install', '-q', '--dry-run', '--report', str(report), '-r', str(requirements))
    # pip download would also fetch what the image already holds (torch and its CUDA wheels, gigabytes).
    wanted = [f'{item["metadata"]["name"]}=={item["metadata"]["version"]}'
              for item in json.loads(report.read_text())['install']]
    print('wheels: to add ' + ' '.join(wanted), flush=True)
    WHEELS.mkdir(parents=True, exist_ok=True)
    pip('download', '-q', '--no-deps', '-d', str(WHEELS), *wanted)
    pip('install', '-q', '--dry-run', '--no-index', '--find-links', str(WHEELS), '-r', str(requirements))
    for path in sorted(WHEELS.iterdir()):
        print(f'wheels: {hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name} {path.stat().st_size}', flush=True)
    (WORKING / 'requirements.txt').write_text(requirements.read_text())
    print(f'wheels: verdict PASS {len(list(WHEELS.iterdir()))} files, offline install resolves', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
