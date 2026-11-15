"""Copy the small files of the mounted model sources to the kernel output, with their sha256.

The served config.json, chat template and tokenizer of a model source are what a probe adapter and the render
check are built from; this CPU kernel reads them without loading any weights.
"""
import hashlib
import shutil
from pathlib import Path

INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working/model_files')
SMALL = 100 * 2**20


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    roots = sorted({p.parent for p in INPUT.rglob('config.json')})
    print(f'modelfiles: {len(roots)} model folders under {INPUT}')
    for root in roots:
        name = '__'.join(root.relative_to(INPUT).parts)
        target = OUT / name
        target.mkdir(parents=True, exist_ok=True)
        for p in sorted(q for q in root.iterdir() if q.is_file()):
            size = p.stat().st_size
            small = p.suffix != '.safetensors' and size < SMALL
            print(f'modelfiles: {root.relative_to(INPUT)}/{p.name} {size} {sha256(p) if small else "not hashed"}')
            if small:
                shutil.copy2(p, target / p.name)


main()
