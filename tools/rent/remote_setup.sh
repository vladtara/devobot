#!/usr/bin/env bash
# Prepare a rented GPU machine for remote_run.py: check the card, torch's use of it and the disk, build a virtual
# environment on the image's torch with the trainer's pins, run the trainer's tests, download the model and hash its
# files.
#
#   bash remote_setup.sh [WORK_DIR] [MODEL_REPO]
#
# Run from the upload folder that tools/rent_gpu.py push copied (this script, train_requirements.txt,
# test_train_lora.py, train_lora.py, adapter_probe.py). The last line is 'setup: ok' or 'setup: FAIL <reason>'.
set -euo pipefail

WORK="${1:-/workspace/devobot}"
REPO="${2:-google/gemma-4-31B-it-qat-w4a16-ct}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MIN_FREE_GB=120
VENV="$WORK/venv"
PY="$VENV/bin/python"
MODEL="$WORK/model"
# Caches inside the work folder, so the wipe at the end takes them too.
export HF_HOME="$WORK/hf-home"
export PIP_CACHE_DIR="$WORK/pip-cache"
export PIP_DISABLE_PIP_VERSION_CHECK=1

fail() {
    trap - ERR
    echo "setup: FAIL $*"
    exit 1
}
trap 'fail "command failed at line $LINENO: $BASH_COMMAND"' ERR

say() {
    echo "setup: $*"
}

mkdir -p "$WORK"

command -v nvidia-smi >/dev/null 2>&1 || fail "no card visible: nvidia-smi is not installed"
cards="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true)"
[ -n "$cards" ] || fail "no card visible: nvidia-smi lists none"
while IFS= read -r card; do
    say "card $card"
done <<<"$cards"

free_kb="$(df -Pk "$WORK" | awk 'NR == 2 { print $4 }')"
free_gb=$((free_kb * 1024 / 1000000000))
say "free disk in $WORK: $free_gb GB"
[ "$free_gb" -ge "$MIN_FREE_GB" ] || fail "free disk in $WORK is $free_gb GB, under $MIN_FREE_GB GB"

command -v python3 >/dev/null 2>&1 || fail "the image has no python3"
python3 -c 'import torch' 2>/dev/null || fail "the image's python3 has no torch"
torch_version="$(python3 -c 'import torch; print(torch.__version__)')"
say "python $(python3 -c 'import sys; print(sys.version.split()[0])') torch $torch_version" \
    "cuda $(python3 -c 'import torch; print(torch.version.cuda, torch.cuda.is_available())')"
# nvidia-smi can list a card that torch cannot use (a driver older than torch's CUDA, a card its build has no
# kernels for); the trainer's tests run on the CPU and would not notice, so one bf16 product on the card decides.
cuda_check="$(python3 - <<'EOF' 2>&1
import torch
if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
    raise SystemExit(f'torch {torch.__version__} (CUDA {torch.version.cuda}) sees no card')
x = torch.ones(64, 64, device='cuda:0', dtype=torch.bfloat16)
torch.cuda.synchronize()
print(f'{torch.cuda.device_count()} cards, {torch.cuda.get_device_name(0)}, bf16 product {float((x @ x)[0, 0]):g}')
EOF
)" || fail "torch cannot use the card: $(tail -n 1 <<<"$cuda_check")"
say "torch on the card: $cuda_check"

if [ ! -x "$PY" ]; then
    if ! python3 -m venv --system-site-packages "$VENV"; then
        say "python3 -m venv failed; trying virtualenv"
        rm -rf "$VENV"
        python3 -m pip install -q virtualenv || fail "neither venv nor virtualenv is available for python3"
        python3 -m virtualenv -q --system-site-packages "$VENV"
    fi
fi
"$PY" -c 'import torch' || fail "the virtual environment does not see the image's torch"

# The image's torch stays: a pin that wants another one stops the install instead of downloading a new torch.
constraints="$WORK/constraints.txt"
echo "torch==$torch_version" >"$constraints"
"$PY" -m pip install -q -r "$HERE/train_requirements.txt" -c "$constraints" \
    || fail "pip could not install train_requirements.txt beside torch $torch_version"
"$PY" -c 'import pytest' 2>/dev/null || "$PY" -m pip install -q pytest -c "$constraints"

# peft 0.21.1 raises ImportError on creating a LoRA module beside a torchao older than 0.16 (drop_torchao in
# notebooks/traingpu/traingpu.py); nothing here uses torchao.
old_torchao() {
    "$PY" - <<'EOF'
import re
import sys
from importlib import metadata
try:
    version = metadata.version('torchao')
except metadata.PackageNotFoundError:
    sys.exit(1)
parts = [int(x) for x in re.findall(r'\d+', version)[:2]] + [0, 0]
print(version)
sys.exit(0 if tuple(parts[:2]) < (0, 16) else 1)
EOF
}
if version="$(old_torchao)"; then
    say "torchao $version is older than 0.16; uninstalling it"
    "$PY" -m pip uninstall -y -q torchao || true
    # A torchao of the image's own site-packages is outside the virtual environment, so its pip removes it.
    if old_torchao >/dev/null; then
        python3 -m pip uninstall -y -q torchao || true
    fi
    if old_torchao >/dev/null; then
        fail "torchao $version is still installed after pip uninstall"
    fi
else
    say "no torchao older than 0.16"
fi
"$PY" - <<'EOF'
from importlib import metadata
names = ('transformers', 'compressed-tensors', 'peft', 'accelerate', 'safetensors', 'huggingface_hub', 'pytest')
print('setup: versions ' + ' '.join(f'{n}={metadata.version(n)}' for n in names))
EOF

# Before the download: a stack that cannot import or pass the tests is found before 20 GB are paid for.
"$PY" -c 'import peft, compressed_tensors
from transformers import CompressedTensorsConfig, Gemma4ForConditionalGeneration' \
    || fail "peft, compressed_tensors or Gemma 4 in transformers does not import beside torch $torch_version"
say "running test_train_lora.py"
(cd "$HERE" && "$PY" -m pytest -q -p no:cacheprovider test_train_lora.py) || fail "test_train_lora.py failed"

say "downloading $REPO into $MODEL"
# A command on the left of || does not fire the ERR trap, so the download's own reason stays the last word.
status=0
"$PY" - "$REPO" "$MODEL" <<'EOF' || status=$?
import sys
from huggingface_hub import snapshot_download

repo, folder = sys.argv[1], sys.argv[2]
try:
    snapshot_download(repo_id=repo, local_dir=folder)
except Exception as exc:
    response = getattr(exc, 'response', None)
    status = getattr(response, 'status_code', None)
    if status in (401, 403):
        # The hub answers 401 for a repository that does not exist too.
        print(f'setup: the download of {repo} answered {status}: either the repository id is wrong or a Hugging '
              f'Face token is needed (set HF_TOKEN on the machine and run setup again)')
        sys.exit(3)
    print(f'setup: the download of {repo} failed: {type(exc).__name__}: {exc}')
    sys.exit(2)
EOF
[ "$status" -eq 0 ] || fail "download of $REPO (exit $status; the line above says why)"

shopt -s nullglob
weights=("$MODEL"/*.safetensors)
shopt -u nullglob
[ "${#weights[@]}" -gt 0 ] || fail "no .safetensors file in $MODEL"
if ! (cd "$MODEL" && sha256sum config.json tokenizer.json chat_template.jinja "${weights[@]##*/}") \
        >"$WORK/model_hashes.txt"; then
    fail "hashing the model files in $MODEL (config.json, tokenizer.json and chat_template.jinja are expected)"
fi
cat "$WORK/model_hashes.txt"
say "hashes in $WORK/model_hashes.txt"

echo "setup: ok"
