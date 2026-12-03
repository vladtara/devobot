#!/usr/bin/env bash
# Prepare a rented GPU machine for serve_canary.py: the organizers' serving stack (vLLM 0.19.1 on torch 2.10.0 for
# CUDA 12.8, from their wheelhouse) in a Python 3.12 virtual environment, and one model from Hugging Face with its
# weights hashed and the small files of the scorer's mounted model laid over the download.
#
#   bash serve_setup.sh WORK WHEELHOUSE MODEL_REPO EXPECTED_SHA256 NAME [MODEL_FILES]
#
# The environment is built once: a second call with another NAME only downloads that model. MODEL_FILES (default:
# model_files beside this script, as tools/serve_check.py bundle writes it) holds chat_template.jinja and the other
# small files of the mounted model; they replace the downloaded ones, since the public chat template differs from the
# served one. The last line is 'setup: ok' or 'setup: FAIL <reason>'.
set -euo pipefail

WORK="${1:?WORK}"
WHEELHOUSE="${2:?WHEELHOUSE}"
REPO="${3:?MODEL_REPO}"
EXPECTED="${4:?EXPECTED_SHA256}"
NAME="${5:?NAME}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_FILES="${6:-$HERE/model_files}"
VENV="$WORK/venv"
PY="$VENV/bin/python"
MODEL="$WORK/models/$NAME"
READY="$VENV/.serve_setup_ok"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"
# vllm 0.19.1 pins torch, torchvision and torchaudio to these (its METADATA).
TORCH_PINS=(torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0)
# Not needed to serve: the harness itself.
SKIP_WHEELS='^(adk_eval_core|adk_submission|swegemma|google_adk)-'
# The environment about 20 GB with no pip cache, the 31B weights 23.3 GB, E4B 11.5 GB, with room for unpacking.
# The second call needs room for the larger model, whichever comes second.
MIN_FREE_GB_FIRST=70
MIN_FREE_GB_MODEL=30
export HF_HOME="$WORK/hf-home"
export PIP_NO_CACHE_DIR=1
export UV_CACHE_DIR="$WORK/uv-cache"
export UV_PYTHON_INSTALL_DIR="$WORK/uv-python"
export PIP_DISABLE_PIP_VERSION_CHECK=1
# pip unpacks torch and its CUDA wheels under TMPDIR; the container disk is small.
export TMPDIR="$WORK/tmp"

fail() {
    trap - ERR
    echo "setup: FAIL $*"
    exit 1
}
trap 'fail "command failed at line $LINENO: $BASH_COMMAND"' ERR

say() {
    echo "setup: $*"
}

[[ "$NAME" =~ ^[A-Za-z0-9._-]+$ ]] || fail "NAME $NAME: use letters, digits, dot, underscore, hyphen"
[[ "$EXPECTED" =~ ^[0-9a-f]{64}$ ]] || fail "EXPECTED_SHA256 is not 64 hex characters"
[ -d "$WHEELHOUSE" ] || fail "no wheelhouse folder $WHEELHOUSE"
[ -f "$MODEL_FILES/chat_template.jinja" ] || fail "no chat_template.jinja in $MODEL_FILES"
mkdir -p "$WORK/models" "$TMPDIR"

command -v nvidia-smi >/dev/null 2>&1 || fail "no card visible: nvidia-smi is not installed"
cards="$(nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv,noheader 2>/dev/null || true)"
[ -n "$cards" ] || fail "no card visible: nvidia-smi lists none"
while IFS= read -r card; do
    say "card $card"
done <<<"$cards"
free_kb="$(df -Pk "$WORK" | awk 'NR == 2 { print $4 }')"
free_gb=$((free_kb * 1024 / 1000000000))
say "free disk in $WORK: $free_gb GB"
need=$MIN_FREE_GB_MODEL
[ -f "$READY" ] || need=$MIN_FREE_GB_FIRST
[ "$free_gb" -ge "$need" ] || fail "free disk in $WORK is $free_gb GB, under $need GB"

wheel_version() {
    # name-version-...whl; the version is the second dash-separated field.
    local f
    f="$(basename "$1")"
    f="${f#*-}"
    echo "${f%%-*}"
}

make_venv() {
    local found
    found="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || true)"
    say "the image's python3 is ${found:-missing}"
    if [ "$found" = "3.12" ] && python3 -m venv "$VENV" 2>/dev/null && "$PY" -m pip --version >/dev/null 2>&1; then
        say "virtual environment from the image's python 3.12"
        return
    fi
    rm -rf "$VENV"
    say "getting python 3.12 with uv from PyPI"
    local tool="$WORK/uv-tool"
    if ! { python3 -m venv "$tool" 2>/dev/null && "$tool/bin/python" -m pip install -q uv; }; then
        rm -rf "$tool"
        PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install -q --target "$tool/lib" uv \
            || fail "uv could not be installed from PyPI with the image's python3"
        mkdir -p "$tool/bin"
        ln -sf "$tool/lib/bin/uv" "$tool/bin/uv"
    fi
    "$tool/bin/uv" venv --python 3.12 --seed "$VENV" || fail "uv could not make a python 3.12 environment"
}

if [ -f "$READY" ]; then
    say "environment already built ($READY)"
else
    [ -x "$PY" ] || make_venv
    "$PY" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version' \
        || fail "$PY is not python 3.12"
    "$PY" -m pip install -q --upgrade pip
    say "installing ${TORCH_PINS[*]} from $TORCH_INDEX"
    "$PY" -m pip install -q --index-url "$TORCH_INDEX" "${TORCH_PINS[@]}" \
        || fail "torch 2.10.0 for CUDA 12.8 did not install"
    shopt -s nullglob
    all=("$WHEELHOUSE"/*.whl)
    shopt -u nullglob
    [ "${#all[@]}" -gt 0 ] || fail "no wheel in $WHEELHOUSE"
    constraints="$WORK/constraints.txt"
    printf '%s\n' "${TORCH_PINS[@]}" >"$constraints"
    wheels=()
    for w in "${all[@]}"; do
        base="$(basename "$w")"
        # Every wheelhouse package is pinned, the harness wheels too, so no resolution moves one of them.
        echo "${base%%-*}==$(wheel_version "$w")" >>"$constraints"
        if [[ "$base" =~ $SKIP_WHEELS ]]; then
            continue
        fi
        wheels+=("$w")
    done
    # As the kernel installs them: with dependency resolution pip stops, since xgrammar asks for transformers<5
    # and the wheelhouse holds 5.13.1.
    say "installing ${#wheels[@]} of ${#all[@]} wheels without their dependencies"
    "$PY" -m pip install -q --no-deps "${wheels[@]}" || fail "the wheelhouse wheels did not install"
    reqs="$WORK/requirements.txt"
    "$PY" - "$reqs" "$constraints" "${wheels[@]}" <<'REQUIRES' || fail "the wheelhouse's dependencies were not listed"
# The dependencies of the served wheels that neither the wheelhouse nor torch provides, read from each wheel's
# METADATA with markers evaluated here, extras of wheelhouse packages followed (vllm asks for mistral_common[image]).
# A requirement on a pinned package is not installed; when the pin is outside it, it is printed, as the kernel runs so.
import sys
import zipfile
from email.parser import HeaderParser

try:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
except ImportError:
    from pip._vendor.packaging.requirements import Requirement
    from pip._vendor.packaging.utils import canonicalize_name

out, constraints, wheels = sys.argv[1], sys.argv[2], sys.argv[3:]
pins = {}
for line in open(constraints):
    name, _, version = line.strip().partition('==')
    if version:
        pins[canonicalize_name(name)] = version


def requires(path):
    with zipfile.ZipFile(path) as z:
        meta = [n for n in z.namelist() if n.count('/') == 1 and n.endswith('.dist-info/METADATA')]
        return HeaderParser().parsestr(z.read(meta[0]).decode()).get_all('Requires-Dist') or []


served = {}
for path in wheels:
    served[canonicalize_name(path.rsplit('/', 1)[-1].split('-')[0])] = requires(path)
todo, seen, wanted, kept = [(name, '') for name in served], set(), {}, []
while todo:
    name, extra = todo.pop()
    if (name, extra) in seen:
        continue
    seen.add((name, extra))
    for text in served[name]:
        req = Requirement(text)
        if req.marker is not None and not req.marker.evaluate({'extra': extra}):
            continue
        if extra and (req.marker is None or 'extra' not in str(req.marker)):
            continue
        dep = canonicalize_name(req.name)
        if dep in pins:
            if not req.specifier.contains(pins[dep], prereleases=True):
                kept.append(f'{name} needs {req.name}{req.specifier}, the pin is {pins[dep]}')
            todo += [(dep, e) for e in req.extras if dep in served]
            continue
        spec, extras = wanted.get(dep, (None, set()))
        wanted[dep] = (req.specifier if spec is None else spec & req.specifier, extras | set(req.extras))
with open(out, 'w') as f:
    for dep in sorted(wanted):
        spec, extras = wanted[dep]
        f.write(f"{dep}{'[' + ','.join(sorted(extras)) + ']' if extras else ''}{spec}\n")
for line in sorted(set(kept)):
    print(f'setup: kept as the kernel runs it: {line}')
print(f'setup: {len(wanted)} dependencies to get from PyPI under the pins, listed in {out}')
REQUIRES
    if [ -s "$reqs" ]; then
        "$PY" -m pip install -q -c "$constraints" -r "$reqs" \
            || fail "the dependencies of the wheelhouse did not install under its pins (pip's lines above say why)"
    fi
    "$PY" -m pip check || say "pip check reports the conflicts above (kept as information)"
fi

shopt -s nullglob
ct_wheels=("$WHEELHOUSE"/compressed_tensors-*.whl)
shopt -u nullglob
[ "${#ct_wheels[@]}" -eq 1 ] || fail "not one compressed_tensors wheel in $WHEELHOUSE"
want_ct="$(wheel_version "${ct_wheels[0]}")"
versions="$("$PY" - "$want_ct" <<'EOF' 2>&1
import sys
import compressed_tensors
import torch
import transformers
import vllm

found = {'vllm': vllm.__version__, 'torch': torch.__version__, 'transformers': transformers.__version__,
         'compressed_tensors': compressed_tensors.__version__}
print(' '.join(f'{k}={v}' for k, v in found.items()))
want = {'vllm': '0.19.1', 'torch': '2.10.0+cu128', 'transformers': '5.13.1', 'compressed_tensors': sys.argv[1]}
wrong = [f'{k} {found[k]} (want {v})' for k, v in want.items() if found[k] != v]
if not torch.cuda.is_available():
    wrong.append(f'torch {torch.__version__} sees no card')
else:
    x = torch.ones(64, 64, device='cuda:0', dtype=torch.bfloat16)
    print(f'{torch.cuda.get_device_name(0)}, bf16 product {float((x @ x)[0, 0]):g}')
if wrong:
    raise SystemExit('wrong: ' + '; '.join(wrong))
EOF
)" || fail "versions or card: $(tail -n 1 <<<"$versions")"
while IFS= read -r line; do
    say "$line"
done <<<"$versions"
touch "$READY"

say "downloading $REPO into $MODEL"
status=0
"$PY" - "$REPO" "$MODEL" <<'EOF' || status=$?
import sys
from huggingface_hub import snapshot_download

repo, folder = sys.argv[1], sys.argv[2]
try:
    snapshot_download(repo_id=repo, local_dir=folder)
except Exception as exc:
    print(f'setup: the download of {repo} failed: {type(exc).__name__}: {exc}')
    sys.exit(2)
EOF
[ "$status" -eq 0 ] || fail "download of $REPO (exit $status; the line above says why)"
[ -f "$MODEL/model.safetensors" ] || fail "no model.safetensors in $MODEL"
say "hashing $MODEL/model.safetensors"
got="$(sha256sum "$MODEL/model.safetensors" | awk '{print $1}')"
[ "$got" = "$EXPECTED" ] || fail "model.safetensors sha256 $got is not the expected $EXPECTED"
say "model.safetensors sha256 $got equals the expected"

for f in "$MODEL_FILES"/*; do
    n="$(basename "$f")"
    before="$( [ -f "$MODEL/$n" ] && sha256sum "$MODEL/$n" | awk '{print substr($1, 1, 12)}' || echo none)"
    cp "$f" "$MODEL/$n"
    say "$n: the mounted file laid over the download (was $before, now $(sha256sum "$MODEL/$n" | cut -c1-12))"
done

echo "setup: ok"
