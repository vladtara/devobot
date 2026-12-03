# devobot

Entry for the Kaggle competition "Google - The Gemma 4 Developer Agent Competition": a declarative
ADK agent configuration (plus optional LoRA adapters) that fixes GitHub issues with Gemma 4.

## Layout

- `submission/` the agent config that gets zipped: `agent.yaml`, `prompts/`, `configs/sampling.yaml`, `eval_config.yaml`
- `submission-e4b/` the E4B variant for the small-model bonus
- `tools/pack.py` validate, compile and zip the submission the way the scorer does
- `tools/soundness.py` gold-patch check of the public dev tasks; writes `data/soundness.jsonl` and `data/sound_tasks.txt`
- `tools/kaggle_eval.py` run the submission on dev tasks on Kaggle L4x4 and pull results
- `tools/submit_when_clear.py` send an approved zip to the leaderboard once the pending run has finished
- `notebooks/eval/` the Kaggle script and kernel metadata used by `kaggle_eval.py`
- `training/` trajectory conversion and adapter training
- `.docs/` PRD and design (`specs/`), plan (`plans/`), decisions (`adr/`), statement of work (`sow/`), experiment log (`log/`)

## Setup

Competition data lives outside the repo in `~/data/gemma4` (symlinked as `data/gemma4`), downloaded file by
file with the Kaggle CLI. The harness wheels come from the `metric/gemma-4-developer-agent-wheelhouse` dataset.

```
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python ~/data/gemma4/wheelhouse/*.whl \
    pytest 'pytest-timeout==2.1.0' typer pdm-backend setuptools wheel poetry-core hatchling flit-core editables
```

## Commands

```
.venv/bin/python tools/pack.py submission --out submission.zip
.venv/bin/python tools/soundness.py --concurrency 2
.venv/bin/python tools/kaggle_eval.py run --label v0-dev40 --tasks data/dev40.txt --concurrency 3
.venv/bin/python tools/kaggle_eval.py status
.venv/bin/python tools/kaggle_eval.py pull --label v0-dev40
```
