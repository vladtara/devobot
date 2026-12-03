# Candidate pub-bf: notes

`candidates/pub-bf/` is the public "Budget-Fit" file set, the most-run public config family, copied without any change. It is not a design of ours and has not been run by us.

## Where each file came from

All four files were written from the `FILES` dictionary of the public notebook `bliverrigpdoge/lb-0-22-4-config-files-no-training` ("LB 0.22 | 4 config files, no training"), pulled with `kaggle kernels pull bliverrigpdoge/lb-0-22-4-config-files-no-training -m` on 2026-11-11. The notebook shows no version number; the pulled copy is the latest version at that date. The dictionary was read as text with Python's `ast` (nothing from the notebook was run) and each value was written as UTF-8 with no newline conversion. The pull is kept at `/home/kreng/data/gemma4-public/lb-0-22-4-config-files-no-training/` (extraction under `submission/`).

| File | Bytes | sha256 |
|---|---|---|
| `agent.yaml` | 314 | `680799291cc7d156d06fb7bfb5577f683ccc0d555b00e8ddb662d577f9bfa5e4` |
| `configs/sampling.yaml` | 119 | `571a934e89911734927533f1d36cbcc7b8d493592febe63b217e911cf7ed4926` |
| `eval_config.yaml` | 94 | `916cf6cb34a6cc3de39837fa72cac681599b9ac2a3ee0b893adadfd36474c531` |
| `prompts/system.md` | 4,683 | `475cc9b7fcc0dc295532f5cb5e1928f26a491f501837ad08b1c79bdbe1a3eaa4` |

## Why these are the Budget-Fit files, checked three ways

1. The notebook asserts its own bundle digest `c9829b6ac709`. Recomputed here as sha256 of `json.dumps(FILES, sort_keys=True)`: `c9829b6ac7093a028a7001fe180a41c6d0dd24beb04b7edfeb75575c55003364`. The census notebook `dariushafshar/gemma-4-most-run-public-config-averages-10-58` lists the file set with files_sha256 starting `c9829b6a` as "Budget-Fit Single Agent V5 (Wilmer E. Henao)", 10 public draws of 11, 9, 11, 10, 11, 8, 11, 9, 10, 10 tasks of 58 (mean 10.00).
2. The original author's notebook `verracodeguacas/gemma-4-agent-budget-fit-single-agent` writes a `FILES` dictionary with the same digest.
3. The notebook `dmitriigluzdov/gemma-4-public-agent-ideas-and-evidence` embeds the Budget-Fit `submission.zip` (zip sha256 `eb3d5ebf21ce39b186d42937de593e3be62bc329024d59e8693e6c5ce1b20c63`). Its four members have the same sha256 values as the files above (checked by reading the zip it writes, which we downloaded with `kaggle kernels output`).

## Things the files contain that our checks and rules care about

- Nine tools are declared, including `get_code_neighbors`, `search_similar_code` and `get_code_subgraph`. The prompt tells the model not to use them. `tools/pack.py` objects to `get_code_subgraph` (array argument).
- `eval_config.yaml`: `timeout_seconds` 240, `max_tool_calls` 28, `max_time_minutes` 8, `max_turns` 80. `tools/pack.py` reports a worst case of 17.8 h and refuses it against the 12 h budget.
- `configs/sampling.yaml` sets no `top_k`.
- `prompts/system.md` has no template tokens (no braces) and contains two U+2014 characters and one U+2013 (the en dash in "8-10"); they are part of the public bytes and were left as they are.

The files are unmodified.
