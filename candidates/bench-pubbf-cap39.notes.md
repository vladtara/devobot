# bench-pubbf-cap39

Reference arm for the bench: `candidates/pub-bf-cap7` (the public Budget-Fit files without `get_code_subgraph`, see `pub-bf-cap7.notes.md` and `pub-bf.notes.md`) with the time cap at 3.9 minutes, the cap of `v3-cap39`.

The change, complete: `eval_config.yaml` `max_time_minutes: 7` becomes `3.9`, and `prompts/system.md` lines 32 and 33 say "3.9 minutes" instead of "7 minutes", so the prompt states the cap the harness enforces, as `pub-bf-cap7` did for its own cap. `agent.yaml` and `configs/sampling.yaml` are byte-equal to `pub-bf-cap7`.

Against `v3-cap39` it still differs in everything else: 28 tool calls (not 40), 80 turns (not 60), command timeout 240 s (not 120), eight tools (`get_code_neighbors` and `search_similar_code` added), thinking budget 4,096 and 8,192 output tokens (not 2,048 and 5,120), no `top_k` (not 64), and its own prompt.

Why: the most-run public config family (its 8-minute files have 10 public draws, mean 10.00 of 58, read in `pub-bf.notes.md`) on the same tasks and cap gives the bench a reference that is not ours. A result at 3.9 minutes is not a reading of the 8-minute files.

Zip: `results/bench/bench-pubbf-cap39.submission.zip`, sha256 `79c15fed...4842`, passes `tools/pack.py` (worst case 9.6 h). Not run by us at this cap.
