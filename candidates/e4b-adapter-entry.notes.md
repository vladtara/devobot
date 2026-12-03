# Small model with its first trained adapter, entered without a dev run (owner's exception)

Written 2026-11-16 11:43 UTC, before the entry is sent and before any task has run with this adapter.

## What is entered

- Zip `results/candidates/e1-e4b1/adapter/submission.zip`, sha256 71f497ab65b196ee410621b0fb3844df7c127bc7baf314fbfe3e54e97c31748f.
- It is `candidates/e4b-t0v3` (thinking off, the v3 prompt, six tools, 30 calls, 4.25 minutes) plus `adapters/e4b1/` and the line `adapter: e4b1` in the agent file. Built by `tools/adapter_entries.py build --candidate candidates/e4b-t0v3 --adapter results/rent/e4b-train1/adapter --name e4b1 --out results/candidates/e1-e4b1`.
- The adapter: rank 16, alpha 16, 258 modules, trained on a rented L40S on 2026-11-16 for 2 epochs (260 steps, accumulation 4, learning rate 1e-4) on 517 windows of teacher sessions; safetensors sha256 2c44d0d7d363dcf3f963f8e8496764b6a55dea88b8cdd8752a05b5e7100e5281. Held-out loss on 24 windows: base 0.7914, then 0.5239 at step 20, 0.4065 at step 100, 0.3940 at step 120 (near the end of the first epoch), 0.3757 at step 260, the lowest point and the exported step.

## Why it goes without gates 2, 4 and 5

The owner's decision of 2026-11-16 ("swap"), after the risks were named: no Kaggle GPU quota exists until 2026-11-21 (0.21 hours), and the score of this entry is wanted before the money for the large model's adapter is planned. The exception covers this one entry. The slot it takes was planned for a second draw of `pub-bf-cap7`, which moves one day.

## What was checked without a GPU run

- `tools/pack.py`: passes; worst case 10.3 hours for 120 tasks at the 4.25-minute cap, which the scored small-model entry also carried (it finished in at most 7.3 hours).
- Two independent reviews (`.docs/sdd/2026-11-14-adapter-track/e4b-entry-serving-review.md`, `e4b-entry-zip-review.md`), both "send, with notes", nothing blocking: the organizers' build has the LoRA interface on the class this model uses; two random adapters loaded and took effect on this model on that build on 2026-11-15; all 258 modules have the shapes the config gives; the 36 modules left out are the key and value projections of the 18 layers that share them; the config file has the sample's keys; the zip differs from the base arm only by the adapter line; the system prompt and the tool block of the training text equal what the entry sends in 517 of 517 windows.
- Greedy continuations on 8 held-out prompts on the rented card (PEFT on the dequantized weights, `results/rent/e4b-train1/gen_check.json`): with the adapter every continuation is a well-formed tool call on the task (7 `run_command`, 1 a Python edit through `run_command` where the teacher used `edit_file`); the base model writes prose or a thought block at the same points. Three of the 8 open with two tool calls in one turn where the teacher made one.

## Not checked, and what it can cost

- This adapter has never been served by vLLM on the 4-bit weights. If the server refuses it, the entry scores nothing and the slot is used.
- The adapter is strong (the canary moves the four short prompts by 3.8 to 6.2 nat, above the 1.5 nat band that G0 calls unproven for stability on this build).
- `e4b-t0v3` itself has never run a task, with or without the adapter. The scored small-model entry (2 of 58) had thinking at 1,024 tokens and the v0 prompt.
- Decoding with an adapter was 1.30 times slower on this model in the probe; the cap bounds each task, so this can cost solved tasks, not the 12 hours.
- The user turn says 4.25 minutes and 30 calls when served; the training text says 4.5 minutes and 40 calls.

## How the score is read (fixed now)

Reference points: our small-model entry without an adapter scored 2 of 58 (one draw, other prompt and thinking setting); the best small-model score on the board is 7 of 58.

| Score of 58 | Reading | What follows |
|---|---|---|
| 6 or more | A gain no single draw of the old entry explains; the adapter route works on real tasks | Evidence for training the large model's adapter. The base arm (`e1-e4b1/base`, no adapter line) is entered on a later free slot to separate the config from the adapter |
| 4 or 5 | Above the old entry, but one draw of a changed config could do it | Weak evidence. The base arm is entered before any claim about the adapter |
| 2 or 3 | No gain shown | No claim. The decision on the large model's adapter rests on its own probe and paired runs, not on this entry |
| 0 or 1, or an error | The adapter was refused, or it hurts | Read the outcome with the base arm only if a slot is free after the freeze; the large model's adapter does not go to a slot before its serving canary has run on Kaggle |

One draw of 58 tasks moves by about 2 tasks without any change (five draws of the large model: 6 to 9). No score of this entry alone stops or starts the large-model training; it is one piece of evidence beside the held-out curve and the continuations.
