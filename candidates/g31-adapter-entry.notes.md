# Large model with its first trained adapter: the entry, what was checked, how its score is read

Written 2026-11-16 17:34 UTC, before any task has run with this adapter and before the owner has decided the slot. Nothing is armed.

## What would be entered

- Zip `results/candidates/e1-g31a-cap39/adapter/submission.zip`, sha256 0e548d6af03f12d4da3037892c54736294417738196cecc962117498a5a3b238.
- It is `candidates/v3-cap39` plus `adapters/g31a/` and the line `adapter: g31a`. `v3-cap39` is `candidates/v3-cap40` (our best scored config: 9 of 58) with `max_time_minutes` 3.9 and nothing else changed.
- The adapter: rank 16, alpha 16, 380 modules (every projection of the 60 decoder layers except the attention of the 10 global layers), trained on a rented H200 on 2026-11-16 for one epoch (110 steps, accumulation 4, learning rate 1e-4) on 438 windows of teacher sessions; safetensors sha256 53cd23e72f9a0118f1063dd95e0c8cb24325d33046201cc0ca1a6cbac40cb9d6. Held-out loss on 19 windows: base 1.3632; 0.7347 at step 20; 0.6139 at 40; 0.5733 at 60; 0.5557 at 80; 0.5445 at 100; 0.5414 at 110, the exported step.

## Why 3.9 minutes and not 4.0

The reviewed 4.0-minute zip (`e1-g31a`, sha256 02197311) has an all-at-cap bound of 11.95 hours once the adapter's extra start-up is counted (85 s; measured 62.8 to 75.1 s on four probe logs), 171 s under the limit. Decoding is 1.13 times slower with an adapter, so more sessions end at the cap and the real run sits closer to that bound than any run of the base config did. A run over 12 hours scores nothing. 0.1 minute less per task takes 120 x 6 s = 0.2 hours off the bound (about 11.75 hours) for 2.5 percent less session time. The two zips differ in that one line (checked with `diff -r`).

## What was checked without a GPU run

Three independent reviews of the 4.0-minute zip, all "send, with notes", nothing blocking (`.docs/sdd/2026-11-14-adapter-track/g31-entry-serving-review.md`, `g31-entry-zip-review.md`, `g31-entry-time-review.md`): every module maps onto the organizers' build with no unmatched key and no shape mismatch; the config file has the sample's keys; rank 16 is within the server's flag; the system prompt, the tool block and the generation settings equal the training text in 438 of 438 windows; the cap is a hard wall-clock limit around the session. Greedy continuations of 8 held-out prompts on the rented card are well formed and close to the teacher's (`results/rent/g31-train1/gen_check.json`).

## Not checked, and what it can cost

- No gate record can be written for this zip (no route of the time gate accepts an adapter), so it can be entered only by the owner's exception. Gates G3 (serving canary of this file) and G4 (paired run) wait for the Kaggle quota of 2026-11-21.
- This trained adapter and its layer pattern have never been served by vLLM on the 4-bit weights; its strength is above the band G0 calls proven for stability.
- Two tool calls in one model turn (12.6 percent of trained calls) read as handled by the parser and ADK and have never occurred on our kernel.
- The adapter also writes ADK's compaction summaries, which it was not trained on.
- The user turn says 3.9 minutes when served; the training text says 4.5.

## How the score is read (fixed now)

Reference: six entries on this model without an adapter scored 7, 8, 9, 6, 8, 8 (mean 7.67); the best on the board is 17.

| Score of 58 | Reading | What follows |
|---|---|---|
| 12 or more | Above anything a config without the adapter has drawn, by 3 or more | Step candidate. A second draw of the same zip on the next free slot; with both at 11 or more the adapter is the entry line, and the money for more teacher data and a longer training is put to the owner |
| 10 or 11 | Above the base's range by 1 or 2, which one draw can do | Promising, not shown. One second draw decides: both draws must sum to 21 or more |
| 6 to 9 | Inside the base's range | No gain shown on the board. The paired run on Kaggle after 2026-11-21 still reads the adapter at equal time before it is dropped |
| 5 or less, or an error | The adapter hurts, or the server refused it, or the run passed 12 hours | No further slot for this file. Read the cause with the serving canary on Kaggle |

One draw moves by about 2 tasks without any change. This rule replaces the plan's first-draw table only for a leaderboard draw; the paired runs keep the plan's tables.
