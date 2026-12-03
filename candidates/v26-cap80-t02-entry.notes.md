# `v26-cap80-t02` on the 11-24 slot (owner's word)

Written 2026-11-23, before arming and before the score of the 11-23 entry (ref 58767573, `pub-bf-cap80`) is known. It replaces `v26-cap80` on this slot.

## What is entered

- Zip `results/submissions/v26-cap80-t02/submission.zip`, sha256 e785ec23786ada25d239cf7b86aee560a2a97f69aa48a8a240bb47386e1882ea, the bytes of `results/bench/v26-cap80-t02.submission.zip`.
- `v26-cap80` at temperature 0.2. Config notes: `candidates/v26-cap80-t02.notes.md`.

## Why it takes the slot

The owner's word of 2026-11-23: "11-24 v26-cap80 tempreature =0.2 потрібно поставити!". It follows the `v22-cap80-t10` reading (8 of 58: temperature goes back to 0.2). The slot itself was given to `v26-cap80` on 2026-11-22 ("Варіант 1: давай потестим на дошці"), without a Kaggle `plain40` run.

## Time, stated before sending

- Estimate about 10.6 to 10.9 h on 120 tasks; no run of this zip measures it.
- A run over 12 hours scores nothing and costs the slot.

## When it is sent

`results/submissions/start-1124.sh`: waits for 2026-11-24 00:00:03 UTC, then runs `submit_when_clear.py --after 58767573`. Kaggle holds one pending entry per team, so it goes when 58767573 has a score. If 58767573 ends in an error, the watcher stops and nothing is sent; the owner decides.

## How the score is read (fixed now)

References on the board: `v21-cap50` 9 of 58 (0.2, 5.0 min, 28 calls, without the `v23` additions); `v22-cap80-t10` 8 (1.0, 8.0 min, 28 calls); `pub-bf-cap80` pending. Against `v21-cap50` this entry changes the cap, the `v23` additions, top_k 64 and 32 calls at once; one draw cannot separate them. One draw moves by 2 to 3 tasks with no change.

| Result | Reading | What follows |
|---|---|---|
| An error, or no score after a run over 12 hours | 32 calls at 8.0 minutes do not fit the hidden tasks | No entry with 32 calls at 8.0 minutes again; the family stays at 28 |
| 12 or more of 58 | Above every entry of ours by more than one draw explains | Candidate for the final; a second draw |
| 10 or 11 | Above our best 9, within one draw | Recorded; the owner decides the next slot |
| 7 to 9 | Within 2 of `v21-cap50` | No lever shown on one draw; recorded |
| 6 or less | Inside two draws; not read as harm on one entry | Recorded |
