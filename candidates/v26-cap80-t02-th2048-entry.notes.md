# `v26-cap80-t02-th2048` on the 11-24 slot (owner's word)

Written 2026-11-23, before arming and before the score of the 11-23 entry (ref 58767573, `pub-bf-cap80`) is known. It replaces `v26-cap80-t02` on this slot.

## What is entered

- Zip `results/submissions/v26-cap80-t02-th2048/submission.zip`, sha256 b9c2356f0456054ddbc796bc50e6f5636dc4e590168a0f8829cfc2e00339f131, the bytes of `results/bench/v26-cap80-t02-th2048.submission.zip`.
- `v26-cap80-t02` with thinking budget 2,048 in place of 4,096, one line. Config notes: `candidates/v26-cap80-t02-th2048.notes.md`.

## Why it takes the slot

- The owner's word of 2026-11-23 12:50 UTC: "так, став 2048 і перезаряджай 11-24".
- The reason given to the owner: `v26-cap80-t02` was estimated at 10.6 to 10.9 h, above the 10.5 h line, and a run over 12 h scores nothing. A 2,048 budget frees an upper bound of 0.16 to 0.47 h per 120 tasks, with no loss in solves shown (`.docs/sdd/2026-11-23-think1024/rule.md`).

## Time, stated before sending

- Estimate about 10.1 to 10.7 h on 120 tasks; no run of this zip measures it.
- A run over 12 hours scores nothing and costs the slot.

## When it is sent

`results/submissions/start-1124.sh`: waits for 2026-11-24 00:00:03 UTC, then runs `submit_when_clear.py --after 58767573`. Kaggle holds one pending entry per team, so it goes when 58767573 has a score. If 58767573 ends in an error, the watcher stops and nothing is sent; the owner decides. The 11-25 starter waits for this entry by its message, so it was re-armed with the new message.

## How the score is read (fixed now)

References on the board: `v21-cap50` 9 of 58 (0.2, 5.0 min, 28 calls, without the `v23` additions); `v22-cap80-t10` 8 (1.0, 8.0 min, 28 calls); `pub-bf-cap80` pending.

Against `v21-cap50` this entry changes five things at once: the cap, the `v23` additions, top_k 64, 32 calls and thinking 2,048. One draw cannot separate them, and one draw moves by 2 to 3 tasks with no change. Outside teams saw one config draw 13, 11, 7 and 7.

| Result | Reading | What follows |
|---|---|---|
| An error, or no score after a run over 12 hours | 32 calls at 8.0 minutes do not fit the hidden tasks even at 2,048 | No entry with 32 calls at 8.0 minutes again; the family stays at 28 |
| 12 or more of 58 | Above every entry of ours by more than one draw explains | Candidate for the final |
| 10 or 11 | Above our best 9, within one draw | Recorded; the owner decides the next slot |
| 7 to 9 | Within 2 of `v21-cap50` | No lever shown on one draw; recorded |
| 6 or less | Inside two draws; not read as harm on one entry | Recorded |
