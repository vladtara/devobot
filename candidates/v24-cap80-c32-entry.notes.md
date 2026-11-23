# `v24-cap80-c32` on the 11-25 slot (owner's word)

Written 2026-11-23, before arming and before the scores of 58767573 (`pub-bf-cap80`) and of `v26-cap80-t02` are known.

## What is entered

- Zip `results/submissions/v24-cap80-c32/submission.zip`, sha256 b7036ba66f5fe4356e08565105af7096d77ccf69a1636a20bfc4a748a5ca92bc, the bytes of `results/bench/v24-cap80-c32.submission.zip`.
- `v24-cap80` with 32 tool calls. Config notes: `candidates/v24-cap80-c32.notes.md`.

## Why it takes the slot

The owner's word of 2026-11-23: "на 11.25 зарядемо v24-cap80, top_k 64 якщо v26-cap80-t02 вдалий, Виклики 32". top_k 64 is the server's default already (config notes), so the zip does not depend on the `v26-cap80-t02` score.

## Time, stated before sending

- Estimate about 9.9 h on 120 tasks; no run of this zip measures it. A run over 12 hours scores nothing and costs the slot.

## When it is sent

`results/submissions/start-1125.sh`: waits for 2026-11-25 00:00:03 UTC, then `submit_when_clear.py --after-message` with the description of `v26-cap80-t02`. Kaggle holds one pending entry per team, so it goes when `v26-cap80-t02` has a score. If `v26-cap80-t02` ends in an error, the watcher stops and nothing is sent: by its table 32 calls at 8.0 minutes would not fit, and the owner decides.

## How the score is read (fixed now)

References: `v21-cap50` 9 of 58; `v22-cap80-t10` 8; `pub-bf-cap80` and `v26-cap80-t02` pending. Against `v26-cap80-t02` the prompt differs (the `rewrite` helper against the `v23` additions); sampling, calls and cap are the same. One draw moves by 2 to 3 tasks with no change.

| Result | Reading | What follows |
|---|---|---|
| An error, or no score after a run over 12 hours | 32 calls at 8.0 minutes do not fit with this prompt | No entry with 32 calls at 8.0 minutes again |
| 12 or more of 58 | Above every entry of ours by more than one draw explains | Candidate for the final; a second draw |
| 3 or more above `v26-cap80-t02` | More than one draw explains | This prompt is the base for the remaining slots |
| Within 2 of `v26-cap80-t02` | Not separated on one draw | Recorded; the two are read as one family by mean |
| 3 or more below `v26-cap80-t02` | Inside two draws | Recorded |
