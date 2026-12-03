# The hybrid config on the 11-21 slot (owner's decision)

Written 2026-11-20, before the entry is sent.

## What is entered

- Zip `results/submissions/v21-cap50/submission.zip`, the bytes of `results/bench/v21-cap50.submission.zip`, packed from `candidates/v21-cap50`; its sha256 is in the ledger line of the arming and in the starter's log.
- Our prompt and procedure, the checked edit script in place of `edit_file`, the test command under pipefail, and the public config's pacing: a 28-call limit and its budget section. Cap 5.0 minutes. The remaining parameters are those of the public config (`pub2-cap39`): 80 turns, 240 s per command, thinking 4,096, 8,192 output tokens, temperature 0.2, `top_p` 0.95. Five tools (no graph tools). Config notes: `candidates/v21-cap50.notes.md`.
- Slot: 2026-11-21 00:00:03 UTC. Starter `results/submissions/start-v21.sh`.

## Why it takes the slot

Owner's decision of 2026-11-20 ("так збери гібрид і постав на слот 21.11", then "також 5хв"), after a comparison of the two prompts. No other entry was chosen for this slot.

## Why it goes without the time gate

The Kaggle GPU quota returns at the same minute the slot opens, so no timing run can come first. Its cap is 5.0 minutes with 28 calls. The packer's worst case (every task at the cap, 45 s of setup each) is 11.8 hours and it warns that this is above its 10.5-hour line; with the measured setup of about 22 s it is about 10.9 hours. Our prompt at 4.7 minutes with 40 calls finished and was scored 11.07 hours after sending, queue and validation included. Corrected 2026-11-20 20:25 UTC: 28 calls do not end most sessions before the cap (a capped session of ours makes 20 to 21 tool calls in 234 s, so 28 calls take 316 to 353 s). The run is to be read as every task at the cap: about 10.9 hours, about an hour inside the limit, and that figure rests on the 22 s of setup. A run over 12 hours scores nothing. Not checked: this exact zip has run on no hardware, not on the bench either, and five things differ from the scored `v3-cap40` at once (edit script, pipefail, pacing, cap, the public sampling and limits).

## How the score is read (fixed now)

References on the board: our prompt with 40 calls 9, 6, 8, 8 (mean 7.75); the public config 6 at 3.9 minutes, 6 with the edit script, 8 at 7 minutes. Also read: the hours from sending to score, against 11.07 for our 4.7-minute entry. One draw moves by 2 to 3 tasks with no change.

| Score of 58 | Reading | What follows |
|---|---|---|
| 12 or more | Above every entry of ours by more than one draw explains | Candidate for the final; a second draw and its Kaggle run before anything is built on it |
| 9 to 11 | At or above our best, inside what one draw can do | Not separated; it stays a candidate beside `v3-cap40`, and its Kaggle run decides |
| 6 to 8 | The same level as every config so far | The hybrid adds nothing on one draw; the final stays `v3-cap40` |
| 5 or less | Below every entry of ours | The 28-call limit is taken off our prompt; the session records of its Kaggle run say whether sessions ended at the limit |
| An error, or over 12 hours | A fault of the config or the time | Read the run; no further entry of this form without a Kaggle run |

Stated now: a single draw cannot tell which of the five changes moved the score, and it cannot show a gain of one or two tasks.
