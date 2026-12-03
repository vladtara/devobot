# The public config with the checked edit script, entered on the 11-20 slot (owner's decision)

Written 2026-11-19, before the entry is sent.

## What is entered

- Zip `results/submissions/pub2-cap39/submission.zip`, sha256 723a68f8f3eab22bfa0cbc1821aba33b9bcb5ad93e9fcdfdab75f4033d680818, the same bytes as `results/bench/pub2-cap39.submission.zip`, packed from `candidates/pub2-cap39`.
- It is the public config as entered on 11-19 (`bench-pubbf-cap39`: 28 calls, 3.9 minutes, thinking 4,096, temperature 0.2) with one change: `edit_file` is off and the prompt gives the script that replaces old lines only when they are found once. Config notes: `candidates/pub2-cap39.notes.md`.
- Slot: 2026-11-20 00:00:03 UTC. Starter `results/submissions/start-pub2.sh`.

## Why it takes the slot

Owner's decision of 2026-11-19 ("сьогодні будем це тестувати на дошці", then the choice of this config over the armed one). It replaces `pubbf-cap50` (the public config at 5.0 minutes), which was armed for this slot and is not sent: on the bench of 2026-11-19 the public config resolved 30 of 73 at 3.9 minutes and 30 at 6.0, so the longer cap is not expected to change the count.

## Why it goes without the time gate

Its cap, call limit, turn limit and command limit are those of `pubbf-cap39`, which finished and was scored (ref 58531125). The script changes how an edit is made, not how long a session may run. Not checked: this exact zip has not run on any hardware; the script form ran on our config on the bench (arm F), not on this prompt.

## How the score is read (fixed now)

Control on the board: the same config with the edit tool, one draw, 6 of 58 (ref 58531125). The public family's ten scored draws have a mean of 10.0 and a spread of about 1.6 per draw; our six entries are 6 to 9. One draw moves by 2 to 3 tasks with no change.

| Score of 58 | Reading | What follows |
|---|---|---|
| 12 or more | Above the control by more than two draws of one config explain | The script form is kept on the public config; a second draw before anything is built on it |
| 9 to 11 | Above the control's one draw, inside what one draw can do | Not separated; the script form stays the candidate base and gets its Kaggle run from 2026-11-21 |
| 4 to 8 | The same as the control | The script neither helps nor harms here on one draw; the Kaggle run decides |
| 3 or less | Below the control by more than one draw explains | The script form is taken off the public config until a Kaggle run shows why |
| An error, or over 12 hours | A fault of the config or the time | Read the run; no further entry of this form without a Kaggle run |

Stated now: one draw cannot show a gain of one task, which is the size expected from the script (0 to 1 task).
