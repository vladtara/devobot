# `v23-cap80` on the 11-23 slot (owner's decision)

Written 2026-11-22 07:44 UTC, before arming and before the score of `v22-cap80-t10` (ref 58700086) is known.

## What is entered

- Zip `results/submissions/v23-cap80/submission.zip`, sha256 75c43ceeb8e1a1b5adb2c86e330b5c41be4cd7fc7e3f9616c29ed79b8e6f1a63, the bytes of `results/bench/v23-cap80.submission.zip` and of the zip run on Kaggle hardware as `v23-cap80-plain40`.
- `v22-cap80-t10` (the 8.0-minute hybrid at temperature 1.0) plus: `top_k` 64, the status line in tool results, edit at the diagnosis, the merged-reads sentence three times, the two `write_file` sentences. Config notes: `candidates/v23-cap80.notes.md`.

## Why it takes the slot

Owner's word of 2026-11-22 ("погоджуюся з v23"), given after the Kaggle runs were shown. It takes the slot the plan gave to the Budget-Fit calibration.

Kaggle run of this exact zip (`.docs/sdd/2026-11-22-v23/rule.md`), 40 fresh dev tasks, one stream:

| Run | Resolved | Sessions without a patch | Projection, 120 tasks |
|---|---|---|---|
| `v23-cap80` | 14 | 5 | 10.09 h |
| `v22-cap80-t10` (1.0, no status line) | 9 | 10 | 8.16 h |
| `v22-cap80` (0.2) | 12 | 3 | 8.38 h |

The status script was in 91 percent of `run_command` calls and in every session.

## Time, stated before sending

- Mean session 269 s against 216 s for `v22-cap80-t10`; 2 of 40 at the 8-minute cap, 4 over 420 s. Projection 10.09 hours by amendment 2 of `.docs/sdd/2026-11-21-v21-timing/rule.md`: under its 10.5 line, the closest of our 8-minute configs.
- It goes without the standing time gate. A run over 12 hours scores nothing and costs the slot of that day.

## How the score is read (fixed now)

References on the board: `v21-cap50` (0.2, 5.0 minutes) 9 of 58; `v22-cap80-t10` (1.0, 8.0 minutes, the same config without the additions) pending when this is written. One draw moves by 2 to 3 tasks with no change.

| Result | Reading | What follows |
|---|---|---|
| 12 or more of 58 | Above every entry of ours by more than one draw explains | Candidate for the final; a second draw of this zip |
| 3 or more above `v22-cap80-t10` | Agrees with the Kaggle run: the additions are a lever on the scorer (not separable among the four) | The base for the remaining slots |
| Within 2 of `v22-cap80-t10` | Not separated on one draw | Recorded; the owner decides between a second draw and the next change |
| 3 or more below | Inside two draws; not read as harm on one entry | Recorded |
| An error, or no score after a run over 12 hours | The longer sessions do not fit the hidden tasks at 8.0 minutes | No entry of this prompt at 8.0 minutes again without a shorter cap |
