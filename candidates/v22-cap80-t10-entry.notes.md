# `v22-cap80-t10` on the 11-22 slot (owner's decision)

Written 2026-11-21 11:04 UTC, before the entry is sent and before the score of `v21-cap50` (ref 58640234) is known. It replaces `v22-cap80`, which was armed this morning and is not sent.

## What is entered

- Zip `results/submissions/v22-cap80-t10/submission.zip`, sha256 5c37a3a53da4174fea560e09846288a446276dcb3b5457f05909094c03fa1e05, the bytes of `results/bench/v22-cap80-t10.submission.zip`.
- `v21-cap50` with two changes: the cap is 8.0 minutes (the prompt says 8 minutes) and the temperature is 1.0 in place of 0.2. Config notes: `candidates/v22-cap80-t10.notes.md`.

## Why it takes the slot

Owner's word of 2026-11-21: "tonight we will test v22-cap80", then "pls add temperatur", "1", "set 1 tempereature to v22-cap80". Stated to the owner before the change: no temperature other than 0.2 has measured better on the bench (25, 26, 25 of 73 at 0.0, 0.6, 1.0 against 27, 27, 28), and with two changes one score cannot say which one mattered.

## Time and health, stated before sending

- This exact zip runs on Kaggle hardware today (`v22-cap80-t10-plain40`, rule `.docs/sdd/2026-11-22-v22t10/rule.md`). If a line of that rule fails, the starter is stopped and the owner is told.
- The zip at 0.2 measured: mean session 221 s, longest 445 s, no session at the cap; projection 8.27 hours by the timing rule, 11.85 by the standing gate. Whether temperature 1.0 lengthens sessions is what today's run shows.
- It goes without the standing time gate. A run over 12 hours scores nothing and costs the slot of that day.

## How the score is read (fixed now)

References on the board: our prompt with 40 calls 9, 6, 8, 8; the public config 8, 6, 6; the hybrid at 5.0 minutes and 0.2 (ref 58640234) pending when this is written. One draw moves by 2 to 3 tasks with no change.

| Result | Reading | What follows |
|---|---|---|
| 12 or more of 58 | Above every entry of ours by more than one draw explains | Candidate for the final; a second entry of this zip, and then one entry at 8.0 minutes and 0.2 to separate the two changes |
| 3 or more above `v21-cap50`'s score | The cap, the temperature or the draw; not separable on one entry | One entry at 8.0 minutes and 0.2 follows, so that the two changes are read apart |
| Within 2 of `v21-cap50`'s score | Neither change is a lever on the scorer on one draw | The base stays 0.2; the cap goes back to the largest value safe by arithmetic |
| 3 or more below | Inside two draws; not read as harm on one entry | Recorded; temperature goes back to 0.2 |
| An error, or no score after a run over 12 hours | The cap is too long for the hidden tasks at this temperature | No entry above 5.4 minutes again without a measured run time |

## Added 2026-11-21 21:26 UTC, before sending: the Kaggle run of this zip, and the owner's decision after it

Run `v22-cap80-t10-plain40` (40 fresh dev tasks, one stream), against the same config at 0.2 on the same tasks: resolved 9 against 12; sessions without any source edit 10 against 3; mean session 213 s against 221 s; projected run of 120 tasks 8.06 hours against 8.27. By `.docs/sdd/2026-11-22-v22t10/rule.md` the no-edit line failed (7 above the control, line 5) and the starter was stopped at 13:39 UTC.

The owner was shown these figures and chose this zip for the slot ("v22-cap80 at temperature 1.0", 21:25 UTC). It is armed again on that word. The reading table above is unchanged. Stated now: if the score is at or under `v21-cap50`'s, the Kaggle run already gives the likely cause (sessions that never edit), and temperature goes back to 0.2.
