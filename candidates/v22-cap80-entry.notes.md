# `v22-cap80` on the 11-22 slot (prepared, not armed)

Written 2026-11-21 03:05 UTC, before the entry is sent and before the score of `v21-cap50` (ref 58640234) is known. It is armed only on the owner's word for this entry.

## What would be entered

- Zip `results/submissions/v22-cap80/submission.zip`, sha256 c7173c47b677ef8ca233473cb1b85b6b8e3e6a7a0afd91e83d0380644b49434c, the bytes of `results/bench/v22-cap80.submission.zip` that ran on Kaggle hardware on 2026-11-21.
- `v21-cap50` with one change: the cap is 8.0 minutes and the prompt says 8 minutes. Config notes: `candidates/v22-cap80.notes.md`.

## Why it may take the slot

Plan option 27 and section 5c (owner's approval of 2026-11-20): the 11-22 slot if the timing run's projection passes. It passes by amendment 2 of `.docs/sdd/2026-11-21-v21-timing/rule.md`: 8.27 hours for 120 tasks against a line of 10.5.

## Time, stated before sending

- Measured on the 4 L4 server, one stream, 40 fresh dev tasks: mean session 221 s, 90th percentile 356 s, longest 445 s; no session at the cap, 14 of 40 at 28 calls.
- The standing time gate of the project (`tools/frontier.py`, factor 1.44 from two early scored entries, three-sigma margin, limit 11 hours) gives 11.85 hours and does not pass; at 5.0 minutes it gives 10.98 and passes. Its factor comes from the time between sending and score, which includes the queue and the grading, so it is an upper bound. The entry therefore goes without that gate record, as an exception that needs the owner's word.
- Bound by the call limit: if every hidden session used all 28 calls at the pace of this run's 28-call sessions (about 310 s), the run is 11.4 hours. No cap above about 5.4 minutes is safe by arithmetic alone; this one relies on the 28-call limit ending sessions.
- A run over 12 hours scores nothing and costs the slot of that day, not a final.

## How the score is read (fixed now)

References on the board: our prompt with 40 calls 9, 6, 8, 8; the public config 8, 6, 6; the hybrid at 5.0 minutes (ref 58640234) pending when this is written. One draw moves by 2 to 3 tasks with no change.

| Result | Reading | What follows |
|---|---|---|
| 12 or more of 58 | Above every entry of ours by more than one draw explains | Candidate for the final; its exact zip gets the reserved Kaggle run |
| 3 or more above `v21-cap50`'s score | More time on the scorer may carry it; one draw | A second entry at this cap before the cap is fixed |
| Within 2 of `v21-cap50`'s score | Time between 5 and 8 minutes is not a lever on the scorer, as the replay says (10 against 12 of 40) | The cap goes back to the largest value that is safe by arithmetic |
| 3 or more below | Inside two draws; not read as harm on one entry | Recorded |
| An error, or no score after a run over 12 hours | The cap is too long for the hidden tasks | No entry above 5.4 minutes again; the time from sending to the failure is recorded |

Also read: the hours from sending to score against those of `v21-cap50`, which is the only direct sign of the run time on the scorer.
