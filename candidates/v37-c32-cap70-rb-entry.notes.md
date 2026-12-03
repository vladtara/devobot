# `v37-c32-cap70-rb` on the 11-28 slot (owner's decision)

Written 2026-11-27 08:52 UTC, before the entry is sent.

## What is entered

- Zip `results/submissions/v37-c32-cap70-rb/submission.zip`, sha256 f15bac2cfba6eedee1c134621b076e5538aaaa4b99defcfae928e56171b67d2a, the bytes of `results/bench/v37-c32-cap70-rb.submission.zip` (commit a9247fb).
- `v36-c32-cap60-rb` at a 7.0-minute cap: the `v32-v21-rb` prompt with the status line, 32 calls, temperature 0.2, thinking 4,096. Config notes `candidates/v37-c32-cap70-rb.notes.md`.
- Sent by its starter when ref 58989292 (`v32-v21-rb`) is scored, about 11-28 14:00 UTC; not sent if that entry ends in an error.

## Why it takes the slot

Owner's word of 2026-11-27 08:52 UTC ("11-28 v37-c32-cap70-rb", with "e4b-v26 on 12-01"). Stated to the owner before: its bench check (`.docs/sdd/2026-11-26-v37val/rule.md`) read 31 of 73, the same as v36 at 6 minutes, so by that rule it was not to be used; the extra minute changed which tasks were solved, not how many.

## Time, stated before sending

- Bench: mean session 319 s, 90th percentile 424 s; projected 120-task run 10.8 hours at the scorer's speed, 12.7 at bench speed, the highest of any config checked. A run over 12 hours scores nothing.
- A free Kaggle run of this exact zip on the 40 fresh dev tasks is pushed at the quota refresh of 11-28 (rule `.docs/sdd/2026-11-28-v37time/rule.md`). If it fails its time or health line, the starter is stopped before the send and the owner is asked.

## How the score is read (fixed now)

References: family H (9, 8, 8, 10; mean 8.75), best `v24-cap80-c32` 10; `v32-v21-rb` pending. One draw moves by 2 to 3 tasks with no change.

| Result | Reading | What follows |
|---|---|---|
| An error, or no score after a run over 12 hours | 7 minutes with 32 calls do not fit the hidden tasks | No entry above 6 minutes again |
| 12 or more of 58 | Above every entry of ours by more than one draw explains | Candidate for final 1; family H gains it |
| 9 to 11 | Family level, within one draw | Recorded; it joins family H |
| 8 or less | At or under the family mean | Recorded; it joins family H |
