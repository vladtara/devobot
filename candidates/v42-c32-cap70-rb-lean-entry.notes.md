# `v42-c32-cap70-rb-lean` on the 11-28 slot (owner's decision)

Written 2026-11-27 15:07 UTC, before the entry is sent. It replaces `v37-c32-cap70-rb`, which was armed for this slot and is not sent.

## What is entered

- Zip `results/submissions/v42-c32-cap70-rb-lean/submission.zip`, sha256 b68e86e9e45319bf066b89fab1af9b338cd1a25a3e1a3156a8892e6c1936343c, the bytes of `results/bench/v42-c32-cap70-rb-lean.submission.zip` (commit e8dfb41).
- v37 with the status line, its messages, the scratch counter and the edit command's file list taken out; 32 calls, 7.0 minutes, temperature 0.2, thinking 4,096. Config notes `candidates/v42-c32-cap70-rb-lean.notes.md`.
- Sent by its starter when ref 58989292 (`v32-v21-rb`) is scored, about 11-28 14:00 UTC; not sent if that entry ends in an error.

## Why it takes the slot

Owner's word of 2026-11-27 15:07 UTC ("Yes, v42 on 11-28"), after its bench check (`.docs/sdd/2026-11-27-v42val/rule.md`): 32 of 73 against 31 for v37, healthy, projected 120-task run 10.18 hours at the scorer's speed against 10.82.

## Time, stated before sending

A run over 12 hours scores nothing. A free Kaggle run of this exact zip on the 40 fresh dev tasks is pushed at the quota refresh of 11-28 (rule `.docs/sdd/2026-11-28-v42time/rule.md`); if it fails its time or health line, the starter is stopped before the send and the owner is asked.

## How the score is read (fixed now)

References: family H (9, 8, 8, 10; mean 8.75), best `v24-cap80-c32` 10; `v32-v21-rb` pending. One draw moves by 2 to 3 tasks with no change.

| Result | Reading | What follows |
|---|---|---|
| An error, or no score after a run over 12 hours | 7 minutes with 32 calls do not fit the hidden tasks | No entry above 6 minutes again |
| 12 or more of 58 | Above every entry of ours by more than one draw explains | Candidate for final 1; family H gains it |
| 9 to 11 | Family level, within one draw | Recorded; it joins family H |
| 8 or less | At or under the family mean | Recorded; it joins family H |
