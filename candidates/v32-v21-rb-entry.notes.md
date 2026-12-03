# `v32-v21-rb` on the slot after 58913794 (owner's word)

Written 2026-11-26, before sending.

## What is entered

- Zip `results/submissions/v32-v21-rb/submission.zip`, sha256 640559d535b4d98dfb99da84c3b640c3e44b7ddecb21290e85f88ad64264eb51, the bytes of `results/bench/v32-v21-rb.submission.zip`.
- `v31-v21-rb` with three prompt changes: the edit command lists the files that hold the changed name and prints a reminder; the fix patterns are ordered by their share in 1,306 reference patches, with a new rule for a new function or method and the twin and backend rules merged; rule 11 is kept. Config notes: `candidates/v32-v21-rb.notes.md`.

## Why it takes the slot

The owner's word of 2026-11-26 ("так, став v32 замість v31"), given after these facts were stated: no run of this zip, three changes at once, Kaggle GPU quota 0.71 h until 11-28. It replaces `v31-v21-rb` there (starter pid 1616404 stopped).

## Time, stated before sending

Same limits as `v21-cap50` (scored 9 of 58 inside 12 hours); the packer's worst case 11.8 h. No run of this zip. Every edit call is two lines longer: an estimate of 5 s more per session on the bench.

## When it is sent

`results/submissions/start-1127-v32rb.sh`: `submit_when_clear.py --after 58913794 --on-error submit`. `e4b-v26` follows once this entry is scored (`results/submissions/start-1128-e4b-c.sh`).

## How the score is read (fixed now)

References: `v21-cap50` 9 of 58 (same base, no runbook); `v30-v21-rb` and `v31-v21-rb` were never sent; family H 9, 8, 8 and `v24-cap80-c32` pending. One draw moves by 2 to 3 tasks with no change. Four changes separate this zip from the bench-measured `v30-v21-rb` (rule 11 and the three of v32); one score cannot say which acted.

| Result | Reading | What follows |
|---|---|---|
| An error, or no score after a run over 12 hours | The prompt does not fit at these limits | No runbook entry at 5.0 minutes again |
| 12 or more of 58 | Above every entry of ours by more than one draw explains | Final 1 by the finals rule (highest count in family H) |
| 10 or 11 | Above `v21-cap50`, inside one draw | Final 1 by the finals rule; not proven better |
| 9 | Level with `v21-cap50` | Final 1 by the finals rule's tie line (the later entry) |
| 8 or fewer | No gain shown on the board | Recorded; final 1 stays `v21-cap50` unless another entry passes it |
