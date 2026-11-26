# `v31-v21-rb` on the slot after 58913794 (owner's word)

Written 2026-11-26, before sending.

## What is entered

- Zip `results/submissions/v31-v21-rb/submission.zip`, sha256 662167148d19ac2a894156a0017061198c001e95983170a8de1a23697d0321f9, the bytes of `results/bench/v31-v21-rb.submission.zip`.
- `v30-v21-rb` with one line added (rule 11, values that cross modules). Config notes: `candidates/v31-v21-rb.notes.md`.

## Why it takes the slot

The owner's word of 2026-11-26 ("додай в промпт те що я прошу в тебе"): the line goes into the config that takes the slot after 58913794. It replaces `v30-v21-rb` there (starter pid 1609173 stopped).

## Time, stated before sending

Same limits as `v21-cap50` (scored 9 of 58 inside 12 hours); the packer's worst case 11.8 h. No run of this zip.

## When it is sent

`results/submissions/start-1127-v31rb.sh`: `submit_when_clear.py --after 58913794 --on-error submit`. `e4b-v26` follows once this entry is scored (`results/submissions/start-1128-e4b-b.sh`).

## How the score is read (fixed now)

References: `v21-cap50` 9 of 58 (same base, no runbook); `v30-v21-rb` was never sent; family H 9, 8, 8 and `v24-cap80-c32` pending. One draw moves by 2 to 3 tasks with no change.

| Result | Reading | What follows |
|---|---|---|
| An error, or no score after a run over 12 hours | The prompt does not fit at these limits | No runbook entry at 5.0 minutes again |
| 12 or more of 58 | Above every entry of ours by more than one draw explains | Final 1 by the finals rule (highest count in family H) |
| 10 or 11 | Above `v21-cap50`, inside one draw | Final 1 by the finals rule; not proven better |
| 9 | Level with `v21-cap50` | Final 1 by the finals rule's tie line (the later entry) |
| 8 or fewer | No gain shown on the board | Recorded; final 1 stays `v21-cap50` unless another entry passes it |
