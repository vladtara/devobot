# `v30-v21-rb` on the slot after the E4B score (owner's word)

Written 2026-11-26, before the Kaggle check run and before sending.

## What is entered

- Zip `results/submissions/v30-v21-rb/submission.zip`, sha256 e5b3233696063bcbff9fb98b3eeb367d1696c13fc15e93b42189e7a970c37556, the bytes of `results/bench/v30-v21-rb.submission.zip` and of bench lane `b30-v30rb`.
- `v21-cap50` with reads up to 100 lines (`v29-v21-r100`) and the "Fix patterns" section. Config notes: `candidates/v30-rb.notes.md`, `candidates/v29-r100.notes.md`.
- Model `gemma-4-31b-it-qat-w4a16-ct`; 5 tools (`run_command`, `read_file`, `write_file`, `get_status`, `submit_patch`); 28 tool calls, 5.0 minutes, 80 turns, command timeout 240 s; temperature 0.2, top_p 0.95, 8,192 output tokens, thinking 4,096.

## Why it takes the slot

The owner's word of 2026-11-26 ("давай змінимо 28 піде наший з ранбуком"), after bench `b30` (`.docs/sdd/2026-11-26-bench-b30/rule.md`, Result): 34 of 73 against 27 for `v29-v21-r100` (8 against 1, p 0.039) and 30 for the unchanged `v21-cap50` (+4, not separated; that zip had 32 on 11-20). It replaces the `v29` entry of `.docs/sdd/2026-11-27-best-plus-22/rule.md` and the plain40 race against v29.

## Time, stated before sending

Same limits as `v21-cap50`, which ran on the scorer and read 9 of 58. On the bench the runbook added 3 to 7 s per session, about 0.1 to 0.2 h over 120 tasks.

## When it is sent

`results/kaggle/start-1128-v30rb.sh` (pid in `results/kaggle/start-1128-v30rb.pid`): at 2026-11-28 00:05 UTC, after the quota refresh and a free `devobot-eval`, a Kaggle `plain40` of the zip (one stream, about 4 hours); then `results/kaggle/gate-v30rb.py` reads it: 40 sessions with no model error and a projection of 10.5 h or less, or not sent; under 9 of 40, held for the owner. On a pass, `submit_when_clear.py --after-message` with the E4B entry's description, `--on-error submit`, so it goes once `e4b-v26` has a score, about 11-28 midday to evening. Stop: `kill $(cat results/kaggle/start-1128-v30rb.pid)`.

## How the score is read (fixed now)

References: `v21-cap50` 9 of 58 (same base, no runbook); family H 9, 8, 8 and `v24-cap80-c32` pending. One draw moves by 2 to 3 tasks with no change.

| Result | Reading | What follows |
|---|---|---|
| An error, or no score after a run over 12 hours | The prompt does not fit at these limits | No runbook entry at 5.0 minutes again |
| 12 or more of 58 | Above every entry of ours by more than one draw explains | Final 1 by the finals rule (highest count in family H) |
| 10 or 11 | Above `v21-cap50`, inside one draw | Final 1 by the finals rule; not proven better |
| 9 | Level with `v21-cap50` | Final 1 by the finals rule's tie line (this config has a 40-task Kaggle count; `v21-cap50` has none) |
| 8 or fewer | No gain shown on the board | Recorded; final 1 stays `v21-cap50` unless another entry passes it |

## Amendment, 2026-11-26 17:13 UTC: when it is sent

On the owner's word of 17:01 UTC ("11-27 07:00 must be v30-v21-rb"), the controller session armed this zip to go as soon as 58913794 (`v24-cap80-c32`) is scored, ahead of `e4b-v26` and without the Kaggle plain40 check: `results/submissions/start-1127-v30rb.sh`, pid 1609173, `--after 58913794 --on-error submit`. The section "When it is sent" above no longer applies. The reading table is unchanged; the tie line of the finals rule no longer holds the 40-task Kaggle count, but the later-entry tie line still picks this entry over `v21-cap50` at 9.
