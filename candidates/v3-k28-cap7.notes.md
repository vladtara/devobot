# Candidate v3-k28-cap7: notes

`candidates/v3-k28-cap7/` is `candidates/v3/` with two limits changed in `eval_config.yaml`: `max_tool_calls` 40 became 28 and `max_time_minutes` 4.5 became 7 (and the comment above them). Prompt, tools and sampling are v3's. Prepared 2026-11-11; not run.

## Why this pair of limits

From the replay of the two 40-task dev runs (`.docs/log/traces/2026-11-11-cap-and-call-frontier.md`, sections 4 and 5; kernel seconds, one session per task):

| Config and limits | Resolved by replay | Mean task time |
|---|---|---|
| v0 at 4.5 min, 30 calls (the entered v0) | 14 | 226.4 s |
| v0 at 7 min, 28 calls | 14 | 239.8 s |
| v3 at 4.5 min, 40 calls | 18 | 233.6 s |
| v3 at 7 min, 28 calls | 21 | 240.3 s |
| v3 at 7 min, 40 calls (the real dev run) | 22 | 287.3 s |

- With 28 calls, 40 percent of sessions end at the call limit and 5 percent at the 7-minute cap, so the long cap adds 14 kernel seconds per task over the entered v0 while v3 keeps 21 of its 22 resolved tasks.
- The public config family uses the same shape (28 calls, 8 minutes) and its runs are scored, which is the evidence that this shape can fit in 12 hours.
- v3's lead over v0 on dev sits in tasks that finish after 200 kernel seconds. A 4.5-minute cap cuts them on the scorer; a 28-call limit with a long cap does not.

## What the replay cannot say

- It keeps the sessions of the 40-call run. Told 28 calls, the model gets its budget warning from call 18 and may edit earlier, rush or skip verification.
- On the scorer every session is slower by an unknown factor. A long cap lets sessions stretch where a short cap cut them, so the run time of this config depends on that factor far more than v0's did. Kernel seconds do not decide whether it fits in 12 hours.

## What decides it (written before any run)

1. Its own 40-task dev run at concurrency 1 (`data/dev40.txt`). dev40 shaped v3, so the count is a regression check, not validation.
2. The time gate on that run. The reference is the scored run of `pub-bf-cap7` (same limits) with that config's own dev40 run; the paired bound must be at most 11.0 h at the cap that is packed. If 7 minutes fails, the largest eligible cap in the table is used, and below 5.5 minutes the candidate is not entered.
3. The claim "v3 keeps its dev lead at 28 calls" holds if the real run resolves at least 18 of 40. Between 15 and 17 it is inconclusive; at 14 or fewer it is rejected and the candidate is dropped.
4. Then the exact zip on `data/holdout16a.txt` (healthy; the held-out rule on the state page).
