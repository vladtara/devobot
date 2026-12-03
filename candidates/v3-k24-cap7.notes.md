# Candidate v3-k24-cap7: notes

`candidates/v3-k24-cap7/` is `candidates/v3-k28-cap7/` with `max_tool_calls` 28 changed to 24 in `eval_config.yaml` (and the number in the comment above it). Prompt, tools and sampling are v3's. Prepared 2026-11-12; not run. It replaces `v3-k28-cap7` as run 2 of the 11-14 budget.

## Why 24 calls

Replay of the v3 dev run (`tools/frontier.py results/kaggle/31b-v3-dev40/output`; kernel seconds, one session per task). The last column weights resolved and unresolved sessions as the hidden set does (12% resolved, v0's public result), because unresolved sessions run longer.

| Limits | Kept of 22 resolved | Mean task time, dev | Mean task time, hidden mix |
|---|---|---|---|
| 4.0 min, 40 calls (the 11-13 entry) | 16 | 215.5 s | 246.3 s |
| 5.0 min, 24 calls | 18 | 207.4 s | 235.1 s |
| 5.5 min, 24 calls | 20 | 213.0 s | 242.2 s |
| 7 min, 24 calls | 20 | 219.2 s | 252.0 s |
| 7 min, 28 calls | 21 | 240.3 s | 277.4 s |
| 7 min, 40 calls (the real dev run) | 22 | 287.3 s | 345.1 s |

- At the same time per task as the 11-13 entry, 24 calls with a 5.5-minute cap keep 20 tasks where 40 calls with a 4.0-minute cap keep 16.
- The 28-call form keeps one task more for 25 s more per task in the hidden mix, which is about 0.8 to 1.0 h of run time at the scorer's speed.
- A rule that stops a session with no source edit by call 20 was replayed as well: it keeps 20 at 245 s with a 28-call limit, no better than the plain 24-call limit, which the harness enforces.

## What the replay cannot say

- It keeps the sessions of the 40-call run. Told 24 calls, the model gets its budget warning from call 14 and may edit earlier, rush or skip verification. After the limit a session goes on until the model stops calling tools; in one v0 session that took 115 s.
- Two of the kept tasks sit within 14 s of a 5-minute cut, so small changes in speed move the count by a task or two.
- dev40 shaped v3. The count is a regression check, not validation.

## What decides it (written before any run)

1. Its own 40-task dev run at concurrency 1 (`data/dev40.txt`), measured at the 7-minute cap.
2. The claim "v3 keeps its dev lead at 24 calls" holds if the real run resolves at least 17 of 40 (the replay says 20). At 15 or 16 it is inconclusive; at 14 or fewer (v0's count) it is rejected and the candidate is dropped.
3. Mechanism counters against the 40-call run, from `tools/report.py`: sessions without a source edit are no more than 5 of 40 (the 40-call run had 5); mean counted calls to the first source edit are not higher; time after the call limit (from the 24th counted call's response to the session's end) is under 30 s on average for sessions that reach the limit. If the third fails, the limit costs more than the replay assumes and the time figures above do not hold.
4. The time gate on that run decides the cap that is packed. The zip that is entered is repacked through the gate; below 5.0 minutes the candidate is not entered, because the replay then keeps no more than the 11-13 entry does.
5. Then the exact zip on `data/holdout16a.txt` (healthy; the held-out rule on the state page).

Zip for the dev run: `results/candidates/31b-v3-k24-cap7/submission.zip`, sha256 `55973494bd0626df55d3db44cc30e9f7a6bef29654dba42ddeb9bede1464ec51`, built with `pack.zip_submission` because the pack check without timing refuses a 7-minute cap (worst case 15.8 h). It is for measuring, not for entering.

The rules of points 2 and 3 as the tool applies them, with the command, are in `candidates/v3-k24-cap7.rules.json` (written 2026-11-12, before any run). Calls to the first source edit are compared on the tasks where both runs have a source edit.
