# F1: the first GPU run on the dev set from other repositories

Written 2026-11-14 05:24 UTC, before any GPU run on this set. It replaces the reading rule of the plan (`.docs/plans/2026-11-14-fresh-dev-set.md`, "Use of the quota and the first run"), which the critique of the plan showed to have one working threshold and to read the cap as the level.

## The list

`data/fresh/lists/plain40.txt`: 40 tasks from 19 repositories, the first 40 of the seeded order (seed 20261114, at most 6 per repository, gold verification within 30 s), all sound in both CPU sweeps of 2026-11-14 in the sandbox as it is (arm `plain`). Statements are pull request texts, as in the competition. None of these repositories shaped any prompt of ours.

Prior that costs no quota (third-party data, not our measurement): the public reference config resolved 9 and 11 of these 40 tasks in two runs with issue texts, an 8-minute cap and its own pinned environments (7 in both), and 5 and 7 of them inside 240 s of agent time. On the leaderboard that family averages 10.0 of 58 (17%).

## The runs

One smoke run first (three tasks, the scored `v3-cap40` zip, concurrency 3): it is the first execution of the changed run path, and it gives the output tokens per second of one stream at concurrency 3.

Then one session with two arms on the 40 tasks, concurrency 3:

| Arm | Zip | Limits in the run |
|---|---|---|
| A | `results/candidates/31b-v3-cap40/submission.zip` (9 of 58 on the leaderboard, one draw) | 40 calls, cap 8 minutes |
| B | `results/candidates/pub-bf-cap7/submission.zip` (the public reference files; 8 of 58 in our one draw, 10.0 as the family's public mean) | 28 calls, cap 14 minutes |

Why concurrency 3 and long caps: three streams share the model server, so one stream is slower by a factor f that the run itself measures (output tokens per second of the run over 33.7, the figure of our kernel at concurrency 1). A cap of C minutes at concurrency 1 corresponds to C / f here. The caps are set long enough that the leaderboard caps (4.0 minutes for A, 7 for B) lie inside the run for any f of 0.5 or more, and the counts at those caps are read by replay (`tools/frontier.py`: a resolved task is kept when its last source edit was in place before the cut). Two arms at concurrency 1 would cost about 13 quota-hours, this session about 7. What it costs in validity: commands of the agent (test runs) do not slow down by the same factor as the model, so a replayed cap is an approximation; both arms are read the same way.

## How it is read (fixed before the run)

1. Health first: both arms healthy by `tools/report.py`; the log shows the fresh snapshots unpacked before the model starts; no agent command names `/kaggle/input` beyond what dev40 runs show. An unhealthy arm is repeated, not read.
2. Instrument check: arm B at its full cap against the prior above. 3 or fewer of 40 means the environment is suspected: per repository, a zero where the third party resolved most tasks is checked before anything is read.
3. Level: counts are quoted as shares, and next to the leaderboard shares of the same zips (A 15.5%, the family of B 17.2%). No count is called "like the leaderboard"; the ratio is what is recorded.
4. A against B, each at its leaderboard cap by replay (A at 4.0 / f, B at 7.0 / f), on the same 40 tasks by the discordant pairs. A difference is stated only when the two-sided sign test gives p of 0.10 or less (5 to 0, 7 to 1, 9 to 2 and so on). Otherwise the result is "inconclusive". The same comparison at the full caps is reported next to it.
5. What time buys off the tuning set: the kept count of each arm at equivalent caps of 4.0, 4.5, 5.0, 6.0 and 7.0 minutes.
6. Use: if B at its leaderboard cap keeps at least 4 more tasks than A at its own, with the sign test at 0.10 or less, the next candidates are built on the reference's shape (28 calls, long cap) and v3's changes are tested on it one at a time. If A keeps as many as B or more, v3 stays the base. Otherwise the traces are read for the largest failure class on unfamiliar repositories (no edit, wrong place, wrong fix, cut by the cap), and the next experiment is aimed at that class.
7. The same zip run twice by the third party changed its outcome on 17 of 165 tasks, about 4 flips per 40 without any change. A pair on 40 tasks therefore shows only a net difference of about 5 tasks or more.

## Stop rules for the session

The kernel is cancelled if the first three finished tasks of an arm all end with an empty patch or a harness error (the log has one line per finished task). `--timeout-hours 4.5`.
