# Candidate runs

Every Kaggle dev run of a candidate config, one row per run. All runs: Gemma 4 31B, official harness, 4x L4, concurrency 1, one sample per task. Resolve counts on 6 or 12 tasks are leads, not rates: `rich_4077` alone has flipped between runs of the same config. Trace metrics come from `tools/report.py`; full comparisons are in each run's `compare.md` under `results/kaggle/<label>/output/` (not tracked).

Task sets: `smoke6` is `data/dev_smoke6.txt` (six rich tasks). `dev40` is `data/dev40.txt` (20 fastapi, 20 rich). `mech12` is `data/dev_mech12.txt` (six tasks v0 resolved in `31b-v0-base1` and six of its near misses; six fastapi, six rich). `holdout16a` is `data/holdout16a.txt` (5 fastapi, 11 rich), half of the 30 sound tasks that no config was tuned on; it is used only to validate a frozen candidate against v0.

| Date | Run | Config | Tasks, cap | Resolved | What it showed |
|---|---|---|---|---|---|
| 2026-11-10 | `31b-v0-smoke6` | `submission/` (v0), temperature 0.2, thinking 1,024 | smoke6, 4.5 min | 2 of 6 | 3 of 6 tasks ended at the time cap, 2 with no patch. 5 failed scratch writes, 15 thoughts cut at the thinking cap. |
| 2026-11-10 | `31b-v0-base1` | v0 | dev40, 8 min | 14 of 40 | Every resolved task had its final patch within 237 s; none of the 15 tasks still running at 4.5 min resolved by 8 min. 12 of 20 failed submits came after the 30th call. 13 of 22 tasks whose issue states the behaviour resolved, 1 of 18 title-only tasks. |
| 2026-11-10 | `31b-v1-smoke6` | `v1`, temperature 1.0 | smoke6, 4.5 min | 2 of 6 | No gain over v0. Rules written as descriptions were ignored; the one literal command was copied verbatim. Token-level slips appeared only at this temperature. |
| 2026-11-10 | `31b-v1t02-smoke6` | `v1-t02`, temperature 0.2 | smoke6, 4.5 min | 2 of 6 | Faster and cleaner than 1.0 (mean session 191 s against 237 s, 4 cut thoughts against 11), but one task repeated the same rejected `edit_file` call 12 times. |
| 2026-11-10 | `31b-v2-smoke6` | `v2`, temperature 0.2 | smoke6, 4.5 min | 2 of 6 | Against `v1-t02`: failed scratch writes 6 to 0, malformed range reads 4 to 0, malformed edit calls 19 to 1. Lost `rich_3718` by editing one of two twin code paths. |
| 2026-11-10 | `31b-v2think512-smoke6` | `v2-think512` | smoke6, 4.5 min | 1 of 6 | Rejected. 41 malformed edit calls, 38 of them identical repeats, 27 thoughts cut at the cap, 4 empty patches. |
| 2026-11-10 | `31b-v2-mech12` | `v2` | mech12, 4.5 min | 8 of 12 | v0 resolved 6 of these 12. All six of v0's resolved tasks kept, two near misses converted. First edit at 72 s against 111 s. Two fastapi tasks repeated a rejected `edit_file` call 12 to 14 times until the time cap. |
| 2026-11-10 | `31b-v2think2048-mech12` | `v2-think2048` (thinking 2,048, output 5,120) | mech12, 4.5 min | 9 of 12 | Adopted for the next candidate. Against `v2`: malformed edit calls 32 to 5, identical repeats 26 to 2, cut thoughts 8 to 2, mean session 183 s against 187 s. Three tasks still end at the time cap; one of them resolved from the patch in place at the cut. |
| 2026-11-10 | `31b-v2t06-mech12` | `v2-t06` (temperature 0.6) | mech12, 4.5 min | 8 of 12 | Rejected. Same count as 0.2 and the repeat loop stays: 22 identical repeats of a rejected `edit_file` call against 26. More empty patches (3 against 1) and more malformed arguments (27 against 18). `fastapi_5077` resolved here for the first time and `rich_3676` was lost, so the resolved set moves between runs of near-identical configs. |
| 2026-11-10 | `31b-v2think4096-mech12` | `v2-think4096` (thinking 4,096, output 7,168) | mech12, 4.5 min | 7 of 12 | Not adopted. No malformed edit call at all (0 against 5 at 2,048), but two tasks that resolved at 2,048 were lost; `rich_3278` made 8 calls in 4.5 minutes and never edited. Worth another look only with a longer time cap. |
| 2026-11-10 | `31b-v3-dev40` | `v3` (v2 plus exit from the edit loop, search of each changed name, no debug prints, 40 calls, thinking 2,048) | dev40, 7 min | 22 of 40 | v0 resolved 14 of these 40. All 14 kept, 8 added; fastapi 14 of 20, rich 8 of 20. Empty patches 4 against 7, scratch write failures 0 against 38, repeated calls 34 against 61, test runs 48 against 10; malformed `edit_file` calls barely moved (55 against 61). Resolved sessions end later than v0's: 13 by 4.5 min, 18 by 5.5, 22 by 7. dev40 shaped this config, so the count is biased upward. |
| 2026-11-10 | `31b-v0-hold16a` | v0, the exact entered zip | holdout16a, 4.5 min | 5 of 16 | Reference for held-out validation. Healthy. 4 sessions ended at the time cap, 3 tasks without an edit. |
| 2026-11-10 | `31b-v3cap55-hold16a` | `v3-cap55`, the exact final zip (sha256 c61848e3) | holdout16a, 5.5 min | 7 of 16 | v0 resolved 5 of these 16. All 5 kept, 2 added, both runs healthy: the rule fixed before the run (queue unless b - c is -2 or lower) is met. Malformed `edit_file` calls 13 against 115 and scratch write failures 0 against 14, as expected; empty patches (3 against 3) and time to first edit did not improve. Half the sessions ended at the 5.5-minute cap. +2 of 16 is inside single-run noise: this run shows v3 is not worse off the tuning set, not that it is better. |
| 2026-11-12 | `think-base-smoke2` and `think-v7-smoke2` (one session, kernel `devobot-eval-b`) | `v3-k24-cap7` against `v7-k24-cap7` (the same with "keep each thought under 40 words" after the first message) | rich_3471 and fastapi_15661, each session cut at 1.5 min | 0 of 2 and 0 of 2 (not a score) | The model ignores the sentence. Thoughts after the first message: base 19 thoughts, mean 636 characters, 8 over 400; v7 18 thoughts, mean 663 characters, 10 over 400 (ratio of means 1.04; the rule written before the run calls anything within 30% ignored). Output tokens per model call 218 against 241. Both arms made 9 to 12 counted calls per session, no session without tool calls. v7 is rejected. From the 40-call v3 run: a hard thinking limit would cut output where a sentence does not (512 tokens: 10% of thoughts cut, 19.6% of all output saved; 256 tokens: 20% cut, 33.7% saved). |
| 2026-11-14 | `31b-v3t26-dev40` | `v3-t26-cap7` (v3 prompt, 26 calls, 26 turns) | dev40, 7 min | 19 of 40 | Base of the 26-turn frame, healthy. Its rule holds (16 or more). The 40-call run resolved 22 of these 40; this run is faster: agent time 209.9 s against 272.2 s, output tokens 6,381 against 8,128 per session. Ends: turn cap 23, submit 15, time cap 2; 11 sessions without a source edit (rule 3a allows 10; it explains, it does not decide). Replay: all 19 resolved tasks have their last source edit in place by 3.75 minutes, where the 40-call run keeps 16 at 4.0 minutes. |
| 2026-11-14 | `31b-v9t26-fail18` (same session as the row above) | `v9-t26-cap7` (read the nearest similar case and the existing test before editing) | the 18 tasks v3 failed, 7 min | 0 of 18 | Out by its rules (3 of 4 fail). The base arm resolved 0 of the same 18. Sessions that look at a test file before the first source edit: 1 against 3 in the base arm, so the sentence is not followed; calls before the first source edit 16.0 against 12.6. |
| 2026-11-14 | `31b-v8t26-mech12` (one session with the two rows below, kernel `devobot-eval-b`) | `v8-t26-cap7` (search and definition in one call, check and test in one call) | mech12, 7 min | 8 of 12 | Out by its rules (5 of 6 fail). Base arm (the same 12 tasks in `31b-v3t26-dev40`): 10 of 12. Calls before the first source edit 9.1 against 8.4, no joint check-and-test call in any session, failed edit attempts 24 against 1. |
| 2026-11-14 | `31b-v5t26-mech12` | `v5-t26-cap7` (scripted edit, four calls after the last edit) | mech12, 7 min | 8 of 12 | Out by its rules (5 of 8 fail). Failed edit attempts 12 against 1 in the base arm, calls after the last edit 7.0 against 6.25. The base arm's own count of failed edits (1 on these 12, 28 on all 40, against 66 in the 40-call run) shows how much this counter moves between runs of one prompt. |
| 2026-11-14 | `31b-v11t26-mech12` | `v11-t26-cap7` (v5 with a 512-token thinking limit) | mech12, 7 min | 9 of 12 | Out: its parent `v5` is out, and against `v5` in the same session it fails two of six rules (output tokens 11.8% lower where 12% was asked; 2 more sessions without a source edit). Session seconds 11.5% lower. |
| 2026-11-14 | `31b-v3t26cap475-hold16a` | `v3-t26-cap475`, the exact zip prepared for the 11-15 slot (sha256 6801ce58) | holdout16a, 4.75 min | 3 of 16 | Held back by the rule written before the run. v0 resolved 5 of these 16 and `v3-cap55` (40 calls, 5.5 minutes) 7. None gained, two lost: b - c is -2, and the rule queues a config only at -1 or better. Healthy. Ends: turn cap 7, time cap 5, submit 4; 5 sessions without an edit. The gain of the 26-turn frame on dev40 (19 kept against 16) does not carry to tasks that did not shape the prompt. |

## Readings so far

- A larger thinking budget goes with fewer malformed tool calls across runs (512: 41 malformed edit calls; 1,024: 32; 2,048: 5; 4,096: 0). Resolved tasks on mech12 were 8, 9 and 7 at 1,024, 2,048 and 4,096, so 2,048 is the setting carried forward. The traces do not show a cut thought directly followed by a malformed call (0 of 46 cut steps), so why this holds is a hypothesis.
- Temperature does not fix the repeat loop: 0.6 loops as much as 0.2, and 1.0 adds token-level slips.
- Across four runs of v2 variants on mech12, 10 of the 12 tasks resolved at least once; single runs resolved 7 to 9, against 6 for v0.
- The model copies literal commands and ignores descriptive rules.
- For v0 the time cap was not the limit: nothing resolved after 4.5 minutes. For v2 it is: resolved tasks end as late as 258 s of 270 and one resolved at the cut.
- The largest failure class is behaviour the issue text does not state, which no procedure change reaches.
- Docker view. The owner's assumption is that the scorer runs the harness's Docker sandbox. In the local Docker sweep (`data/docker/soundness.jsonl`) 47 of the 129 public tasks are sound (38 rich, 9 fastapi), against 72 on the Kaggle kernel, and no requests or httpx task is. On the tasks that are sound in both: dev40 (20 tasks: 18 rich, 2 fastapi) v0 5, v3 8; holdout16a (14 tasks: 10 rich, 4 fastapi) v0 4, v3-cap55 6. v3's lead holds there. Kaggle kernels cannot run Docker, so runs stay on the Kaggle sandbox and this subset is reported next to every result.
- The time gate limits v3 to a 5.5-minute cap (projection 10.77 h; 6 minutes projects 11.21 h and fails). On dev40, 18 of v3's 22 resolved sessions had ended by 5.5 minutes. The entered candidate is `v3-cap55`.

## What the first 31B score says

- v0 scored 0.12 public: 7 of 58 tasks. On dev it resolves 31% to 35%. Dev overstates the hidden set by about a factor of three for this config.
- The public notebooks near the top are one config family (28 calls, 8-minute cap, thinking 4,096). By a public census their exact files average 9 to 10 of 58 per draw with a spread of about 1.5 tasks; the 0.22 and 0.24 on the board are best draws. v0 is 2 to 3 tasks below that family. Public reports put lowered time caps at 0.13 to 0.15 (`.docs/research/research_notes/.../competitor_intelligence.md`).
- Time. v0's run took at most 10.95 hours, against 7.7 expected from dev timing: per task about 325 s on the scorer against 226 s on our kernel, a factor of 1.43 if the entry did not wait in a queue. The time gate's hidden factor of 1.10 was too low; from here it is 1.43 until a run shows otherwise. With that factor the gate allows v3 at most 3.75 minutes (projection 10.63 h); v0 itself would have been refused at 4.5.
- So on the scorer the 12-hour budget leaves roughly 260 s of agent time per task on average. Time spent on rejected calls, repeats and thoughts cut at the budget is paid for in solved tasks.

## What the dev runs say once time is counted the scorer's way

Replay of the two 40-task runs: a resolved task counts within a budget if its last source edit was done by then (kernel seconds; optimistic for a session cut right after its edit).

| Kernel budget, s | 100 | 120 | 140 | 160 | 180 | 200 | 225 | 255 | 270 | 300 | 330 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v3 (22 resolved at 7 min) | 11 | 13 | 13 | 13 | 14 | 14 | 16 | 17 | 18 | 20 | 22 |
| v0 (14 resolved at 8 min) | 7 | 9 | 12 | 14 | 14 | 14 | 14 | 14 | 14 | 14 | 14 |

A scorer cap of C minutes at a slowdown k leaves 60 C / k kernel seconds per session. At k = 1.6 a 4.5-minute cap is 169 s: v3 14, v0 14. At k = 2.0 it is 135 s: v3 13, v0 11. At k = 1.3 it is 208 s: v3 15, v0 14.

- v3's lead on dev40 (22 against 14) sits in tasks whose last edit comes after 200 kernel seconds. Inside the scorer's budget at caps up to 4.5 minutes it is worth 0 to 3 of 40 tasks.
- v0 solves what it solves fast: all 14 by 151 s. v3 is faster on the easiest tasks (11 against 7 by 100 s) and slower on the rest.
- So the cap, and what ends a session before it, decide more than the prompt changes do. The public family runs an 8-minute cap with 28 calls and averages 10 of 58; its sessions end early often enough to fit 12 hours.

The same replay with the call limit varied (`.docs/log/traces/2026-11-11-cap-and-call-frontier.md`; kernel seconds per task, time outside the agent loop included):

| Limits | v0 resolved | v0 mean task time | v3 resolved | v3 mean task time |
|---|---|---|---|---|
| 4.5 min, 30 calls (v0 as entered) | 14 | 226.4 s | | |
| 4.5 min, 28 calls | 14 | 211.6 s | 17 | 214.4 s |
| 4.5 min, 40 calls | | | 18 | 233.6 s |
| 7 min, 28 calls | 14 | 239.8 s | 21 | 240.3 s |
| 7 min, 40 calls (v3's dev run) | | | 22 | 287.3 s |

- With 28 calls a session usually ends at the call limit, not at the cap (v3 at 7 minutes: 40 percent of sessions at the call limit, 5 percent at the cap). Raising the cap from 4.5 to 7 minutes then adds 26 to 28 kernel seconds per task and v3 keeps 21 of its 22 resolved tasks.
- This is the shape the public family uses. `candidates/v3-k28-cap7` is v3 with these limits; it is not run yet.
- Kernel seconds do not show whether it fits in 12 hours: on the scorer a long cap lets sessions stretch by the unknown slowdown where a short cap cut them. The reference entry of 11-12 (`pub-bf-cap7`, same limits) is the scored run it will be bounded against.

## Solved and unsolved sessions take different time

Unsolved sessions run longer than solved ones, and the hidden set has far more of them (v0 solves 35 percent of dev40 and 12 percent of the public hidden tasks). A dev mean therefore understates the time per hidden task. Kernel seconds per task, time outside the agent loop included; the limits other than the real ones are replays of the two 40-task runs; the hours are startup plus 120 tasks at the weighted time, with no scorer slowdown and no extra overhead.

| Config and limits | Solved | Unsolved | Dev mean | Weighted to 12 percent solved | Hours for 120 tasks |
|---|---|---|---|---|---|
| v0 at 4.5 min, 30 calls (as entered) | 163.8 s | 260.1 s | 226.4 s | 248.5 s | 8.41 |
| v0 at 7 min, 28 calls | 163.8 s | 280.7 s | 239.8 s | 266.7 s | 9.02 |
| v3 at 4.5 min, 40 calls | 179.6 s | 277.8 s | 233.6 s | 266.0 s | 9.00 |
| v3 at 7 min, 24 calls | 185.6 s | 252.7 s | 219.2 s | 244.7 s | 8.29 |
| v3 at 7 min, 28 calls | 201.4 s | 283.3 s | 240.3 s | 273.5 s | 9.25 |

- v0's scored run took 10.29 to 10.95 hours from sending to score, 1.9 to 2.5 hours more than the 8.41 above. That remainder is the scorer's slowdown, its overhead per task, any wait in the queue and the scorer's own test runs, in shares we cannot separate from one run. Public reports say the wait and the test runs do not count against the 12 hours.
- A public measurement of the Budget-Fit files on the same hardware (4x L4) gives 228 s solved and 319 s unsolved at an 8-minute cap, and its author gates on a time weighted to a solve rate of 0.15 (10.4 hours for 120 tasks by his formula).
- For the time gate this means a candidate that solves more dev tasks than its reference looks faster on dev than it will be on the hidden set. With both configs weighted to the reference's public solve rate, v3 against v0's scored run is bounded at 10.88 h at 4.0 minutes and 11.17 h at 4.2 (plain means: 10.70 and 10.95).
- At 28 calls a lower call limit buys time: v3 at 24 calls is 29 s per task cheaper than at 28 on the weighted figure, for one solved dev task fewer by replay.
- E4B's run (4.25-minute cap) was scored 7.1 to 7.3 hours after sending. It has no dev timing run; one would give a second equation for the scorer's slowdown and overhead, because its sessions are much shorter than a 31B config's.

## Leaderboard runs

Public scores, one row per scored run. One submission per day is allowed (`max_daily_submissions` 1). Repeats of one config are pooled by their mean (ADR-010).

| Sent (UTC) | Ref | Config | Public score | Note |
|---|---|---|---|---|
| 2026-11-10 13:47 | 58203007 | E4B v0 (`submission-e4b/`): single agent, six tools, 30 calls, 4.25 min cap | 0.03 | Finished before 21:03 UTC, at most 7.3 hours after it was sent. |
| 2026-11-11 00:04 | 58218140 | 31B v0 (`submission/`): single agent, six tools, 30 calls, 4.5 min cap | 0.12 | 7 of the 58 public tasks. Finished between 10:57 and 11:01 UTC, at most 10.95 hours after it was sent (queue wait included). Dev: 14 of 40 on dev40, 5 of 16 on holdout16a. The time gate had projected 9.19 h with a hidden factor of 1.10. |
| 2026-11-12 00:03 | 58253891 | `candidates/pub-bf-cap7/`: the public Budget-Fit files, 28 calls, cap lowered from 8 to 7 min, `get_code_subgraph` not declared (zip sha256 b839db86) | 0.13 | 8 of the 58 public tasks. Reference measurement, not a design of ours. Sent 00:03:39 UTC (watcher log: `2026-11-12T00:03:39Z submitted`), last seen PENDING 12:52:06 UTC, first seen COMPLETE 12:57:07 UTC (poll log `results/submissions/poll-2026-11-12.log`): 12.81 to 12.89 hours from sending to score, so at least 0.81 h of that interval lay outside the 12 hours the scorer counts. Entered without the time gate, as a recorded exception (no dev run of ours); no later entry is. Inside the range of single draws of the public files (7 to 13); one task above v0, which is inside the draw-to-draw spread. Its entry in `data/scored_runs.json` is written on 11-14 from the dev run `31b-pubbf7-dev40`. |
| 2026-11-13 00:03 | 58288400 | `candidates/v3-cap40/`: v3 (single agent, six tools, 40 calls) with a 4.0-minute cap (zip sha256 3d64299d) | 0.15 | 9 of the 58 public tasks, our best run so far (v0 7, the public reference 8). Sent 00:03:38 UTC (watcher log: `2026-11-13T00:03:38Z submitted`), last seen PENDING 10:21:34 UTC, first seen COMPLETE 10:26:35 UTC (poll log `results/submissions/poll-2026-11-13.log`): 10.30 to 10.38 hours from sending to score. By the rule written before it was sent (`candidates/v3-cap40.notes.md`), 9 or more is a sign that v3's changes carry over to the hidden set; it is one draw, and draws of one config differ by about 1.5 tasks. Run time: inside the undecided band of the prediction (10.2 to 10.6 h), so the gate projection is not changed. Implied hidden factor 1.427 (v0: 1.435), so the gate's 1.44 stands on two runs. The gate had bounded this entry at 10.88 h. Dev: the replay of `31b-v3-dev40` at this cap keeps 16 of 40. Entry in `data/scored_runs.json` added on 11-13. |
| 2026-11-14 00:03 | 58324823 | `candidates/v3-k40-cap44/`: the scored `v3-cap40` config with `max_time_minutes` 4.4 and nothing else changed (zip sha256 4b4fd4f7) | 0.10 | 6 of the 58 public tasks, against 9 for the same prompts and limits at 4.0 minutes: two draws of one config, mean 7.5. Last seen PENDING 11:06:48 UTC, first seen COMPLETE 11:11:49 UTC: 11.05 to 11.14 hours from sending to score, so 0.89 to 1.00 of the hidden sessions ran to the cap by the rule written before the run. The gate had estimated 11.18 h. Cap probe, not a challenger. Sent 00:03:37 UTC (watcher log `results/submissions/watch-v3-k40-cap44.log`: `2026-11-14T00:03:37Z submitted`; the listing gives 00:03:35). Gate: eligible by the cap-shift figure, 10.3825 h + 120 tasks x 0.4 min = 11.1825 h against 11.5 h. Reading rule written before the run: `candidates/v3-k40-cap44.notes.md`. |
