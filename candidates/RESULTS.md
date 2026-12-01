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
| 2026-11-14 | `31b-v3cap40-fresh40c3` (one session with the row below, kernel `devobot-eval`, concurrency 3) | the scored `v3-cap40` zip, cap set to 8 min in the run | plain40 of the dev set from other repositories (40 tasks, 19 repositories), pull request statements | 12 of 40 | First run on tasks that shaped no prompt. Healthy. One stream ran at 21.4 output tokens per second (33.7 at concurrency 1), so 8 minutes here are about 5.1 at concurrency 1. Kept by replay at the equivalent of a leaderboard cap: 5 at 3.0 min, 7 at 3.5, 9 at 4.0, 10 at 4.5, 12 at 5.0. Its leaderboard draws at 4.0 and 4.4 minutes are 9 and 6 of 58. The replay is a script on the final patch time of each task; `tools/frontier.py` refused its own table because one resolved task has no detected source edit. |
| 2026-11-14 | `31b-pubbf7-fresh40c3` | the public reference zip (`pub-bf-cap7`, 28 calls), cap set to 14 min in the run | same 40 tasks | 12 of 40 | Healthy. Third-party runs of these files on the same ids gave 9 and 11, so the instrument reads as theirs does. Kept at the equivalent of 3.0, 3.5, 4.0, 4.5, 5.0, 6.0 and 7.0 minutes: 5, 7, 10, 10, 10, 11, 12. Against v3 on the same tasks: at 4.0 minutes each 9 against 10; at each config's leaderboard cap (v3 4.0, reference 7.0) 9 against 12, only the reference 4, only v3 1, sign test p 0.38: inconclusive by the rule written before the run. Both resolve 12 at their full caps, 10 of them the same tasks. |
| 2026-11-14 | `31b-v3cap40-fresh40c3-acc` (unplanned: the probe push of 14:38 UTC mounted the previous version of the run dataset and repeated the session of the two rows above on kernel `devobot-eval-b`; ended by its 1.5-hour limit) | the scored `v3-cap40` zip, cap set to 8 min in the run | same 40 tasks | 12 of 40 | A second draw of the same config, complete and healthy; no rule was written for it, so it is read only as spread. One stream ran at 26.3 output tokens per second (factor 0.781 against 0.634 in the first draw). Kept by replay at the equivalent of 3.0, 3.5, 4.0, 4.5, 5.0 minutes: 5, 7, 8, 10, 10 (first draw 5, 7, 9, 10, 12). The counts repeat within 2; the tasks do not: at 4.0 minutes 5 tasks are kept in both draws, 4 only in the first and 3 only in the second, and at full caps 10 of 12 are the same. So one draw against one draw of two configs shows about 3 to 4 discordant tasks each way from chance alone. The reference arm of the stray session stopped after 6 tasks and is not read. |
| 2026-11-14 | `31b-v3cap40-fresh40c3-r2` (one session with the row below, kernel `devobot-eval`, concurrency 3, pushed 14:51 UTC) | the scored `v3-cap40` zip, cap set to 8 min in the run | same 40 tasks | 12 of 40 | Third draw of v3 on the list, healthy. Three draws resolve 12, 12, 12 at the full cap; 9 tasks in all three, 15 in at least one. At the equivalent of a leaderboard cap the draws differ much more: 5, 7, 9, 10 at 3.0, 3.5, 4.0, 4.7 minutes in the first, 5, 7, 8, 10 in the second, 1, 4, 5, 6 in this one. So a v3 run keeps 5 to 9 of 40 at a 4.0-minute cap by chance alone, which fits its leaderboard draws of 9 and 6 of 58. |
| 2026-11-14 | `31b-v19-fresh40c3` | `v19-k40-cap40` (v3 with the after-edit sentence pointed at siblings and the library's own helpers), cap 8 min in the run | same 40 tasks | 15 of 40 | Healthy. Read by `candidates/v19-k40-cap40.notes.md` (rules before the run; base = the v3 arm of the same session, with the two other v3 draws beside it). Followed (final patches with 2 or more source files, 8 or more asked): 6, against 5 in the base and 4 and 9 in the other draws: **not met**. Working (2 or more gold source files touched on the 13 multi-file tasks, 5 or more asked): 5, against 3, 2, 5: met. Guards: patches that touch a source file the gold does not: 2 against 6, 6, 6; of the base's resolved tasks 1 lost, 4 gained: both hold. Resolved 15 against 12 in the same session, 4 against 1 discordant, sign test p 0.38: no difference is stated. Kept at the equivalent of 3.0, 3.5, 4.0, 4.7, 5.0 minutes: 7, 9, 10, 12, 13, above all three v3 draws at every cap; against the same-session base at 4.7 minutes 7 against 1 discordant, p 0.07, but that base is the weakest of the three v3 draws. It resolves two tasks no v3 draw resolved (dynaconf-811, more-itertools-892), both named before the run as the likely conversions, and loses none of the 9 tasks v3 resolves in every draw. Sessions are shorter (mean 293 s against 311 s, 6 at the time cap against 9). By the rule's decision clause v19 does not go on, because 'followed' is not met. The list is also in-sample for this sentence: it was written from the failures of these 40 tasks. See the notes for what is done with it. |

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
| 2026-11-15 00:03 | 58360408 | `candidates/v3-k40-cap47/`: the scored `v3-cap40` config with `max_time_minutes` 4.7 and nothing else changed (zip sha256 2d463efc) | 0.13 | 8 of the 58 public tasks. Third draw of the v3 prompts with 40 calls (9 at 4.0, 6 at 4.4, 8 at 4.7 minutes): mean 7.7; by the rule written before the run, 4 to 11 decides nothing alone. Last read PENDING 11:02:12 UTC, first read COMPLETE 11:08:05 UTC: 10.98 to 11.07 hours from sending to score, against 11.74 estimated by the gate, so the interval did not grow with the cap this time. Note `.docs/log/status/2026-11-15-root-cause-and-lessons.md`. |
| 2026-11-16 00:08 | 58406728 | `v19-k40-cap40`: the `v3` prompt with one sentence on sibling code and library conventions, 40 calls, 4.0-minute cap (zip sha256 a4704a2c) | 0.13 | 8 of the 58 public tasks, inside the 6 to 9 of the unchanged prompt (9, 6, 8); six entries on the large model now average 7.67. Last read PENDING 16:05:45 UTC, first read COMPLETE 16:10:46 UTC: 15.95 to 16.04 hours from sending, above the 12-hour run limit, so the interval is mostly queue and is not entered into `data/scored_runs.json`. The entry was accepted five minutes later than the earlier ones (00:08:36 against 00:03:36), behind most of the midnight rush. Note `.docs/log/status/2026-11-16-root-cause-and-lessons.md`. |
| 2026-11-17 00:00 | 58448030 | `e4b-t0v3` with the adapter `e4b1` (small model, thinking off, six tools, 30 calls, 4.25-minute cap, LoRA rank 16 trained 2026-11-16; zip sha256 71f497ab), entered by the owner's exception without gates 2, 4, 5 | 0.00 | 0 of the 58 public tasks. Last read PENDING 10:48:13 UTC, first read COMPLETE 10:53:06 UTC: 10.80 to 10.88 hours from acceptance to score, against 7.1 to 7.3 hours for the small-model entry without an adapter and an all-at-cap bound of 10.3 hours. By the rule written before sending (`candidates/e4b-adapter-entry.notes.md`): the adapter was refused, or it hurts. Not entered into `data/scored_runs.json` until the cause is read. Root-cause reviews: `.docs/sdd/2026-11-14-adapter-track/e4b-zero-*.md`. |
| 2026-11-18 00:00 | 58485501 | `e4b-t0v3` without the adapter line (the base arm of 58448030: small model, thinking off, six tools, 30 calls, 4.25-minute cap, adapter files present and unused; zip sha256 c765ea05), entered by the controller's ruling without gates 2, 4, 5 | 0.01 | 1 of the 58 public tasks. Read COMPLETE between 14:55 and 15:00 UTC, about 15 hours after it was sent (queue, not run time). By the rule written before sending: the config itself is poor on the small model (the old entry with thinking 1,024 and the v0 prompt scored 2), so the adapter arm's 0 cannot be put on the adapter alone; the small-model track goes back to the old entry's settings. |
| 2026-11-19 00:08 | 58531125 | `pubbf-cap39`: the public reference config, 8 tools, 28 calls, 3.9-minute cap (zip sha256 79c15fed), entered by the controller's ruling without gates 2, 4, 5 | 0.10 | 6 of the 58 public tasks. Last read PENDING 20:09:36 UTC, first read COMPLETE 20:14:15 UTC: 20.0 to 20.1 hours from acceptance to score (queue; the run is at most 9.6 hours). By the table in `candidates/pubbf-cap39-entry.notes.md`, written before sending: 6 to 9 is the same as ours; the large-model final stays `v3-cap40` and this config is set aside. Two leaderboard draws of the public config: 8 at 7.0 minutes, 6 at 3.9 (mean 7.0); four of the v3 prompts: 9, 6, 8, 8 (mean 7.75). The bench lead of the public config (30 against 27.33 of 73, under the 5 that is read) does not show on the leaderboard. Seven large-model entries now average 7.43. |
| 2026-11-20 00:00 | 58584250 | `pub2-cap39`: the public reference config with the checked edit script in place of `edit_file`, 7 tools, 28 calls, 3.9-minute cap (zip sha256 723a68f8), entered by the owner's decision without the gates | 0.10 | 6 of the 58 public tasks. Last read PENDING 13:29:27 UTC, first read COMPLETE 19:40:42 UTC (the 5-minute poll ended with its session, so the time to score is known only as 13.5 to 19.7 hours). By the table in `candidates/pub2-cap39-entry.notes.md`, written before sending: 4 to 8 is the same as the control (ref 58531125, 6 of 58); the script neither helps nor harms on one draw. Three leaderboard draws of the public config: 8, 6, 6 (mean 6.67); four of the v3 prompts: 9, 6, 8, 8 (mean 7.75). Eight large-model entries now average 7.25. The final stays `v3-cap40`. |
| 2026-11-21 00:00 | 58640234 | `v21-cap50`: the hybrid (our prompt with the public budget section, checked edit script, pipefail, public limits and sampling, 28 calls, 5.0-minute cap, thinking 4,096; zip sha256 33afb421), entered by the owner's decision without the gates | 0.15 | 9 of the 58 public tasks, level with our best (`v3-cap40`). Last read PENDING 03:35:01 UTC, first read COMPLETE 03:40:03 UTC on 11-22: 27.5 to 27.7 hours from acceptance to score, the longest so far (Kaggle's general backlog: on the board of 00:18 UTC only 40 teams had a score for anything sent on 11-21). By the table in `candidates/v21-cap50-entry.notes.md`, written before sending: 9 to 11 is at or above our best, inside what one draw can do; not separated; it stays a candidate beside `v3-cap40`. On the bench the same zip was 32 of 73 against 26 for its base; scaled by that ratio from our mean of 7.25 the expected board count is about 8.9, so the score fits the bench gain and also fits one draw of the old level. Nine large-model entries now average 7.44. |
| 2026-11-22 03:38 | 58700086 | `v22-cap80-t10`: the hybrid at an 8.0-minute cap, the prompt saying 8 minutes, and temperature 1.0 (zip sha256 5c37a3a5), entered on the owner's word after its Kaggle run failed the no-edit line of its rule (10 of 40 sessions without a source edit against 3 at 0.2) | 0.13 | 8 of the 58 public tasks. Last read PENDING 07:52:45 UTC, first read COMPLETE 07:57:46 UTC on 11-23: 28.2 hours from sending to score. By the table in `candidates/v22-cap80-t10-entry.notes.md`, written before sending: within 2 of `v21-cap50`'s 9, so neither the longer cap nor the temperature is shown as a lever on one draw; the note added before sending says temperature goes back to 0.2 when the score is at or under 9. Two changes at once, so the cap and the temperature are not separated. Ten large-model entries now average 7.5. |
| 2026-11-23 07:54 | 58767573 | `pub-bf-cap80`: the public Budget-Fit config unchanged at 8 minutes (9 tools, 28 calls; zip sha256 510deccf), sent by the 11-23 rule of the owner (58700086 scored 8 or less), a calibration against outside draws of the same files | 0.13 | 8 of the 58 public tasks. Last read PENDING 13:37:31 UTC, first read COMPLETE 13:42:33 UTC on 11-24: 29.8 hours from sending to score. By the table in `candidates/pub-bf-cap80-entry.notes.md`, written before sending: 8 is at the lowest of the 10 outside draws in the census (11, 9, 11, 10, 11, 8, 11, 9, 10, 10; mean 10.0); not separated from either reading; recorded, the owner decides. Our entries of the public files: unchanged 8 (7 minutes), 6 (3.9), 8 (8.0), and 6 with the edit script; mean 7.0 against the outside mean of about 10. Eleven large-model entries average 7.5. |
| 2026-11-24 13:40 | 58832613 | `v26-cap80-t02-th2048`: `v23-cap80` with 32 tool calls, temperature 0.2 and thinking 2,048; 8.0-minute cap, top_k 64 (zip sha256 b9c2356f), entered on the owner's word without a Kaggle run of its own zip | 0.13 | 8 of the 58 public tasks. Scored between 23:16:35 and 23:17:36 UTC on 11-25 (read from the 11-25 starter's log; the score poll of this session had stopped at 23:06 UTC for a reason not found): 33.6 hours from sending to score. By the table in `candidates/v26-cap80-t02-th2048-entry.notes.md`, written before sending: 7 to 9 is within 2 of `v21-cap50`, no lever shown on one draw; recorded. Five changes against `v21-cap50` at once. Twelve large-model entries now average 7.5. |
| 2026-11-25 23:17 | 58913794 | `v24-cap80-c32`: the 8.0-minute hybrid at temperature 0.2 with the `rewrite` helper, 32 tool calls (zip sha256 b7036ba6), entered on the owner's word without a Kaggle run of its own zip | **0.17** | **10 of the 58 public tasks, our best so far** (before: 9). Last read PENDING 07:44:51 UTC, scored by 07:47:54 UTC on 11-27 (the next starter's log): 32.5 hours from sending to score. By the table in `candidates/v24-cap80-c32-entry.notes.md`, written before sending: within 2 of `v26-cap80-t02-th2048` (8), not separated on one draw; the two are read as one family by mean. Family H (finals rule): 9, 8, 8, 10, mean 8.75, the highest family mean (O 7.6, P 7.0). Thirteen large-model entries now average 7.8. |
| 2026-11-27 07:47 | 58989292 | `v32-v21-rb`: `v21-cap50` with 100-line reads, the runbook ordered by share and a file list in the edit command; 28 calls, 5.0 minutes, temperature 0.2 (zip sha256 640559d5), entered on the owner's word; bench check v32v 30 of 73 | 0.13 | 8 of the 58 public tasks. Last read PENDING 11:08:09 UTC, scored by 11:11:45 UTC on 11-28: 27.4 hours from sending to score. By the table in `candidates/v32-v21-rb-entry.notes.md`, written before sending: 8 or fewer, no gain shown on the board; final 1 stays the highest entry of family H, now `v24-cap80-c32` (10). Family H 9, 8, 8, 10, 8 (mean 8.6). Fourteen large-model entries now average 7.8. |
| 2026-11-28 11:11 | 59049766 | `v42-c32-cap70-rb-lean`: v37 without the status line and the edit-command lists; 32 calls, 7.0 minutes, temperature 0.2 (zip sha256 b68e86e9), entered on the owner's word after its bench check (32 of 73) and its Kaggle time check (13 of 40, projection 10.02 hours) | 0.12 | 7 of the 58 public tasks. Last read PENDING 19:37:41 UTC, first read COMPLETE 19:42:43 UTC on 11-29: 32.5 hours from sending to score; no overrun. By the table in `candidates/v42-c32-cap70-rb-lean-entry.notes.md`, written before sending: 8 or less, at or under the family mean; recorded, it joins family H. Family H 9, 8, 8, 10, 8, 7 (mean 8.33); final 1 stays `v24-cap80-c32` (10). Fifteen large-model entries now average 7.8. |
| 2026-11-29 20:29 | 59121360 | `v43-v30-c32-cap70`: `v30-v21-rb` with the limits of v42 (32 calls, 7.0 minutes; zip sha256 68e8cb33), entered on the owner's word without a run of its zip | 0.15 | 9 of the 58 public tasks. Last read PENDING 00:51:55 UTC, scored by 00:55:40 UTC on 12-01: 28.4 hours from sending to score; no overrun. By the table in `candidates/v43-v30-c32-cap70-entry.notes.md`, written before sending: 9 or less, family level; recorded, it joins family H. Family H 9, 8, 8, 10, 8, 7, 9 (mean 8.43); final 1 stays `v24-cap80-c32` (10). Sixteen large-model entries now average 7.9. |
| 2026-12-01 00:55 | 59182977 | `e4b-v26`: `v26-cap80-t02` on the small model E4B; temperature 0.2, thinking 4,096, 32 calls, 8.0 minutes (zip sha256 002061c6), on the owner's word for the small-model bonus | 0.03 | 2 of the 58 public tasks, level with our best small-model entry (`e4b-v0`, 2). Last read PENDING 22:40:23 UTC, first read COMPLETE 22:45:25 UTC on 12-01: 21.8 hours from sending to score. Small-model entries: 2, 0, 1, 2. By the finals rule every small-model entry is at 2 or less, so final 2 goes to the owner with the numbers. |
| 2026-11-24 13:40 | 58832613 | `v26-cap80-t02-th2048`: `v23-cap80` with 32 tool calls, temperature 0.2 and thinking 2,048 (top_k 64, 8.0-minute cap, 5 tools), sent on the owner's word with `--after 58767573` | 0.13 | 8 of the 58 public tasks. Last read PENDING 23:06 UTC, COMPLETE by 23:17 UTC on 11-25 (the 11-25 entry went out at 23:17:38): about 33.5 hours from sending. By its notes, 7 to 9 is within 2 of `v21-cap50`: no lever shown on one draw; recorded. Family H now 9, 8, 8 (mean 8.3). |

## Served sessions with the large-model adapter, 2026-11-17

Not Kaggle dev runs: the organizers' server build (vLLM 0.19.1, the scorer's command, one A100 80 GB instead of four L4) on a rented card, the harness in a free Kaggle CPU kernel, pool tasks from repositories the adapter never saw, the entry's own limits (40 calls, 3.9 minutes). Per-session reports in `results/teacher/<label>/served_report.json`; single-request check in `results/rent/serve-s1/`.

| Run | Model and thinking budget | Tasks | Resolved | Ended by itself with a patch | Model calls | Median output tokens | Answers with a repeating thought |
|---|---|---|---|---|---|---|---|
| `serve-g31a-6` | adapter `g31a`, 2,048 (the armed entry's config) | six of `amaranth` | 2 of 6 | 1 | 73 | 81 | 12 |
| `serve-g31base-6` | base model, 2,048 | same six | 5 of 6 | 3 | 143 | 121 | 4 |
| `serve-g31a-tb512-6` | adapter, 512 | same six | 1 of 6 | 0 | 80 | 549 | 21 |
| `serve-g31base-b2` | base model, 2,048 | six tasks of six other repositories | 2 of 6 | 0 | 147 | 111 | 1 |
| `serve-g31a-tb512-b2` | adapter, 512 | same six | 2 of 6 | 1 | 55 | 249 | 10 |

- Single requests (24 chat cases, 8 replays): the server loads the adapter, renders the saved requests token for token as the training windows, reproduces the adapter's known continuations on 6 of 8, parses 68 of 68 tool-call answers including two-call turns, never hangs. The adapter is served as trained.
- In sessions the adapter is worse than the base model: 3 of 12 against 7 of 12 on the paired runs with the smaller budget, 2 of 6 against 5 of 6 with the entry's own budget. It makes half as many model calls in the same time. In a quarter to a half of its answers the thought repeats a short cycle of lines until the thinking budget cuts it; one answer repeated a tool call 109 times up to the 5,120-token limit and used the whole call budget in one turn. A thinking budget of 512 does not cure it.
- The base model at this cap also ends at the cap in 9 of 12 sessions; 4 of its 7 resolved tasks were scored on the diff left when the cap hit.
- Decision: the large-model adapter entry (`e1-g31a-cap39`) is not sent. An adapter goes to a leaderboard slot only after served sessions against a base control.

## Test bench on a rented server, 2026-11-17 (base-model variants and two adapter arms)

Same set-up as the served sessions above (organizers' server build on one A100 80 GB with the adapter flags on, harness in free Kaggle CPU kernels, concurrency 2 per kernel, three kernels at once, 27 to 31 output tokens per second per stream). Base arms: `results/bench/bench-dev.txt`, 24 pool tasks of 24 repositories, cap 3.9 minutes, 40 calls. Rule written before the run: `.docs/sdd/2026-11-17-bench/rule.md`. Reader: `tools/bench_report.py`.

| Run | Config (one change against `v3-cap39`) | Resolved of 24 | On the 19 tasks no variant was designed from | Sessions with a patch | Never edited | Calls per session |
|---|---|---|---|---|---|---|
| `bench-control-1` | control | 3 | 3 | 13 | 10 | 21.1 |
| `bench-control-2` | control, second draw | 5 | 5 | 15 | 8 | 17.4 |
| `bench-t1024-1` | thinking budget 1,024 | 4 | 4 | 18 | 4 | 19.5 |
| `bench-edit12-1` | edit by the 12th tool call | 5 | 4 | 16 | 6 | 18.2 |
| `bench-v19-1` | the sibling sentence of v19 | 5 | 5 | 18 | 4 | 18.9 |

- The two control draws differ by 2 (3 and 5; mean 4). No variant is 2 above the mean, so by the rule none is carried and none is dropped: the bench does not separate them at this size.
- The variants do what they were written for (fewer sessions without an edit, more sessions with a patch) and resolve no more: on these tasks the limit is a correct fix, not a missing patch.
- The control's rate here, 3 to 5 of 24, is the leaderboard's (7 to 9 of 58). The 12 tasks of the morning runs were easier (7 of 12).
- `bench-t1024`: 40 of 469 calls were cut at the 1,024 budget and the seconds in long calls did not fall (61 s per session against 53 and 59): its counter did not move.

Adapter arms on the 12 tasks of the morning runs (base model: 7 of 12, 2 percent of calls cut by the thinking budget):

| Run | Adapter | Resolved of 12 | Calls cut by the budget | Calls per session |
|---|---|---|---|---|
| morning, `serve-g31a-6` and b2 | full strength, temperature 0.2 | 3 (paired runs at budget 512), 2 of 6 at 2,048 | 15 percent at 2,048 | 12 |
| `bench-g31ah-1` | half strength (`lora_alpha` 8) | 5 | 4.4 percent (8 of 183) | 15.2 |
| `bench-g31a-t06-1` | full strength, temperature 0.6 | 4 | 10.4 percent (15 of 144) | 12.0 |

- Both arms are killed by the rule (below 7 resolved, above 3 percent cut). Less adapter is better in a straight line: base 7, half strength 5, full strength 3 to 4. Every task an adapter arm resolved the base model resolved too.

## Larger bench run, 2026-11-17 evening: our config against the public reference at the same cap

One wave on `results/bench/bench-big-first72.txt` (72 pool tasks of 37 projects, the 24 of `bench-dev` first), one A100-SXM4 80 GB, 28.5 output tokens per second per stream at six streams. Rule written before the run: `.docs/sdd/2026-11-17-bench/big-rule.md`.

| Run | Config | Resolved of 72 | On the 48 tasks outside `bench-dev` | Sessions with a patch | Submitted before the cap | Model calls |
|---|---|---|---|---|---|---|
| `big-pubbf-1` | `bench-pubbf-cap39`: the public reference at 3.9 minutes (28 calls, 8 tools, thinking 4,096) | 22 | 18 | 61 | 39 | 1,154 |
| `big-control-1` | `v3-cap39` | 22 | 15 | 56 | 27 | 1,388 |
| `big-control-2` | `v3-cap39`, second draw | 19 | 15 | 56 | 22 | 1,502 |

- The two draws of our config differ by 3 (d0); their mean is 20.5. The reference is 1.5 above it on the 72 and 3 above on the 48 new tasks. The rule asked for at least 5 on the 72: **not separated**. The large-model final stays with our scored best, `v3-cap40`.
- Paired: the reference against draw 1 has 5 tasks each way, against draw 2 it has 6 and 3.
- The reference hands in more often before the cap (39 sessions against 27 and 22) with fewer calls; it does not resolve more.
- All three arms healthy: no model error, no session without a call, no call at the length limit.
- Resolve rates here are 26 to 31 percent; on the first 24 tasks alone they were 13 to 21 percent in the afternoon. The task list matters more than the config.

## Retrain on the base model's own resolved sessions, 2026-11-18: A/B on training targets

Two adapters for the large model, trained on the same 65 windows of 47 of its own resolved sessions (31 projects), same steps, order, settings and seed; A with loss on its reasoning and tool calls, B on tool calls only with the reasoning as context. Check on `results/bench/bench-val.txt` (24 pool tasks of 24 projects none of the training sessions came from), `v3-cap39`, 3.9-minute cap, two draws each, one A100-SXM4 80 GB, 23.4 output tokens per second per stream at six streams. Rule written before any result: `.docs/sdd/2026-11-17-selfdistill/check-rule.md`.

| Run | Served | Resolved of 24 | Sessions with a patch | Median seconds to the first edit call | Calls cut by the thinking budget |
|---|---|---|---|---|---|
| `sd-val-base-1` | plain | 2 | 16 | 178.8 | 1.3 percent |
| `sd-val-base-2` | plain | 5 | 16 | 121.0 | 1.7 percent |
| `sd-val-a-1` | adapter A | 3 | 14 | 130.9 | 1.5 percent |
| `sd-val-a-2` | adapter A | 5 | 14 | 103.8 | 0.6 percent |
| `sd-val-b-1` | adapter B | 3 | 19 | 114.0 | 1.1 percent |
| `sd-val-b-2` | adapter B | 4 | 14 | 109.2 | 1.4 percent |

- The two plain draws differ by 3 (d0), so the margin is 4; the plain mean is 3.5. A's mean is 4.0 and its lower run (3) is not above the higher plain run (5); B's mean is 3.5 and its lower run is 3. **Neither adapter advances: not separated. The adapter route ends and the base model stays.**
- Both adapters are healthy (no model error, no call at the length limit, cut share 1.0 and 1.2 percent, no looping): the fault of the first adapter is gone. They edit a little sooner than the plain model in the median and resolve no more.
- Training: A held-out loss 0.0906 to 0.0452, B (on tool calls) 0.0429 to 0.0308, 34 steps each. The guard on the training card stopped neither and measured no effect for either.

## Pod session of 2026-11-18/19: nine arm runs on 73 unused pool tasks, a blind review test and two replays

Recorded 2026-11-19 06:53 UTC. Bench: the organizers' server build on a rented A100 80 GB (pod `arms1`, 21.70 dollars, removed with proof), the real harness on free Kaggle CPU kernels, 3.9-minute cap, list `results/bench/bench-fresh.txt`. Rules written before the runs: `.docs/sdd/2026-11-19-arms/rule.md`. Every run healthy: 0 sessions not run, 0 model errors, 0 calls at the length limit.

| Arm | Config | Resolved of 73 | On the 43-task subset | Sessions at the cap | Only this arm against the three plain runs' union | Lost of the 20 tasks every plain run resolves |
|---|---|---|---|---|---|---|
| A | `control` (plain) | 27 | 17 | 48 | | |
| A2 | plain, second draw | 27 | 17 | 46 | | |
| A3 | plain, third draw | 28 | 16 | 47 | | |
| F | `bench-noedit` | 26 | 15 | 48 | 0 | 1 |
| D | `bench-probe` | 26 | 16 | 47 | 1 | 2 |
| E | `bench-merge` | 25 | 15 | 49 | 0 | 3 |
| C | `bench-loc5ev` | 23 | 13 | 52 | 1 | 3 |
| G | `bench-combo` | 23 | 14 | 56 | 0 | 3 |
| N | `bench-nothoughts` | 16 | 10 | 49 | 0 | 6 |

- Plain: d0 = 1, m = 27.33. Adoption needs an arm above every plain draw and at least 5 above m. **No arm is adopted and none is a candidate for a draw (3 above m); every arm is below m by more than d0.**
- The three plain runs together resolve 33 tasks (20 in all three, 4 in only one). All nine runs together resolve 34: six changed configs open one task the plain config never solved. 39 of 73 tasks are solved by no run.
- Arm N (thoughts not sent back) loses 12 tasks and gains at most 1 against each plain run (sign test p 0.003 or less): closed.
- Arm F removes the rejected edits (time lost to them 50 s against 77 s per session) and resolves no more: the edit slip costs time, not tasks.
- Arm C: the search skill was called in 30 of 73 sessions (first call in 29), with evidence in 11.
- Blind review test (172 saved final states, check skill, 2-minute cap): 4 of 109 failed states rescued, 1 of 63 passing states broken; neither its go line nor its kill line; not adopted in this form.
- Replays: an `edit_file` slip is repeated in 83 percent of answers at temperature 0 and 64 percent at 1.0. With the line "edit now" the first call is an edit in 44 percent of samples against 11 percent without it; 137 start patches of 35 tasks saved, their verification runs on free kernels after the pod.
- Smoke: thinking level low is accepted and changes output length little (339 against 357 tokens per call); two tool calls in one turn work and were used in 1 of 31 turns.

### Edit-now verification (free verify-only runs, recorded 2026-11-19 07:11 UTC)

- Runs `en-v2`, `en-v4`, `en-v6`, `en-v11`: 2 of 34, 7 of 40, 0 of 30 and 8 of 33 saved patches pass, all healthy; 24 of 24 repeats agree with their first run.
- 100 sampled states, 600 samples: 227 ask for an edit of a source file, 175 apply, 113 distinct patches, 15 verify. 7 of 100 states (7.0 percent) have a verifying sample, on 4 tasks.
- On tasks the three recorded runs never resolved: 3 of 82 states (3.7 percent), all on one task. On tasks resolved once: 3 of 12 states on 2 tasks.
- Rule: go at 15 percent of states on at least 8 tasks resolved at most once, kill under 5 percent. **Between the lines (6 of 94 states on 3 such tasks): recorded; no edit trigger is built on it and no adapter is proposed (options 6 and 10).** A forced early edit rarely passes where the full session failed, so late editing is not the main cause of the failures.

## Pod session `cap1` of 2026-11-19: temperature and time cap on the 73 pool tasks

Written 2026-11-19 19:00 UTC. Rules written before the pod: `.docs/sdd/2026-11-19-cap1/rule.md` (arm T10 added by a dated amendment before it started). Server and load as in the session of 2026-11-18/19 (28.2 tokens per second per stream with six requests in flight, against 29.9 then). Every arm healthy: no session lost, no model error. Cost 10.47 dollars of a 13-dollar ceiling.

| Arm | Config | Solved of 73 | Subset of 43 | With a patch | At the cap |
|---|---|---|---|---|---|
| A, A2, A3 (earlier) | ours (`v3-cap39`), temperature 0.2 | 27, 27, 28 | 17, 17, 16 | 57, 56, 57 | 53, 49, 49 |
| T0 | ours, temperature 0.0 | 25 | 15 | 56 | 51 |
| T06 | ours, temperature 0.6 | 26 | 16 | 51 | 51 |
| T10 | ours, temperature 1.0 (three thirds: 9 of 25, 7 of 24, 9 of 24) | 25 | 16 | 52 | 49 |
| P39 | public config, 3.9 minutes, 28 calls (halves: 16 of 37, 14 of 36) | 30 | 20 | 55 | 45 |
| P60 | public config, 6.0 minutes, 33 calls | 30 | 18 | 67 | 21 |

Readings, by the rule:

- Temperature: no arm reaches 33 and none falls to 22. Temperature is not a lever between 0 and 1.0 on this model and these tasks; 0.2 stays. The kill line of plan option 20 is not met either (sessions with a call at the thinking limit: 16 at 1.0 against 16, 20, 18; no tool call with unreadable arguments in any arm). The three temperature arms together solve 30 different tasks and none that the three runs at 0.2 did not solve (their union is 33): a higher temperature does not open new tasks.
- Cap and calls: P60 and P39 solve 30 each, 26 in common and 4 only each. More time between 3.9 and 6.0 minutes is not a lever. Inside P60, 15 of the 30 solved sessions ran longer than 234 s, and P39 solved 11 of those tasks inside its cap; 14 sessions used 29 or more calls and 3 of them resolved. The longer cap changes how sessions end (21 at the cap against 45, 6 without a patch against 18), not the count.
- Public config against ours on one list: 30 against a mean of 27.33, a difference of 2.67, under the 5 that is read.
- Limits: one run per arm; the third T10 lanes and the last minutes of P39 ran with four requests in flight for a few minutes each; the fill arm (3 of 12 on `bench-dev`) is not read.

## Pod session `clu1` of 2026-11-20: clue diagnostic, and the hybrid `v21-cap50` against its base on the 73 pool tasks

Written 2026-11-20 23:55 UTC. Rules written before the pod: `.docs/sdd/2026-11-21-clu1/rule.md`, `.docs/sdd/2026-11-21-clue/rule.md`. Server as in the sessions of 2026-11-19 (27.4 tokens per second per stream with six requests in flight, against 29.9 then). Every arm healthy: no session lost, no model error. Cost 7.58 dollars of a 10-dollar ceiling.

| Arm | Config | Resolved | At the time cap | At the call limit | No patch | `submit_patch` called | Mean seconds |
|---|---|---|---|---|---|---|---|
| clu-V21 | `v21-cap50` (zip 33afb421, the entry of 11-21): our prompt, public budget section, 28 calls, 5.0 minutes, thinking 4,096 | 32 of 73 | 25 (6 resolved) | 8 (3 resolved) | 7 | 52 | 237 |
| clu-V20 | `v20-cap39` (zip b26b3e31), its base: 40 calls, 3.9 minutes, thinking 2,048 | 26 of 73 | 49 (13 resolved) | 0 | 14 | 28 | 209 |
| clu-V20b | the base again on 25 tasks | 8 of 25 (clu-V20 7, clu-V21 11 on the same 25) | | | | | |

- By the rule: clu-V21 is 6 above clu-V20 (5 or more), so the hybrid is adopted as the base for new builds, and a second draw comes before anything is built on it. 24 tasks in common, 8 only the hybrid, 2 only the base. It is above every one of the fourteen earlier runs on this list (23 to 30) and resolves three tasks no plain run resolved (amaranth-798, keras-19641, keras-20609). Kill line not met: 1 session at the call limit without a patch (5 or more would kill).
- Not separated: five things differ from the base at once (28 calls, the budget section, the 5.0-minute cap, thinking 4,096, the public limits). 13 of the hybrid's resolved sessions ran longer than 234 s, which is the most the longer cap can have added.
- Load: 14 sessions of clu-V20 started after lane 1 ended and ran with four requests in flight (4 resolved); without them the base is 22 of 59. The lighter load favours the base.
- Clue diagnostic (config `v3-cap39`, 11 never-resolved tasks and 6 controls): resolved of the 11: A plain 0, B where 1, C expected behaviour 4, D both 3; controls 6, 6, 5, 6; sessions with no patch 7, 7, 2, 3. By its fixed table: recorded, nothing is built on it.

## Pod session `var1` of 2026-11-22: first-call variants (option 29) on the clue task set

- Arms on the 17 tasks of clue set A (11 never-resolved, 6 controls), two lanes at concurrency 2, one draw each: `v22-cap80` (control) and `v25-cap80` (its step 1 makes the first call a script of three or four variants of the issue's call, each printing OK or FAIL). Cost about 2.93 dollars.
- Resolved of the 11: control 1 (keras-19641), variants 0; controls 6 and 6; sessions with no patch on the 11: 1 and 3; mean session 267 s and 295 s.
- Delivery 8 of 17 by the strict check (11 if any first python script counts), under the rule's 14; six sessions started with grep.
- The variants failed on the model's own guesses (wrong import names, a keyword the API never had, a wrong input shape), not on the fault; the one honest FAIL was a function still to be added. By the rule: closed. The clue sentence's gain came from the failing call it carried from the test.

## Pod session `b30` of 2026-11-26: the runbook (`v30`) and 100-line reads (`v29`) against `v21-cap50` on the 73 pool tasks

Rule written before the pod: `.docs/sdd/2026-11-26-bench-b30/rule.md`. Three lanes at concurrency 2, 28 calls, 5.0 minutes, one draw each. Every arm healthy: no session lost, no model error. Cost 8.02 dollars of a 12-dollar ceiling.

| Arm | Config | Resolved | 2+ source files | Empty patch | Mean seconds |
|---|---|---|---|---|---|
| b30-v30rb | `v30-v21-rb` (zip e5b32336): `v29-v21-r100` plus the "Fix patterns" section | 34 of 73 | 21 | 9 | 249 |
| b30-v29 | `v29-v21-r100` (zip fdbd601c): `v21-cap50` with reads up to 100 lines | 27 of 73 | 16 | 13 | 246 |
| b30-v21 | `v21-cap50` (zip 33afb421), unchanged | 30 of 73 | 20 | 10 | 242 |

- By the rule: the runbook is 7 above its parent (8 tasks only it, 1 only the parent, p 0.039): strong support, the 11-28 Kaggle run of v30 decides. The 100-line reads are 3 below the base, within 4: the v29 run goes as armed.
- Against the unchanged base the runbook is +4 (7 against 3, p 0.34), not separated; the base had 32 on the same tasks on 11-20 (`clu-V21`). Part of the +7 comes from a low v29 draw.
- The runbook lost none of the 22 tasks both other arms solve. Grep after the first edit (heuristic): 40 of 66 sessions with an edit, against 33 and 31.

## Bench check `v32v` of 2026-11-26: `v32-v21-rb` before its board entry

Written 2026-11-26 18:48 UTC. Rule written before the pod: `.docs/sdd/2026-11-26-v32val/rule.md`. The 73 tasks of bench b30 in three thirds, six requests in flight at 28.3 tokens per second per stream. Healthy: 73 of 73 sessions, no model error. Cost 2.70 dollars of a 6-dollar ceiling.

| Arm | Resolved of 73 | No patch | Mean seconds | At the 5.0-minute cap | At 28 calls |
|---|---|---|---|---|---|
| `v32-v21-rb` (zip 640559d5) | 30 | 13 | 250 | 26 | 9 |
| b30 `v30-v21-rb`, for reference | 34 | 9 | 249 | 22 | |
| b30 `v21-cap50`, for reference | 30 | 10 | 242 | 22 | |

- By the rule: 30 or more with clean health, so the entry goes as armed. Edit scripts: 136 results, 14 (10 percent) with a count other than 1, under the line of a quarter.
- Against `v30-v21-rb`: 27 tasks in common, 3 only v32, 7 only `v30-v21-rb`; 4 below, under the 5 that is read. Against `v21-cap50`: 5 only each. The three prompt additions of v32 show no gain on the bench.

## Bench check `v36v` of 2026-11-26: `v36-c32-cap60-rb`

Written 2026-11-26 20:39 UTC. Rule written before the pod: `.docs/sdd/2026-11-26-v36val/rule.md` (lane timing amended before the lanes started). The 73 tasks of b30 and v32v in three thirds, six requests in flight at 27.1 tokens per second per stream. Healthy: 73 of 73 sessions, no model error. Cost 3.83 dollars of a 5-dollar ceiling.

| Arm | Resolved of 73 | No patch | Mean seconds | p90 | At the cap | At the call limit |
|---|---|---|---|---|---|---|
| `v36-c32-cap60-rb` (zip 536be2a4; 32 calls, 6.0 minutes) | 31 (10, 11, 10) | 12 | 302 | 370 | 24 | 4 at 32 |
| `v32-v21-rb` (v32v, today) | 30 | 13 | 250 | | 26 | 9 at 28 |
| `v30-v21-rb` (b30, today) | 34 | 9 | 249 | | 22 | |

- By the rule: 30 to 34, not separated; `v32-v21-rb` stays armed. Status line at the head of 1,471 of 1,504 run_command calls (98 percent); edit scripts 169, 8 percent with a count other than 1.
- Against v32: 27 tasks in common, 4 only v36, 3 only v32. Against `v30-v21-rb`: 4 only v36, 7 only `v30-v21-rb`.
- Time: sessions are 52 s longer on average than v32's. Projection of 120 tasks by the timing rule from unresolved sessions: 11.87 hours at bench speed, 9.78 hours scaled to the scorer's 33.6 tokens per second.

## Bench check `v37v` of 2026-11-26/27: `v37-c32-cap70-rb`

Written 2026-11-27 00:12 UTC. Rule written before the pod: `.docs/sdd/2026-11-26-v37val/rule.md` (lane timing amended before the lanes started). The same 73 tasks in thirds, six in flight at 28.1 tokens per second per stream. Healthy: 73 of 73 sessions, no model error. Cost 3.79 dollars of a 6-dollar ceiling.

| Arm | Resolved of 73 | No patch | Mean seconds | p90 | At the cap | At 32 calls |
|---|---|---|---|---|---|---|
| `v37-c32-cap70-rb` (zip f15bac2c; 7.0 minutes) | 31 (12, 10, 9) | 9 | 319 | 424 | 15 | 11 |
| `v36-c32-cap60-rb` (6.0 minutes), for reference | 31 | 12 | 302 | 370 | 24 | 4 |

- By the rule: 27 to 35, not separated from v36; the extra minute is not shown to pay; v37 is not used.
- 25 tasks in common, 6 only each: the minute changes which tasks are solved, not how many. 9 resolved sessions ran past 360 s, about as many as the 6 tasks v37 lost.
- Time: projection of 120 tasks 12.73 hours at bench speed, 10.82 hours scaled to the scorer's 33.6 tokens per second; the most of any config checked, with little margin under 12.

## Bench check `v42v` of 2026-11-27: `v42-c32-cap70-rb-lean`

Written 2026-11-27 12:57 UTC. Rule written before the pod: `.docs/sdd/2026-11-27-v42val/rule.md` (lane timing amended before the lanes started). The same 73 tasks in thirds, six in flight at 27.5 tokens per second per stream. Healthy: 73 of 73 sessions, no model error. Cost 5.02 dollars of a 6-dollar ceiling (the pod landed in a slower data center; setup took 49 minutes).

| Arm | Resolved of 73 | No patch | Mean seconds | p90 | At the 7-minute cap | At 32 calls | Projection, scaled to 33.6 tok/s |
|---|---|---|---|---|---|---|---|
| `v42-c32-cap70-rb-lean` (zip b68e86e9) | 32 (11, 10, 11) | 8 | 307 | 430 | 17 | 14 | 10.18 h |
| `v37-c32-cap70-rb` (v37v), for reference | 31 | 9 | 319 | 424 | 15 | 11 | 10.82 h |

- By the rule: healthy, 27 to 35, and the projection 0.64 hours under v37's: put to the owner as the same count with less time risk, to replace v37 on the 11-28 slot.
- 27 tasks in common, 5 only v42, 4 only v37. The first command wrote `/tmp/st` in 32 of 73 sessions; edit scripts 180, 12 percent with a count other than 1.

## Kaggle run `e4b-v26-rb-plain20` of 2026-11-28

Rule `.docs/sdd/2026-11-28-e4b-rb/rule.md`, written before the push. Kernel devobot-eval, the 20 E4B tasks of `results/bench/e4b-plain20.txt`, concurrency 1; 1.49 quota-hours.

- `e4b-v26-rb` (zip 04dadb90, `e4b-v26` plus the "Fix patterns" section): 1 of 20 against 3 for `e4b-v26` on the same tasks (2 only `e4b-v26`, 0 only rb). Healthy; 0 sessions with 5 or more cut thoughts; 18 of 20 end with a changed source file; mean session 108 s and 10.9 calls (78.5 s and 12.3); projection 4.33 h. Every line passes; the difference of 2 on 20 tasks is not separated.

## Kaggle run `e4b-v43-plain20` of 2026-11-30

Rule `.docs/sdd/2026-11-30-e4b-v43/rule.md` (Result).

- `e4b-v43` (zip eb679680, `v43-v30-c32-cap70` with the E4B model and top_k 64): 1 of 20 (pynetbox-128) against 3 for `e4b-v26` and 1 for `e4b-v26-rb` on the same tasks. Healthy; 0 sessions with 5 or more cut thoughts; 17 of 20 end with a changed source file; mean session 110.5 s and 15.2 calls; projection 4.89 h. Every line passes by its letter.
- 13 of the 17 patches delete most of the file they touch (removed lines 100 or more and over three times the added), against 1 for `e4b-v26` and 5 for `e4b-v26-rb`; write_file 51 calls in 15 sessions against 6 in 2 and 13 in 5. The same count on the 31B is 0 in five plain40 runs. more-itertools-903 is lost to a wiped `recipes.py`.
