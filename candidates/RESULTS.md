# Candidate runs

Every Kaggle dev run of a candidate config, one row per run. All runs: Gemma 4 31B, official harness, 4x L4, concurrency 1, one sample per task. Resolve counts on 6 or 12 tasks are leads, not rates: `rich_4077` alone has flipped between runs of the same config. Trace metrics come from `tools/report.py`; full comparisons are in each run's `compare.md` under `results/kaggle/<label>/output/` (not tracked).

Task sets: `smoke6` is `data/dev_smoke6.txt` (six rich tasks). `dev40` is `data/dev40.txt` (20 fastapi, 20 rich). `mech12` is `data/dev_mech12.txt` (six tasks v0 resolved in `31b-v0-base1` and six of its near misses; six fastapi, six rich).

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

## Readings so far

- A larger thinking budget goes with fewer malformed tool calls across runs (512: 41 malformed edit calls; 1,024: 32; 2,048: 5; 4,096: 0). Resolved tasks on mech12 were 8, 9 and 7 at 1,024, 2,048 and 4,096, so 2,048 is the setting carried forward. The traces do not show a cut thought directly followed by a malformed call (0 of 46 cut steps), so why this holds is a hypothesis.
- Temperature does not fix the repeat loop: 0.6 loops as much as 0.2, and 1.0 adds token-level slips.
- Across four runs of v2 variants on mech12, 10 of the 12 tasks resolved at least once; single runs resolved 7 to 9, against 6 for v0.
- The model copies literal commands and ignores descriptive rules.
- For v0 the time cap was not the limit: nothing resolved after 4.5 minutes. For v2 it is: resolved tasks end as late as 258 s of 270 and one resolved at the cut.
- The largest failure class is behaviour the issue text does not state, which no procedure change reaches.

## Leaderboard runs

Public scores, one row per scored run. One submission per day is allowed (`max_daily_submissions` 1). Repeats of one config are pooled by their mean (ADR-010).

| Sent (UTC) | Ref | Config | Public score | Note |
|---|---|---|---|---|
| 2026-11-10 13:47 | 58203007 | E4B v0 (`submission-e4b/`): single agent, six tools, 30 calls, 4.25 min cap | 0.03 | Finished before 21:03 UTC, at most 7.3 hours after it was sent. |
