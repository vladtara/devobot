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
| 2026-11-10 | `31b-v2think512-smoke6` | `v2-think512` | smoke6, 4.5 min | 1 of 6 | Rejected. Thoughts cut at 512 tokens are followed by malformed calls: 41 malformed edit calls, 38 identical repeats. |
| 2026-11-10 | `31b-v2-mech12` | `v2` | mech12, 4.5 min | 8 of 12 | v0 resolved 6 of these 12. All six of v0's resolved tasks kept, two near misses converted. First edit at 72 s against 111 s. Two fastapi tasks repeated a rejected `edit_file` call 12 to 14 times until the time cap. |
| 2026-11-10 | `31b-v2think2048-mech12` | `v2-think2048` (thinking 2,048, output 5,120) | mech12, 4.5 min | 9 of 12 | Adopted for the next candidate. Against `v2`: malformed edit calls 32 to 5, identical repeats 26 to 2, cut thoughts 8 to 2, mean session 183 s against 187 s. Three tasks still end at the time cap; one of them resolved from the patch in place at the cut. |

## Readings so far

- A thought cut at the thinking cap is usually followed by a malformed tool call. Budget 512 is worse than 1,024, and 2,048 is better, at no cost in session time.
- The model copies literal commands and ignores descriptive rules.
- For v0 the time cap was not the limit: nothing resolved after 4.5 minutes. For v2 it is: resolved tasks end as late as 258 s of 270 and one resolved at the cut.
- The largest failure class is behaviour the issue text does not state, which no procedure change reaches.
