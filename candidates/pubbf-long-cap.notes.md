# The public reference config at a longer cap (6.0, 5.5 or 5.0 minutes)

Written 2026-11-19 08:50 UTC, before the score of ref 58531125 (the same config at 3.9 minutes) is known. The owner asked for a longer cap on 2026-11-19 and decides the entry after that score.

## What is prepared

- `candidates/pubbf-cap60`, `pubbf-cap55`, `pubbf-cap50`: `candidates/bench-pubbf-cap39` with `max_time_minutes` 6.0, 5.5, 5.0 and the two prompt lines that state the cap changed to match. Nothing else differs.
- Zips, each named `submission.zip`: `results/submissions/pubbf-cap60/` (sha256 94ea43e8), `pubbf-cap55/` (746af3c7), `pubbf-cap50/` (679bbb4e). The packer refuses 6.0 and 5.5 on its worst case (13.8 h and 12.8 h if every task runs to the cap); those two zips were built with `pack.zip_submission`. 5.0 passes with a warning (11.8 h).

## Why

Sessions are limited by model output per task: on the bench 36 of 72 sessions of this config are cut at 3.9 minutes after about 14 of their 28 calls, and resolved tasks grow with time up to the cap (`.docs/research/2026-11-18-win/time-curve.md`). One change against tonight's entry, so the pair can be read.

## Which cap (fixed now)

D is the time from sending ref 58531125 to the first sight of its score, in hours. The 7-minute entry of this config (ref 58253891) took 12.85 h the same way and was scored, so queue and validation took at least 0.85 h of it.

- Estimate for a cap c: E(c) = D + (c - 3.9) / 3.1 x (12.85 - D); run-time estimate G(c) = E(c) - 0.85.
- The entry takes the largest of 6.0, 5.5, 5.0 with G(c) at most 11.25 h (45 minutes under the limit). If none qualifies, or ref 58531125 ends in an error, no longer cap is entered.
- What it risks: a run over 12 hours scores nothing.

## How its score is read (fixed now)

S39 is the score of ref 58531125 in tasks of 58; the 7-minute entry scored 8.

| Result | Reading |
|---|---|
| 4 or more above S39 and above 8 | Time per task is a lever on the scorer; the longer cap becomes the base of later configs |
| Within 3 of S39 | Not separated by one entry each; time alone is not shown to help; no further cap entries |
| 4 or more below S39 | Not explained by the cap; read the run time |
| No score, run time exceeded | The cap was too long; the estimate above is wrong and is corrected before any further cap entry |

## Amendment, 2026-11-19 12:21 UTC (written while ref 58531125 is still pending, its score unknown)

Ref 58531125 is still pending 12.2 hours after it was sent. Its run cannot have taken more than 9.6 hours (120 x (3.9 min + 45 s) + 20 min), so the rest is the scorer's queue, as on 11-16 (16.0 h) and 11-18 (about 15 h). D therefore measures the queue, not the run, and the rule above cannot clear any cap: at D of 12.2 or more G(5.0) is above 11.25 h.

What replaces D, from numbers that do not depend on the queue:

- The 7-minute entry of this config scored after 12.85 h, so its run took at most 12.0 h: at most 5.08 minutes of mean session time (120 x (m + 45 s) + 20 min = 12.0 h).
- A shorter cap can only shorten sessions. Upper bounds on the run: 5.0 minutes 11.83 h (every session at the cap); 5.5 and 6.0 minutes 12.0 h (no session shortened). Likely values, with the sessions above the new cap cut to it: about 10.4 h, 11.0 h and 11.3 h.
- Only 5.0 has an upper bound under the 12-hour limit. 5.5 and 6.0 have no margin that can be shown.

Amended rule: if a longer cap is entered, it is 5.0 minutes (`results/submissions/pubbf-cap50`). 5.5 and 6.0 are not entered without a measured run time. The reading table above is unchanged.
