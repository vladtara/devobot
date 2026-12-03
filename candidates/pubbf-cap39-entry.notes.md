# The public reference config at a 3.9-minute cap, entered on a free slot (controller's ruling)

Written 2026-11-18 15:40 UTC, before the entry is sent.

## What is entered

- Zip `results/bench/bench-pubbf-cap39.submission.zip`, sha256 79c15fedcc4c15d2ccdbcd6eccbe2d4fd80f2c97e86ae35375803dd6e1a44842, packed from `candidates/bench-pubbf-cap39` by `tools/pack.py`.
- It is `candidates/pub-bf-cap7` (the public Budget-Fit files: 28 tool calls, 8 tools, thinking 4,096, its own prompt; scored 8 of 58 at a 7-minute cap as ref 58253891) with the cap set to 3.9 minutes and the two prompt lines that state the cap changed to match. Nothing else differs.
- Slot: 2026-11-19 00:00:03 UTC. Starter `results/submissions/start-pubbf39.sh`.

## Why this entry takes the slot

- No entry with a gate record exists for this slot, Kaggle GPU quota is 0.21 hours until 2026-11-21, and the adapter route was closed today by its own rule. The other choices are an empty slot or a second draw of a scored zip, which the owner's ruling of 2026-11-13 does not want without a strong reason.
- It is a new large-model config, and the only one with evidence of its own from this week: on 72 pool tasks on the test bench it resolved 22 against 22 and 19 for two draws of our best config at the same cap (not separated by the rule of that run), 18 against 15 and 15 on the 48 tasks outside the first list, with more sessions handed in before the cap (39 against 27 and 22) (`candidates/RESULTS.md`, "Larger bench run").
- The bench could not separate the two configs; a leaderboard draw of this one is the missing measurement for the choice of the large-model final.

## Why it goes without gates 2, 4 and 5

Controller's ruling, not an owner's exception; the owner is told in the session's last report and can have the starter stopped before 00:00 UTC.

- Time: same session cap as `v3-cap39` and fewer calls. On the bench its 72 sessions took 197.6 s on average against 214.2 and 215.8 for our config, with the same number of sessions over 240 s (11 each) and a longest session of 348 s against 354 and 307. Our entries at a 4.0-minute cap finished inside 12 hours on the scorer every time (10.5 to 11.1 hours with the queue). So this entry should not run longer than they did.
- What it risks: the command timeout is 240 s inside a 234 s session cap, a mix the scorer has not run; a slow night with most sessions at the cap. A run over 12 hours scores nothing; the slot has no other use tonight.
- Not checked: the exact zip has not run on Kaggle hardware.

## How the score is read (fixed now)

Reference points: `v3-cap40` 9 of 58 (our best); our six large-model entries 6 to 9 (mean 7.67); `pub-bf-cap7` at 7 minutes 8. One draw moves by 2 to 3 tasks without any change.

| Score of 58 | Reading | What follows |
|---|---|---|
| 12 or more | Above every draw of ours by more than one draw explains | Candidate for the large-model final; confirmed on Kaggle validation from 2026-11-21 before the choice |
| 10 or 11 | Above our best, within what one draw can do | Candidate beside `v3-cap40`; Kaggle validation decides |
| 6 to 9 | The same as ours, as the bench said | The final stays with `v3-cap40`; this config is set aside |
| 5 or less | Worse at this cap | Set aside |
| An error, or over 12 hours | A time or config fault | Read the run time; no further entry of this config without a Kaggle timing run |
