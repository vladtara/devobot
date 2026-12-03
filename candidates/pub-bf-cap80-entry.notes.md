# `pub-bf-cap80` on the 11-23 slot, only if ref 58700086 scores 8 or less (owner's rule)

Written 2026-11-22 10:27 UTC, before arming and before the score of `v22-cap80-t10` (ref 58700086) is known.

## The rule

Owner's word of 2026-11-22 ("так"): the 11-23 slot goes to `v23-cap80` if `v22-cap80-t10` scores 9 or more of 58, and to the public config unchanged at 8 minutes if it scores 8 or less. If that entry ends in an error or with no score, nothing is sent automatically and the owner decides. The starter `results/submissions/start-1123.sh` applies it through `results/submissions/decide-1123.py`.

## What is entered in that case

- Zip `results/submissions/pub-bf-cap80/submission.zip`, sha256 510deccfa91c9e1b59e67a10dc0fbc294b19aac466e7c2301433b5630360a350, written with `pack.zip_submission` from `candidates/pub-bf`. Its four members carry the public sha256 values listed in `candidates/pub-bf.notes.md` (checked 10:26 UTC): nine tools, 28 calls, 8 minutes, 80 turns, temperature 0.2.
- It has never been sent by us unchanged. Our three entries of this family changed it: 8 tools and 3.9 minutes (6, 6), 8 tools and 7 minutes (8).

## Why

The board recount of 2026-11-22: teams with 10 to 19 entries have a median best of 11; ours is 9 at our mean of 7.4. Outside draws of this exact file set at 8 minutes average about 10 (census notebook: 10 draws, 11, 9, 11, 10, 11, 8, 11, 9, 10, 10; the plan counts 16 draws, mean 9.94). If our 8-minute hybrid scores 8 or less, this entry tells whether the gap is in our configs or in something about our entries.

## How the score is read (fixed now)

| Result | Reading | What follows |
|---|---|---|
| 9 or more of 58 | Our entries reproduce the outside level; the gap is in our configs | The next slots go to the higher of this config and our 8-minute family |
| 8 | At the lowest outside draw; not separated from either reading | Recorded; the owner decides |
| 7 or less | Below every one of the 10 outside draws in the census | Something in our entries differs from the field's; look there before any new config |
| An error, or no score after a run over 12 hours | One outside report of these limits ran over the time (`one-bundle-three-outcomes-0-24-0-17-no-score`) | Recorded; no further 8-minute entry before the cause is read |
