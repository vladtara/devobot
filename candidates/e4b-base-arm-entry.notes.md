# Small model, base arm of the adapter entry, entered on a free slot (controller's ruling)

Written 2026-11-17 14:55 UTC, before the entry is sent.

## What is entered

- Zip `results/candidates/e1-e4b1/base/submission.zip`, sha256 c765ea050aac2a4f7ac3dc9ee01bfef9f5fa7b29b09f689a857278120a6a7fe7.
- It is the scored entry 58448030 (`e4b-t0v3` with the adapter `e4b1`, 0 of 58) without the line `adapter: e4b1` in the agent file. Every other file is byte-equal, the adapter files included: the server loads the adapter and no call uses it.
- Slot: 2026-11-18 00:00:03 UTC. Starter `results/submissions/start-e4bbase.sh`.

## Why this entry takes the slot

- The entry armed for this slot, the large model with its adapter, is held: served sessions on the organizers' server build solved 3 of 12 pool tasks with the adapter against 7 of 12 without it (ledger `.docs/sdd/2026-11-14-adapter-track/progress.md`, 2026-11-17).
- No new entry with a gate record exists and Kaggle GPU quota is 0.21 hours until 2026-11-21. The other choices were an empty slot or a second draw of a scored zip, which the owner's ruling of 2026-11-13 does not want without a strong reason.
- The notes of the adapter entry (`candidates/e4b-adapter-entry.notes.md`) already name this base arm as the entry that separates the config from the adapter on a free slot.
- It is the only score that can move the small-model track before 11-21: `e4b-t0v3` has never been scored without the adapter.

## Why it goes without gates 2, 4 and 5

Controller's ruling, not an owner's exception; the owner was told at 14:45 UTC and can stop the starter before 00:00 UTC.

- Time: entry 58448030 has the same limits (30 calls, 4.25 minutes), the same server set-up and the same files. Its run time of 10.80 to 10.88 hours fits every session waiting to its cap, so the scorer has already run this entry's worst case inside 12 hours. A session without the adapter cannot run longer than its cap either.
- What it risks: a night-to-night slowdown of more than about 10 percent with most sessions at the cap, which would pass 12 hours and score nothing. The slot has no other use tonight.
- Not checked: `e4b-t0v3` without the adapter has never run a task.

## How the score is read (fixed now)

Reference points: the old small-model entry (v0 prompt, thinking 1,024) scored 2 of 58; the adapter arm of this config scored 0 of 58; the best small-model score on the board is 7 of 58. One draw moves by about 2 tasks without any change.

| Score of 58 | Reading | What follows |
|---|---|---|
| 4 or more | The config is better than the old small-model entry, and the adapter cost at least 4 tasks on the scorer | `e4b-t0v3` is the base of the small-model track; it is a candidate for the small-model final |
| 2 or 3 | The config is no better than the old entry; the adapter arm's 0 against it still points at the adapter | The small-model config pick of 11-21 decides between this config and the old one on Kaggle runs |
| 0 or 1 | The config itself is poor on the small model; the adapter arm's 0 cannot be put on the adapter alone | The small-model track goes back to the old entry's settings; no claim about the adapter from this pair |
| An error, or over 12 hours | A time or serving fault | Read the run time; no further entry of this config without a Kaggle timing run |

No score of this entry sends another adapter to a slot: an adapter goes to a slot only after served sessions against a base control.
