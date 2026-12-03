# `v26-cap80` on the 11-24 slot (owner's word)

**Superseded 2026-11-23 08:44 UTC on the owner's word: the slot goes to `v26-cap80-t02` (this zip at temperature 0.2), read by `candidates/v26-cap80-t02-entry.notes.md`. This zip was not sent.**

Written 2026-11-22 21:57 UTC, before arming and before the scores of ref 58700086 (`v22-cap80-t10`) and of the 11-23 entry are known.

## What is entered

- Zip `results/submissions/v26-cap80/submission.zip`, sha256 b6cdb3e4fb59139ef04668ec20b69a80907618984d0eb59d5725290317be24ca, the bytes of `results/bench/v26-cap80.submission.zip`.
- `v23-cap80` with 32 tool calls in place of 28. `diff -r` of the two zips shows three lines: `max_tool_calls` 32 and the two budget sentences of the prompt. Config notes: `candidates/v26-cap80.notes.md`.

## Why it takes the slot

The owner's word of 2026-11-22 ("Варіант 1: давай потестим на дошці"), given after the recount of the 28-call losses on the four `plain40` runs:

- 17 tasks were lost with a rejected call; 12 of them were never solved by any run.
- In `v23-cap80-plain40` only 3 such losses sit on tasks that other runs solve (babel-1196, pynetbox-138, mpmath-777).
- On babel-1196 the rejected call 29 held the one-line edit that the outside note's replay found to pass 42 of 42.
- Ceiling about 3 of 40, not a forecast.

It goes to the board without the Kaggle `plain40` run that `.docs/sdd/2026-11-28-v26/rule.md` planned for after 11-28. That rule's first line (a projection above 10.5 h is not a board entry) is set aside by the owner's word.

## Time, stated before sending

- Estimate about 10.6 h on 120 tasks (four more calls, about 16 s per task, from the 16 `v23-cap80` sessions at the limit), against 10.09 h for `v23-cap80`. The estimate is crude, and no run of this zip measures it.
- A run over 12 hours scores nothing and costs the slot.
- If the 11-23 entry ends in an error, the watcher stops and nothing is sent, since this config is longer.

## When it is sent

`results/submissions/start-1124.sh`:

- Waits for 2026-11-24 00:00:03 UTC.
- Waits for the 11-23 rule's choice in `watch-1123.log`.
- Runs `submit_when_clear.py` with `--after-message` set to the 11-23 entry's description.
- Kaggle holds one pending entry per team, so v26 goes when the 11-23 entry has a score.
- If the 11-23 rule sent nothing (an error of 58700086), nothing is sent and the owner decides.
- If the 11-23 entry itself goes out on 11-24 and scores the same UTC day, the send may meet the daily limit; check the log then.

## How the score is read (fixed now)

References on the board: `v21-cap50` 9 of 58; `v22-cap80-t10` pending; the 11-23 entry (`v23-cap80` or `pub-bf-cap80` by the rule). One draw moves by 2 to 3 tasks with no change.

| Result | Reading | What follows |
|---|---|---|
| An error, or no score after a run over 12 hours | 32 calls at 8.0 minutes do not fit the hidden tasks | No entry with 32 calls at 8.0 minutes again; the family stays at 28 |
| 12 or more of 58 | Above every entry of ours by more than one draw explains | Candidate for the final; a second draw |
| 11-23 was `v23-cap80`: 3 or more above it | More than the ceiling (about 3 of 40, about 4 of 58) explains on its own | The base for the remaining slots; a second draw before the finals |
| 11-23 was `v23-cap80`: within 2 of it | Not separated on one draw | Recorded; `v23-cap80` and `v26-cap80` are read as one family by mean |
| 11-23 was `v23-cap80`: 3 or more below it | Inside two draws; not read as harm on one entry | Recorded |
| 11-23 was `pub-bf-cap80` | Compared with `v22-cap80-t10`, it mixes the `v23` additions and 32 calls; one draw cannot separate them | Recorded; the owner decides |
