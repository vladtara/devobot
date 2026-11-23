# `e4b-v26` on the 11-26 slot (owner's word)

Written 2026-11-23, before arming and before its Kaggle run (`.docs/sdd/2026-11-23-e4b-v26/rule.md`). If that run fails a line, the starter is stopped and the owner decides.

## What is entered

- Zip `results/submissions/e4b-v26/submission.zip`, sha256 002061c690cb57c3a22ff0e6e7644665c180487c5cc519a66b13f8d0f78a2111, the bytes of `results/bench/e4b-v26.submission.zip`. Config notes: `candidates/e4b-v26.notes.md`.

## When it is sent

`results/submissions/start-1126.sh`: waits for 2026-11-26 00:00:03 UTC, then `submit_when_clear.py --after-message` with the description of `v24-cap80-c32`, `--on-error submit` (an error of the 31B entry says nothing about the E4B one). Kaggle holds one pending entry per team, so it goes when `v24-cap80-c32` has a score. If `v24-cap80-c32` is never sent, this watcher waits up to 72 hours; the owner decides.

## How the score is read (fixed now)

References: our E4B entries 2, 0, 1 of 58; public E4B recipes at 8 minutes 5; small-model board top 7 (data 2026-11-21). One draw moves by 2 to 3 tasks with no change.

| Result | Reading | What follows |
|---|---|---|
| An error, or no score after a run over 12 hours | E4B at 8.0 minutes and 32 calls does not fit | No E4B entry at this cap again |
| 7 or more of 58 | At the small-board top | The E4B final; a second draw if a slot is free |
| 5 or 6 | At the public recipe level | E4B final candidate; one E4B change next |
| 3 or 4 | Above our old E4B entries | Recorded; the owner decides on a second E4B slot |
| 0 to 2 | Our old E4B level | The 8-minute family does not carry to E4B; the owner decides the bonus track |
