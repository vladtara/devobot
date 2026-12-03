# Candidate v5-k24-cap7: notes

`candidates/v5-k24-cap7/` is `candidates/v5-k28-cap7/` with `max_tool_calls` 28 changed to 24 in `eval_config.yaml` (and the number in the comment above it). Prepared 2026-11-12; not run.

It exists because the frame moved from 28 to 24 calls (`candidates/v3-k24-cap7.notes.md`). What v5 changes against v3, why, and the counters that decide it are in `candidates/v5-k28-cap7.notes.md` and apply unchanged, with `v3-k24-cap7` as the base arm in the same dev_mech12 session.

## Amended 2026-11-12, before any run

The base arm is the same 12 tasks in the 40-task run of `v3-k24-cap7` (run 1 of 11-14), which is another kernel session. Counts are compared as they are; seconds are scaled by the ratio of the two sessions' output-token rates (`tools/counters.py --scale-seconds`). The rules as the tool applies them, with the command, are in `candidates/v5-k24-cap7.rules.json`. "Lower" is read as lower by at least one attempt and by at least 0.1 s; "no more sessions that submit an empty patch or never submit" is read as two rules, one for each.
