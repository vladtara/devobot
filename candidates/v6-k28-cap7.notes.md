# Candidate v6-k28-cap7: notes

`candidates/v6-k28-cap7/` is `candidates/v5-k28-cap7/` with one change: file reads go only through bounded `sed` windows. Prepared 2026-11-11; not run.

## The change, complete

- `agent.yaml`: `read_file` is removed from `tools` (five tools remain: `run_command`, `edit_file`, `write_file`, `get_status`, `submit_patch`).
- `prompts/system.md`, step 2, last sentence: "Read code with sed -n 'A,Bp' FILE in run_command, at most 60 lines at a time, not with read_file." became "Read code only with sed -n 'A,Bp' FILE in run_command, at most 60 lines at a time; never print a whole file." The prompt no longer names a tool that is not declared.

`diff -r candidates/v5-k28-cap7 candidates/v6-k28-cap7` shows only these. The same two edits apply to `candidates/v3-k28-cap7/` if v5's changes fail their check.

## Why

From the read of the v3 dev40 run (`.docs/log/traces/2026-11-11-compaction-read.md`; v3, 7-minute cap, 40 calls):

- 29 of 40 sessions had at least one context compaction, 41 in all. Each summary call takes 23.9 s on average; together they are 979 s of 10,887 s (9.0% of run time). Net of the shorter context a compaction costs about 20 s (inference from a latency fit).
- Resolved: 8 of 11 sessions with no compaction, 11 of 19 with one, 3 of 10 with two or more. Harder tasks run longer and compact more, so this is not a causal figure. A rival measured the odds of solving halved by one compaction after controlling for difficulty (2,970 runs, `.docs/research/2026-11-11-rivals/report-B-measurements.md`).
- v3's prompt already asks for `sed` windows "not with read_file". The model used `read_file` anyway: 229 calls in 34 of 40 sessions, 49 of them with no end line (cut at 150 lines, 3,847 characters on average), against 100 `sed -n` reads, 83 of which stay within 60 lines.
- Before the first compaction, `read_file` output is at least 48.5% of all tool output characters (no end line 24.7%, windows of 41 to 100 lines 15.0%, windows over 100 lines 8.8%).
- Recomputed on the same calls with every file read cut to 60 lines, 19 of the 29 compacting sessions never reach the 14,336-token threshold, and no session compacts before its first source edit (9 do in the run). With only `read_file` cut to 60 lines it is 15 of 29.

A rule in the prompt did not bound the reads, so the tool is taken away.

## What the recomputation cannot say

- It keeps the calls of a run that had `read_file`. Without it the model may read with `cat` (12 such calls on source files in the run, 1,609 characters on average; `run_command` cuts output at 5,000 characters), may need more reads to see the same code, or may call the missing tool by name, which costs a turn.
- The run had 40 calls. With 28 calls sessions are shorter and fewer compact in the first place (the first compaction comes at call 18 in the median), so the saving is smaller than the 40-call figures suggest.
- The re-read measure found no lost state after a compaction (0.66 re-reads per compaction in the five calls after it against 0.68 in the five before). The expected gain is therefore time; a gain in resolved tasks is possible and unproven.

## What decides it (written before any run)

One session on `data/dev_mech12.txt` (12 dev tasks, one sample each) against its base (`v5-k28-cap7`, or `v3-k28-cap7` with the same two edits). Twelve tasks cannot show a difference in resolved tasks, so the change is read on counters from `tools/report.py` and the traces:

1. Sessions with at least one compaction, and compactions per session, are lower than the base by at least a third.
2. Mean characters of file-read output per session before the first source edit are lower than the base.
3. Calls to a tool named `read_file` are at most 2 in the 12 sessions, and whole-file prints (`cat` of a source file without a range) are no more frequent than in the base.
4. Sessions without a source edit are no more than in the base, and mean counted calls to the first source edit are not higher by more than 2.
5. Against the change: v6 resolves two or more tasks fewer than the base on the 12. A difference of one is noise.

If 1 to 4 hold and 5 does not apply, the change is kept in the next 40-task timing run. If 3 or 4 fails, `read_file` returns and the prompt sentence is tried alone. dev_mech12 is a dev set; no held-out task is read for this.
