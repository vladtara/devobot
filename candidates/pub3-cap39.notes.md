# pub3-cap39

Option 23 of the plan (the owner's idea): `pub2-cap39` with one change, reads go through one command template and the `read_file` tool is off. Written 2026-11-20 19:42 UTC, before any run. Nothing has run and nothing is armed.

## Changes from `pub2-cap39`

1. `agent.yaml`: `read_file` is removed from the tool list (six tools remain).
2. `prompts/system.md`, section 1: the sentence that names `read_file` is replaced by a one-line `run_command` form that takes several `FILE:START:END` ranges and prints each under its file name with line numbers, and by a sentence that asks for every known range in one command.

Everything else is `pub2-cap39`: 28 calls, 3.9 minutes, 80 turns, 240 s per command, temperature 0.2, thinking 4,096, the checked edit script.

## A limit found while building it

The harness cuts the output of `run_command` at 5,000 characters; `read_file` returns up to 10,000 characters or 150 lines. So this form cannot read more per call than the tool it replaces. In the base's bench run (`cap-P39a`, `cap-P39b`, transcripts as they stood at the last call): 264 `read_file` results, median 1,849 characters, 39 (15 percent) above 5,000; 163 of them sit in runs of two or more reads in a row (65 runs), so at most about 98 calls of 751 could merge if the model knew the second range in advance. The prompt therefore asks for about 100 lines per command.

## Reading

Base on the board: `pub2-cap39` 6 of 58 (ref 58584250); its control with the edit tool 6 (ref 58531125). Expected size: 0 to 1 task, which one draw cannot show.

Measures: calls before the first source edit, share of read commands that follow a read command, ranges per read command, read commands whose output reached the 5,000-character cut, sessions at the call limit, compaction calls.

Kill (plan, section 4): sessions with no source edit rise by 5 or more of 73 against the base; or compaction calls rise by 10 or more with no fall in calls before the first edit. Added here: more than a quarter of read commands reach the cut.
