# bench-merge

One change from `candidates/v3-cap39`: `prompts/system.md`, step 2, two sentences appended after "...not with read_file.": "Put every read you already know you need into one command, separated by semicolons, for example git grep -nF 'name' DIR | head -n 10; sed -n '40,99p' FILE1; sed -n '1,60p' FILE2. Never spend a step on one read when you can already name a second." Source: `.docs/research/2026-11-18-win/more-options.md`, option 8.

Mechanism: in three recorded runs 46 to 48 percent of model calls are a read-only turn that follows a read-only turn, 32 to 41 percent of session time (about 60 s per session). Each such turn pays for its own thought. Several reads in one command pay for one. The rule "Make one tool call per step" is unchanged; the merging happens inside the command.

Measure that should move: read-only turns that follow a read-only turn, as a share of model calls (control 46 to 48 percent); seconds to the first edit request (control median about 71 s in resolved sessions, 90 s in failed patches).

Kill: the share of read-after-read turns does not fall by at least a quarter (the rule is not followed); or more sessions end at the prompt-size compaction than in the control by 10 or more of 73 (longer tool results fill the history).
