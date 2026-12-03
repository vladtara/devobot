# pub2-cap39

The public config (`candidates/bench-pubbf-cap39`) with one change: edits go through the checked script, and the edit tool is off. Written 2026-11-19, before any run. Nothing has run and nothing is armed.

It replaces the first form of the same day (`pub2-cap36`: cap 3.6 minutes, temperature 0.3, `top_k` 100, five tools, a pipefail sentence), which the owner changed back to the public values so that one change is left.

## Changes from `bench-pubbf-cap39`

1. `agent.yaml`: `edit_file` is removed from the tool list (seven tools remain, the two graph tools among them, as in the public config).
2. `prompts/system.md`, section 2: "using `edit_file` or `write_file`" is replaced by the script of arm F: old and new lines go through quoted heredocs, the script counts the places that hold the old text and replaces only when the count is 1. `write_file` stays for new files.

Everything else is the public config as run on 2026-11-19: 28 calls, 3.9 minutes, 80 turns, 240 s per command, temperature 0.2, `top_p` 0.95, thinking 4,096 with thoughts kept, 8,192 output tokens, the same prompt.

Not carried over from the first form, with the reason: the pipefail sentence (the public config piped 1 of 129 test commands, so it has nothing to act on) and the removal of the graph tools (they are part of the measured config and were never called).

## Mechanism

On the public config a lost edit call costs a call, and calls are its limit: in its runs of 2026-11-19 the edit tool had 17 and 31 identical repeats of a rejected call, and 7 and 9 sessions ended at the call limit. On our config the script applied at once in 117 of 127 uses, with 2 repeats, and the count stayed level (26 against 27.3).

## Reading

Control: the public config's runs on the 73 tasks, 30 (3.9 minutes) and 30 (6.0 minutes, 33 calls); only the first has the same limits, so a second draw of `bench-pubbf-cap39` runs beside this config. Adopted at 5 or more above the control mean, dropped at 5 or more below, between: not separated.

Measures that should move: identical repeats of an edit call (17 in the control at these limits), sessions at the call limit (7), edit scripts that print a count other than 1.

Kill: more than a quarter of the edit scripts print a count other than 1; or sessions with no source change rise by 5 or more of 73.

Board, for scale: this public config at 3.9 minutes scored 6 of 58 on 2026-11-19 (ref 58531125), at 7 minutes 8; our six entries 6 to 9.
