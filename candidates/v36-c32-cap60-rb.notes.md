# v36-c32-cap60-rb: v35-v21-rb at 32 calls and 6.0 minutes, on the owner's word

Built 2026-11-26 on the owner's word ("тоді давай зробимо так": calls 32, cap 6 minutes, temperature 0.2, thinking 4096, max out 8,192, 5 tools), after this session's reading of the risks of a first set (32 calls, 7 minutes, max out 14,000). Parent `v35-v21-rb` (zip cf00f846), which is untouched. Notes written before any run. Not armed.

## The changes

Two limits, and the numbers of the prompt that name them. Nothing else differs from the parent.

1. `eval_config.yaml`: `max_tool_calls` 28 to 32, `max_time_minutes` 5.0 to 6.0.
2. `prompts/system.md`, five lines:
   - the status line reads "call C of 32; used T of 360 seconds";
   - the two late messages come from call 26 or 260 seconds (they came from call 22 or 200 seconds), which keeps the same room before the end: 6 calls and 100 seconds;
   - "calls after 28 are refused" becomes "calls after 32 are refused";
   - the budget heading and its first line say 32 tool calls and 6 minutes.

Kept as in the parent: the push at 120 seconds and at call 12, "by your 12th tool call" and "after your 20th tool call" in the budget section (the earlier 32-call configs `v24-cap80-c32` and `v30-v26-rb` keep them too), temperature 0.2, top_p 0.95, max_output_tokens 8,192, thinking 4,096, 80 turns, 240 s per command, 5 tools.

Zip `results/bench/v36-c32-cap60-rb.submission.zip`, sha256 536be2a459be19caa0e34139cd8b3b30a6eb4226e542330818b3ac6820bde600. The packer's only PROBLEM is the every-task-at-the-cap line for the 6.0-minute cap (13.8 h against the 12 h budget); the cap is the owner's decision, so the zip was written with `pack.zip_submission`. Against the parent's zip only `eval_config.yaml` and `prompts/system.md` differ. Brace groups: `{problem_description}` and `{hints?}` only. `tests/test_pack_checks.py`: 151 passed.

Tokens, tokenizer of the 31B serving bundle: prompt without the issue 2,943; status script 483; edit command 279.

## Time

- Worst case, every task at the cap: (120 x (360 + 45) + 1,200) / 3,600 = 13.8 h, above the 12-hour limit. The run fits only if tasks finish early.
- Projection for 120 tasks from the four 8-minute `plain40` runs on Kaggle hardware, each session cut at 6.0 minutes: 8.79 to 10.25 h at 28 calls; 9.17 to 10.62 h at 32 calls (every session at the call limit uses four more calls at its own pace); 9.90 to 11.28 h with 28 s more typing per session for this prompt (an estimate, not a run). The top of each range is `v23-cap80`, the run with the status line.
- The other way: three 8-minute entries finished and were scored (`v22-cap80-t10`, `pub-bf-cap80`, `v26-cap80-t02-th2048`); `v24-cap80-c32` (32 calls, 8.0 minutes, thinking 4,096) is pending, score about 2026-11-27 07:00 UTC.
- No run of this zip measures its time.

## What the records say for it

- Cap: of the 49 resolved sessions of the four `plain40` runs, 38 have their final patch in place by 5 minutes, 42 by 6, 48 by 7.
- Calls: of the 29 sessions with no source edit, 28 ended at 28 calls, and in 16 the first edit command came on call 29 or later and was refused.
- Max out stays 8,192: no call reached it (largest completion 5,393 tokens over three bench runs, 0 truncated calls in four Kaggle runs).
- Checked here without a model: the status script under dash gives the expected line at call 1, call 12, call 25 and 26 without an edit, 255 and 262 seconds with an edit, 262 seconds without one; exit status 0, nothing on stderr; the edit command applies the edit and lists the test file.

## What the records say against it

- The time above: over the 10.5 h line in the projection built on the status-line run, with nothing measured for this zip.
- On the board the three 8-minute entries read 8, 8, 8 against 9 for the 5.0-minute `v21-cap50`; the 32-call entry `v26-cap80-t02-th2048` read 8. One draw each, different configs.
- The thresholds 26 and 260 are new numbers with no run.
- Compaction is set by the scorer above 14,336 tokens; four more calls and a longer session mean more of it (39 compactions in 40 sessions on `v23-cap80-plain40`).
- Everything listed against `v35-v21-rb` stands. Seventeen changes now separate this zip from the bench-measured `v30-v21-rb`: its fifteen, and the two limits.

## Measures that should move

- Time first: projection for 120 tasks from a run of this exact zip on 40 tasks, under 10.5 h.
- Edit commands refused after the call limit: 0 or 1 of 40.
- Sessions with no applied source edit, and sessions that end with an edit and no test after it: under the control's.
- Tasks gained and tasks lost against the control, both counts.

## Kill line

Projection for 120 tasks above 10.5 h; or `/tmp/st` created in fewer than 30 of 40 sessions; or edits applied at once under 85 percent; or resolved 3 or more of 40 under the control.

## Control

`v35-v21-rb` in the same session.
