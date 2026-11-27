# v37-c32-cap70-rb: v36-c32-cap60-rb at 7.0 minutes, on the owner's word

Built 2026-11-26 on the owner's word ("змінюмо Cap min 7 в v36-c32-cap60-rb"). The parent `v36-c32-cap60-rb` (zip 536be2a4) has a bench run behind it (check `v36v`, 31 of 73), so it is untouched and the change is a new config. Notes written before any run. Not armed.

## The changes

One limit, and the numbers of the prompt that name it. Nothing else differs from the parent.

1. `eval_config.yaml`: `max_time_minutes` 6.0 to 7.0.
2. `prompts/system.md`, five lines:
   - the status line reads "call C of 32; used T of 420 seconds";
   - the two late messages come from call 26 or 320 seconds (they came from call 26 or 260 seconds), which keeps the same 100 seconds before the end;
   - the budget heading and its first line say 32 tool calls and 7 minutes.

Kept as in the parent: 32 calls, the push at 120 seconds and at call 12, the late messages from call 26, "calls after 32 are refused", temperature 0.2, top_p 0.95, max_output_tokens 8,192, thinking 4,096, 80 turns, 240 s per command, 5 tools.

Zip `results/bench/v37-c32-cap70-rb.submission.zip`, sha256 f15bac2cfba6eedee1c134621b076e5538aaaa4b99defcfae928e56171b67d2a. The packer's only PROBLEM is the every-task-at-the-cap line for the 7.0-minute cap (15.8 h against the 12 h budget); the cap is the owner's decision, so the zip was written with `pack.zip_submission`. Against the parent's zip only `eval_config.yaml` and `prompts/system.md` differ. Brace groups: `{problem_description}` and `{hints?}` only. `tests/test_pack_checks.py`: 151 passed.

Tokens, tokenizer of the 31B serving bundle: prompt without the issue 2,943, the same as the parent.

## Time

- Worst case, every task at the cap: (120 x (420 + 45) + 1,200) / 3,600 = 15.8 h, above the 12-hour limit. The run fits only if tasks finish early.
- Projection for 120 tasks from the four 8-minute `plain40` runs on Kaggle hardware, each session cut at 7.0 minutes: 8.90 to 10.56 h at 28 calls; 9.41 to 11.02 h at 32 calls (every session at the call limit uses four more calls at its own pace); 10.25 to 11.79 h with 28 s more typing per session for this prompt (an estimate, not a run). The top of each range is `v23-cap80`, the run with the status line.
- From the bench check of the parent (`v36v`, 73 sessions at 6.0 minutes): 32 sessions ended with the session timeout (24 not resolved, which is the count in `candidates/RESULTS.md`, and 8 resolved). Each of them can run up to 60 s longer at 7.0 minutes: at the same share that is at most 26 s more per session, 0.88 h over 120 tasks, on top of the parent's projection of 9.78 h at the scorer's speed (11.87 h at bench speed). An upper bound, not a run. Corrected 2026-11-27: the bench check `v37v` projects 10.82 h at the scorer's speed, 0.16 h above this bound of 9.78 + 0.88 = 10.66 h. At bench speed the bound held (12.73 h measured against 11.87 + 0.88 = 12.75 h). The two checks ran at 27.1 and 28.1 tokens per second and were scaled separately, so the scaled figures do not share one scale.
- The other way: three 8-minute entries finished and were scored (`v22-cap80-t10`, `pub-bf-cap80`, `v26-cap80-t02-th2048`); `v24-cap80-c32` (32 calls, 8.0 minutes, thinking 4,096) is pending, score about 2026-11-27 07:00 UTC.
- No run of this zip measures its time.

## What the records say for it

- Cap: of the 49 resolved sessions of the four `plain40` runs, 42 have their final patch in place by 6 minutes and 48 by 7.
- Bench check of the parent: of its 32 sessions at the timeout, 12 held a patch and were not resolved, 12 held no patch, 8 were resolved from the working tree. These are the sessions a longer cap reaches.
- Checked here without a model: the status script under dash gives the expected line at call 1, at 130 seconds, at call 12, at 265 and 315 seconds with an edit (ok), at 322 seconds with and without an edit, at call 25 and 26 without an edit and call 26 with one; exit status 0, nothing on stderr.

## What the records say against it

- The time above: over the 10.5 h line at the top of every projection, with nothing measured for this zip.
- The bench check of the parent read 31 of 73, not separated from `v32-v21-rb` (30) or `v30-v21-rb` (34) on the same tasks; its sessions were 52 s longer on average than v32's.
- On the board the three 8-minute entries read 8, 8, 8 against 9 for the 5.0-minute `v21-cap50`. One draw each, different configs.
- The threshold 320 is a new number with no run.
- Compaction is set by the scorer above 14,336 tokens; a longer session means more of it.
- Everything listed against `v36-c32-cap60-rb` and `v35-v21-rb` stands. The same seventeen changes separate this zip from the bench-measured `v30-v21-rb`, with the cap at 7.0 minutes in place of 6.0.

## Measures that should move

- Time first: projection for 120 tasks from a run of this exact zip, under 10.5 h.
- Sessions that end at the timeout with a patch and not resolved, and with no patch: under the control's 12 and 12 of 73.
- Tasks gained and tasks lost against the control, both counts.

## Kill line

Projection for 120 tasks above 10.5 h; or `/tmp/st` created in fewer than 90 percent of sessions; or edits applied at once under 85 percent; or resolved 3 or more under the control on the same tasks.

## Control

`v36-c32-cap60-rb`: bench check `v36v` (31 of 73, mean session 302 s) for a bench run at the same load, or the same Kaggle session for a timing run.
