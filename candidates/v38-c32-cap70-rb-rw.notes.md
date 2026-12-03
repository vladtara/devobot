# v38-c32-cap70-rb-rw: v37-c32-cap70-rb with the rewrite helper, on the owner's word

Built 2026-11-27 on the owner's word ("давай додамо до v37-c32-cap70-rb rewrite"). The parent `v37-c32-cap70-rb` (zip f15bac2c) has the bench check `v37v` behind it and is armed for the 11-28 slot (starter pid 1812853), so it is untouched and the change is a new config. Notes written before any run. Not armed.

## The changes

The helper of `v24-cap80-c32`, moved over unchanged. Nothing else differs from the parent.

1. `agent.yaml`: a sixth tool, `agent_tool` with `rewrite.yaml`. The file is now byte-equal to the one of `v24-cap80-c32`.
2. `rewrite.yaml` and `prompts/rewrite.md`: copied from `v24-cap80-c32`, byte-equal. The helper is a second agent with the same model and sampling, the tool `run_command` only, and at most six tool calls by its own prompt.
3. `prompts/system.md`: the step "5. Rewrite helper", word for word from `v24-cap80-c32`, placed after Verify; Finish becomes step 6.

Kept as in the parent: 32 calls, 7.0 minutes, the status script and its thresholds, the edit command, the fix patterns, temperature 0.2, top_p 0.95, max_output_tokens 8,192, thinking 4,096, 80 turns, 240 s per command.

Zip `results/bench/v38-c32-cap70-rb-rw.submission.zip`, sha256 2cd13c7ba8ba552ee5414dfa28f4d817c06ecf54736e11e18f875f6be7e24ba9, six files. The packer's only PROBLEM is the every-task-at-the-cap line for the 7.0-minute cap (15.8 h against the 12 h budget), as for the parent; the zip was written with `pack.zip_submission`. Against the parent's zip `agent.yaml` and `prompts/system.md` differ and two files are added; `agent.yaml`, `rewrite.yaml`, `prompts/rewrite.md` and `configs/sampling.yaml` equal those of the `v24-cap80-c32` zip. Brace groups: `{problem_description}` and `{hints?}` in `system.md`, `{problem_description}` in `rewrite.md`. `tests/test_pack_checks.py`: 151 passed.

Tokens, tokenizer of the 31B serving bundle: system prompt without the issue 3,079 (parent 2,943, so 136 more); helper prompt 545. The tool declaration adds 90 tokens to every model call: the first-call prompt of `v24-cap80` is 226 tokens above that of `v22-cap80` on each of the 40 `plain40` tasks, and the prompt text accounts for 136. Every call of the coder so carries 226 tokens more than the parent's.

## Time

- Worst case, every task at the cap: 15.8 h, as for the parent.
- The parent's bench check `v37v`: mean session 319 s, projection for 120 tasks 10.82 h at the scorer's speed (12.73 h at bench speed), the highest of any config checked.
- The helper adds time only when it is called. In the one recorded session with a call it ran 219 s (from 182 s to 401 s of the session).
- No run of this zip measures its time.

## What the records say for it

- `v24-cap80-c32` (this helper with the `v21-cap50` prompt, 32 calls, 8.0 minutes) read 10 of 58 on the board, our best entry. One draw moves by 2 to 3 tasks, so it is not separated from 8 or 9. The harness accepted the agent tool and the run finished inside 12 hours.
- Kaggle `v24-cap80-plain40` (28 calls, 8.0 minutes): 14 of 40 against 12 for `v22-cap80`, the same prompt without the helper.

## What the records say against it

- The helper was called in 1 of the 40 sessions of `v24-cap80-plain40` (`pycqa__pyflakes-698`), and there it could not act: the coder called it after its 28 tool calls were used (the first refused call is at 97 s). The `rewrite` call itself was accepted, each of the helper's 14 `run_command` calls was refused with BudgetExceeded, the helper ran until 401 s, and the session ended at the time cap with a patch of size 0. No record shows the helper working inside the budget.
- So the 14 of 40 against 12, and the 10 of 58, are not shown to come from the helper.
- The helper's calls come out of the session's 32, and it needs up to six. Called after call 26 it cannot finish; called after call 32 it uses time and changes nothing.
- The helper's commands do not begin with `sh /tmp/st;`, so the status line does not count them: after a helper call the line shows fewer calls used than the harness has counted, by up to six.
- When to call the helper is a sentence of the prompt. From the records the model follows command templates and text in tool results, not such sentences ("edit by call 12": 0 of 8).
- The parent itself: bench check 31 of 73, not separated from `v36-c32-cap60-rb` (31), `v32-v21-rb` (30) or `v21-cap50` (30); by its rule it was not to be used. Its time projection is the highest checked, and 226 more tokens in every call bring the scorer's compaction (above 14,336 tokens) a little earlier.
- Eighteen changes now separate this zip from the bench-measured `v30-v21-rb`: the parent's seventeen and the helper.

## Measures that should move

- Sessions that call `rewrite`: the count; how many of them had six or more calls left; how many of those resolved.
- `run_command` calls of the helper refused for the budget: 0.
- Tasks gained and tasks lost against the control, both counts.
- Time: projection for 120 tasks from a run of this exact zip, under 10.5 h.

## Kill line

Projection for 120 tasks above 10.5 h; or a helper call with refused commands in 2 or more sessions; or resolved 3 or more under the control on the same tasks; or mean session time more than 20 s above the control.

## Control

`v37-c32-cap70-rb`: bench check `v37v` (31 of 73, mean session 319 s) for a bench run at the same load, or its Kaggle time check of 2026-11-28 on the 40 fresh tasks for a Kaggle run.
