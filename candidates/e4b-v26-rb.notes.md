# e4b-v26-rb: the E4B config plus the runbook

Built 2026-11-26 on the owner's word ("пропоную зібрати e4b конфіг з ранбуком"), for the small-model bonus. Notes written before any run.

## The change

One prompt section, "# Fix patterns" (381 words, ten rules), copied byte for byte from `candidates/v30-v21-rb/prompts/system.md` and placed before "# Issue". `diff -r` against `candidates/e4b-v26` shows only that block. Everything else is `e4b-v26`:

- model `gemma-4-e4b-it-qat-w4a16-ct`; 5 tools (`run_command`, `read_file`, `write_file`, `get_status`, `submit_patch`);
- 32 tool calls, 8.0 minutes, 80 turns, command timeout 240 s;
- temperature 0.2, top_p 0.95, top_k 64, 8,192 output tokens, thinking 4,096 with thoughts on;
- the v23 prompt with the status line, the edit script and reads of at most 60 lines (the 100-line change of v29 is not taken: one change only).

Zip `results/bench/e4b-v26-rb.submission.zip`, sha256 04dadb90adf1881c2fdcde521b0f1ac6cdc5bf9ccb7f4618d83561b67fe493e4, written with `pack.zip_submission`: the packer's only PROBLEM is the every-task-at-the-cap line (17.8 h), as for its parent. Brace groups: `{problem_description}` and `{hints?}` only. `tests/test_pack_checks.py`: 151 passed.

## What the records say for it

- On the 31B, bench b30: the runbook config 34 of 73 against 27 for its parent (8 against 1) and 30 for the unchanged base (+4, not separated). One draw.
- `e4b-v26-plain20`: sessions are short (mean 81 s and 12.3 calls of 480 s and 32), so the checks the runbook asks for before `submit_patch` fit the budget.

## What the records say against it

- The runbook was never run on E4B. `e4b-v26` solved 3 of 20 where the 31B solves about 12.3 of 20 on the same tasks.
- On the 31B, behaviour rules are followed in about a third of sessions; on E4B this is not measured.
- A longer prompt (about 500 tokens) on a smaller model.
- 20 tasks at 3 solved cannot separate a change of one or two.

## Measures

Against `e4b-v26-plain20` on the same 20 tasks (`results/bench/e4b-plain20.txt`): resolved, sessions with a source edit, patches on two or more source files, mean session seconds and calls, cut thoughts, repeated calls.

## Lines for a Kaggle run (not armed; the owner decides the run and the slot)

As `.docs/sdd/2026-11-23-e4b-v26/rule.md`: a model error or a session with no tool call; 5 or more of 20 sessions with 5 or more cut thoughts or a call repeated 10 times; 5 or fewer sessions ending with a changed source file; a projection above 10.5 h. Any of these: not sent.
