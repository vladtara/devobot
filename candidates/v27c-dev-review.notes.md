# v27c-dev-review

Built 2026-11-23 on the owner's word, after the bench `b27` closed the QA, developer and reviewer loop ("давай заберемо qa або об'єднаємо з dev", then "32 виклика та 7 хв"). Notes written before any run.

## The change

Parent `candidates/v26-cap80-t02-th2048` (the 11-24 board entry: 32 calls, temperature 0.2, top_k 64, thinking 2048). QA is merged into the developer: the single agent stays the root and does its own locating, edit and check, as before. Added:

- An agent_tool `review` (`review.yaml`, `prompts/review.md`): include_contents none, run_command only, at most 3 tool calls; it runs `git diff` and the command the coder names, the module's test file, and one input from the issue or docstring; replies PASS, or FAIL with one line per problem.
- Prompt step 5: after the edit passes its check, call review once with a three-line request (file and function, the input that showed the fault, the command that shows it fixed); on FAIL fix and rerun; skip review past 330 seconds.
- `max_time_minutes` 7.0; status line "of 420 seconds"; budget lines "7 minutes", the reviewer's calls included.

Against the parent only `agent.yaml`, `eval_config.yaml` and `prompts/system.md` differ, plus the two new files. Zip `results/bench/v27c-dev-review.submission.zip`, sha256 9390d8cdfca7e3e9cfb0633cd0862065b240699fb181b58109151a5c36665dde, written with `pack.zip_submission`: the packer's only PROBLEM is the every-task-at-the-cap line (15.8 h at 7.0 minutes). Brace groups in the packed prompts: only `{problem_description}` and `{hints?}`.

## Why this form

- `b27`: QA took 13.7 tool calls and about 200 of 339 s per session; the developer started again with no context and never ran in 5 sessions; 29 of 40 sessions were cut at 6 minutes. The root coder keeps its own context, so nothing is read twice, and it keeps compaction and the harness nudges, which agent_tool children do not have.
- The reviewer is the one part of the loop that costs little: 2.2 tool calls and 17 model-seconds per session in `b27`.

## What the records say about a reviewer (the case against)

- `b27`: the reviewer's first verdict was PASS in 16 sessions (11 resolved, 5 not) and FAIL in 2 (both resolved in the end, on tasks every arm solved). It passed 5 of the 7 patches that failed.
- Blind review test (2026-11-18, 172 saved patches, `.docs/sdd/2026-11-19-arms/rule.md`): a review of its own patch rescued 4 of 109 failing patches and broke 1 of 63 passing; neither go nor kill.
- Ceiling from these: about 1 task of 58. This is a count from two readings, not a forecast.

## Time, stated before any run

- Parent estimate 10.1 to 10.7 h at 8 minutes (its entry notes).
- Reviewer: about 3 model calls and one pytest run, about 35 to 50 s on the scorer per reviewed session; reviewed in most sessions with an edit: about +0.8 to +1.2 h.
- 7 minutes instead of 8 cuts 60 s from each session at the cap: about -0.3 to -0.5 h.
- Net about 10.6 to 11.6 h: likely above the 10.5 h line, below 12 h. No run measures it.

## Measures and lines

- Delivery first: review called in at least half the sessions with an edit; the request carries a command; no session error from the tool.
- Kaggle `plain40` (control `v23-cap80`, 14 of 40, 10.09 h): board only at 17 of 40 or more and a projection at 10.5 h or less; at 13 or fewer closed.
