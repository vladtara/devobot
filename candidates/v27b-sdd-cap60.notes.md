# v27b-sdd-cap60

`candidates/v27-sdd-cap80` changed in two ways on the owner's word of 2026-11-23 ("збирай, давай зменшимо до 6 хв"); notes written before any run.

## The changes

- Structure: the QA engineer works once, first; then the developer and the reviewer run in a LoopAgent of two rounds. `fix_flow.yaml` (SequentialAgent: `qa`, `fix_loop`) is the agent_tool of the lead; `fix_loop.yaml` (LoopAgent, max_iterations 2) holds `dev` and `review`. Prompts changed to match: QA has no round 2 and no reviewer section; in round 2 the developer fixes what the reviewer names and runs the check, the reviewer's failing inputs and the test file.
- Time: `max_time_minutes` 6.0; the prompts say 6 minutes and the status line says 360 seconds.

Calls (32), sampling (T 0.2, top_k 64, thinking 4096) and tools are those of `v27-sdd-cap80`. Zip `results/bench/v27b-sdd-cap60.submission.zip`, sha256 7376de7aba9ac7c2e3bcb691cb39512cc0b6dde85db634fc6678f449547d9314. The packer's PROBLEM is the every-task-at-the-cap line (13.8 h at 6.0 minutes); the zip was written with `pack.zip_submission`. Its placeholder warnings are the output_key reports, which the smoke showed are filled from state (request_0029 of `v27-sdd-smoke3`).

## Why

- `v27-sdd-smoke3` passed its four delivery lines, but in slack-sdk-1262 QA ignored the reviewer's PASS in round 2 and reopened the analysis until the 8-minute cap. With QA once, a PASS can only meet the developer, who answered DONE to it in 2 of 2 cases.
- The smoke's sessions took 298, 328 and 483 s (mean 370) against 251 s for `v23-cap80` on the same tasks; at 8 minutes the projection was about 13.4 h.

## Time, stated before any run

- Every session at the 6-minute cap: 13.8 h by the packer, above 12 h.
- The smoke's sessions cut at 360 s: mean 329 s, about 12.0 h by the timing rule's formula (startup 20 minutes, setup 22 s). Without QA's round 2, slack-sdk-1262 would likely end earlier: about 11.4 h if the mean is 310 s. Both above the 10.5 h line.
- So 6 minutes is not a sure fit; the `plain40` run measures it. 5 minutes would be about 11.1 h on the same sessions.

## Next

A Kaggle `plain40` run after the quota refresh on 2026-11-28 (about 8 quota-hours). Board only at 17 of 40 or more and a projection at 10.5 h or less; above 10.5 h the owner chooses between 5 minutes and 28 calls.
