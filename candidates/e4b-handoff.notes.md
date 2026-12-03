# e4b-handoff

Built 2026-11-23 by the second session on the owner's word given in the paper-scout session ("так, віддай другій сесії на 28.11", ledger 17:59 UTC): the E4B search and edit handoff of `.docs/research/2026-11-23-e4b-retry/README.md`. Notes written before any run.

## The change against `e4b-v26`

- The coder (E4B, the ordinary agent, same tools, 32 calls, 8.0 minutes, T 0.2, thinking 4096) gets an agent_tool `handoff` (SequentialAgent): `search` (run_command, at most 3 calls by its prompt, read-only; output_key `search_report`: up to five source files and the code of the best one or two) then `editor` (run_command; one anchored replacement with the checked edit script and `git diff`, one correction allowed; replies EDITED or NO EDIT).
- Prompt: new step 2, the first tool call is handoff; step 3 creates the status script and shows `git diff`; with a change the coder verifies it (step 5), without one it searches and edits as before. The coder is the fallback in every case.
- Against `e4b-v26` only `agent.yaml` and `prompts/system.md` differ, plus five new files. Zip `results/bench/e4b-handoff.submission.zip`, sha256 32361a47790c075f8908aff6708f640dc309ed39b1a57a08adec0bea1a94c4bc, written with `pack.zip_submission` (the packer's only PROBLEM is the every-task-at-the-cap line, 17.8 h; its warning on `{search_report?}` is the output_key, filled from state as in `v27-sdd-smoke3`).

## Why

On the original 20-task E4B run the first three calls surfaced every reference source file on 7 of 17 failures, and on three of those the final patch still missed one of them (more-itertools-689: right file found, empty patch). Dente et al. report 14.6 to 44.6 percent for E4B when the harness asks for the edit after a file selection (README).

## Against

- The child agents have no compaction and no nudges; the prompt call limits are sentences (the 31B reviewer of `v27c-smoke3` used 10 calls against 3).
- Extra E4B work has damaged patches before (`e4b-nosub-plain16` lost faker-2203 and semver-245).
- A fixed shortlist can miss a valid fix elsewhere (bump-my-version-180).
