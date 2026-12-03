# bench-pipefail

One change from `candidates/v3-cap39`, in `prompts/system.md`, step 4: the test command gains `set -o pipefail;` in front, so it reads `set -o pipefail; timeout 30 pytest -q --tb=line FILE | tail -n 30`. Nothing else differs.

Written 2026-11-19, before any run of it. Owner's word: add the line to the next config (2026-11-19).

Source: the owner's second agent (2026-11-19), recounted on the same day from the calls of `arm-A`, `arm-A2`, `arm-A3`.

Mechanism: a pipeline returns the exit status of its last command, so `pytest ... | tail` returns 0 when tests fail and the tool answers `"status": "ok"`. In the three plain runs 27 of 92 piped pytest commands printed failed tests under that status, in 20 of 219 sessions. Those 20 sessions resolved 8; in 13 of them the last test run still showed failures, and 8 of the 13 were not resolved. With the line, a failing test run comes back as `"status": "error"` with the exit status, and the pytest lines are still in the answer (`error_message` and `details.stdout`, read in `swegemma/tools/execution.py`).

Shell: commands run under bash in the Docker backend (`/bin/bash -c`) and in the Kaggle kernel sandbox (its error lines begin `bash: line 1:`), so the option is accepted in both.

Reach: at most the 8 unresolved sessions of 219, under 3 per run of 73. Estimate 0 to 1 task of 73. It does not get a run of its own; it is folded into the next config that is measured, and read there by its counter.

Measure that should move: piped pytest commands that print failures under `"status": "ok"` (control 27 in 219 sessions; expected 0); sessions whose last test run shows failures and that end without a further edit.

Kill: output tokens per session rise by more than 5 percent against the control (the failing output comes back twice when stderr is empty); or sessions with no source edit after the first failing test run rise by 5 or more of 73 (the model chases a test of the old behaviour that the issue asks to change).
