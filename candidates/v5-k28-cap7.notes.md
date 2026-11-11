# Candidate v5-k28-cap7: notes

`candidates/v5-k28-cap7/` is `candidates/v3-k28-cap7/` (v3 with 28 calls and a 7-minute cap) with two changes to `prompts/system.md`. `agent.yaml`, `eval_config.yaml` and `configs/sampling.yaml` are the v3-k28-cap7 files. Prepared 2026-11-11; not run.

## Change 1: file edits through a script template (step 3)

Step 3 is v4's, byte for byte (`candidates/v4.notes.md` gives its reasons and its checks on real dev snapshots). Why it matters more here: in v3's 40-task dev run 66 edit attempts failed and cost 801 s, and a failed edit counts against the call limit, which is now 28.

## Change 2: at most four calls after the last edit, then submit (steps 4 and 5)

From the read of the two 40-task dev runs (`.docs/log/traces/2026-11-11-after-last-edit.md`), v3:

- Resolved sessions spend 74.3 s and 9.45 counted calls after their last source edit, 34 percent of their agent time. 60.0 s and 8.73 calls of that come before the first `submit_patch`.
- Of the calls after the last edit, 106 are re-reading or searching (cat, grep, git diff, `read_file`) and 85 are checks (51 script runs, 34 pytest runs).
- Replay: ending a session three counted calls after an edit that no further edit follows keeps all 21 tasks that v3 resolves at 7 minutes and 28 calls, and saves 30.3 s and 2.80 calls per task (mean task time 210.0 s against 240.3 s). Two calls lose one task (fastapi_14458).
- Ending at the first `submit_patch` saves 5.3 s per task: sessions already end seconds after the submit. So the rule limits what comes between the edit and the submit; it is not a stop after submit.

Why four and not three. The replay keeps all 21 tasks at three and at four calls; four saves 23.3 s and 2.02 calls per task (mean 217.0 s), three saves 30.3 s. A wording review on the dev traces (`.docs/log/traces/2026-11-11-v5-prompt-review.md`) found that three leaves no margin: fastapi_14458 keeps its task by zero calls, 13 of the 22 resolved sessions needed more than three counted calls to reach a pytest summary line because the test file had to be found first, and a session that fixes several places can be cut after the first. Only one resolved session (fastapi_14419) needed a corrective edit after a check, two calls after the previous edit.

Wording. Step 4 begins "Make the edit at every place the fix needs first. After the last one you have at most four more calls before submit_patch: the git grep of step 3 if a name changed, one behaviour check, and up to two calls to find and run the module's existing test file." A failed check, of either kind, is fixed "as a new edit with four more calls". Its last sentence is new: "After a check has passed, do not reread code, print the diff or search again." Step 5 begins "Call submit_patch after the fourth call that follows your last edit, or sooner when both checks have passed; a failed check that needs a fix comes first." and no longer calls the submit "your last tool call", which contradicted "call submit_patch again". The rest of both steps is v3's text with three shortenings from the review ("it was cut off", "never reach your change", "reply in one sentence").

## What decides it (written before any run)

One session with `v3-k28-cap7` and `v5-k28-cap7` on `data/dev_mech12.txt` (12 dev tasks, one sample each). Twelve tasks cannot show a difference in resolved tasks, so each change is read on its own counter:

1. Scripted edit: failed edit attempts of all kinds and their seconds (`tools/report.py`) are lower for v5, and v5 has no more sessions without a source edit than v3-k28-cap7.
2. Four-call limit: mean counted calls and seconds from the last source edit to the first `submit_patch`, over sessions that submit, are lower for v5 by at least a third (v3 on dev40: 8.73 calls and 60.0 s in resolved sessions), and v5 has no more sessions that submit an empty patch or never submit.
3. Against either change: v5 resolves two or more tasks fewer than v3-k28-cap7 on the 12. A difference of one is noise.

If both counters move as stated and point 3 does not apply, v5-k28-cap7 gets its own 40-task timing run. If one counter fails, that change is taken out and the other kept. dev_mech12 is a dev set; no held-out task is read for this.

## What the replay cannot say

The replay cuts sessions that ran without the rule. Told to submit after four calls, the model may submit a wrong edit it would have caught on a fifth call, or ignore the rule. Only the run shows which.
