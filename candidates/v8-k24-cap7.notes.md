# Candidate v8-k24-cap7: notes

`candidates/v8-k24-cap7/` is `candidates/v3-k24-cap7/` with two sentences of the procedure changed in `prompts/system.md` so that one call does two things. Prepared 2026-11-12; not run.

## The change, complete

- Step 2: the search command `git grep -nF 'text' DIR | head -n 10` became one call that lists the uses and prints the definition: `git grep -nF 'NAME' DIR | head -n 10; git grep -nE -A 30 '(def|class) NAME\b' DIR | head -n 45`, NAME being one bare identifier, plus a form for an error message: `git grep -nF -B 20 -A 10 'MESSAGE' DIR | head -n 50`.
- Step 4: the behaviour check and the run of the module's test file, two calls in v3, are asked for in one `run_command` call, as a literal: `python3 -c 'CHECK' 2>&1 | head -n 20; timeout 30 pytest -q --tb=line FILE | tail -n 30`, never joined with `&&`.
- Checked on the 12 dev_mech12 repositories with the terms the agent really searched (`.docs/log/traces/2026-11-12-candidate-wording-review.md`): the definition part found a def or class in 18 of 26 tries and the right one in 16; in 8 of 11 tasks the one call would have shown the code the agent then read with a second call; no output passed 5,000 characters with the earlier, larger windows. A name that is an attribute or a constant prints nothing in the second part.

## Why

- Every call carries a thought: 610 characters of thinking per agent call in the v3 dev run, 71.8% of all output. Fewer calls for the same information is less output and leaves calls for the fix under a 24-call limit.
- Published measurements: fewer, larger reads take fewer steps (5.87 steps at 119 lines against 22.16 at 12 lines), and search results shown in one capped summary beat stepping through them (18.0% against 12.0%, an older GPT-4 result) (`.docs/research/reports/Papers for budgeted repair agents.md`, items 4 and 7).

## Risk

Larger outputs fill the context sooner; the harness summarises at 14,336 prompt tokens and a summary costs about 24 s. The compaction counter below guards this.

## How it is read (written before any run)

One session on `data/dev_mech12.txt` (12 dev tasks, one sample each) with `v3-k24-cap7` as the base arm in the same session. Twelve tasks cannot show a difference in resolved tasks, so the change is read on counters from `tools/report.py` and the traces, against the base arm:

1. Mean counted calls to the first source edit are at least 2 lower (base on these 12 tasks in the 40-call v3 run: 12.25).
2. Mean seconds to the first source edit are at least 15 s lower.
3. Of the sessions that verify, at least half do the behaviour check and the test run in one call (base: 10 of 12 sessions used separate calls).
4. Compactions per session are at most 0.3 higher, and sessions without a source edit at most 1 more.
5. Against the change: it resolves two or more tasks fewer. A difference of one is noise.

If 1 and 2 both fail, the candidate is dropped.

If the counters hold and the last rule does not apply, the change goes into the next 40-task run. dev_mech12 is a dev set; no held-out task is read for this. The wording is checked against dev traces and repository snapshots before the run (`.docs/log/traces/2026-11-12-candidate-wording-review.md`).

## Amended 2026-11-12, before any run

The base arm is the same 12 tasks in the 40-task run of `v3-k24-cap7` (run 1 of 11-14), which is another kernel session; the trimmed budget on the state page took the base arm out of this session. Counts are compared as they are. Seconds are scaled by the ratio of the two sessions' output-token rates (`tools/counters.py --scale-seconds`), because one machine can be faster. The rules as the tool applies them, with the command, are in `candidates/v8-k24-cap7.rules.json`. The change is in when rule 1 or rule 2 passes and rules 4 and 5 pass; rule 3 alone failing means the model ignored the second half of the change.
