# Candidate v9-k24-cap7: notes

`candidates/v9-k24-cap7/` is `candidates/v3-k24-cap7/` with one sentence added to step 2 of `prompts/system.md`. Prepared 2026-11-12; not run.

## The change, complete

Added after the sentence on reading code: "If the issue does not state the expected output, exception type or message, before editing read the nearest similar case in the same file and the existing test of that function, in at most two calls, and follow that pattern." The two-call limit keeps it from fighting "Edit early".

## Why

- Of the 18 unresolved sessions of the v3 dev run, 11 had an issue with only a title, a link or a template. A second read judged that in 7 of the 18 the missing detail could be found in the repository: in 4 from a sibling code path in the same file, in 1 from an existing test (`.docs/log/traces/2026-11-11-31b-v3-dev40-underspecified-read.md`; the verdicts are the reader's inference). No repository test file was opened in any of the 18 sessions.
- Published: Gemma 4 31B kept 44.6% of previously solved tasks when the requirements section of the issue was removed, and "committed to one reading without searching further" (`.docs/research/reports/Papers for budgeted repair agents.md`, item 5). No paper measures this sentence as an instruction.

## Risk

It is one more rule, and a rule that fires on a condition is the kind a model of this size follows least. It can also delay the first edit, which the prompt otherwise asks for early.

## How it is read (written before any run)

One session on `data/dev_mech12.txt` (12 dev tasks, one sample each) with `v3-k24-cap7` as the base arm in the same session. Twelve tasks cannot show a difference in resolved tasks, so the change is read on counters from `tools/report.py` and the traces, against the base arm:

1. Sessions that open a file under `tests/` before the first source edit are at least 4 of the 12 (base in the 40-call v3 run: 0 of 12; about 6 of 12 already read a second function of the edited file, so that part cannot serve as the counter).
2. Mean counted calls to the first source edit are at most 2 higher, and sessions without a source edit at most 1 more.
3. Against the change: it resolves two or more tasks fewer. A difference of one is noise.

If 1 fails the model ignores the sentence and the candidate is dropped.

If the counters hold and the last rule does not apply, the change goes into the next 40-task run. dev_mech12 is a dev set; no held-out task is read for this. The wording is checked against dev traces and repository snapshots before the run (`.docs/log/traces/2026-11-12-candidate-wording-review.md`).
