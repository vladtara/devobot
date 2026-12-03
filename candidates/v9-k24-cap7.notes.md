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

## Amended 2026-11-12, before any run: read on the tasks v3 fails

The reading above (12 easy tasks, compliance only) cannot show whether the sentence helps: the base resolves 11 of those 12. The candidate is the only one in the queue aimed at solving more tasks and not at time, so it is run where a gain can show.

- Tasks: `data/dev_fail18.txt`, the 18 tasks the 40-call v3 run did not resolve (11 of them with an issue that gives only a title, a link or a template).
- Base: the same 18 tasks inside run 1 of 11-14 (the base config on dev40). A task that failed once passes in another run now and then, so the base count on these 18 is not zero; run 1 measures it. The v9 arm runs as the second entry of run 1's kernel session, so both arms have the same machine.
- Rules as the tool applies them: `candidates/v9-k24-cap7.rules.json`. In: at least 4 more of the 18 sessions than in the base arm look at a test file before the first source edit (a search of the tests directory or a read of a test file; running a file or listing names does not count; the 40-call base run has a few such sessions, so the rule is a difference), calls before the first source edit at most 2 higher, sessions without a source edit at most 1 more, and at least 2 more of the 18 resolved than in the base arm.
- A difference of two on 18 tasks is weak evidence. It decides only whether the sentence goes into run 3 (state page), where it is read again on 40 tasks; it does not decide an entry.
- The frame is the turn cap fixed on 11-13 (state page), like every other arm; the prompt is unchanged.
