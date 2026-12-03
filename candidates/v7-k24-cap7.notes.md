# Candidate v7-k24-cap7: notes

`candidates/v7-k24-cap7/` is `candidates/v3-k24-cap7/` with one rule changed in `prompts/system.md`. Prepared 2026-11-12; not run.

## The change, complete

"Keep each thought under ten lines: never copy code into it and never trace code by hand; run the code instead." became "After the first message, keep each thought under 40 words: what the last result showed and what the next call is for. Never copy code into it and never trace code by hand; run the code instead." Words can be counted where lines cannot, and the first message is left out because step 1 asks for two or three lines of specification there.

## Why

- Run time is model output (96% of model time in the v3 dev run), and thinking text is 71.8% of the output characters there: 610 characters per agent call on average, 65.1% of output in resolved sessions and 77.0% in unresolved ones.
- The vendor's prompt guide for this model says a "LOW" thinking instruction in the system turn cuts thinking tokens by about 20% and calls it a proof of concept with no fixed wording. Published effort studies find little gain from more thinking (`.docs/research/reports/Papers for budgeted repair agents.md`, item 9 and the list of ideas the evidence speaks against, 7).

## Risk

In our v2 runs a lower hard thinking budget went with more malformed `edit_file` calls (512: 41, 1,024: 32, 2,048: 5). This is a sentence, not a hard cut, and the budget stays at 2,048, but the direction is a risk and is counted below.

## How it is read (written before any run)

One session on `data/dev_mech12.txt` (12 dev tasks, one sample each) with `v3-k24-cap7` as the base arm in the same session. Twelve tasks cannot show a difference in resolved tasks, so the change is read on counters from `tools/report.py` and the traces, against the base arm:

1. Mean thinking characters per thought are at least 20% lower (base on these 12 tasks in the 40-call v3 run: 430.6 over 341 thoughts), and thoughts of more than 2,000 characters are fewer.
2. Mean session seconds are at least 10% lower.
3. Malformed edit calls are at most 5 more in total, and sessions without a source edit at most 1 more.
4. Against the change: it resolves two or more tasks fewer. A difference of one is noise.

If 1 fails the model ignores the sentence and the candidate is dropped. If 1 holds and 3 fails it is dropped.

If the counters hold and the last rule does not apply, the change goes into the next 40-task run. dev_mech12 is a dev set; no held-out task is read for this. The wording is checked against dev traces and repository snapshots before the run (`.docs/log/traces/2026-11-12-candidate-wording-review.md`).

## Result (2026-11-12): rejected

Paired smoke run `think-base-smoke2` and `think-v7-smoke2` (one kernel session, rich_3471 and fastapi_15661, each session cut at 1.5 minutes; reading rule written in the ledger before the push). Thoughts after the first message: base 19 thoughts, mean 636 characters, 8 over 400 characters; v7 18 thoughts, mean 663 characters, 10 over 400. The ratio of means is 1.04, which the rule calls ignored. Every session made 9 to 12 counted tool calls. The sentence does not shorten thoughts, so the candidate is dropped. What does limit thoughts is the hard `thinking_budget`; see `candidates/RESULTS.md` for what each level would save.

