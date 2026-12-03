# v42-c32-cap70-rb-lean: v41-c32-cap70-rb-ex-pr with the status line, its messages, the scratch counter and the lists of the edit command taken out, on the owner's word

Built 2026-11-27 on the owner's word ("як ми можем оптимізувати системний промпт", then "оптимізувати!!!"). The parent `v41-c32-cap70-rb-ex-pr` (zip 73445e95) is untouched. Notes written before any run. Not armed.

## The rule of the cut

Tokens the model types cost time: about 30 s per 1,000 at the scorer's 33.6 tokens per second. Tokens it reads cost almost none (0.01 to 0.03 s per 1,000 per call), but they fill the context that the scorer compacts above 14,336 tokens. So the cut takes out what the model has to type, or what lands in every tool result, where the delivery reading `.docs/sdd/2026-11-27-rule-delivery/rule.md` shows the model does not act on it. What is followed, and what is only read once, stays.

## What is taken out, with the count behind each

1. **Messages A, B, D and E of the status script** (4 lines, 202 typed tokens). Followed in the next call in 2 of 21, 9 of 42, 2 of 16 and 6 of 28 sessions of `v37v`; within two or three calls in 33, 29, 25 and 43 percent. The one contrast available (B): the 13th call is an edit in 7 of 43 sessions with the message and 4 of 41 without any script.
2. **The scratch counter and message C** (148 typed tokens). Followed in 1 of 7. The exclude line of v39, which is kept, takes `repro*` files out of the patch by itself.
3. **The status line with its counters, and the prefix `sh /tmp/st;` on every command** (about 150 typed tokens once and 7 on each of 18.2 commands per session). The thought of the next call names the status line in 0 of 21, 1 of 42, 1 of 14 and 0 of 23 sessions. The lines took a median of 830 tokens of context per session on `v37v`. The harness itself warns about calls from 10 remaining.
4. **The file list and the echo reminder of the edit command** (75 typed tokens per edit command). DIR was filled with the edited file itself in 129 of 152 commands, so the list named another file after 8 percent of applied edits; "read the listed places, fix each" was followed in 2 of 6 and 3 of 19 sessions. In their place the sentence of `v21-cap50` and `v24-cap80-c32` is back: "After each edit, run git grep -nF 'NAME' DIR for each name you changed and fix every other place that needs the same change." Fix pattern 7 names the same search in place of "the edit command lists the files".
5. **The sentences that only served those pieces**: the status sentences of step 2, step 5, the budget section and the rules; and the second copy of the rule on `write_file` and `/tmp` (step 2 keeps the first).

## What is kept

- The script `/tmp/st` as a tool typed once: the exclude line for `repro*` (v39), the `test:` list of test files (moved here from the edit command, so it is typed once and not in every edit), and the `in tests:` lines (v40, v41). With no name it prints nothing.
- The first call hands its search text to the script (v41); the edit command begins with `sh /tmp/st 'NAME'`; the python block that applies an edit is unchanged (97 percent of changes go through it).
- The first paragraph of v40, steps 1 and 4, the budget section, the rules, and the twelve fix patterns (786 tokens that are read, none typed).
- 32 calls, 7.0 minutes, temperature 0.2, top_p 0.95, max_output_tokens 8,192, thinking 4,096, 80 turns, 240 s per command, 5 tools.

## Tokens

Tokenizer of the 31B serving bundle.

| Config | Prompt | First call as typed | Edit command |
|---|---|---|---|
| `v21-cap50` | 1,191 | no script | 148 |
| `v24-cap80-c32` | 1,323 | no script | 148 |
| `v37-c32-cap70-rb` | 2,943 | 506 | 279 |
| `v41-c32-cap70-rb-ex-pr` | 3,228 | 666 | 282 |
| this config | 2,528 | 232 | 157 |

Template tokens typed per session, with the counts of `v37v` (2.23 edit commands and 18.2 other prefixed commands per session): `v37-c32-cap70-rb` 1,256; `v41-c32-cap70-rb-ex-pr` 1,423; this config 583. Room before the scorer compacts, after the prompt and the 528 tokens of tools and template: 11,280 tokens (v41 10,580).

Zip `results/bench/v42-c32-cap70-rb-lean.submission.zip`, sha256 b68e86e9e45319bf066b89fab1af9b338cd1a25a3e1a3156a8892e6c1936343c. The packer's only PROBLEM is the every-task-at-the-cap line for the 7.0-minute cap (15.8 h against the 12 h budget), as for the parent; the zip was written with `pack.zip_submission`. Against the parent's zip only `prompts/system.md` differs. Brace groups: `{problem_description}` and `{hints?}` only. `tests/test_pack_checks.py`: 151 passed.

## Time

- Against `v37-c32-cap70-rb` the model types 674 template tokens less per session: 20 s at 33.6 tokens per second, 31 s at 21.4. A session that runs to the cap does not get shorter, and 56 of 73 sessions of `v37v` ended on their own, so the estimate is 0.51 to 0.81 h over 120 tasks: about 10.3 h against the 10.82 h projected for `v37-c32-cap70-rb` at the scorer's speed.
- Against the parent: 841 tokens less per session.
- An estimate from token counts, not a run. Worst case, every task at the cap: 15.8 h.

## What the records say for it

- The delivery reading above: every piece taken out is one the model does not act on, by the counts given with it.
- No record shows that the status line adds resolved tasks: on the bench `v36-c32-cap60-rb` and `v37-c32-cap70-rb` read 31 and 31 against 30 for `v32-v21-rb` (no script) and 30 for `v21-cap50`; on `plain40` `v23-cap80` 14 against 14 for `v24-cap80`; on the board the status-line entry read 8 against 9 and 10 for the two entries without it. One draw each.
- Checked here without a model on a toy repository with the harness's path translation: the first call gives the `test:` line, the `in tests:` lines and the search result; the edit command gives the same lines and `matches 1`; exit status 0, nothing on stderr; the exclude file holds the pattern once; a `repro.py` stays out of the patch as the harness takes it. The script under dash, bash --posix and busybox sh: the same output with a name, nothing without one, nothing for a name no test uses, for `[bad` and for `-x`. An edit command sent before `/tmp/st` exists still applies the edit, with one line on stderr.

## What the records say against it

- Nothing is measured. The cut rests on counts of whether the next calls do what a line says, not on a run without the pieces. An effect that measure does not see is possible: message E is followed within three calls in 43 percent, and a check after the edit is made in 90 percent of `v37v` sessions against 75 percent of `v32v`, which has neither the script nor the `test:` line. The `test:` line is kept; the messages are not.
- The model no longer sees the time used or its call count, apart from the harness warning. 17 of 73 sessions of `v37v` ended at the time cap without a submit, with the time on screen.
- Time saved in a session that runs to the cap becomes more work in that session, with no record of what it gives.
- The search for other places is a sentence again, and sentences that ask for an action are followed in about a third of sessions.
- Many pieces change at once against the measured `v37-c32-cap70-rb`: the five cuts here and the changes of v39, v40 and v41. One draw cannot tell them apart; what a run can read is this zip against v37 on the same tasks, in resolved tasks and in seconds.
- Everything listed against the first-call change of `v41-c32-cap70-rb-ex-pr` stands: in 19 of 73 first calls the model did not search, and a placeholder left as `text` would print unrelated test lines.

## Measures that should move

- Time: mean session under the control's 319 s by 10 s or more; projection for 120 tasks under 10.5 h.
- `/tmp/st` created as written: 90 percent or more of sessions; changes through the edit script 90 percent or more, applied at once 85 percent or more.
- A check after the edit: 80 percent or more of sessions with an edit (control 90, `v32v` 75).
- Sessions with no patch and sessions at the cap without a submit: not above the control's 9 and 17 of 73.
- Patches that carry a top-level `repro*` file: 0.
- Resolved tasks: gained and lost against the control, both counts.

## Kill line

Resolved 3 or more under the control on the same tasks; or mean session time not under the control's; or `/tmp/st` created as written in fewer than 90 percent of sessions; or edits applied at once under 85 percent; or the placeholder `text` handed to `/tmp/st` in 5 or more of 73 sessions.

## Control

`v37-c32-cap70-rb`: bench check `v37v` (31 of 73, mean session 319 s) for a bench run at the same load, or its Kaggle time check of 2026-11-28 for a Kaggle run. `v39-c32-cap70-rb-ex`, `v40-c32-cap70-rb-ex-pr` and `v41-c32-cap70-rb-ex-pr` have no run.
