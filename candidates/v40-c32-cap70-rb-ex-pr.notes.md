# v40-c32-cap70-rb-ex-pr: v39-c32-cap70-rb-ex with the task text named for what it is and existing test lines printed by the edit command, on the owner's word

Built 2026-11-27 on the owner's word ("давай зберемо з v39-c32-cap70-rb-ex, додамо 1, 2"), after the reading of the owner's item 4 (the model does not infer the expected behaviour from the task text; report of 2026-11-26 18:5x UTC in `.docs/log/status/2026-11-26-reports.md`). Options 1 and 2 of that report. The parent `v39-c32-cap70-rb-ex` (zip 6159e71c) is untouched. Notes written before any run. Not armed.

## The changes

Four lines of `prompts/system.md` differ from the parent. Nothing else differs.

1. **What the text and the tests are (first paragraph).** The sentence "Hidden tests written from the issue text decide whether the task passes, so every concrete name, message, type and behaviour in the issue is the specification." becomes three sentences:

   "The issue text is the title and description of the pull request in which the maintainers made this change, and the hidden tests that decide whether the task passes are the tests of that pull request. Every concrete name, message, type and behaviour in the issue is the specification. Where the issue leaves a detail open (a return value, an exception type, a message, a name), take it from the nearest existing code and tests of this repository, not from your own preference."

2. **Existing test lines in the result of the edit command.** Three places:
   - one line at the end of the status script:
     ```
     [ -z "$1" ] || git grep -hw -A1 "$1" -- 'test_*.py' '*/test_*.py' '*_test.py' 2>/dev/null | grep -v -e import -e '^--$' | head -n 8 | cut -c1-150 | sed 's/^ */in tests: /'
     ```
   - the first line of the edit command is `sh /tmp/st 'NAME'` in place of `sh /tmp/st`;
   - the paragraph after the edit command says "the result lists the files" in place of "the result starts with the files" and adds: "The lines marked in tests: are existing test lines that use NAME, each with the line after it: they show the form of result, exception and message that this repository's tests expect. If your change gives the new case another form than its neighbours have, correct the edit."

   Without an argument the status script prints what the parent prints. With a name it adds at most 8 lines of at most 150 characters: lines of python test files that use the name as a word, each with the line after it, import lines left out.

Kept as in the parent: the exclude line for `repro*`, every other sentence, the echo line of the edit command, 32 calls, 7.0 minutes, temperature 0.2, top_p 0.95, max_output_tokens 8,192, thinking 4,096, 80 turns, 240 s per command, 5 tools.

Zip `results/bench/v40-c32-cap70-rb-ex-pr.submission.zip`, sha256 9b49866a4a03487451274c090b02df0e3e693571a6cc67fdb80e97a5d69b255b. The packer's only PROBLEM is the every-task-at-the-cap line for the 7.0-minute cap (15.8 h against the 12 h budget), as for the parent; the cap is the owner's decision, so the zip was written with `pack.zip_submission`. Against the parent's zip only `prompts/system.md` differs. Brace groups: `{problem_description}` and `{hints?}` only. `tests/test_pack_checks.py`: 151 passed.

Tokens, tokenizer of the 31B serving bundle (parent in brackets): prompt without the issue 3,221 (3,013); status script 618 (535); edit command 281 (278); first paragraph 123 (57).

## Three changes at once against the measured config

The last config with a run is `v37-c32-cap70-rb` (bench check `v37v`, 31 of 73). This zip differs from it by the exclude line of v39 (no run), change 1 and change 2. One draw cannot tell them apart; delivery of each is counted on its own (measures below).

## Mechanism

- Change 1 gives the model a fact, not a form. Every prompt of ours so far says the hidden tests are written from the issue text; no prompt in `candidates/` names a pull request. The tests are the tests of the maintainers' own change, so they check that change in the repository's style, also where the text is silent.
- Change 2 puts the repository's own evidence on screen through the one template the model copies. The status script is created as written in 72 of 73 sessions of `v37v`, and NAME is filled in 152 of 159 edit commands. No sentence asks for a new action: the lines arrive in the tool result of a command the model already runs.
- What the clue diagnostic showed (`.docs/sdd/2026-11-21-opt26/clue-facts5.md`): in 4 of the 5 tasks the behaviour sentence opened, the same fact was in the checkout by implication (sibling tests, a sibling function, the docs); in 2 the model did not open it, in 2 it saw it and did not use it. Example: `amaranth-809`, all four plain patches return the value itself for a 0-bit rotate, while every existing rotate test pins a cat of two slices; those assert lines were on screen in 0 of 4 sessions before the edit, and one grep showed only the first line of each two-line assert. The line after each match is printed for that reason.

## What the records say for it

- Recounted by script, 2026-11-26: near miss 22 of the 90 failed patches of the four `plain40` runs; clue arms on the 11 never-solved tasks: plain 0, place 1, behaviour 4, both 3; first-call variants (`var1`) 0 against 1.
- A traceback is in 1 of 40 `plain40` statements and 1 of 129 public competition statements: the text describes a change, it rarely reports a failure to reproduce.
- Replay of change 2 on `v37v` (script kept in the session scratchpad; base snapshots read as text, nothing run; reader check: 73 sessions, 31 resolved, 159 edit commands, NAME filled in 152, as in the rule-delivery reading). Of the 60 sessions with an edit command: the `test:` line of the parent showed a test file in 38; a python test file line uses a filled NAME for 46, and for 44 when import lines are left out; the matched line holds `assert`, `raises` or `==` for 31, the matched line or the line after it for 38. Longest shown line: median 66 characters, largest 131.
- Checked here without a model on a toy repository, under dash, bash and busybox sh (the toy path in place of `/workspace`): with no argument the same status line as the parent, exit status 0, nothing on stderr; with a name the status line and 8 lines marked `in tests:`, the import line and the `--` separators left out, a 238-character line cut at 150 (indentation counted, then removed); with a name no test uses, the status line only, exit status 0. The whole edit command under bash: status line, `in tests:` lines, file list, `test:` line, echo line, `matches 1`; 801 characters; the file changed. The call counter rises by one per command.

## What the records say against it

- The form of the hidden statements is not known. The public competition file looks like pull request text by its counts (record of 2026-11-22); for a task whose text is an issue report the first new sentence is wrong, the third still holds.
- 15 of the 22 near-miss patches are four never-solved tasks whose failing test checks what neither the text nor the repository holds (a new constant, a private flag, a second feature of the same commit, a new raise). Neither change reaches them. The other 7 are three tasks solved in other runs.
- On `plain40` the graded detail was in the repository in 0 of 7 green-test misses and implied in 2 (report of 2026-11-23, not recounted here).
- Sentences in the prompt are followed in about a third of sessions, and the fix patterns already point at siblings (patterns 1, 2, 4): "check the fix patterns before submit" shows in 3 of 56 sessions by its proxy. Change 1 is one more sentence of that kind, read once.
- The `in tests:` lines arrive after the edit is applied, in the same result. Lists in that result are acted on rarely: "read the listed places, fix each" 2 of 6 on `v37v` and 3 of 19 on `v32v`; status messages are followed in the next call in 2 of 21, 9 of 42, 2 of 16 and 6 of 28 sessions.
- Having a test line is not a sign of a win: resolved 24 of 44 sessions with such a line against 7 of 16 without (description of `v37v`, no causal reading).
- A common name (`get`, `run`) gives 8 unrelated lines, up to about 1,290 characters per edit command, into the context.
- The path patterns are relative to the directory of the command, as for the parent's `test:` line: from a subdirectory the toy run printed no test line.
- The replay matched text in every python test file of the snapshot, not only tracked files, and took the names of all edit commands of a session.
- Time: 83 more tokens typed once per session and 3 per edit command (2.18 edit commands per session on `v37v`), about 90 tokens per session: 2.7 s at 33.7 tokens per second (Kaggle, one stream) and 4.2 s at 21.4, so 0.09 to 0.14 h over 120 tasks on top of the parent's 0.07 to 0.11 h on top of `v37-c32-cap70-rb`, whose bench check projects 10.82 h at the scorer's speed, above the 10.5 h line. No run of this zip measures its time.
- Everything listed against `v39-c32-cap70-rb-ex` and `v37-c32-cap70-rb` stands.

## Measures that should move

- Delivery of change 2: edit commands whose first line hands a name to `/tmp/st` (NAME is filled in 152 of 159 grep lines of `v37v`); sessions with an edit command whose result holds an `in tests:` line (replay: 44 of 60).
- After a result with `in tests:` lines: sessions whose next edit changes the same function again, counted on this run and on the control.
- Delivery of change 1, descriptive: first thoughts that name the pull request or the maintainers; searches of test files before the first edit.
- `/tmp/st` created as written: 90 percent or more of sessions (72 of 73 on `v37v`).
- Resolved tasks: gained and lost against the control, both counts; failed patches whose one failing test is an added one.

## Kill line

The parent's lines (projection for 120 tasks above 10.5 h; `/tmp/st` created in fewer than 90 percent of sessions; edits applied at once under 85 percent; resolved 3 or more under the control on the same tasks; text of the status script on stderr in a tool result), and two of its own: a name handed to `/tmp/st` in fewer than half of the edit commands (change 2 is not delivered and nothing is read about it); an edit command result in which the `in tests:` lines push `matches N` past the 5,000 characters the harness keeps.

## Control

`v37-c32-cap70-rb`: bench check `v37v` (31 of 73) for a bench run at the same load, or the same Kaggle session for a timing run. `v39-c32-cap70-rb-ex` has no run.
