# v41-c32-cap70-rb-ex-pr: v40-c32-cap70-rb-ex-pr with blank test lines dropped and test lines shown in the first result, on the owner's word

Built 2026-11-27 on the owner's word ("внеси обидва виправлення новою версією v41"), to the two fixes named in this session's reading of `v40-c32-cap70-rb-ex-pr` (reports of 2026-11-27 in `.docs/log/status/2026-11-27-reports.md`). The parent `v40-c32-cap70-rb-ex-pr` (zip 9b49866a), built by another session, is untouched. Notes written before any run. Not armed.

## The changes

Two lines of `prompts/system.md` differ from the parent. Nothing else differs.

1. **Blank lines are left out of the `in tests:` listing.** In the last line of the status script the filter `grep -v -e import -e '^--$'` becomes `grep -v -e import -e '^--$' -e '^ *$'`.
2. **The first call hands its search text to the status script.** The last line of the first call, `sh /tmp/st; git grep -nF 'text' DIR | head -n 10`, becomes `sh /tmp/st 'text'; git grep -nF 'text' DIR | head -n 10`. The first result then holds up to 8 existing test lines that use the searched identifier, before any edit. In the parent these lines come only in the result of the edit command, after the edit is written.

Kept as in the parent: every sentence of the prompt, the exclude line for `repro*`, the edit command, 32 calls, 7.0 minutes, temperature 0.2, top_p 0.95, max_output_tokens 8,192, thinking 4,096, 80 turns, 240 s per command, 5 tools.

Zip `results/bench/v41-c32-cap70-rb-ex-pr.submission.zip`, sha256 73445e954468bd3bb2b582a12d073c2f02ebdd2b115437cf4bc7281b662ca5a7. The packer's only PROBLEM is the every-task-at-the-cap line for the 7.0-minute cap (15.8 h against the 12 h budget), as for the parent; the zip was written with `pack.zip_submission`. Against the parent's zip only `prompts/system.md` differs. Brace groups: `{problem_description}` and `{hints?}` only. `tests/test_pack_checks.py`: 151 passed.

Tokens, tokenizer of the 31B serving bundle (parent in brackets): prompt without the issue 3,228 (3,221); status script with its `cat` and `ST_END` lines 641 (636); first call as typed 666 (659); edit command 282 (282). The parent's notes give 618 for the script by another cut.

## Against the measured config

The last config with a run is `v37-c32-cap70-rb` (bench check `v37v`, 31 of 73). This zip differs from it by the exclude line of v39, the first paragraph and the test lines after an edit of v40, and the test lines in the first result. Change 1 here only corrects the listing of v40. One draw cannot tell them apart; delivery of each is counted on its own.

## Mechanism

The lines of existing tests reach the model before it writes its first edit, through the first-call template it already copies. On `v37v` 73 of 73 first calls begin with `sh /tmp/st;`, 54 of them search with a quoted text, and none leaves the placeholder `text` in the search. No sentence asks for a new action.

## What the records say for it

Replay on the 73 sessions of `v37v`, base snapshots read as text, nothing run. This reader finds 62 sessions with an edit command and 163 commands (the parent's notes: 60 and 159) and 45 sessions with test lines after an edit (the parent's notes: 44).

- Change 1: of 394 lines the parent's listing shows after edits, 56 are blank. Without them 360 lines are shown, and lines holding `assert`, `==`, `raises` or `warns` go from 129 to 137. Sessions with such a line: 34 either way.
- Change 2: 26 of 73 sessions get test lines in the first result, 16 with a line holding `assert`, `==`, `raises` or `warns`; in the parent the count before the first edit is 0. 10 of the 26 get no line after an edit in the parent, 4 of them have no edit command at all. Sessions with lines before or after an edit: 55 against 45.
- Size: the first result grows by a median of 141 tokens in those 26 sessions (mean 138, largest 206; 7.6 lines on average).
- Checked here without a model on a toy repository with the harness's path translation (`swegemma/sandbox/subprocess.py:434-449`): the first call as written, with the text filled, gives the status line, the `in tests:` lines and the search result; the edit command gives `matches 1` and no blank `in tests:` line; exit status 0, nothing on stderr. The status script under dash, bash --posix and busybox sh: the same output with a name, without one, with a name no test uses, with `[bad` and with `-x`.

## What the records say against it

- In 8 of the 26 sessions the text searched first is a name the session later edits. In the others the lines show tests of the searched identifier, not of the edited function.
- In 19 of the 73 first calls the model did not search: it read a file or listed a directory. What it will write for `sh /tmp/st 'text'` there is not known. With the placeholder left as it stands the script prints test lines that hold the word "text" (toy run): up to 8 unrelated lines in the first result.
- No sentence of step 2 says what the lines in the first result are. Step 3 explains the mark for NAME, and the model reads it before its first call.
- The lines stay in the context for every later call until the scorer compacts.
- Lists in a result are acted on rarely: "read the listed places, fix each" 2 of 6 on `v37v` and 3 of 19 on `v32v`; status messages are followed in the next call in 2 of 21, 9 of 42, 2 of 16 and 6 of 28 sessions (the parent's notes).
- Not changed: the line before a match is not shown, so an exception named by `with pytest.raises` above the call stays out (shown in 2 sessions, missed in 3 by this replay).
- The replay matched text in every python test file of the snapshot, not only tracked files, and used a plain word match in place of git's basic regular expression.
- Time: 7 more tokens typed per session, about 0.2 s, on top of the parent, whose notes put it 0.16 to 0.25 h above the 10.82 h projected for `v37-c32-cap70-rb` at the scorer's speed. That is above the 10.5 h line. No run of this zip measures its time.
- Everything listed against `v40-c32-cap70-rb-ex-pr`, `v39-c32-cap70-rb-ex` and `v37-c32-cap70-rb` stands.

## Measures that should move

- First calls that hand a filled text to `/tmp/st`: about 54 of 73 by the replay; first results that hold an `in tests:` line: about 26 of 73.
- First calls that hand the placeholder `text` to `/tmp/st`: 0.
- Blank `in tests:` lines in any result: 0.
- Descriptive: sessions whose first edit comes after a result with `in tests:` lines; first edits later changed in the same function, on this run and on the control.
- `/tmp/st` created as written: 90 percent or more of sessions.
- Resolved tasks: gained and lost against the control, both counts.

## Kill line

The parent's lines, and two of its own: the placeholder `text` handed to `/tmp/st` in 5 or more of 73 sessions (3 or more of 40); a blank `in tests:` line in a tool result.

## Control

`v37-c32-cap70-rb`: bench check `v37v` (31 of 73) for a bench run at the same load, or the same Kaggle session for a timing run. `v39-c32-cap70-rb-ex` and `v40-c32-cap70-rb-ex-pr` have no run.
