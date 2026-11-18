# bench-noedit

Changes from `candidates/v3-cap39`, one idea (edits are delivered by a checked script, not by the edit tool):

1. `agent.yaml`: `edit_file` is removed from the tool list (five tools remain).
2. `prompts/system.md`, step 3: the sentences about `edit_file` and its retry rule are replaced by a fixed `python3 - <<'EOF'` script for `run_command` that reads the file, counts the places that hold the old text, replaces only when the count is exactly 1, and prints the count. The first sentence says "your next call must be the edit" where it said "must be edit_file". The `write_file` and `git grep` sentences are unchanged.

Source: `.docs/research/2026-11-18-win/edit-interface-and-function-repair.md` (the owner's second agent), recounted from the recorded calls on 2026-11-18.

Mechanism: in seven recorded runs 226 of 718 `edit_file` requests were rejected. In 191 of them the model closed `new_string` with a backtick instead of the string delimiter, so the parser took `,old_string:` as part of the new text and the call arrived without `old_string`. The tool lists `new_string` before `old_string`, and 488 of 492 well-formed calls follow that order, so the slip always sits at the same place. In the three 72-task runs 175 of 683 edit or write requests were rejected, 128 of those were an identical repeat of the rejected call, in 23 sessions of 17 tasks, at 62 model seconds per affected session; those sessions resolved 4 of 23. The prompt's "retry once, then use a script" was not followed. A heredoc with a quoted marker has no string delimiter to close.

Measure that should move: rejected edit requests per session (control: 175 in 216 sessions); sessions with three or more identical calls in a row; scripts that print a match count other than 1 (the new failure this arm can introduce); seconds to the first successful source change.

Kill: sessions with no source change rise by 5 or more of 73 against the control; or more than a quarter of the edit scripts print a count other than 1 or fail to run.
