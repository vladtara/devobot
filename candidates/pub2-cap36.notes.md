# pub2-cap36

The owner's config of 2026-11-19: the public config (`candidates/bench-pubbf-cap39`) with the owner's parameter list and the checked edit script. Written 2026-11-19, before any run. Nothing has run and nothing is armed.

## Changes from `bench-pubbf-cap39`

| Where | From | To |
|---|---|---|
| `eval_config.yaml` | `max_time_minutes` 3.9 | 3.6 (the two budget lines of the prompt say 3.6 as well) |
| `configs/sampling.yaml` | `temperature` 0.2 | 0.3 |
| `configs/sampling.yaml` | no `top_k` | `top_k` 100 |
| `agent.yaml` | 8 tools | 5: `run_command`, `read_file`, `write_file`, `get_status`, `submit_patch` (the two graph tools and `edit_file` removed) |
| prompt, section 1 | the sentence that forbids the graph tools | removed, the tools are not declared |
| prompt, section 2 | "using `edit_file` or `write_file`" | the script of arm F: old and new lines through quoted heredocs, replaced only when the old text is found once |
| prompt, section 3 | | one sentence: a test command piped into `tail` or `head` begins with `set -o pipefail;` |

Unchanged, as the owner listed them: 28 calls, 80 turns, 240 s per command, `top_p` 0.95, thinking 4,096 with thoughts kept, 8,192 output tokens, the public prompt otherwise.

## What the records say about each change (2026-11-19)

- Cap 3.6: of the 30 sessions the public config resolved at 3.9 minutes, 27 made their last edit inside 216 s. By that count the lower cap costs up to 3 of 30 on the bench, and the scorer is slower than the bench. Between 3.9 and 6.0 minutes the count did not move (30 and 30).
- Temperature 0.3 and `top_k` 100: temperature 0, 0.6 and 1.0 gave 25, 26, 25 against 27.3 at 0.2 on our config; no effect is expected from 0.3. `top_k` was never measured.
- Graph tools: never called in three runs of the public config on the bench (the public prompt forbids them). Whether hidden repositories carry graph files is not known.
- Edit script: on our config 26 against 27.3 with 92 percent of scripts applied at once. On the public config the edit tool had 17 and 31 identical repeats per run and 7 to 9 sessions ended at the call limit, so a lost edit call costs more there. Not measured on this prompt.
- Pipefail sentence: the public config piped 1 of 129 test commands, so the sentence has almost nothing to act on here.

## Reading

Seven things change at once, so a difference from the public config cannot be put on one of them. It is read as one config against the two runs of the public config on the 73 tasks (30 and 30), by the usual line: 5 or more above is adopted, 5 or more below is dropped, anything between is not separated. Read beside the count: edit scripts that print a count other than 1, sessions at the call limit, sessions with a patch, resolved sessions whose last edit lands after 200 s.

Recommendation recorded with it (the second session's, not a ruling): keep the cap at 3.9 and leave temperature and `top_k` at the measured values, so that the script is the one change against a config with two runs behind it.
