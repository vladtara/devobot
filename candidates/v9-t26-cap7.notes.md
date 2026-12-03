# v9-t26-cap7

`candidates/v9-k24-cap7` with `max_turns` and `max_tool_calls` set to 26 in `eval_config.yaml`: v3 with one sentence: read the nearest similar case and the existing test before editing. The prompt, the agent file and the sampling file are byte-identical to that folder; why the change exists and how it is read is in `candidates/v9-k24-cap7.notes.md`.

Why the frame changed (ruling of 2026-11-12 19:04 UTC on `.docs/STATE.md`, T fixed on 2026-11-13): a session that reaches the call limit runs on for about 52 s with no tool left, and `max_turns` ends it outright. A cap of 26 gives 26 model calls. A counted tool call issued by the last one is refused, so 25 working calls fit; `submit_patch` and `get_status` are not gated on turns, and a submit issued by the last model call is graded (offline scenario D of 2026-11-13). A stopped session is graded on its work tree when it never called `submit_patch`; a source edit made after its last submit is lost, which the counter `stale_submits` watches.

Rules: `candidates/v9-t26-cap7.rules.json`, written before any run.

Amended 2026-11-13 11:57 UTC, before any run, after an independent review: rule 2b (sessions without a source edit) allows 2 more of the 18, not 1. Under the turn cap the two reads the sentence asks for can push a late first edit past the cut. In a replay of the 40-call base run at 26 turns, two extra calls before the first edit in every session leave 8 of the 18 without a source edit against 7; the bound is that 1 plus one for noise. `candidates/v9-t26-cap7.dev40.rules.json` holds the reading of this config on dev40 when it is run 3 by itself.
