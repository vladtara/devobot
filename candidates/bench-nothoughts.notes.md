# bench-nothoughts

One change from `candidates/v3-cap39`: `configs/sampling.yaml`, `include_thoughts: true` becomes `include_thoughts: false`. Thinking stays on (the budget of 2,048 is unchanged).

What the harness does with it (read in `adk_submission/resolvers/generation.py`): thought parts are removed from the session history after each response, and `reasoning` and `reasoning_content` are stripped from outgoing messages. So the model still thinks at every step, and its earlier thoughts are not sent again.

Mechanism: in three recorded runs 28 to 36 of 72 sessions reach the prompt-size compaction, which costs a median of 21 to 25 s in those sessions and replaces what the model had read with a summary. Thoughts are about 72 percent of output tokens, so a history without them grows slower.

Measure that should move: sessions with a compaction call (control 39 to 50 percent); prompt tokens per call at the same call index.

Kill: malformed tool calls or repeated identical calls rise against the control by 10 or more in 73 sessions (the model may need its earlier thoughts inside a tool loop); or sessions with no source edit rise by 5 or more.

Place in the session of 2026-11-19: a reserve arm. It runs only if the skill smoke test fails and arms B and C are dropped (`.docs/sdd/2026-11-19-arms/rule.md`).
