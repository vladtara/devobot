# bench-edit12

One change from `candidates/v3-cap39`: `prompts/system.md`, step 2, a sentence appended after "...not with read_file.": "By your 12th tool call you must have edited a source file. If you have not, stop exploring and make your best-guess edit in the most likely place now." The public reference prompt's sentence word for word. Source: `.docs/sdd/2026-11-17-bench/variants.md`, variant 2.

Mechanism: a session still reading at call 12 puts its best guess in the tree; at the cap the fallback diff is graded, so a guess can score where an empty tree cannot. It does not wait for the model to name a line.

Measure that should move: sessions with no source edit (control in today's 12: 2) and sessions with a source edit attempt by call 13 (control: 7 of 12, inferred in variants.md).

Kill: among sessions where it should fire (12 calls and no edit), fewer than half edit within the next two calls; or, of the tasks the control resolves, 2 or more lost beyond those gained; or any session with zero tool calls.
