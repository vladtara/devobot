# bench-v19

One change from `candidates/v3-cap39`: `prompts/system.md`, step 3, last sentence. "After each edit, run git grep -nF 'NAME' DIR for each name you changed ..." becomes v19's sibling sentence, byte for byte from `candidates/v19-k40-cap40/prompts/system.md`. So this is `v19-k40-cap40` with the cap at 3.9 minutes. Source: `.docs/sdd/2026-11-17-bench/variants.md`, variant 3.

Mechanism: a partial fix that misses a parallel code path gets the second site.

Why repeat it: never read on tasks that did not shape the sentence, and it is the config of the nightly entries since 11-16.

Measure that should move: final patches that touch 2 or more source files; guard: patches that touch a source file the control never touches.

Kill: multi-file final patches not above the control and resolved not above the control; or more than 2 extra calls before the first edit in median.
