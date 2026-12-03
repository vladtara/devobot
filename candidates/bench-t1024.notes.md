# bench-t1024

One change from `candidates/v3-cap39`: `configs/sampling.yaml` `thinking_budget: 2048` becomes `1024`. `max_output_tokens` stays 5120. Source: `.docs/sdd/2026-11-17-bench/variants.md`, variant 1.

Mechanism: a thought that traces code by hand for about 60 s is cut near 30 s, so the model acts sooner; the shorter thought is also resent in every later prompt, so compaction comes later. In today's 12 base sessions calls over 1,000 output tokens took 835 s of 2,584 s (read: variants.md).

Measure that should move: seconds per session in calls with more than 1,000 output tokens, down by at least a third (control 70 s per session); seconds to the first source edit earlier (control median 126 s); more model calls per session.

Kill: rejected or malformed `edit_file` calls per session more than twice the control's on the same tasks; or the first edit not earlier by at least 15 s in median; or, of the tasks the control resolves, 2 or more lost beyond those gained.

Caveat: a limit variant, so the bench's speed bias against the scorer (sign unknown, mechanics.md section 1) applies to it more than to the prompt variants.
