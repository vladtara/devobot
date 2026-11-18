# bench-probe

Changes from `candidates/v3-cap39`, all in `prompts/system.md`, all one idea (a fixed probe written before the first edit and rerun after it):

1. Step 2, appended after "...not with read_file.": "Probe. Before your first edit, spend exactly one run_command on a probe: cat > /tmp/probe.py <<'EOF' ... EOF; python3 - < /tmp/probe.py. The script makes two checks and prints PASS or FAIL for each: REPORTED, the case from the issue, which fails now; ORDINARY, one normal use of the same code, which works now and must keep working. If you cannot write it from what you have read, skip it and edit."
2. Step 4, inserted before the existing test-file sentence: "After your edit, rerun python3 - < /tmp/probe.py if you wrote it: REPORTED and ORDINARY must both print PASS; if one fails, change your edit." The next sentence then begins "Then run the module's existing test file...".
3. Step 3, "Once you can name the line to change" gains "and the probe of step 2 is written or skipped", so the two steps do not contradict each other.
4. Step 4, "never create scratch files" becomes "never create scratch files inside the repository", because the probe file lives in /tmp, outside the graded tree.

Source: `.docs/research/2026-11-18-win/issue-probe-replay.md` (the owner's second agent) and `base-gemma-repair-proposal.md`, section 2.

Mechanism: 14 of 43 never-solved bench tasks came within one failing test, and hand-written probes exposed the missing behaviour on two of them. The probe is kept in a file so the rerun costs one short call instead of rewriting it.

Measure that should move: sessions that write `/tmp/probe.py` before the first edit; of those, sessions that rerun it after an edit; seconds spent before the first edit (the recorded cost of spontaneous pre-edit runs is 46 s per session, and 15 of 216 sessions probed for about 91 s and never edited).

Kill: fewer than half of the sessions write the probe; or sessions with no source edit rise by 5 or more of 73 against the control; or the median first edit request moves later by more than 40 s.

The probe is run as `python3 - < /tmp/probe.py` so that `/tmp` is not first on the import path, as with the other `python3 -` forms of the prompt.
