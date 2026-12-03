# bench-review

A review session, not an entry. Its workspace starts with a patch of an earlier session of ours already applied (`tools/kaggle_teacher.py run --start-patches`, the patches chosen by `tools/review_select.py select`), and the session is not told whether that patch passed.

Two changes from `candidates/v3-cap39`; `agent.yaml` and `configs/sampling.yaml` are the same files.

1. `prompts/system.md` is rewritten for the review.
   - Opening: the workspace already holds a patch for the issue, applied and not committed, and its verdict is not given. The sentence that the issue text is the specification is kept.
   - "What counts" is kept, without the sentence "An unedited tree always scores zero, so a plausible early edit beats a perfect analysis that runs out of budget": the tree is not unedited here, and the sentence pushes toward an edit.
   - Procedure, five steps in place of the five of the original: read the patch with `git add -N . && git diff` (the kernel applies the start patch with `git apply`, so the files it adds are untracked and plain `git diff` leaves them out: 37 of the 172 start patches add a file, 16 consist of added files only; the harness runs the same `git add -N .` before it takes the final patch); answer one question, "what input, default, or public caller could still violate this issue after this patch?", and point to evidence in the repository (a caller of the changed code, a sibling implementation, an existing test); run one focused check; make at most one revision if the check exposes a defect, otherwise leave the patch as it is; call `submit_patch`.
   - Kept word for word from the original where they still apply: the search and read commands (`git grep -nF`, `sed -n 'A,Bp'`, 60 lines), the check commands (`python3 -c`, the heredoc form, no scratch files or debug prints), the edit mechanics (small `new_string`, `old_string` of at most four lines, one retry, then the script fallback), `submit_patch` as the last call, the one-sentence summary.
   - Rules: the thought limit, one tool call per step and the style rule are kept. "Never conclude that no change is needed. Every task requires a source modification." is removed: leaving the patch as it is must be allowed.
   - Removed with the original procedure: the specification restatement in the first message, "Edit early", the run of the module's existing test file, the patch-size-0 sentence. The prompt is 2,571 bytes against 3,505.
2. `eval_config.yaml`: `max_time_minutes: 2.0` (was 3.9) and `max_tool_calls: 16` (was 40). A review is one read, one search, one check and at most one revision, so it gets about half the time of a full session and no room for a second exploration.

Why the question is fixed: an open "review this patch" lets the model restate the patch and submit. The question asks for a case outside the patch (an input, a default, a caller), and the evidence rule ties the answer to something in the repository that a command can show.

Pack: `.venv/bin/python tools/pack.py candidates/bench-review --no-zip` passes.
