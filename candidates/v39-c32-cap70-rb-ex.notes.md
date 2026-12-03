# v39-c32-cap70-rb-ex: v37-c32-cap70-rb with scratch scripts kept out of the patch, on the owner's word

Built 2026-11-27 on the owner's word ("збирай A новою версією v38 і починай C"), after the recount of the owner's item on prompt rules that are not followed. The number v38 was taken at 08:55 UTC the same day by `v38-c32-cap70-rb-rw`, so this config is v39. The parent `v37-c32-cap70-rb` (zip f15bac2c) has a bench run behind it (check `v37v`, 31 of 73) and is armed for the 11-28 place, so it is untouched and the change is a new config. Notes written before any run. Not armed.

## The change

One line of the status script in `prompts/system.md` is replaced by two. Nothing else differs from the parent.

```
grep -qsF '/repro*' /workspace/.git/info/exclude || ( mkdir -p /workspace/.git/info && echo '/repro*' >> /workspace/.git/info/exclude ) 2>/dev/null
s=$(( $(git ls-files -o --exclude-standard | grep -c '\.py$') + $(ls /workspace | grep -c '^repro.*\.py$') ))
```

1. The first line writes the pattern `/repro*` once into the repository's local exclude file. An untracked path at the top of the repository whose name starts with "repro" then stays out of the patch.
2. The second line keeps the scratch counter of the parent alive: a file hidden by the pattern is no longer listed by `git ls-files -o --exclude-standard`, so top-level `repro*.py` files are counted beside it. The message for a scratch script with no library file changed fires as in the parent.

Kept as in the parent: every sentence of the prompt, including "never create scratch files inside the repository"; 32 calls, 7.0 minutes, temperature 0.2, top_p 0.95, max_output_tokens 8,192, thinking 4,096, 80 turns, 240 s per command, 5 tools.

Zip `results/bench/v39-c32-cap70-rb-ex.submission.zip`, sha256 6159e71c6c53c120c7adaaccf740f31d7c5fb7036849132df8a3c750ff0e73ac. The packer's only PROBLEM is the every-task-at-the-cap line for the 7.0-minute cap (15.8 h against the 12 h budget), as for the parent; the cap is the owner's decision, so the zip was written with `pack.zip_submission`. Against the parent's zip only `prompts/system.md` differs. Brace groups: `{problem_description}` and `{hints?}` only. `tests/test_pack_checks.py`: 151 passed.

Tokens, tokenizer of the 31B serving bundle (parent in brackets): prompt without the issue 3,013 (2,943); status script 535 (465).

## Mechanism

The harness builds the patch with `git add -N .` and `git diff --binary _swegemma_baseline`, at `submit_patch` and at the end of a session (`swegemma/tools/execution.py:86-89`, `swegemma/harness/agent_runner.py:1057-1061`). `git add` skips untracked paths named in `.git/info/exclude`. The status script is copied by the model in its first call and run at the start of every command, so the pattern is in place before any scratch file exists. No sentence asks the model for anything new: the rule the model does not follow is taken over by a script it already runs.

## What the records say for it

- The rule is not followed as a sentence. Four `plain40` runs: 17 of 90 lost patches and 4 of 49 resolved patches carry a file outside the reference patch; they are scratch scripts at the top of the repository, not test files (the harness strips test files). 23 of the 24 scratch `.py` names start with "repro". A top-level `repro*` file is in 20 of the 139 patches of those runs and in 3 of 60, 2 of 61 and 7 of 64 patches of the bench checks `v32v`, `v36v`, `v37v`.
- Delivery of the script: in `v37v` `/tmp/st` was created in 73 of 73 sessions, its body copied exactly in 72, and the replaced line was present word for word in 73.
- Reference patches: 130 new files in 1,435 tasks, none at the top of a repository, so the pattern hides no file a reference fix adds in our task sets.
- Checked here without a model, parent and new script side by side on twin toy repositories under dash, bash and busybox sh (the toy path in place of `/workspace`): the same status line on a clean tree and with a scratch script before any submit, the scratch message on the third scratch call in both; the exclude file holds the pattern once after 8 calls; it is created when `.git/info` is missing; the script works from a subdirectory; exit status 0, nothing on stderr. Patch as the harness takes it: with `repro.py` and `repro_out.txt` only, 2 files for the parent and 0 for this config; with a source edit, a new module and `check_layers.py` added, 5 files against 3 (the source edit, the new module, and the scratch name outside the pattern).
- Found by the same test, a second difference: in the parent the `git add -N .` of `submit_patch` makes a scratch `.py` appear in `git diff --name-only HEAD`, so after a submit the status line reads "source files changed: 1; ok" with no library file changed, and step 5 tells the model to trust that number. Here the count stays 0 for `repro*` names and the scratch message goes on. For scratch names outside the pattern the parent's behaviour stands.

## What the records say against it

- No record shows that a scratch file in the patch costs a task: 4 of the 49 resolved `plain40` patches carry one. A clean patch by itself is not expected to add resolved tasks.
- The true "patch size 0" reaches few sessions. `plain40`: 8 patches hold only scratch files, 7 of those sessions got a size above 0 from `submit_patch`, and in 5 every file is under the pattern: 5 of 160 sessions, a ceiling and not a forecast. Bench checks: only files outside the reference in 1, 3 and 6 patches (`v32v`, `v36v`, `v37v`), and those sessions called `submit_patch` in 0, 0 and 1 case (the 1 is a new rule module, not a scratch script): they ended at a limit, where an empty patch and a scratch-only patch score the same.
- Not covered: data files written for a check (`settings.yaml`, `settings.toml`, `A.md`) and scratch names outside the pattern (`verify_form_urlencoded.py`, `check_layers.py`, `model_def.py`). In 3 of the 8 scratch-only `plain40` sessions a data file stays in the patch.
- A hidden task whose fix adds a new top-level path starting with "repro" would lose that file. None among 130 new files of 1,435 reference patches; the hidden repositories are not known.
- The sentence of step 5 "A scratch file also gives a size above 0" no longer holds for `repro*` names. It is kept so that the config differs by the mechanism alone.
- Time: 70 more tokens typed once per session, 2.1 s at 33.7 tokens per second (Kaggle, one stream) and 3.3 s at 21.4, so 0.07 to 0.11 h over 120 tasks on top of the parent, whose bench check projects 10.82 h at the scorer's speed, above the 10.5 h line. No run of this zip measures its time.
- Everything listed against `v37-c32-cap70-rb` stands.

## Measures that should move

- Patches that carry a top-level `repro*` file: 0 (control 7 of 64).
- Sessions whose first command holds the exclude line as written: 90 percent or more.
- Sessions that hold only scratch files and call `submit_patch`: the answer reads size 0; counted with what the next call was.
- Resolved tasks: not expected to move; gained and lost against the control, both counts.

## Kill line

The parent's lines (projection for 120 tasks above 10.5 h; `/tmp/st` created in fewer than 90 percent of sessions; edits applied at once under 85 percent; resolved 3 or more under the control on the same tasks), and three of its own: a patch that carries a top-level `repro*` file from a session whose `/tmp/st` holds the line as written; a file of a reference patch left out by the pattern; text of the status script on stderr in a tool result.

## Control

`v37-c32-cap70-rb`: bench check `v37v` (31 of 73) for a bench run at the same load, or the same Kaggle session for a timing run.
