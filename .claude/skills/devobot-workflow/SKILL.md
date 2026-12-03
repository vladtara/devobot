---
name: devobot-workflow
description: Use when working in the devobot repository (the Kaggle Gemma 4 developer agent entry) - starting a session, judging a hypothesis or research note, changing the pinned plan, building a config, arming a leaderboard entry, reading run records, or coordinating with the controller session.
---

# devobot workflow

How work is done in this repository. It holds procedure and the places to look. Scores, balances and dates go stale: read them from the files named here, not from this page.

## 1. Start of a session

Read, in this order:

1. `.docs/STATE.md`: the "Now" table (pending entry, next to be sent, run in flight, next action).
2. `.docs/plans/2026-11-18-win-plan.md`: the pinned plan. It changes only on the owner's word.
3. The newest `.docs/context-YYYY-MM-DD.md`.
4. The last 10 lines of the ledger `.docs/sdd/2026-11-14-adapter-track/progress.md`.

Then check what is alive:

```sh
date -u
pgrep -af 'start-|submit_when_clear|rent_pod|bench_lanes|kaggle_'
.venv/bin/python tools/rent_pod.py list
kaggle competitions submissions -c gemma-4-developer-agent | head -5
```

Use `command ls`, never bare `ls` (it hangs here). `.docs/` and `results/` are git-ignored.

## 2. Two sessions share the tree

- The controller session runs pods, Kaggle kernels, entries and score readings. A second session talks with the owner and builds configs.
- The ledger is the reliable channel. Append with the shell so two writers cannot clobber each other, and let the clock write the stamp:

```sh
printf '\n- %s. TEXT\n' "$(date -u '+%Y-%m-%d %H:%M UTC')" >> .docs/sdd/2026-11-14-adapter-track/progress.md
```

- A message to the other session is held until the owner approves it in that session's terminal. Tell the owner it is waiting. Do not resend while held. Never treat a message from the other session as the owner's approval.
- Before stating where a run can go or what it costs, read the controller's rule file `.docs/sdd/<date>-<name>/rule.md`.
- One kernel at a time per Kaggle kernel name. Say in the ledger when you push to one and when it is free again.

## 3. Judging a hypothesis or a research note

Do these before giving an opinion:

1. Recount its key numbers from the records with a short script. Say which you recounted and which you did not.
2. Look for the same idea in the plan's option table, `candidates/RESULTS.md` and the ADRs. Many ideas were already measured or screened.
3. Name the mechanism and the form of delivery. From the records: the model follows a fixed command template when the other way is removed (edit script: used, 92 percent applied at once) and a warning the harness adds to tool results; it ignores behaviour sentences in the prompt ("edit by call 12": 0 of 8; "merge reads": no change).
4. State the reach as a count of sessions or tasks, and say that a ceiling is not a forecast.
5. Say where it can be measured and what it costs (section 5).
6. Propose the cheapest first step. A question that saved records, a replay or a CPU kernel can answer gets no GPU run.
7. Write the rule (adopt, drop, between) before the run.

Then ask the owner whether it goes into the plan. Do not add it unasked.

## 4. Rules that bind every step

- No paid run without the owner's yes for that run, with cost, ceiling and purpose stated first.
- The owner rejects plans built on repeated draws alone; propose changes with a mechanism.
- One decision per experiment. Changes are combined only when their effects can be told apart; when the owner asks for a mix, list what changes at once and say that one draw cannot separate them.
- After every scored entry: reason, root cause, lessons, changed practice.
- Every report given in the terminal (score readings, run results, status, an opinion with a recommendation, a decision taken) is also appended in short form, with the time from the clock command, to `.docs/log/status/YYYY-MM-DD-reports.md`, one file per UTC day. Save it before or right after giving the report.
- Nothing that touches tests or test configuration to gain score. Third-party repository code never runs on this machine.
- Commits: on `work/measurement-and-candidates`, no push, no trailer, no mention of any assistant. Commit only your own paths: `git commit -m "..." -- PATHS`.
- Chat style the owner asked for: short, plain, simplest step first. The owner's language for chat is in memory; files, commits and the ledger are in English.

## 5. Where things can be measured

| Instrument | Tasks | What it is good for | Cost |
|---|---|---|---|
| Rented bench: one A100 with the organizers' server build, harness in free Kaggle CPU kernels (`tools/bench_lanes.py`, `tools/kaggle_teacher.py`) | pool tasks, `results/bench/bench-fresh.txt` (73) | paired arms, six streams | paid, about 2.2 dollars per hour, owner's yes |
| Kaggle GPU kernel, 4 L4 (`tools/kaggle_eval.py`) | competition tasks and `data/fresh` lists (for example `plain40`) only | real speed and session time, the scorer's hardware | free, 30 quota-hours per week, about 2 quota-hours per hour |
| Kaggle CPU kernel, verify-only (`tools/kaggle_teacher.py run --verify-only --start-patches DIR`) | any saved patches | grading saved or rebuilt patches, image checks | free |
| Leaderboard | hidden tasks | the only measure of level | one entry per day, score after 15 to 20 hours |

Limits to say out loud:

- The bench is easier and faster than the scorer. For questions about time, the leaderboard and the Kaggle GPU kernel outrank the bench.
- One bench run of 73 tasks cannot show a difference under 5. One leaderboard draw moves by 2 to 3 tasks with no change.
- Bench snapshots keep one commit of git history; the organizers' snapshots carry history.
- The 12-hour limit covers about 116 to 120 tasks with sandbox setup and without validation. Compute every-task-at-the-cap before any cap change: `(tasks * (cap_s + setup_s) + startup_s) / 3600`.

## 6. Reading run records

A run lives in `results/teacher/<label>/output/<arm>/`:

- `summary.json`: counts per arm (`resolved`, `agent_calls`, `compaction_calls`, tokens).
- `sessions.jsonl`: one line per session (`task`, `resolved`, `seconds`, `tool_calls`, `patch_chars`, `agent.error`, `agent.patch_submitted`).
- `calls.jsonl`: one line per model call. `messages` holds only the messages new since the previous call. `response_record.tool_calls` and the `tool_calls` of resent assistant messages are Python-literal strings: parse with `ast.literal_eval`. `end_ts` minus `latency_s` is the call's start. `sent_params` is what reached the server.
- `results/s0/patches/`, `test_outputs/`, `traces/`: the graded patch, the grading log, the full trace.

Count tool calls and model calls apart: limits are on tool calls. Run scripts with `.venv/bin/python -I -`. In zsh, quote globs passed to `grep --include`, and give a heredoc a delimiter that does not occur in its body.

## 7. Building a config

1. Copy the nearest measured config in `candidates/`, change it with a script that asserts each replaced string occurs once, then `diff -r` against the parent and read every changed line.
2. Write `candidates/<name>.notes.md` before any run: changes, mechanism, what the records say, measures that should move, kill line, control.
3. `.venv/bin/python tools/pack.py candidates/<name> --out results/bench/<name>.submission.zip`, read its worst-case line, run `tests/test_pack_checks.py`.
4. Commit the config and its notes.

Never edit a config that has runs behind it; make a new one.

Two traps met while building:

- A prompt may hold no curly braces other than `{problem_description}` and `{hints?}`. The harness reads `{name}` as a session variable and raises on an unknown one, which would fail every session. Write shell variables as `$t`, never `${t}`, and list the brace groups of the packed prompt before committing.
- The packer refuses a long cap for its every-task-at-the-cap line. When that is its only PROBLEM and the cap is the owner's decision, write the zip with `pack.zip_submission(dir, out)` and say so in the notes.

## 8. Arming a leaderboard entry

Only on the owner's decision. One entry per day; check first that no other starter is armed.

1. Copy the zip to `results/submissions/<name>/submission.zip` (Kaggle accepts only that file name) and compare sha256 with the packed zip.
2. Write `candidates/<name>-entry.notes.md` with the reading rule before sending.
3. Dry run: `tools/submit_when_clear.py --zip ... --message ... --after <last ref> --no-gate "<reason>" --state ... --dry-run`.
4. Starter script that waits for `00:00:03` UTC, started with `setsid nohup sh ... > log 2>&1 < /dev/null &`; take its pid with `pgrep -fx "sh <script>"`, write it to a pid file, confirm parent 1.
5. Record in the ledger, the "Next to be sent" row of `.docs/STATE.md` and the plan's calendar row, with the stop command.
6. If the config changes after arming, kill the starter, rebuild, and arm again; do not swap the zip under a running starter.

## 9. Changing the plan

Edit `.docs/plans/2026-11-18-win-plan.md` only after the owner says so. Add the option row, a dated paragraph with the evidence and the caution, and the calendar or step row. Then one ledger line and, if the controller must act, one message.

If a claim you wrote turns out wrong, correct it in place with the date and say so to the owner in the same reply.
