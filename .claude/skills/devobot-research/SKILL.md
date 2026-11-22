---
name: devobot-research
description: Use when, in the devobot repository, judging an idea, a research note or another agent's proposal, scouting saved run records for why tasks are lost, sizing what a change could reach, or planning a free reading before any Kaggle or bench run.
---

# devobot research and scouting

Section 3 of `devobot-workflow` (recount, prior ideas, mechanism, reach, cost, cheapest step, rule first) still applies. This page adds where the earlier answers are, how to read the records, and the checks that changed decisions.

## 1. Search what is already answered, before proposing a step

A free reading proposed today may have been done this morning. Grep these first, newest first:

| Where | What it holds |
|---|---|
| `.docs/sdd/*/rule.md` | every reading and run rule, with a `## Result` section once read |
| `.docs/log/status/*-reports.md` | every report given to the owner, by UTC day |
| `.docs/sdd/2026-11-14-adapter-track/progress.md` | the ledger: runs, results, who holds which kernel |
| `.docs/plans/2026-11-18-win-plan.md`, sections 4 and after | options 1 to 30 with their status and dated paragraphs |
| `candidates/RESULTS.md`, `candidates/*.notes.md` | measured results and each config's reasons |

```sh
grep -rln -i 'KEYWORD' .docs/sdd .docs/log/status candidates | xargs ls -t | head   # xargs runs /bin/ls, not the eza alias
```

If the step you would propose has a `Result`, quote it and propose the next one.

## 2. Records and loaders

`scripts/records.py` loads them (run with `.venv/bin/python -I`):

```python
import sys; sys.path.insert(0, '.claude/skills/devobot-research/scripts'); import records as R
T = R.tasks()                                  # statement, test_patch, reference patch
rows = R.kaggle_rows('v23-cap80-plain40')      # id, resolved, duration_s, tool_calls, end, no_edit
steps = R.kaggle_steps('v23-cap80-plain40', task)   # trace; BudgetExceeded shows in observations
sessions, calls = R.bench_sessions('clu-C'), R.bench_calls('clu-C')
```

- Kaggle GPU runs: `results/kaggle/<label>/output/` (`report.json`, `results/task_results.jsonl`, `results/patches/`, `results/test_outputs/`, `results/traces/trace_<id>.json`).
- Bench runs: `results/teacher/<label>/output/<arm>/` (`sessions.jsonl`, `calls.jsonl`).
- `tasks_pr.jsonl` of the train and fresh sets has an empty `patch`; the reference is in `gold.jsonl`. `tasks()` merges it.

Before trusting a new reader, run it on a record whose counts are known (the ledger or `RESULTS.md` has them) and check they match. A class that is empty across every item (no "wrong file" in 90 patches) is a reader bug until shown otherwise.

## 3. Checks that changed decisions

| Check | How | Why it mattered |
|---|---|---|
| Knowledge or form | Does the change give the model a fact it lacks, or only change the form of what it already does? | A clue written from the test opened 4 of 11 tasks; a template asking the model to find the same fact opened 0: the variants failed on its own API guesses |
| Its own early probes | Read what the model ran first in recorded sessions of the same failure | If its probes already hide the fault, a new form of the same probes will too |
| Solvable subset | Split the reached sessions by how many runs ever solved the task (`sometimes`: 1 to 3 of 4, `never`: 0) | 12 losses at the call limit shrank to 3 on tasks the model can solve |
| Oracle across runs | Union of resolved tasks over runs, and the best per-task pick | 18 of 40 solved by some run, 17 by the best pick: a switch between configs adds little |
| Delivery before score | Count sessions that followed the change (strict and loose), before counting resolved | A template followed in 8 of 17 sessions says nothing about the idea |
| Time | For a change that adds calls or time, add the extra seconds per task from the sessions it touches and project 120 tasks against the 10.5 h line | 4 more calls estimated +0.5 h, above the line, before any run |
| Losses by class | Classify failed sessions with a patch: wrong file, missing file, regression, one test, several | Shows whether one mechanism covers enough tasks to build for |

## 4. Rules and verdicts

- Write the rule, with its lines, before counting. Note honestly anything read before it was written.
- If the verdict's conditions turn out too narrow for cases that plainly fit the rule's question, report both readings (by the letter, by the question) and let the owner decide. Do not move the line yourself.
- A ceiling is a count of sessions or tasks, never a forecast.

## 5. An outside note (another agent's proposal)

Recount each number it gives and mark it confirmed, wrong or not checked. Add what the recount found that the note did not say. Then give one line per option it lists: worth it now, later, or not, with the reason from the records, and one cheapest first step.

## Common mistakes

- Proposing a reading that `.docs/sdd/` already holds.
- Reading the score of a prompt change whose delivery was never counted.
- Treating a reach over all lost sessions as the reach over tasks the model can solve.
- Using `tail -2`: here `tail` needs `-n 2`. Bare `ls` hangs: use `command ls`.
