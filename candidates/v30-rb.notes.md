# v30-rb: the v29 build plus a short runbook of fix patterns

Built 2026-11-26 on the owner's word ("так, робимо вузький ранбук"), after the owner asked for clear examples of what to fix and where to look. Notes written before any run. Rule: `.docs/sdd/2026-11-28-runbook/rule.md`.

## Builds

One per possible base, the same base the v29 run uses (`results/kaggle/start-1128-v30.sh` reads it from the pulled v29 label):

| Config | Parent | Zip sha256 |
|---|---|---|
| `v30-v21-rb` | `v29-v21-r100` | e5b3233696063bcbff9fb98b3eeb367d1696c13fc15e93b42189e7a970c37556 |
| `v30-v26-rb` | `v29-v26-r100` | 3940793e21722918551c85ec7f2bef75c8ffbec3d04cb591d724bb42701de145 |
| `v30-v24c32-rb` | `v29-v24c32-r100` | 0aa252b32f5d8b463c247d422b1d3951c1f598486096cc9133276a5b1448181c |

## The change

One prompt section, "# Fix patterns", 381 words, placed after "# Rules" and before "# Issue". Ten rules, each with one concrete example, from the failure classes of the four 8-minute `plain40` runs:

| Rule | Class it targets (90 failed patches) |
|---|---|
| 1 twin code, 2 same bug elsewhere | missing file (28): sync and async twins, sibling copies; 13 sessions saw the missed file and did not change it |
| 3 new names with their siblings, 4 new options need a default, 5 packaging, 6 every backend | missing file: message class, defaults module, `setup.py`, one file per backend |
| 7 errors follow the module, 8 keep old calls working, 9 fix the cause, 10 nearby inputs | near miss (22), regression or changed expectation (14), several (10) |

The examples are generic; no reference patch or test text is copied.

## What the records say against it

- Behaviour rules are followed in about a third of sessions (the existing grep-after-edit line: 12 of 39 on v23, 12 of 40 on v24).
- The expected behaviour that 46 failed patches lack is in the hidden tests, not in a runbook.
- The classes come from the same 40 tasks the run uses, so a gain there overstates.
- Outside: playbooks transfer weakly across repositories; prompt changes on Gemma 4 31B in this harness were inside noise.

## Time

About 500 more prompt tokens, cached after the first call (about 0.4 ms per new token). Rules 1, 2 and 7 may add a search call in some sessions: about +10 to 20 s in those. Measured by the run.

## Packing

All three written with `pack.zip_submission` (the 8-minute builds fail only the every-task-at-the-cap line, as their parents). Brace groups: `{problem_description}` and `{hints?}` only. `tests/test_pack_checks.py`: 151 passed.
