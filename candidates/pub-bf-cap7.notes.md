# Candidate pub-bf-cap7: notes

`candidates/pub-bf-cap7/` is `candidates/pub-bf/` (the public Budget-Fit files, see `pub-bf.notes.md`) with the time cap lowered from 8 to 7 minutes and the array-argument tool removed from the tool list. It has not been run by us on any dev set.

## The change, complete

- `eval_config.yaml`: `max_time_minutes: 8` became `7`.
- `prompts/system.md`, lines 32 and 33: "8 minutes" became "7 minutes" in the budget heading and in the sentence under it, so the prompt agrees with the budget the harness states.

- `agent.yaml`: the line `  - get_code_subgraph` is removed from `tools`. It is the only built-in tool with an array argument; a community report says the scorer's vLLM tool parser can loop forever on some array arguments, after which every later task gets no model (`.docs/research/research_notes/Winning the Gemma 4 agent competition/competitor_intelligence.md`, section 3). The prompt already tells the model not to use the graph tools. The other two graph tools stay declared, as in the public files.

Nothing else differs (`diff -r candidates/pub-bf candidates/pub-bf-cap7` shows those four lines). `configs/sampling.yaml` keeps the public sha256.

| File | Bytes | sha256 |
|---|---|---|
| `agent.yaml` | 292 | `5173004afbd656a35a686a7c3132d3bf797d43d3b43f46a762bb35195b8103dc` |
| `eval_config.yaml` | 94 | `ab47233d109f4862350dbe37f1b6d813387330ab760f17156eebffb97f3f2e8e` |
| `prompts/system.md` | 4,683 | `6c26633a6d05b60e1b57cba9e1ec92061c1c74c2ff4782711a13672127b71e76` |

Zip: `results/candidates/pub-bf-cap7/submission.zip`, sha256 `b839db86d18db289e55b5a5181deec5b52568e32e32e46909288e15c4b0ca406`, built with `pack.zip_submission` (four members, the same names as the scored v0 zip).

## Why 7 minutes and not the public 8

- The public notebook `one-bundle-three-outcomes-0-24-0-17-no-score` reports that a bundle of the same family with the same limits (28 calls, 8 minutes) drew 0.24, 0.17 and "exceeded the allowed runtime" on identical bytes, and that the same bundle with only the cap lowered to 7 minutes and the prompt line changed to match finished and scored 0.15 (one draw). Its authors project from 101 local runs that 7 minutes saves 40 to 45 minutes of run time at their estimate of the scorer's speed and loses at most one solved task in 30.
- Our own scored run (v0, 4.5-minute cap) took between 10.29 and 10.95 hours from sending to score, so a config whose sessions run longer than v0's has little room.
- A run over 12 hours scores nothing and uses the day's only slot.

## What is not known

- These exact bytes have no scored run. The 10 public draws (mean 10.00 of 58, SD 1.56 pooled) belong to the 8-minute files with nine tools declared.
- How often the 8-minute files time out: the public census counts only runs that got a score.
- The effect of the 7-minute cap on the score. The public projection (at most one solved task in 30) comes from local runs of a sibling prompt.

## Checks it does not pass

`tools/pack.py candidates/pub-bf-cap7 --no-zip` reports one problem: the worst case (every task at the cap) is 15.8 h. There is no dev timing run, so the time gate has nothing to size it from. It is entered with the watcher's `--no-gate` and the reason logged. This is an exception to the rule that a candidate brings its own timing evidence; the evidence used instead is the public record above.
