# Teacher pilot: the arms and the rule of gate G1

Written 2026-11-14 19:36 UTC, before the smoke and before the pilot. Plan: `.docs/plans/2026-11-14-adapter-track.md` (section G1, Task 8); binding amendments A1, A2, A4, A13 in `.docs/sdd/2026-11-14-adapter-track/amendments.md`; research of today's prices, providers and terms: `.docs/research/2026-11-14-adapter/pilot-arms.md`.

## Arms (`data/train/pilot_arms.json`)

| Arm | Model | Provider pin | Reasoning sent | Prices in the file (dollars per million tokens, in / out) |
|---|---|---|---|---|
| `gemma` (reference) | `google/gemma-4-31b-it` | `novita/bf16` | enabled | 0.14 / 0.40 |
| `dsv41f1017` | `deepseek/deepseek-v4.1-flash-1017` (MIT) | `deepinfra/fp8` | effort low | 0.20 / 0.60 |
| `qwen27` | `qwen/qwen3.8-27b` (Apache 2.0) | `deepinfra/bf16` | effort low | 0.20 / 2.50 |

Every call carries: provider order of one, fallbacks off, the quantization, data collection denied. Dollars are taken from the cost the router returns; the prices in the file are list prices without today's discounts and price a call only when that field is missing, so a fallback errs high. Not used: GLM 5.3 Flash (its vendor's terms forbid training other models on its outputs on the vendor's endpoint, and whether that follows the weights to another host is not established) and the Crusoe endpoint of the reference (its terms forbid benchmarking).

## Smoke (cents; allowed before the sweep with arm `deps` is read)

One task per arm (`data/train/lists/pilot_smoke1.txt`), budget 0.50 dollars. Read per arm, each a condition for the pilot: the session ran to a submit or a limit without a harness error; tool calls were parsed; the response carries thought text; `cost_source` is the router's field and `request_source` is the recorded request (Kaggle has LiteLLM 1.82.4, the tests ran on 1.108.1); the provider did not reject the sampling fields the harness sends; no thinking-off switch of the harness reached the provider; the harness verified or rejected the patch; no output file and no log line holds the key. An arm that fails one of these is fixed or leaves the pilot.

## Pilot

40 tasks (`data/train/lists/pilot40.txt`: sound, at most 2 per repository), one sample per arm, concurrency 4, budget 14 dollars split evenly over the arms, agent cap of the submission (`results/candidates/31b-v3-k40-cap45/submission.zip`). Not started before the sweep with arm `deps` is read (amendment A13).

## The rule of G1, as `tools/adapter_gate.py g1` applies it (fixed now)

A teacher passes when all of these hold; the reader exits 0 when one passes and 3 when none does.

1. Coverage: every arm ran at least 90 percent of the tasks asked and has no session skipped by the budget guard; at most 10 percent of an arm's calls are priced by fallback. Otherwise there is no reading (exit 1) and the run is repaired or repeated, not interpreted.
2. Margin: over the tasks that both the teacher and the reference ran, the tasks only the teacher verified minus the tasks only the reference verified is at least 6 (two teachers against one reference; 5 with one teacher). False-pass rate of that margin for one teacher of the reference's strength: 5.5 to 15 percent (amendment A4).
3. Thought text: at least 90 percent of the calls of verified sessions carry thought text, in the teacher and in the reference.
4. Yield: the teacher's sessions that pass every filter of G2 (resolved and verified, no network command, the exclusion rule, no thought above 2,048 tokens, generated tokens within B = 7,920 from gate G0, at most 2 per task and 16 per repository), projected to the sound tasks and to 53 dollars (56 less the purchase fee), number at least 400.
5. If both teachers pass, the one with the larger projected yield is chosen; within 10 percent, the cheaper per kept session.

A stop at G1 ends the adapter track for the large model at the dollars spent so far. The 40 sessions of the chosen arm and of the reference are kept either way.

## What is not decided here

Whether training imitates teacher sessions or contrasts resolved with unresolved sessions of the served model (amendment A5) is written down after the pilot is read and before any GPU is rented.
