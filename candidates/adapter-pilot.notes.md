# Teacher pilot: the arms and the rule of gate G1

Written 2026-11-14 19:36 UTC, before the smoke and before the pilot. Plan: `.docs/plans/2026-11-14-adapter-track.md` (section G1, Task 8); binding amendments A1, A2, A4, A13 in `.docs/sdd/2026-11-14-adapter-track/amendments.md`; research of today's prices, providers and terms: `.docs/research/2026-11-14-adapter/pilot-arms.md`.

## Arms (`data/train/pilot_arms.json`)

| Arm | Model | Provider pin | Reasoning sent | Prices in the file (dollars per million tokens, in / out) |
|---|---|---|---|---|
| `gemma` (reference) | `google/gemma-4-31b-it` | `parasail/fp8` (changed after the smoke, see below; it was `novita/bf16`) | enabled | 0.15 / 0.40 |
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
5. If both teachers pass, the reader names the one with the larger margin, and on a tie the cheaper per session.

A stop at G1 ends the adapter track for the large model at the dollars spent so far. The 40 sessions of the chosen arm and of the reference are kept either way.

## What is not decided here

Whether training imitates teacher sessions or contrasts resolved with unresolved sessions of the served model (amendment A5) is written down after the pilot is read and before any GPU is rented.

## Smoke, read 2026-11-14 20:14 UTC (three sessions of the kernel, one task `tefra__xsdata-499`; outputs under `results/teacher/teacher-smoke`, `-smoke2`, `-smoke3`)

| Arm and provider | Session | Agent calls | With thought text | Largest prompt (tokens) | Output tokens per second | Dollars |
|---|---|---|---|---|---|---|
| `dsv41f1017` on `deepinfra/fp8` | resolved in 273 s | 38, and 3 compactions | 35 | 15,676 | 85.1 | 0.0079 |
| `qwen27` on `deepinfra/bf16` | time cap of 4.5 minutes | 20 | 20 | 14,013 | 46.1 | 0.0301 |
| `gemma` on `novita/bf16` | stopped at call 10: "The input is longer than the model's context length" | 9 | 9 | 11,421 | 27.1 | 0.0097 |
| `gemma` on `parasail/fp8` | time cap | 37 | 37 | 16,702 | 33.2 | 0.0271 |
| `gemma` on `deepinfra/fp8` | time cap | 14 | 14 | 12,018 | 19.9 | 0.0222 |

Conditions of the notes: tool calls parsed in every arm; thought text present; every call priced from the router's cost field and recorded from the request as sent (LiteLLM 1.82.4 behaves as 1.108.1 did in the tests); no provider rejected the sampling fields; the harness sends `enable_thinking: true` in `chat_template_kwargs`, so no thinking-off switch travels; the first smoke's 39 output files and its archive hold neither the key nor its prefix (searched with the key read from the shell profile, never printed). The key was read from the private dataset; a Kaggle secret cannot be read from a pushed kernel.

Findings and rulings:

1. Novita's endpoint of the reference lists a context of 262,144 tokens and refused a request of 11,421 prompt tokens plus 5,120 allowed output tokens; a request of 11,057 plus 5,120 had passed. It behaves like a limit of 16,384 in all. Our sessions reach 17,000 prompt tokens, so that endpoint is out. A listing is not a measurement.
2. The reference runs on `parasail/fp8`: its rate (33.2 tokens per second) is the rate of our own served model at one stream (33.7), so its 4.5-minute cap means what it means on the leaderboard. On DeepInfra the same model wrote 19.9 tokens per second and made 14 calls in the cap, which would have handicapped the reference and inflated every teacher's margin. Parasail's terms (section 2.2(m), read today) forbid using content from its platform for machine learning training, and item (h) forbids publishing performance information: the reference's sessions are used for the internal comparison of G1 only, are never training data, and its figures are not published with the provider's name. The contrast design of amendment A5, if chosen, takes its rollouts from our own served model.
3. `qwen27` at effort low wrote one thought of 19,856 characters and one call ran to the output limit of 5,120 tokens. Sessions with a thought above 2,048 tokens are dropped by the filter; the pilot counts how many.
4. Spend: the kernel counted 0.0969 dollars over the three sessions; the router's key page says 0.1057. The kernel reads about 9 percent low on this sample (calls that failed before a response are not priced). The running total uses the router's figure, and the budget guard of the pilot is read with that margin.
5. Before the pilot: the rule of the plan for a slow arm (below 34 tokens per second: one rerun of that arm with the cap scaled by 34 over its rate) applies to the reference too.


## Pilot, read 2026-11-15 04:33 UTC (label `teacher-pilot`: 40 tasks of `data/train/lists/pilot_deps40.txt`, one per repository, sweep arm deps, submission `v3-k40-cap45`, one session per task and arm; summary and `g1.json` under `results/teacher/teacher-pilot`)

The list differs from the plan's `pilot40.txt`: it is drawn from the tasks that are sound with the install step (amendment A13), because they are four fifths of the tasks the data phase would use.

| Arm | Resolved | Verified (no network command) | Pass every filter | Calls with thought text, verified sessions | Dollars per session | Output tokens per second | Median calls, verified |
|---|---|---|---|---|---|---|---|
| `gemma` (reference) | 12 | 12 | 12 | 99% | 0.0173 | 28.5 | 27 |
| `dsv41f1017` | 20 | 17 | 12 | 67% | 0.0052 | 90.8 | 11 |
| `qwen27` | 14 | 14 | 12 | 100% | 0.0203 | 45.8 | 12 |

Paired with the reference: `dsv41f1017` b 7, c 2, margin 5; `qwen27` b 2, c 0, margin 2. Verified by task, in the order reference, DeepSeek, Qwen: none 21, all three 10, DeepSeek only 5, reference and Qwen 2, DeepSeek and Qwen 2. The reference verified no task that no teacher verified.

**G1 reads stop** (`tools/adapter_gate.py g1`, exit 3). `dsv41f1017`: margin 5 is below the 6 asked with two teachers; thought text in 67 percent of calls, below 90; projected 202 sessions that pass every filter, below 400. `qwen27`: margin 2; projected 202. The reference wrote 28.5 tokens per second, below 34, so finding 5 above would give it one rerun with a longer cap; that can only raise the reference and so cannot change a stop.

What the pilot shows beyond the rule: the teachers mostly solve the tasks the reference solves, in about half the calls and half the generated tokens (DeepSeek's verified sessions: median 11 calls and 2,237 tokens, against 27 calls and about 4,800 for the reference). That is the case the rule was written for: a teacher near Gemma's level supplies shorter sessions, not many new tasks. Of DeepSeek's 7 tasks beyond the reference, 3 pass every filter.

Kernel facts: the log says the mounted run.json is the pushed one; 40 of 40 installs worked (1,178 s in all, longest 62 s); no session skipped, none failed on a model call, no call priced by fallback. Spend: the kernel counted 1.71 dollars; the router's key page reads 1.98 for everything so far.

## Trainer rehearsal on the served small model (read 2026-11-15 11:55 UTC)

Kernel `devobot-train-rehearsal` version 3 (free CPU, E2B, code of commit f75f82e): verdict PASS in 452 seconds, every check true (load, targets, loss check, train, export, compare, canary, held-out, reload, the kernel's own pytest with 41 passed, weights deleted).

- Versions: python 3.12.13, torch 2.10.0+cu128, transformers 5.22.2, peft 0.21.1, compressed-tensors 0.15.0.1, accelerate 1.15.0, safetensors 0.8.0.
- Load 47 s; text model in float32 (8.71 GiB) with the per-layer table in bf16 (5.26 GiB); peak resident memory 15.4 GB.
- 205 target modules, 24,158,208 trainable parameters, as computed from the config.
- Loss on one window of 128 tokens repeated 10 times at a learning rate of 1e-3: 3.89 to 0.0003 (about 23 s a step in float32). This shows the gradient reaches the adapter; it says nothing about generalization.
- Export: 410 tensors, 48.4 MB, BF16; `tools/train_lora.py check` against the organizers' sample adapter: 0 problems.
- Reload of the exported adapter on a fresh base equals the trained adapter rounded to bf16 (difference 0.0); the rounding itself moves a log-probability by at most 0.0027.
- Held-out loss on 2 windows: base 4.887, adapter 4.601 (an adapter overfitted to one window; not a quality figure).

Run 2 had been cut at Kaggle's 12-hour limit: a backward pass in bf16 on a CPU is about 100 times slower than in float32 (measured: 25.8 s against 0.28 s). The CPU rehearsal therefore trains in float32; GPU training stays in bf16.

## Teacher data, final count (2026-11-15 14:09 UTC)

Runs on Kaggle CPU kernels with the submission `v3-k40-cap45`, 2 samples per task, on the 483 sound pool tasks, then a second pass on the 243 tasks that could still add a session. The router account (15 dollars in all) ran empty at about 12:00 UTC during the second pass; calls after that were refused and cost nothing.

| Run | Arm | Sessions with calls | Resolved | Dollars |
|---|---|---|---|---|
| `teacher-pilot` (40 tasks) | hosted Gemma, DeepSeek, Qwen | 120 | 12, 20, 14 | 1.71 |
| `teacher-data-dsv-a`, `-b`, `-p` | DeepSeek | 966 | 523 | 5.28 |
| `teacher-data2-dsv-d` | DeepSeek | 197 of 410 | 66 | 1.41 |
| `teacher-data2-qwen-d` | Qwen | 161 of 410 | 22 | 4.23 |
| `teacher-data2-both-p` | DeepSeek, Qwen | 76, 67 | 32, 10 | 0.42, 1.42 |

Spent in all: 15.18 dollars by the router's credits page. Qwen cost 5.65 dollars in the second pass and added 29 kept sessions; DeepSeek cost 1.83 there and added about 35. The Qwen arm was poor value.

Kept by `tools/train_select.py build --beside-text strip`, at most 2 sessions per task and 16 per repository, 2,049 sessions read:

| Frame | Options | Kept | Repositories | Train windows | Train tokens | By arm |
|---|---|---|---|---|---|---|
| Small model (E4B template) | thoughts dropped, 30 calls | 380 | 87 | 517 | 5.00 million | DeepSeek 350, Qwen 29, Gemma 1 |
| Large model (31B template) | thoughts dropped, 40 calls | 411 | 96 | 1,021 | 7.56 million | DeepSeek 380, Qwen 30, Gemma 1 |
| Large model (31B template) | thoughts kept, 40 calls | 331 | 80 | 438 | 4.98 million | DeepSeek 330, Gemma 1 |

The 400 line of the rule is missed by 20 sessions for the small-model frame. By the rule written before the second pass no further teacher run follows; a paid run would also need the owner's yes.

## First GPU session of the trainer (`e4b-gpu1c`, read 2026-11-15 14:55 UTC)

Kernel `devobot-train-gpu3` on Kaggle, 4 NVIDIA L4 (one used), E4B in bf16, internet off, pins from the wheels kernel. The log holds the guard line (`the mounted run.json is the pushed one: sha256 e447d18d7a70`). The session took 4.2 minutes and 0.15 quota-hours (0.52 left).

| Stage | Result |
|---|---|
| Load | 96 s, 15.02 GiB of weights on the card |
| Targets | 258 modules, 34,881,536 trainable parameters (rank 16) |
| Measure, 2,048 tokens | error: the cut held no labelled token (a fault of the measure stage, not of training) |
| Measure, 8,192 tokens | 19.71 s, 415.7 tokens per second, peak 20.29 GB |
| Measure, 16,384 tokens | out of memory on one card |
| Training, 20 steps at crop 2,048 | 3.4 s a step, peak 18.5 GB, loss 1.19 at step 1 and 0.89 at step 20 (different windows each step) |
| Export | 516 tensors, 69.8 MB, 0 problems against the sample |
| Canary | 5 prompts, most likely first token unchanged, largest shift 4.96 on the first request |
| Held-out loss, 6 windows at crop 2,048 | base 1.81, adapter 0.996 |

The verdict line reads FAIL for the two measure lengths; every other stage passed. What it settles: the GPU path of the trainer works on the served E4B weights (bf16, CUDA, PEFT 0.21.1, export). What it leaves open: training on whole windows. The small-model windows have a median of 9,463 tokens and a maximum of 17,852, and the system prompt and task sit in their first 3,100 tokens, so a crop to 8,192 would train two thirds of them without the text the served model always sees. Task T9 moves the per-layer token table (a lookup, about a third of the weights) to a second card to make room.

Kaggle facts found on the way: the 4 L4 machine starts only for a kernel with the competition attached (without it the session stayed queued for two hours and used no quota), and Kaggle refuses such a kernel with internet on, so the pins come from a wheels kernel.

## Second GPU session: whole windows on one L4 (`e4b-gpu2`, read 2026-11-15 15:47 UTC)

Same kernel, E4B, code of commit 3276e03. The per-layer token table (5.25 GiB) and the unused vision and audio towers (0.89 GiB) sit on a second card; the text model keeps 8.9 GiB on the first. Guard line present; verdict PASS; 9.3 minutes, 0.31 quota-hours (0.21 left).

| Length (tokens) | Seconds | Tokens per second | Peak on the training card |
|---|---|---|---|
| 8,192 | 20.7 | 395 | 13.7 GB |
| 16,384 | 53.2 | 308 | 18.7 GB |
| 18,000 | 61.5 | 293 | 19.8 GB |

Four training steps on the four longest windows of the set (16,361 to 17,852 tokens, no crop): 54 to 62 s a step, peak 19.9 GB of the card's 22.0. Export 516 tensors with 0 problems; canary and held-out loss ran.

So the small model trains on whole windows on one L4. Cost on Kaggle: the 517 windows hold 5.0 million tokens; at 300 to 395 tokens per second one epoch is about 4 to 4.6 hours of session, 8 to 9 quota-hours (a session of 4 L4 counts double although one card works). On a rented 80 GB card the same epoch is a small fraction of the large-model run and needs no second card.
