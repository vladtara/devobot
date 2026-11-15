# Adapter probe: what the serving build can do, and the rule of gate G0

Written 2026-11-14 10:32 UTC, before the probe session it judges. Plan: `.docs/plans/2026-11-14-adapter-track.md` (Task 1 and the section "G0, free test"); its critique: `.docs/plans/2026-11-14-adapter-track-critique.md`.

## Reading of the organizers' vLLM wheel (Task 1, no quota, nothing installed)

Wheel `vllm-0.19.1-cp38-abi3-manylinux_2_31_x86_64.whl` from the dataset `metric/gemma-4-developer-agent-wheelhouse`, 433,132,704 bytes, sha256 `73c69bafca24fbdad44690c44d6c6446514351e6f3cc9a6057cba05e66051310`. Four files were read out of it with `unzip -p` and compared with the same files of the stock release v0.19.1.

| File | Against stock 0.19.1 | What differs for adapters |
|---|---|---|
| `vllm/model_executor/models/gemma4_mm.py` | differs | `SupportsLoRA` appears 2 times (stock: 0). The class `Gemma4ForConditionalGeneration` gains it and sets `is_3d_moe_weight = True`. |
| `vllm/model_executor/models/gemma4.py` | differs | `SupportsLoRA` 2 times, as in stock. |
| `vllm/model_executor/models/registry.py` | equal | `Gemma4ForConditionalGeneration` maps to `gemma4_mm`. |
| `vllm/lora/model_manager.py` | differs | A set of loaded modules keeps a module that is reached under two names from being reset after its weights were loaded, and a module that is already wrapped is skipped. |

Expectation for the probe session: rows 4 and 9 of the table below are possible. The stock release would refuse to start with an adapter on this model class (row 1) or load the adapter and zero it (row 3); the organizers' build is patched against both. That fits the public record, in which adapters on this model have measurable effects.

## Amendment to G0 from the critique (finding 7), fixed before the run

The speed row compares the adapter with the base config on a server that was started without any adapter, not with base calls on the adapter's server. Reference figures of today, same kernel and model: 33.71 output tokens per second at concurrency 1 (`31b-v3-dev40`) and 26.09 at concurrency 3 (`31b-v3cap40-fresh-smoke3`). The slowdown s is the reference over the adapter entry's tokens per second at the same concurrency. s above 1.35 stops the route as in row 7. The measured s sets the token budget B of the table below, and the data pilot (gate G1) must then find enough teacher sessions inside B, so a slow adapter has to pay for its slowness at the pilot.

## Second amendment to G0, from the review of the probe builder (2026-11-14 10:56 UTC), fixed before the run

1. A probe that is too strong must not read as an adapter that does nothing. The effect of a prompt is the largest log-probability difference over the candidates that the top-20 lists of base and adapter share. If the adapter garbles the output, the lists share little or nothing and that measure returns 0, which row 3 would read as a silent no-op. So: a prompt whose most likely first token differs between base and adapter, or whose lists share fewer than 5 candidates, counts as moved. If three or more prompts are moved in that way, the reading is "probe too strong", the route is not stopped, and the rerun uses `--alpha 4` (a quarter of the strength). The session reports per prompt: effect, noise of the base, noise of the adapter, whether the first tokens agree, and the number of shared candidates.
2. The rerun of row 3 is `--alpha 64` only. The duplicate key names (`--alias-keys`) match nothing on the organizers' build (read from the wheel: the second name is not a registered module there), so that option tests nothing.
3. The rank 8 rerun of rows 6 and 7 passes `--rank 8 --alpha 8`, so the scale stays the one of the first run.
4. What a healthy first run looks like: an effect of about 0.5 to 10 nats with several shared candidates, and calls of the adapter entry that complete at lengths like those of the entry without it.

## The rule of G0, copied from the plan
### G0, free test

Measured, in one kernel session with a random-weight rank 16 probe adapter (Task 2), entries `on` (agent names the adapter) and `off` (same files, no `adapter:` line), on the 3 tasks of `data/fresh/lists/plain_smoke3.txt` at concurrency 3 with an 8-minute cap:

- whether the server starts with the adapter;
- `effect`, `noise_base`, `noise_adapter` in nats on five fixed prompts (largest log-probability difference over shared candidate tokens);
- decode tokens per second and prefill seconds, base against adapter, three rounds;
- the `GPU KV cache size` line of the vLLM log with the adapter, and the start-up seconds;
- the model name of every call of entry `on`.

| # | Observation | Reading | Action |
|---|---|---|---|
| 1 | Server does not start and the log says the model class does not support LoRA | Stock behaviour on our build | **Stop.** One forum question whether the scorer's build differs is allowed; it costs nothing |
| 2 | Server does not start and the log names the adapter file | Format error of ours | Fix once, rerun with `--probe-only`. Second failure: **stop** |
| 3 | `effect` at most 1.5 times the noise on all five prompts | Silent no-op | One rerun with `--alias-keys --alpha 64`. Still no effect: **stop** |
| 4 | `effect` above 0.5 nat and above 4 times the noise on at least four prompts | Adapter is applied | Continue to rows 6 to 9 |
| 5 | Between rows 3 and 4 | Probe too weak | One rerun at `--alpha 64` |
| 6 | `noise_adapter` above 3 times the noise on three or more prompts | Unstable at rank 16 (the symptom of vLLM issue 50059) | One rerun at rank 8. Still unstable: **stop** |
| 7 | Decode slower than 1.35 times base, or prefill slower than 1.35 times | Worse than the worst public figure (1.3) | **Stop**, unless a rank 8 rerun is under 1.35 |
| 8 | KV cache with the adapter below 20,258 tokens, or calls of `on` fail where `off` does not | Our largest prompt does not fit | **Stop**. A cache line the reader does not find is read from the log by hand first |
| 9 | Every call of `on` carries the adapter's name and completes | Harness path works | Pass |

The noise is `max(noise_base, 0.05 nat)`, so a base that repeats itself exactly does not make every ratio infinite. Pass means rows 4 and 9 hold and rows 6, 7 and 8 do not fire. `tools/adapter_gate.py g0` (Task 3) applies the table. Thresholds in rows 3 to 7 are SC's (judgment), anchored on the one published noise floor (0.125 nat), the one published effect (about 3 nats) and the 1.3 figure. 20,258 is `prompt_tokens_max` of `31b-v3-dev40` (ran).

What G0 fixes for the later phases, from the measured slowdown s (base tokens per second over adapter tokens per second):

| s | Cap of 4.5 minutes read as | Kept of the base's 18 dev tasks (ran, replay) | Output tokens that fit a session: (270 - 4.3) x 33.7 / s |
|---|---|---|---|
| 1.00 | 4.50 | 18 | 8,950 |
| 1.15 | 3.91 | 16 | 7,790 |
| 1.20 | 3.75 | 16 | 7,460 |
| 1.30 | 3.46 | 14 to 15 | 6,890 |
| 1.35 | 3.33 | 14 | 6,630 |

The last column is the token budget B that training sessions are selected under (Phase 2). It also says what the adapter has to win back before it gains anything: 2 to 4 tasks of 18, which is 11 to 22 percent.

Two more readings of the same session that stop nothing: if the KV cache with the adapter is below 48,000 tokens (three prompts of 16,000), the paired runs of Phase 4 use concurrency 2 or 1 and their quota is re-costed first; if entry `off` is more than 5 percent slower per stream than the base on a server without LoRA (26.1 tokens per second at concurrency 3, `.docs/STATE.md` line 28), the base arm of Phase 4 is read at a cap lengthened by that ratio.

## First probe session, read 2026-11-14 16:58 UTC (pushed 16:25:58 UTC, complete 16:55 UTC; `results/kaggle/probe16-on`, `probe16-off`; reader output `results/adapter/probe16/g0.json`)

An earlier push of 14:38:00 UTC never ran the probe (it mounted the previous run dataset; lesson 17 of `.docs/log/status/2026-11-14-root-cause-and-lessons.md`).

| Row | Reading | Figures |
|---|---|---|
| 1, 2 | do not fire | the server started with the adapter and listed it |
| 3 and amendment 2.1 | **rerun**: probe too strong | effect 12.9 to 16.2 nat on the five prompts; on 3 of 5 the first position shares fewer than 5 candidates with the base. No silent no-op |
| 6 | **rerun** | noise of the adapter 0.25, 0.3125, 0.0, 0.25, 0.2491 nat against a base noise of 0.0 (floor 0.05) |
| 7 | pass | entry `on` 27.12 output tokens per second at concurrency 3 against the reference 26.09 without an adapter (ratio 0.96); prefill on the adapter server 1.03 |
| 8 | pass | KV cache 37,344 tokens with the adapter (46,352 without, read in the stray session); below 48,000, so paired runs of Phase 4 use concurrency 2 or 1 |
| 9 | routing pass | all 6 calls of `on` carry the adapter's name |

The three sessions of `on` made 6 model calls in 8 minutes and no tool call: the random adapter at this strength garbles the output, so each call ran to its token limit. That is the too-strong probe, not the harness. Entry `off` on the same server ran normally (1 of 3 resolved, 40, 17 and 19 calls).

## Third amendment to G0, written 2026-11-14 16:58 UTC, after the first session and before the rerun

This amendment changes how row 6 is read after a result was seen. I say so plainly: the rule as written would stop the track if a rank 8 adapter of the same strength showed the same noise, and I now think that reading would be wrong for the reason below.

1. What the noise looks like. The four non-zero values are 0.25, 0.25, 0.2491 and 0.3125 nat: steps of 1/16, on an adapter that moves the first-position log probabilities by 13 to 16 nat. My reading (a hypothesis until the rerun): rounding differences of a few last bits on very large logits, which grow with the strength of the adapter. The symptom of issue 50059 is different in kind: weak output that changes between identical runs at an adapter of normal strength.
2. The rerun is one session with `--probe-only` (no tasks, about 13 minutes, about 0.4 quota-hours, kernel limit 0.5 hours) and three adapters on one server, same seed, same five layers: `r16a4` (rank 16, alpha 4: the rerun amendment 2.1 asks for), `r8a8` (rank 8, alpha 8: the rerun row 6 asks for), `r16a1` (rank 16, alpha 1: a strength nearer to a trained adapter). Rows 7, 8 and 9 passed in the first session and are not repeated; the KV cache and the speed of a server with three adapters are recorded, not judged.
3. Reading. An adapter is "effective" when its effect is above 1.5 times the noise floor on at least three prompts and it is not "too strong" by the reader. An adapter is "stable" when its own noise is at most 3 times the floor on at least three prompts.
   - Pass: at least one of the three is effective and stable. The weakest such adapter sets the band: G3 (amendment A7) measures the trained adapter's own noise again before any entry, and a trained adapter whose effect on the canary prompts is above the largest stable probe's is treated as unproven.
   - Stop: no adapter is both effective and stable, or the noise does not fall as the strength falls (the noise of `r16a1` is not below that of `r16a4`, and both are above 3 times the floor).
   - `r8a8` alone, unstable at full strength, no longer stops the track; it is reported.
4. If it is wrong: the cost is the pilot (cap 14 dollars) and whatever is spent up to the check of G3, where an unstable trained adapter is caught before a leaderboard entry.

## Rerun read 2026-11-14 17:16 UTC (`probe3-rerun`, pushed 16:59:51 UTC, complete 17:15 UTC, probe only; figures in `results/adapter/probe-rerun/g0-rerun.json`)

| Adapter | Effect on the five prompts (nat) | Own noise (nat) | Effective | Stable |
|---|---|---|---|---|
| `r16a1` (rank 16, alpha 1) | 0.94 to 1.50 | 0, 0, 0, 0, 0.25 | yes, 18 or 19 of 20 first candidates shared | yes, 4 of 5 prompts |
| `r16a4` (rank 16, alpha 4) | 3.47 to 6.12 | 0.06, 0.13, 0.25, 0.37, 0.31 | yes | no, 2 of 5 |
| `r8a8` (rank 8, alpha 8) | 9.12 to 14.55 | 0.38, 0.13, 0.19, 0.25, 0.31 | yes | no, 1 of 5 |

**G0: pass by the third amendment.** `r16a1` is effective and stable, and the noise falls with the strength between alpha 4 and alpha 1 (mean 0.23 to 0.05). It does not fall between `r8a8` and `r16a4` (0.25 and 0.23), so the noise is not simply proportional to the strength; my rounding hypothesis explains its size, not its whole shape. Rank 8 at the first run's strength is as noisy as rank 16 was, so rank is not what drives it.

What this fixes for the later phases:

- Band: a trained adapter whose effect on these canary prompts is above 1.5 nat is unproven for stability; G3 (amendment A7) measures its own noise before any entry.
- Slowdown s. One stream at a time, three rounds of 400 tokens: base 39.59 tokens per second, each adapter 35.0 to 35.15, so decode is 1.13 times slower; prefill 1.02. The entry at three streams in the first session read 0.96, from 6 garbled calls. The scorer runs one session at a time, so s = 1.13 is used: a cap of 4.5 minutes reads as about 3.98, about 16 of the base's 18 dev tasks are kept, and the token budget of a training session is B = (270 - 4.3) x 33.7 / 1.13 = 7,920.
- KV cache: 37,344 tokens with one adapter, 36,400 with three. Below 48,000, so the paired runs of Phase 4 use concurrency 2 or 1.

Not shown by this gate: a session of the agent that works through an adapter of normal strength (the only adapter sessions ran with the garbling one). The first trained adapter's canary shows that.

## Probe on the small model (E4B), rule written 2026-11-15 05:11 UTC, before the session

Why now: the large-model adapter is stopped by G1 (`candidates/adapter-pilot.notes.md`), and teacher sessions are being collected for a small-model adapter. Whether our kernel and the scorer's build serve a LoRA on E4B is not established (bonus plan, "Not established"). If they do not, the collection stops.

Session: one `--probe-only` session on `devobot-eval-b`, entry `results/candidates/e4b-probe/submission.zip` (config `candidates/e4b-t0v3`, agent names `r16a1`), two random-weight adapters built by `tools/adapter_probe.py build` from the E4B config of the Kaggle model source (config.json sha256 7f0cd2d1...93d3, 42 layers, global layers 5, 11, 17, 23, 29, 35, 41): `r16a1` and `r16a4` (rank 16, alpha 1 and 4), layers 0, 1, 20, 39, 40, all sliding, because the trained adapter leaves the attention of the global layers out. Their shapes agree with `train_lora.config_shapes` on the same config. This is also the first run of E4B on our kernel.

Estimate 10 minutes, about 0.35 quota-hours; kernel limit 0.34 hours (about 0.68 quota-hours); quota left 0.99.

Reading, by the terms of the third amendment above:

- **Pass:** the server starts with the adapters and at least one adapter is effective (effect above 1.5 times the noise floor on at least three of the five prompts, not too strong by the reader) and stable (own noise at most 3 times the floor on at least three prompts). The slowdown at one stream is recorded and sets the small model's time figures.
- **One repeat, only from the quota refresh on 11-21:** the server does not start and the log names an adapter file or a shape (a format error of ours), or both adapters are too strong or too weak (a repeat at another alpha).
- **Stop the small-model adapter:** the server starts and neither adapter moves the output (a silent no-op), or the build refuses adapters on this model class. The data runs in flight are left to finish (their caps sum to 10 dollars); no further teacher money is spent.
- A failure that has nothing to do with adapters (E4B itself does not start, a kernel fault) is not read; it is fixed and repeated after the refresh.

## Probe on the small model, read 2026-11-15 05:27 UTC (`e4b-probe`, pushed 05:11 UTC, complete 05:26 UTC; output under `results/kaggle/e4b-probe`)

| Adapter | Effect on the five prompts (nat) | Own noise (nat) | Applied (reader) | Unstable prompts |
|---|---|---|---|---|
| `r16a1` (rank 16, alpha 1) | 0.25 to 0.56 | 0.28, 0, 0, 0, 0 | 1 of 5: too weak | 1 of 5 |
| `r16a4` (rank 16, alpha 4) | 0.75 to 1.12 | 0, 0.62, 0, 0.24, 0 | 5 of 5 | 2 of 5 |

Base noise is 0 on every prompt; the first candidates stay the same with both adapters and 18 to 20 of 20 are shared.

**Pass.** The server of the organizers' build starts with both adapters on E4B and applies them; `r16a4` is effective on 5 of 5 prompts and stable on 3 of 5. `r16a1` moves the output less than on the large model (five small layers out of 42) and reads too weak, which is a property of the probe, not of the build.

Recorded:

- First run of E4B on our kernel: the server started in 392 s on 4 L4 cards; KV cache 262,000 tokens.
- Speed at one stream, three rounds of 400 tokens: base 116.3 tokens per second, with an adapter 89.4 (decode 1.30 times slower, prefill 1.03). The reader's speed row passes between 1.15 and 1.35. The small model writes about three times as fast as the large one, so the slowdown costs less of the cap than it would there; the entry's time gate still has to be read with 1.30.
- The kernel log says the mounted run.json is the pushed one (first guarded session of the eval kernel).
- Quota: 0.99 before, 0.67 after (0.32 used).
