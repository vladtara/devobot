# E1: the paired evaluation of a trained adapter (gate G4), and G4-E for the small model

Written 2026-11-15, before any trained adapter exists and before any paired run. The rule is the plan's (`.docs/plans/2026-11-14-adapter-track.md`, G4, with one row amended today; `.docs/plans/2026-11-14-bonus-track.md`, G4-E). This file fixes how it is run and read. No run is made before gate G3 has passed for the adapter file.

## Arms

Both arms come from one command, so they differ only by the adapter line in the agent file:

`tools/adapter_entries.py build --candidate candidates/v3-cap40 --adapter ADAPTER_DIR --name NAME --out results/candidates/e1-NAME`

- Large model: candidate `candidates/v3-cap40`. Small model: candidate `candidates/e4b-t0v3`.
- Why `v3` and not `v19`: the training text carries the `v3` system prompt and its six tools (checked on the first request of both training frames: the `v3` sentence of step 3 is there, the `v19` sentence is not). An adapter is read on the prompt it was trained on.
- Arm `base` holds the same `adapters/NAME/` folder and no adapter line, so both servers load the same files and the base's start-up carries the adapter's load.

## Run

One session, both arms, on `data/fresh/lists/plain40.txt` at concurrency 3 with the cap at 8 minutes, as in F1 (`candidates/fresh40-f1.notes.md`). About 7 quota-hours; the push follows the six rules for GPU pushes in `.docs/STATE.md`.

Health of both arms by `tools/report.py` before anything is read. An unhealthy arm is repeated, not read.

## Reading, large model

`tools/adapter_gate.py g4 --base BASE_OUT --adapter ADAPTER_OUT --entered-cap-min 4.0 --stream-factor F --startup-base S0 --startup-adapter S1 --free-quota-hours Q`

- F is the session's own factor: output tokens per second of one stream in this session over 33.7 (the figure of our kernel at concurrency 1), measured on the base arm.
- S0 is the start-up of a server without any adapter (the last scored run of `v3-cap40` on our kernel), S1 the start-up of this session's server. Both from `timing_meta.json`.
- The base is read at 4.0 / F minutes. The adapter is read at the largest cap not above that at which its mean task seconds plus (S1 - S0) / 120 is not above the base's mean. b is the number of tasks only the adapter keeps, c the number only the base keeps.

| First draw | Reading | Exit code |
|---|---|---|
| b - c of 4 or more | Second draw, same arms, new session | 0 |
| b - c of 1 to 3 | Second draw only if 7 quota-hours are free after the reserved runs; otherwise stop | 0 with Q of 7 or more, 4 with less, 8 when Q is not given |
| b - c of 0 or less, or no cap at which the adapter matches the base's time | Stop for good | 3 |

| Both draws | Reading | Exit code |
|---|---|---|
| Sum at least 7 and no draw below 2 | Step candidate: time gate, exact-zip run, entries | 5 |
| Sum 3 or more, no draw below 1, not a step candidate | Small gain: no more money; eligible for a slot through the six gates | 6 |
| Anything else | No gain shown: stop for good | 7 |

The tool refuses to read (exit 1) when the arms hold different task ids, differ in call limit or turn cap, fail the replay's self-check, or were run with a cap below 4.0 / F.

## Reading, small model

`tools/adapter_gate.py g4e --base BASE_OUT --adapter ADAPTER_OUT`, on the runs as they ran. The adapter is entered only if all four hold: b - c of 3 or more; empty patches no more than the base's plus 2; schema-rejected calls at most 1.5 times the base's; mean session seconds at most 1.3 times the base's. Otherwise it is out, with no retraining.

## What the instrument can show (measured 2026-11-15 on runs we have, no adapter involved)

- The same `v3-cap40` zip in two sessions (F1 and its second draw), read by `g4` at an entered cap of 4.0: b 0, c 4 at the first session's factor (0.634), b 0, c 6 at the second's (0.777). So with no change at all, one draw moves by 4 to 6 tasks of 40 across sessions. E1 runs both arms in one session, which removes the difference between sessions but not the flips of single tasks.
- `v19` against `v3-cap40`: b 4, c 1 at 0.634 and b 3, c 1 at 0.777.
- This is why the first draw alone releases nothing but a second draw, and why a step candidate needs two draws that agree.

## Known limits of the reading

- A resolved task is timed by its last edit on any path of its patch outside tests. An edit to documentation after the code fix can drop the task at a low cap. The error is toward dropping, on either arm.
- The start-up term is in scorer seconds while the replayed means are session seconds at concurrency 3, so a start-up penalty weighs about F times what it would on the scorer. The existing time gate on the adapter's own run at concurrency 1 measures it directly before any entry.
