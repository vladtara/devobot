# Rented GPU runbook

This page is for the controller. It gives the order of commands for the probe hour and for the full run of the
31B adapter, what to read after each one, and what to do when a step fails. Every command runs from the repository
root on this machine. The rented machine only gets what `tools/rent_gpu.py bundle` puts in the upload folder, plus
the model weights that it downloads from Hugging Face.

This page does not cover creating the machine, paying for it, or stopping it at the provider. The owner does those.
Every paid run needs the owner's yes first.

## What the owner provides

- A Linux machine with one NVIDIA card of 141 GB (80 GB as the fallback), an image with Python 3 and PyTorch
  (2.10.0 and 2.15.0 are the versions these pins have run with), and at least 120 GB of free disk under
  `/workspace`.
- SSH access, written to `~/.config/devobot/gpu_host.json` as `{"host": ..., "port": ..., "user": ...,
  "identity": "<private key file>"}`. The tool reads this file and never writes it. It prints only the host name.
  Options `--host`, `--port`, `--user` and `--identity` take precedence over the file.

## Before the machine starts

1. The render check of gate G3 (item 1 in `.docs/plans/2026-11-14-adapter-track.md`) has passed. Without it, no
   paid hour.
2. Build the upload folder:

   ```
   .venv/bin/python tools/rent_gpu.py bundle --train /home/kreng/data/train/set-v1/train.jsonl \
       --heldout /home/kreng/data/train/set-v1/heldout.jsonl --canary <canary.jsonl> --out <new folder>
   ```

   The windows are those of set-v1, the training set that `tools/train_select.py build --set set-v1` writes with the
   31B template (plan, Phase 2). The probe and the full run use the same two files; the probe takes the windows of
   their first 20 sessions. No other windows file goes to the rented machine: the pilot windows under
   `/home/kreng/data/train/upload-code` and `rehearsal` come from eval runs on competition and fresh tasks, and
   `bundle` refuses them. The canary is the five prompts of `tools/train_render.py prompts`.

   Read the list it prints: 11 files with sizes (10 without `--heldout`), and the path of `bundle.json`. A refusal
   names the file and the rule: a path with `hold`, a wheel, the wheel, weights or fresh-task folder, a window whose
   `source` or `session` names `results/kaggle` or `fresh` or is missing, the teacher key name, or a line that looks
   like an API key (`sk-` and 20 or more word characters or hyphens, which covers `sk-or-v1-`, `sk-proj-` and
   `sk-ant-` keys). The last two rules also run on the windows decoded with the served tokenizer
   (`/home/kreng/data/train/tokenizer/tokenizer.json`, whose sha256 must equal the one in `expected.json`), because
   a byte scan of token ids sees no text. Fix the input; never edit the bundle by hand, because `push` compares
   every file with `bundle.json`.

## The probe hour (gate G3, item 2)

The clock starts when the owner starts the machine. Times are estimates, not measurements.

| Step | Command (`.venv/bin/python tools/rent_gpu.py ...`) | Read | Estimate |
| --- | --- | --- | --- |
| 1 | `status` | One `nvidia-smi` row with the card name and its memory. | 1 min |
| 2 | `push --bundle <folder>` | `push: 11 files match bundle.json`. | 1 min |
| 3 | `setup` | `started setup`. The script runs detached. | under 1 min |
| 4 | `follow --label setup --every 60` | It ends when the setup process has ended. Setup prints no `rent:` lines, so `follow` ends with exit 3 and prints the last 30 log lines: the last one must read `setup: ok`, and the line after them says `follow: setup passed` or `follow: setup did not pass`. In those lines, in this order: the card, the free disk, the versions, `torch on the card: ... bf16 product 64`, the result of the tests, the download, one `sha256  name` row per model file. The software is checked before the download, so a broken image fails in the first minutes. | 10 to 20 min |
| 5 | `probe --label probe1 --train-minutes 18 --time-limit-minutes 40` | `started probe1`. | under 1 min |
| 6 | `follow --label probe1` | The lines below, in order, each once with its UTC time in front. Exit 0 means the run ended with `verdict PASS`. | 25 to 35 min |
| 7 | `pull --label probe1 --out results/rent/probe1` | The check line (`0 problems`), the verdict, the measure rows, the projection, the overfit rule. | 1 to 3 min |

What step 6 prints, and the rule for each line (`tail --log probe1` shows the same log at any time):

- `rent: load seconds=...`: the served weights loaded and dequantized on the card.
- `rent: targets modules=... trainable=...`: the picked modules match `config.json` and the adapter is attached.
  `targets FAIL` means the modules differ from the config; stop.
- `rent: measure warm-up length=1024 seconds=... (not counted)`: one pass that pays the start-up costs of CUDA and
  its kernels, so they do not slow the first measured length. It is in neither the rate nor the projection.
- `rent: measure length=8000 ...`, `16000`, `30000`: seconds, tokens per second and peak memory of one training
  pass. A length that runs out of memory prints `ERROR OutOfMemoryError` and the run goes on.
- `rate: 8000=<tokens/s> 16000=<tokens/s> 30000=<tokens/s>`, then
  `projected hours for 10000000 token passes: <h> (slowest rate ...)`. The projection uses the slowest length.
  **Gate G3, item 2:** continue only if `<h>` times the machine's price per hour is at most 37 dollars. At the
  plan's example price of 5.29 dollars per hour the line is 7.0 hours; the plan's 440 tokens per second gives 6.3
  hours, about 33 dollars.
- `rent: overfit steps=100 first10=... last10=... PASS`: the windows of the first 20 sessions, 100 steps at learning
  rate 1e-4, each window cut to its last 4,096 tokens. **Rule:** the mean loss of the last 10 steps is below half
  the mean of the first 10.
- `rent: export ... ok` and `rent: compare problems=0 ok`: the exported adapter has the served layout and agrees
  with the organizers' sample.
- `rent: canary ...`: five rows, top token with the adapter off and on.
- `rent: verdict PASS` or `rent: verdict FAIL <stage> (<reason>) ...`. This line always prints, even when a stage
  fails.

After step 7, if both rules hold and the owner says yes to the full run, go on to the full run on the same machine,
since the model is already there. Otherwise do the last step below.

`--train-minutes 18` stops the overfit before a step that would end after 18 minutes. `--time-limit-minutes 40` means
no stage starts after minute 40 of the run. Together they leave time for the export and the canary.

## The full run

1. The probe's bundle already holds set-v1, so nothing is pushed again. If set-v1 was rebuilt since the probe,
   build a new bundle from it and push it to the same machine (`bundle`, then `push`). The model and the virtual
   environment stay.
2. Choose `--train-minutes` from the projection: the hours the owner approved, minus 30 minutes for the export, the
   canary and the held-out loss. Choose `--time-limit-minutes` about 20 minutes above it.
3. Start:

   ```
   .venv/bin/python tools/rent_gpu.py train --label train1 --train-minutes <T> --time-limit-minutes <L> \
       --crop <largest length that passed the measure>
   ```

   The recipe values are the defaults: learning rate 1e-4 with cosine decay, warm-up 0.04, accumulation 8,
   2 epochs, at most 15 million token passes, rank 16 and alpha 16, a checkpoint every 200 steps (`--save-every`).
4. Follow it to its end with one command, its output kept in a file that can be read while it runs:

   ```
   mkdir -p results/rent
   .venv/bin/python tools/rent_gpu.py follow --label train1 --max-minutes <L + 30> > results/rent/train1.follow 2>&1
   echo "follow exit $?"
   ```

   Every 120 seconds (`--every`) one poll prints whether the run lives with its last `step n/N loss=...` line, and
   every `rent:` line of the log once, with the UTC time in front. A poll that fails or times out prints
   `follow: poll failed (...)` and the next poll comes as planned; a dropped connection does not stop the run. It
   ends with exit 0 when the run has ended with `rent: verdict PASS`, exit 3 when it has ended without one (it then
   prints the last 30 log lines), and exit 4 at `--max-minutes` (default 600), when the run may still be alive: run
   `status`, then `follow` again. A second `follow` prints all `rent:` lines from the start again.
5. When it ends, read the end of the log: `train stop=plan` (or `stop=hook` if the time guard stopped it),
   `export ... ok`, `compare problems=0 ok`, five canary rows, `heldout base=... adapter=...` and the verdict.
6. `pull --label train1 --out results/rent/train1`. The check must print `0 problems`. Gate G3, item 3, needs the
   held-out loss with the adapter at least 5 percent below the base. That gate and the serving canary run on Kaggle;
   they are not covered here. A failed pull prints `retry: <command>`: run that line. When the transfer fails, a
   folder this pull made that holds nothing is removed; a folder that holds part of the run is kept, and the retry
   line then ends in `--resume`, which continues into it. Without `--resume`, `pull` takes only a new or empty
   folder.

### The held-out curve and the best step (`--eval-every`)

The end of a run can be past its best point. `--eval-every N` measures the held-out loss during the run, so the
adapter of the lowest point can be kept.

- `--eval-every N`: the held-out loss every N optimizer steps and at the last step, also when the time guard stops
  the run. `0`, the default, keeps the run as it was. The run is refused when it has no held-out file.
- `--eval-windows M`: the first M held-out windows in file order. The default is all of them. `--crop` applies to
  them as it does to the training windows.
- For the small model, 2 epochs with accumulation 4 on its 517 windows is 260 steps. Add
  `--accum 4 --eval-every 20 --base-name google/gemma-4-e4b-it-qat-w4a16-ct`. That is 14 passes over the 24
  held-out windows (209,781 tokens): one for the base, then steps 20, 40 and so on up to 260. On the Kaggle L4 the
  forward pass ran at about 2,000 tokens per second, so each pass takes about 2 minutes and the 14 take about
  25 minutes. `--train-minutes` already counts the evaluations: give it the training time plus these
  25 minutes, or the guard stops the run before its last steps.

The lines to read:

- `rent: heldout step=0 loss=<base> seconds=<t>`: the base model with the adapter off, once, before step 1.
- `rent: heldout step=<S> loss=<L> base=<B> ratio=<L/B> seconds=<t>`: the adapter at step S. A ratio below 1 means
  the adapter beats the base on these windows. Gate G3 needs 0.95 or lower. An evaluation that fails prints
  `heldout step=<S> ERROR ...` and the training goes on.
- `rent: best step=<S> loss=<L> ratio=<R>`: the lowest point. On a tie the earlier step wins.
- Then either `rent: best step=<S> is the last step: adapter/ holds it, no adapter_best/`, or `export_best ... ok`,
  `compare_best problems=0 ok`, `best adapter_best/ holds step <S>: sha256 equal to checkpoints/step-<S>` and five
  `canary_best` rows.
- The verdict line ends in `best=<S>`.

Which adapter goes on: **the adapter of the best step**. That is `adapter_best/` when it exists, with
`canary_peft_best.json` as its canary. When the best step is the last one, it is `adapter/`. If `export_best`,
`compare_best` or `canary_best` failed, or the run ended before `adapter_best/` was written (for example when
the best stage was skipped past the time limit), `adapter_best/` is not used: take `checkpoints/step-<S>/`,
which holds the same export of that step and which `rent.json` names under `folders`, run
`train_lora.py check` on it, and make its canary with `train_lora.py canary` before the machine is removed.
`adapter/` holds the last step and goes on only when the last step is the best one.

Every evaluation leaves a kept checkpoint under `checkpoints/step-<S>/`. `--save-every` checkpoints keep their
rotation: the latest two that are not evaluation checkpoints stay. A step that is both is one folder, and it is
kept. One checkpoint of rank 16 takes 69.9 MB for the small model (258 modules). For the 31B model it is about
229 MB for the 380 modules its config gives, and about 247 MB for 410. A small-model run evaluated every 20 steps
keeps 13 checkpoints, about 0.9 GB.

`rent.json` holds `eval_every`, `eval_windows`, `heldout_base`, `heldout_curve` (one row per evaluation, with its
checkpoint, or `error` when it failed), `heldout_best` and `folders` (which folder holds which step).

## Time limits and exit codes

Every remote call has a time limit, so no command can sit in ssh for long. The short calls (`status`, `tail`, a
`follow` poll, the start lines of `setup`, `probe` and `train`, the checks of `push` and `pull`, `wipe`) stop after
90 seconds, each `rsync` after 1,800. `--ssh-timeout SECONDS` and `--transfer-timeout SECONDS` change them. A call
past its limit is stopped together with its children (SIGTERM, so rsync keeps the file in flight for `--resume`,
then SIGKILL after 5 seconds), the tool prints one line `<kind>: no answer within <N> s` and ends with exit 124.
Every command ends with a nonzero code when its remote call or its transfer failed, so check `$?` even when the
output goes to a file.

A start line past its limit is different: the remote process may have started anyway. The same holds when ssh
itself ends with exit 255, which it does on a lost connection, often before the limit. In both cases the tool says
the state is unknown and ends with 124 or 255. Run `status` before starting anything again. If `status` lists the
label as `running`, `follow` it; if it lists it as `ended`, read its log with `tail --log <label>`; if the label is
not listed, nothing started, and the same command may run again (the remote guard still refuses a label whose log
exists). Only a refusal of the remote guard (a used label, no venv) prints `the remote command did not start`.

## When a step fails

| Where | What it prints | What to do |
| --- | --- | --- |
| `push` | `the remote machine has no rsync` | Install it over SSH with the owner's key (`apt-get install -y rsync`), then push again. |
| `push` | `the remote files differ from bundle.json` | Push again. If it differs a second time, stop and report. |
| setup | `setup: FAIL no card visible` | The machine has no usable card. Stop. The owner gives the machine back. |
| setup | `setup: FAIL torch cannot use the card: ...` | The driver is older than the image's torch needs, or torch has no kernels for this card. Report the line and the torch and CUDA versions above it. The owner gives the machine back or picks another image. Nothing was downloaded. |
| setup | `setup: FAIL free disk ... under 120 GB` | Ask the owner for a larger volume. Nothing was downloaded. |
| setup | `setup: FAIL pip could not install ...` | The image's torch conflicts with the pins. Report the torch version from the log. Do not install another torch. |
| setup | `setup: FAIL torchao ... is still installed` | Report. peft cannot create LoRA modules next to that torchao. |
| setup | `... answered 401` or `403` | The repository id is wrong, or a token is needed. The script never asks for a token. Check the id, or have the owner set `HF_TOKEN` on the machine, then run `setup` again. |
| setup | `setup: FAIL peft, compressed_tensors or Gemma 4 ... does not import` | The pins do not work with the image's torch. Report the error above the line. Nothing was downloaded. |
| setup | `setup: FAIL test_train_lora.py failed` | Read the failing test in the log. Do not start the probe. The model was not downloaded yet. |
| probe | `load ERROR OutOfMemoryError` | The weights do not fit the card. The plan's fallbacks (unquantized QAT weights in BF16, then NF4 on an 80 GB card) need code that this bundle does not have. Stop and report. |
| probe | `measure length=30000 ERROR` | The other lengths still count. The full run needs `--crop` at or below the largest length that passed. |
| probe | `overfit ... FAIL` | Gate G3, item 2, does not hold. Do not start the full run. Pull, wipe, report. |
| any | `skipped at minute ..., past the time limit` | The stages after it did not run. A new run needs a new label and the owner's yes. |
| any | `<label> was used ...; choose a new label` | Each run needs a new label. Nothing was started. |
| any | `<kind>: no answer within <N> s` (exit 124) | Run the command again. If it repeats, the connection is down: check it with `status`. |
| setup, probe, train | `... The state is unknown` (exit 124 or 255) | Run `status` first, as above. Never start a second run without it. |
| `push` | `push check: ssh ended with exit 255` or `push sums: ...` | The connection, not the files: check it with `status`, then push again. |
| `pull` | `retry: ...` | Run the retry line. A kept folder is continued with `--resume`. |
| `pull` | `rsync temporary files ...` or `Remove them before the folder is used: ...` | An rsync was killed and left its hidden `.name.XXXXXX` files. They are not part of the run; remove the named files before the folder is packed or used. |

## The last step, every time

1. `pull` every run that you have not pulled yet.
2. `wipe`: it stops the remote runs that are still alive and removes the work folder, which holds the weights, the
   data, the virtual environment and the caches. It prints the size it removed and `removed /workspace/devobot`.
3. Tell the owner to stop the machine and delete its volume at the provider.

## Hashes the downloaded model must have

Read on 2026-11-15 15:24 UTC: a Kaggle CPU kernel (`notebooks/modelfiles`) hashed the model files the competition mounts, and the public file list of Hugging Face gives the same sha256 and size for the weights and the tokenizer. Compare the `sha256  name` rows that setup prints with these before any probe or training; a different weight file means training on weights the scorer does not serve.

| Model | File | Bytes | sha256 |
|---|---|---|---|
| `google/gemma-4-31B-it-qat-w4a16-ct` | `model.safetensors` | 23,265,352,448 | `1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20` |
| `google/gemma-4-E4B-it-qat-w4a16-ct` | `model.safetensors` | 11,513,861,828 | `19d89d2a4b3e401a3eae75ec08ab112810421a036c91d8c8226b686be7fe0c5d` |
| both | `tokenizer.json` | 32,169,626 | `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f` |
| 31B | `config.json` | 18,711 | `b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2` |

The chat template and `tokenizer_config.json` of Hugging Face differ from the mounted ones (18,683 against 16,934 bytes for the 31B template). That does not touch training: the windows are rendered on this machine with the template copied out of the kernel, and the rented machine receives token ids.

The probe hour is capped at 12 dollars (gate G3, item 2 of the plan).
