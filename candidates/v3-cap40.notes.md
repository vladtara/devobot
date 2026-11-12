# v3-cap40

`v3` with `max_time_minutes` 4.0 in `eval_config.yaml`. Nothing else differs from `candidates/v3` (`diff -r candidates/v3 candidates/v3-cap40` shows that one line). Prepared 2026-11-11 as the fallback entry; not run and not entered.

## Why it exists

The rules for reading the `pub-bf-cap7` leaderboard run (`.docs/STATE.md`) say: if that run exceeds the runtime, the 11-13 slot goes to v3 at the largest cap the time gate allows against v0's scored run. That cap is 4.0 minutes, and until now it had no directory and no zip. `v3-cap375` was sized before the gate had the paired bound and is replaced by this one as the fallback.

## What the gate says

`tools/pack.py candidates/v3-cap40 --timing results/kaggle/31b-v3-dev40/output/timing_meta.json --caps 3.75,4.0,4.25`, hidden factor floor 1.44 from scored run 58218140:

| cap (min) | projection (h) | paired bound (h) | verdict |
|---|---|---|---|
| 3.75 | 10.70 | 10.48 | eligible |
| 4.0 | 11.21 | 10.88 | eligible by the paired bound only |
| 4.25 | 11.72 | 11.24 | failed |

The limit is 11 h for both figures. At 4.0 minutes the plain projection is over it; the cap passes because v3's dev sessions, paired with v0's and weighted to the hidden solve rate, come to 10.88 h against v0's scored run of at most 10.95 h. The gate warns that only one dev run was given (ADR-009 asks for two) and that the cap binds for 26 of 40 dev tasks.

## What it costs

The replay of the v3 dev run (`.docs/log/traces/2026-11-11-cap-and-call-frontier.md`, which takes the last source edit from the traces) keeps 16 of v3's 22 resolved dev tasks at a 4.0-minute cut and 14 at a 3.0-minute cut. The scorer is slower than our kernel, by a factor of up to 1.44, so its 4.0 minutes are about 2.8 minutes of ours and the expectation is about 14 of 40, which is what v0 resolves at every cap. That is why the entry is expected near v0's 7 of 58.

The report's `patch_final_s` is the time of the last successful `submit_patch`, so it is later than the last edit: by that field 11 of the 22 had finished by 240 s.

## What an entry would test (written before any run)

Whether v3's changes carry over to the hidden set at a tighter cap than v0 had. v0 at 4.5 minutes scored 7 of 58, and public draws of one config differ by about 1.5 tasks. So 9 or more is a sign that they carry over, 6 to 8 says nothing, and 5 or fewer is a sign that the tight cap costs more than the changes gain.

Zip: `results/candidates/31b-v3-cap40/submission.zip`, sha256 `3d64299d4fc0328992da845293150ddc8b3e208239a1431e831c450f1f0228c4`, gate record `submission.gate.json` next to it (verdict pass, by the paired bound). This exact zip has had no run of its own.
