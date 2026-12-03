# v3-cap50

`v3` with `max_time_minutes` 5.0 in `eval_config.yaml`. Nothing else differs from `v3-cap55` (`diff -r candidates/v3-cap55 candidates/v3-cap50` shows that one line).

Why 5.0 and not 5.5: the rule written on 2026-11-11 at 04:10 UTC, before the result, ties v3's cap to how long the v0 leaderboard run takes. v0's plain expectation from dev timing is 7.7 hours. At 09:10 UTC on 11-11 it had been pending for 9.1 hours, so the hidden set may be up to 1.18 times slower than dev (an upper bound, since the time includes any wait in the queue). At that ratio v3 at 5.5 minutes comes to about 11.5 hours including its three-sigma term, too close to the 12-hour limit; at 5.0 minutes it comes to about 10.9.

Time gate on v3's own 40-task run (`31b-v3-dev40`): projection 10.20 h at 5.0 minutes with the standard hidden factor 1.10, worst case 10.63 h.

Cost of the lower cap, from the read of that run's traces: replayed at a 300-second cut, 20 of v3's 22 resolved tasks still have their final patch in place (22 of 22 at 330 seconds).

Zip: `results/candidates/31b-v3-cap50/submission.zip`, sha256 889ae604, with its gate record. The exact-zip run and the held-out check were done with the 5.5-minute zip (`31b-v3cap55-hold16a`); this zip differs from it in that one number and has not had a run of its own.
