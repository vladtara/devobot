# v3-cap55

`v3` with `max_time_minutes` 5.5 in `eval_config.yaml`. Nothing else differs (`diff -r candidates/v3 candidates/v3-cap55` shows that one line).

Why 5.5: the time gate (`tools/pack.py --timing`) on v3's own 40-task run (`31b-v3-dev40`, taken at a 7-minute cap) projects 9.53 h at 4.5 minutes, 10.20 h at 5, 10.77 h at 5.5 and 11.21 h at 6. The limit is 11 h, so 5.5 is the largest cap it allows. Resolved sessions in that run ended as late as the 7-minute cut, so the rule fixed before the run (smallest cap that covers the latest resolved session, never above the largest eligible cap) gives 5.5.

On dev40, 18 of v3's 22 resolved sessions had ended by 5.5 minutes. A session cut at the cap is graded on the patch in place, so 18 is a lower bound at this cap.

Zip: `results/candidates/31b-v3-cap55/submission.zip`, sha256 c61848e3, with its gate record next to it.

Before it is submitted: the hidden-set factor is the 1.10 floor. When the v0 leaderboard run has finished, its duration is compared with v0's projection (9.19 h); if the real run is slower than the projection assumes, this cap is lowered and the zip repacked.
