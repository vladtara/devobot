# E-1: first experiment for the small-model bonus prize

Written 2026-11-14 15:25 UTC, before any run. Plan: `.docs/plans/2026-11-14-bonus-track.md`; notes under `.docs/research/2026-11-14-bonus/`.

## Why

The bonus prize goes to the best entry on Gemma E2B or E4B among a team's two finals. The last known small-model top on the board is 0.12 (7 of 58, data of 2026-11-08); a new entry probably needs 8 of 58, and 9 for a margin. Our one small-model entry scored 2 of 58 with 1,024 thinking tokens. The best-measured public setting is thinking switched off (16 against 10 of 114 public tasks in a rival's screen), and small-model sessions fail by wrong fixes, not by time.

## The arms, on `data/fresh/lists/plain40.txt`, one session at concurrency 3, cap 8 minutes and 40 calls set in the run

- B, `candidates/e4b-t0` (zip sha256 fbbc1a26): our entered small-model config with only `thinking_budget` changed from 1,024 to 0.
- C, `candidates/e4b-t0v3` (zip sha256 2ca7a2c2): B with only the prompt replaced by the v3 prompt of the large model.
- A, the entered zip, runs as a third arm only if 4.3 or more quota-hours are left.

Pushed only if `kaggle quota` shows at least 3.2 hours; otherwise after the refresh on 2026-11-21.

## Reading rule, fixed now

1. Both arms must be healthy.
2. Each arm is replayed at the equivalent of a 6-minute cap (6 / f, with f the per-stream speed factor of the run), at 30 and at 40 calls. L is the larger of the two arms' kept counts.
3. Scope: L of 8 or more means full scope (entries, and an adapter if its conditions hold); 4 to 7 means minimum scope (one entry, no money for small-model data); 3 or less means stop, with at most one entry after the freeze and no money.
4. The arm with more kept tasks is entered. Within 1 task, C is entered unless it has more than 2 extra empty patches; then B.
5. The entry's cap goes to 7 minutes if more than 5 percent of sessions end at the cap.

With a small model at about 1 to 5 of 40, this run cannot separate B from C by solved tasks; it sets the level and the scope.

## Known risks

The Prizes page ends with a sentence that submissions must be made by 2026-11-12. It most likely belongs to the paper track (a third-party listing gives that date for the paper track), but no organizer has answered the forum question. If it covers the bonus, no new small-model entry is eligible. The small-model top may also have moved since 2026-11-08.

## Amendment to the push condition (2026-11-14 15:45 UTC, before any run)

The owner agreed that the bonus track comes first. The condition "at least 3.2 quota-hours" came from the plan's estimate for sessions with thinking on. With thinking off a small-model call takes a second or two, and sessions end at their call limit: my estimate is about 20 minutes per arm at concurrency 3 and about 1.5 quota-hours for both arms with the start-up (the entered config averaged 106 s of agent time per task in a rival's screen with thinking on). New condition: the session is pushed with a kernel limit of 1.25 hours (at most 2.5 quota-hours) when the quota left, less what the run in flight still needs, is at least 2.5. If the kernel reaches its limit, the run is read as "too slow for one session", not as a result, and is repeated after the refresh with one arm per session. The third arm (the entered zip) is dropped from this session.

## Note on the date risk (2026-11-14 16:30 UTC)

A web search of today returns, as text of the competition's own page on the bonus prize, "Same submission deadlines apply as the main track prizes", and ties 12 November only to the paper track (a third-party article). I did not open the page itself, so this is a search result, not a reading of the rules. It lowers the risk named above; it does not remove it.

## Second amendment to the push condition (2026-11-14 17:17 UTC, before any run): E-1 waits for the refresh

Quota at 17:17 UTC: 1.18 hours left with F2 still running, about 1.0 after it. My estimate of 15:45 UTC ("about 20 minutes per arm") was too low: our scored small-model entry (thinking 1,024, cap 4.25 minutes) took 7.1 to 7.3 hours on the scorer, which is about 3.4 minutes per task (ran, `candidates/RESULTS.md`). Thinking off shortens that by an unknown amount. One arm of 40 tasks at concurrency 3 is therefore 20 to 45 minutes plus 6 of start-up, 0.8 to 1.5 quota-hours, and may not fit; a session cut by its limit gives no reading. E-1 is pushed after the refresh of 2026-11-21 00:00 UTC, both arms, with a kernel limit of twice an estimate that is taken from the first sessions' measured time. The hour that is left this week is kept for a loading probe of an adapter on the small model (about 0.35 quota-hours), which the bonus adapter needs before its training run, and as reserve.
