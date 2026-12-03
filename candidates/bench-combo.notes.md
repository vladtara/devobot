# bench-combo

The three single arms of the session of 2026-11-19 in one config, built before any of them has run:

- from `bench-loc5ev`: the `locate` skill, the first tool call and the stated old and new behaviour before the first edit (the folder is a copy of `bench-loc5ev`);
- from `bench-merge`: the two sentences on putting several reads into one command, appended in step 2;
- from `bench-noedit`: `edit_file` removed from the tool list and step 3's edit sentences replaced by the script that checks the match count.

Nothing else differs from `bench-loc5ev`; the skill files are byte-identical.

Why it runs on the same day as its parts (owner's approval of a third wave, 2026-11-18): a combination that works is known one day sooner, which is one more leaderboard slot for it. It is read against the two or three plain draws by the arm rule, and against each of its parts: the tasks it rescues that no part rescues, and the rescues of its parts that it loses.

Measures that should move: those of its three parts (read-after-read turns, rejected edit requests, sessions that state old and new behaviour before the first edit).

Kill: the kill line of any part is met in this arm; or it is below its best part by more than the difference between the plain draws.

If the skill smoke test fails, `bench-combo-ns` runs in its place.
