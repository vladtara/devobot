# bench-reviewcheck

A review session like `candidates/bench-review`, with one script run before the patch is read. Differences from `bench-review`; `configs/sampling.yaml` and `eval_config.yaml` are byte-identical.

1. `agent.yaml`, lines 14 and 15, added after the tools list:

   ```yaml
   skills:
     - skills/check
   ```

   The harness loads the directory as an ADK skill, which adds four tools (`list_skills`, `load_skill`, `load_skill_resource`, `run_skill_script`) and ADK's fixed skills instruction (1,333 characters) to every request.

2. `skills/check/SKILL.md`, new: `name: check`, a one-sentence description, and the call.

3. `skills/check/scripts/check.py`, new, standard library only. It takes no arguments and ignores any it gets. It prints:
   - CHANGED: the Python source files, tests left out, that differ from the tag `_swegemma_baseline` (HEAD when the tag is missing), new untracked files included. With none it prints one line and the verdict "no source change".
   - IMPORT: per changed file PASS, FAIL or SKIP. A syntax check in the script's own process, then an import of the module in a subprocess from the repository root; the module name comes from the path (packages by their `__init__.py`, a `src`, `lib` or `python` directory as import root). `setup.py`, `__main__.py` and files outside a package are skipped with one line. A FAIL names the file and line and the last line of the error. A file that also fails to import in the baseline checkout is marked so and not counted.
   - TESTS: up to three existing, unchanged test files (4 points for an import of the changed module, 2 for its dotted name, 3 for the file name `test_<module>.py` or `<module>_test.py`, 2 for each function or class name the diff touches, at most three names), run by `python -m pytest` in one process without a pipe. It prints the exit status, pytest's summary line and up to eight failing tests with a one-line reason. Not run when an import is broken.
   - For the failing tests, a second run of just those ids in a git worktree of the baseline under the system temp directory, that tree first on the import path. Each failing test is marked "fails only with your change" or "also fails before your change". When this cannot be done it prints "baseline comparison not available" and the plain list.
   - VERDICT, last line: "no source change", "import broken", "N tests fail only with your change", "no failure found in M tests of K files" or "no related test file found". Four more for the cases those five cannot state truthfully: "no test fails only with your change, N also fail before it", "N tests fail, baseline comparison not available", "tests did not finish in S s", "tests did not run".

   Output is at most 2,500 characters and the verdict line is never cut. The work stops after 60 s and the script is over before 75 s. It writes nothing into the repository: bytecode and the pytest cache are off, coverage and hypothesis data go to a temp directory, and the worktree is removed with its registration.

4. `prompts/system.md`, line 12 (step 1). Was: "1. Read the patch. Your first tool call is git diff in run_command." Now:

   > 1. Read the patch. Your first tool call is run_skill_script with skill_name "check" and file_path "scripts/check.py", with no other argument; never call list_skills, load_skill or load_skill_resource. The script imports the changed files and runs the existing tests around them. Your second tool call is git diff in run_command. Then read the last line of the script's output, VERDICT: if it says import broken, or names tests that fail only with your change, fix that first, editing as step 4 describes; this fix does not count as the one revision of step 4. With any other verdict go on.

   Steps 2 to 5, the rules and the rest of the prompt are unchanged.

The call is `run_skill_script` with `skill_name` (string) `"check"` and `file_path` (string) `"scripts/check.py"`, and no `args`. How a skill script runs in the sandbox is described in `bench-loc5.notes.md`.

Mechanism: in three recorded runs up to 40 of 110 failed patches carried a failure the checkout itself prints: 13 broke the patched module at import and 27 failed older tests that the hidden test patch does not touch. The model often never ran those tests, or ran pytest through tail, which hides its exit status. One call at the start puts the import result, pytest's own status and the tests that fail only with the patch in front of the model before it spends its one review question.

Measure that should move: how often the verdict names a failure ("import broken" or "N tests fail only with your change") on start patches that failed grading against start patches that passed grading; and of the failed start patches with such a verdict, how many the session turns into a pass.

Kill: the verdict names a failure on more than a quarter of the start patches that passed grading; or more than 10 percent of the sessions have no script output.

Pack: `.venv/bin/python tools/pack.py candidates/bench-reviewcheck --no-zip` passes.

Follows `bench-review`'s change of 2026-11-18: the diff call is `git add -N . && git diff`, because 37 of the 172 start patches add a file and plain `git diff` omits untracked files.
