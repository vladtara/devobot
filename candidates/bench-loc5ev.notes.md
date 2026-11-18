# bench-loc5ev

Differences from `candidates/v3-cap39`. `configs/sampling.yaml` and `eval_config.yaml` are byte-identical. `agent.yaml`, `skills/locate/SKILL.md` and `skills/locate/scripts/locate.py` are byte-identical to `candidates/bench-loc5`, whose notes describe them and how the call runs.

1. `agent.yaml`, lines 14 and 15, added after the tools list:

   ```yaml
   skills:
     - skills/locate
   ```

2. `skills/locate/SKILL.md` and `skills/locate/scripts/locate.py`, new, as in `bench-loc5`. With `--mode evidence` the script prints the same five paths and excerpts and adds, under the definitions of the first two files, one caller in another source file and one existing test that uses the definition, each with path, line number and an excerpt, in at most 6,000 characters in all. It prints nothing for a caller or a test it does not find.

3. `prompts/system.md`, line 13 (step 2). Inserted after `2. Locate. `, the rest of the line unchanged:

   > Your first tool call is run_skill_script with skill_name "locate", file_path "scripts/locate.py" and args {"title": "<the first line of the issue>", "mode": "evidence"}; never call list_skills, load_skill or load_skill_resource. It prints up to five source files, best match first, each with the line range and an excerpt of its best matching definition, and for the first two definitions a caller in another source file and an existing test where it finds them. Its paths are leads, not answers: go to the one that fits the issue, and when none fits, search in the ordinary way.

   Against `bench-loc5` this line differs in `, "mode": "evidence"` and in the clause from `, and for the first two definitions` to `where it finds them`.

4. `prompts/system.md`, line 14 (step 3). Inserted after `3. Edit early. `, the rest of the line unchanged:

   > In the message that makes your first edit, before the call, state in one line each the old behaviour that must keep working, as the caller or test from the script shows it or else as the code you read shows it, and the new behaviour the issue asks for.

   The statement is asked for in the message that carries the edit call because a message without a tool call ends the turn and draws a harness nudge.

The call is `run_skill_script` with `skill_name` (string) `"locate"`, `file_path` (string) `"scripts/locate.py"` and `args` (object) `{"title": "<text>", "mode": "evidence"}`, which ADK turns into `--title <text> --mode evidence`.
