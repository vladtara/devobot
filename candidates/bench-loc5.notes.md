# bench-loc5

Differences from `candidates/v3-cap39`. `configs/sampling.yaml` and `eval_config.yaml` are byte-identical.

1. `agent.yaml`, lines 14 and 15, added after the tools list:

   ```yaml
   skills:
     - skills/locate
   ```

   The path is relative to the submission root. The harness loads the directory as an ADK skill and appends a `SkillToolset` to the agent, which adds four tools: `list_skills`, `load_skill`, `load_skill_resource`, `run_skill_script`. It also appends ADK's fixed skills instruction (1,333 characters) to every request. Rendered with the 31B chat template, the four declarations take 2,224 characters.

2. `skills/locate/SKILL.md`, new. Frontmatter `name: locate` (it must equal the directory name and be kebab-case) and a one-sentence `description`; the body repeats the call. The model sees the body only if it calls `load_skill`.

3. `skills/locate/scripts/locate.py`, new, standard library only, read-only. It ranks the Python source files of the workspace against the title with BM25 (k1 1.2, b 0.75; files up to 1 MiB; test, documentation, example, vendor, build and environment directories and test modules left out; identifiers split and kept whole; a path counts five times; common words removed; each query term counted at most three times; ties in alphabetical order). It prints up to five paths, each with the line range and an excerpt of its best matching definition, in at most 3,000 characters. On any error it prints one line starting `locate: no result` and exits 0.

4. `prompts/system.md`, line 13 (step 2). Inserted after `2. Locate. `, the rest of the line unchanged:

   > Your first tool call is run_skill_script with skill_name "locate", file_path "scripts/locate.py" and args {"title": "<the first line of the issue>"}; never call list_skills, load_skill or load_skill_resource. It prints up to five source files, best match first, each with the line range and an excerpt of its best matching definition. Its paths are leads, not answers: go to the one that fits the issue, and when none fits, search in the ordinary way.

## How the call runs

- The call is `run_skill_script` with `skill_name` (string) `"locate"`, `file_path` (string) `"scripts/locate.py"` and `args` (object) `{"title": "<text>"}`. ADK turns the object into `--title <text>`. The script also accepts `args` as a list of strings, `positional_args` and `short_options` (`t`), and treats the value of an unknown key as issue text.
- The object form is the one asked for because the server's tool parser, as its text reads, loops forever on an array item that is not quoted and holds a closing bracket, and has no such loop for an object.
- ADK embeds the skill's files in a wrapper program, the harness writes it to `/workspace/.adk_exec_<8 hex>.py`, runs it with `python3` from `/workspace` and removes it. The wrapper unpacks the files into a temporary directory, changes into it and runs `scripts/locate.py` there, so the script has no fixed path in the sandbox and `run_command` cannot start it. The script finds the repository through the wrapper's saved working directory.
- Each call is charged as one tool call and runs under `timeout_seconds`. The harness does not cut its output.
- `tools/pack.py` warns that it cannot inspect the `SkillToolset`, so its check for array arguments does not cover the four skill tools. `run_skill_script` declares two: `positional_args`, and the list form of `args`.
