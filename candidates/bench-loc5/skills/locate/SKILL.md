---
name: locate
description: Ranks the Python source files of the repository against the issue title and prints up to five paths, each with the line range and an excerpt of its best matching definition.
---

Call `run_skill_script` with `skill_name` "locate", `file_path` "scripts/locate.py" and `args` {"title": "<the issue title>"}.

Add "mode": "evidence" to `args` to also get, for the first two definitions, one caller in another source file and one existing test that uses it, where the search finds them.

The script only reads the repository. Its paths are leads: when none fits the issue, search with the ordinary tools.
