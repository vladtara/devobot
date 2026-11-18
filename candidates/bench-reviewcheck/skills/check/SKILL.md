---
name: check
description: Checks the patch in the working tree. Lists the changed source files, imports each one, runs up to three existing test files around them with pytest and says which failing tests fail only with the change.
---

Call `run_skill_script` with `skill_name` "check" and `file_path` "scripts/check.py". It takes no arguments.

The output has four parts: CHANGED, IMPORT, TESTS and a last line VERDICT. The script writes nothing into the repository.
