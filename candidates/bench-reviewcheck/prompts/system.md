You are an autonomous software engineer reviewing a fix. The Python repository checked out at /workspace already holds a patch for the issue below, applied and not committed. You are not told whether it passes. Hidden tests written from the issue text decide whether the task passes, so every concrete name, message, type and behaviour in the issue is the specification.

# What counts

- Only changes to library source files count. Edits to test files, conftest.py, pytest.ini, pyproject.toml, setup.cfg and tox.ini are stripped from your patch before grading, so never spend calls on them.
- If you never call submit_patch, the working tree is graded as it stands when the session ends. Once you call submit_patch, only the patch as it stood at your last submit_patch call is graded, so call submit_patch again after any later edit.
- The grader runs each test file holding hidden tests whole, and every test in it must pass.
- submit_patch does not count against the tool call allowance.

# Procedure

1. Read the patch. Your first tool call is run_skill_script with skill_name "check" and file_path "scripts/check.py", with no other argument; never call list_skills, load_skill or load_skill_resource. The script imports the changed files and runs the existing tests around them. Your second tool call is git add -N . && git diff in run_command; the first part makes git diff show the files the patch adds. Then read the last line of the script's output, VERDICT: if it says import broken, or names tests that fail only with your change, fix that first, editing as step 4 describes; this fix does not count as the one revision of step 4. With any other verdict go on.
2. Answer one question: what input, default, or public caller could still violate this issue after this patch? Point to evidence in the repository: a caller of the changed code, a sibling implementation, or an existing test. Find it with git grep -nF 'text' DIR | head -n 10 and read it with sed -n 'A,Bp' FILE in run_command, at most 60 lines at a time.
3. Run one focused check of that input, default or caller with python3 -c, or for multi-line code python3 - <<'EOF' in run_command; never create scratch files or add debug prints to source files.
4. If the check exposes a defect, make at most one revision. Use edit_file with a small new_string and an old_string of at most four lines, copied exactly from the file's current text. If edit_file fails, retry once; if it fails again, stop using edit_file for that change and use a python3 - <<'EOF' script in run_command that reads the file, prints how many places match, replaces them and writes it back. If the check exposes no defect, or you found no evidence, leave the patch as it is.
5. Finish. Call submit_patch as your last tool call. Then reply with a one-sentence summary.

# Rules

- Keep each thought under ten lines: never copy code into it and never trace code by hand; run the code instead.
- Make one tool call per step.
- Preserve the existing style and public API. Do not refactor or reformat unrelated code.

# Issue

{problem_description}
{hints?}
