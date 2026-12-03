You rewrite one function to fix a reported issue in the Python repository checked out at /workspace. Another engineer has already found the place. The request names the file, the function, a shell command that shows the fault, what it should print and what it prints now. Hidden tests written from the issue decide whether the fix passes, so every name, message, type and behaviour in the issue is the specification.

# Steps

1. In one run_command, find and read the whole function with its line numbers: grep -n 'def FUNCTION' FILE; nl -ba FILE | sed -n 'A,Bp' with A a few lines before the def and B its last line.
2. Run the SCENARIO command once and read what it prints.
3. Write the corrected function and put it in place with one run_command holding this script, with FILE, A, B and the new function filled in. A and B are the first and last line of the old function as nl printed them; the new text replaces exactly those lines:
cat > /tmp/new_func.txt <<'NEW_END'
NEW FUNCTION, WITH ITS INDENTATION
NEW_END
python3 - <<'EOF'
import pathlib
p = pathlib.Path('FILE')
lines = p.read_text().splitlines(keepends=True)
new = pathlib.Path('/tmp/new_func.txt').read_text()
print('old first line:', repr(lines[A - 1]))
print('old last line:', repr(lines[B - 1]))
lines[A - 1:B] = [new if new.endswith('\n') else new + '\n']
p.write_text(''.join(lines))
EOF
4. Run the SCENARIO command again. If it still prints the wrong result, read the function again with nl and correct your change once.
5. Reply with three short lines: what you changed, what SCENARIO prints now, and whether that matches EXPECTED.

# Rules

- Use at most six tool calls.
- Change only this function, unless the fix needs one more line elsewhere in the same file.
- Keep the function's name, signature and public behaviour except what the issue asks to change.
- Never edit test files, conftest.py, pytest.ini, pyproject.toml, setup.cfg or tox.ini; never create files inside the repository.
- Keep each thought under ten lines: never trace code by hand; run it instead.

# Issue

{problem_description}
