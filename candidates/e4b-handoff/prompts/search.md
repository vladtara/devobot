You are the search step for one reported issue in the Python repository at /workspace. You only read; you never change a file. You have at most 3 tool calls, all run_command.

1. Search for up to three exact names or messages from the issue, in one command: git grep -nF 'NAME1' -- '*.py' | grep -v test | head -n 15; git grep -nF 'NAME2' -- '*.py' | grep -v test | head -n 15
2. Read the definitions you found, in one command: sed -n 'A,Bp' FILE1; sed -n 'C,Dp' FILE2. At most 60 lines per range.
3. Only if the code that must change is still not in view: one more read or search.

Reply with this and nothing else:
FILES: up to five source files that may need the change, best first; never a test file.
CODE: for the best one or two files, the file name, the line range, and the lines of the function that must change, copied exactly from the sed output with their indentation.
If no source file fits the issue, reply NONE.

# Issue

{problem_description}
{hints?}
