import hashlib
import io
import json
import shutil
import subprocess
import tarfile

import pytest

import branch_states as bs

ARM = 'served-g31base'
TOOLS = [{'type': 'function', 'function': {'name': n, 'parameters': {'type': 'object', 'properties': {}}}}
         for n in ('run_command', 'read_file', 'edit_file', 'write_file', 'submit_patch')]
TOOLS_SHA = hashlib.sha256(json.dumps(TOOLS, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
PARAMS = {'temperature': 0.2, 'top_p': 0.95, 'max_completion_tokens': 5120,
          'extra_body': {'thinking_token_budget': 2048, 'top_k': 64.0}}
CORE = ''.join(f'def f{n}(): return {n}  # core\n' for n in range(1, 31))
MOD = ''.join(f'mod_line_{n} = {n}\n' for n in range(1, 13))
CALC = 'def calc(a, b):\n    """Twice the sum."""\n    total = compute(a, b)\n    return total * 2\n\n\nEND = True\n'


def ran(stdout='out', code=0):
    return {'status': 'ok', 'stdout': stdout, 'stderr': '', 'exit_code': code}


def cmd(command, stdout='out'):
    return 'run_command', {'command': command}, ran(stdout)


def read(path, start, end, content='text'):
    return 'read_file', {'filepath': path, 'start_line': start, 'end_line': end}, {
        'status': 'ok', 'filepath': path, 'content': content, 'start_line': start, 'end_line': end,
        'total_lines': 200, 'is_truncated': False}


def edit(path, status='ok'):
    return 'edit_file', {'filepath': path, 'old_string': 'a', 'new_string': 'b'}, {'status': status, 'diff': 'd'}


def write(path):
    return 'write_file', {'filepath': path, 'content': 'print(1)\n'}, {'status': 'ok', 'filepath': path, 'size': 9}


def session_calls(task, steps, sample=0, t0=1000.0, compaction_at=None):
    """One call row per step; a request is the system and user message and every earlier step with its answer.
    compaction_at puts a compaction row before that step, so the later rows' call numbers move up by one."""
    rows = []
    request = [{'role': 'system', 'content': 'S'}, {'role': 'user', 'content': f'issue of {task}'}]
    shared, number = 0, 0
    for n, (name, args, result) in enumerate(steps):
        if n == compaction_at:
            rows.append({'task': task, 'sample': sample, 'call': number, 'kind': 'compaction', 'shared': 0,
                         'messages': [{'role': 'user', 'content': 'The following is a conversation history'}],
                         'tools_sha256': None, 'response_record': {'tool_calls': []}, 'usage': {},
                         'latency_s': 1.0, 'end_ts': t0 + 10.0 * n - 1.0, 'model': 'openai/g31base'})
            number += 1
        rows.append({
            'task': task, 'sample': sample, 'call': number, 'kind': 'agent', 'shared': shared,
            'messages': request[shared:], 'tools_sha256': TOOLS_SHA, 'params': {'temperature': 0.2},
            'sent_params': PARAMS, 'response_record': {'content': '', 'reasoning': 'r', 'finish_reason': 'tool_calls',
                                                      'tool_calls': [{'name': name, 'arguments': json.dumps(args)}]},
            'usage': {'prompt_tokens': 1000 + 100 * n, 'completion_tokens': 50}, 'latency_s': 4.0,
            'end_ts': t0 + 10.0 * n + 4.0, 'model': 'openai/g31base'})
        number += 1
        shared = len(request)
        call = {'type': 'function', 'id': f'c{n}', 'function': {'name': name, 'arguments': json.dumps(args)}}
        request = request + [{'role': 'assistant', 'tool_calls': [call], 'reasoning_content': 'r'},
                             {'role': 'tool', 'tool_call_id': f'c{n}', 'content': json.dumps(result)}]
    return rows


def write_run(runs, label, sessions, calls=(), arm=ARM):
    out = runs / label / 'output' / arm
    (out / 'tools').mkdir(parents=True)
    rows = [{'task': task, 'sample': 0, 'resolved': resolved, 'skipped': None, **more}
            for task, resolved, more in sessions]
    (out / 'sessions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (out / 'calls.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in calls))
    (out / 'tools' / f'{TOOLS_SHA}.json').write_text(json.dumps(TOOLS))


def write_snapshot(folder, task, files):
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(folder / f'{task}.tgz', 'w:gz') as tar:
        for path, text in files.items():
            data = text.encode() if isinstance(text, str) else text
            info = tarfile.TarInfo(f'./{path}')
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


GOLD = {
    't1': bs.git_diff('pkg/core.py', CORE, CORE.replace('def f12(): return 12  # core', 'def f12(): GOLDFIX'))
    + bs.git_diff('tests/test_core.py', 'old = 1\n', 'GOLDTEST = 1\n'),
    't2': bs.git_diff('pkg/mod.py', MOD, MOD.replace('mod_line_7 = 7\n', 'GOLDFIX = 0\nmod_line_7 = 7\n')),
    't3': bs.git_diff('pkg/calc.py', CALC, CALC.replace('    total = compute(a, b)\n    return total * 2\n',
                                                        '    return GOLDFIX(a, b)\n')),
    't4': bs.git_diff('pkg/new.py', None, 'GOLDFIX = 1\n'),
    't5': bs.git_diff('pkg/x.py', 'x = 1\ny = 2\n', 'x = 1\ny = GOLDFIX\n'),
    't6': bs.git_diff('pkg/x.py', 'x = 1\ny = 2\n', 'x = 1\ny = GOLDFIX\n'),
}


@pytest.fixture
def world(tmp_path):
    runs, snapshots = tmp_path / 'runs', tmp_path / 'snapshots'
    write_snapshot(snapshots, 't1', {'pkg/core.py': CORE, 'tests/test_core.py': 'old = 1\n'})
    write_snapshot(snapshots, 't2', {'pkg/mod.py': MOD})
    write_snapshot(snapshots, 't3', {'pkg/calc.py': CALC})
    for task in ('t5', 't6'):
        write_snapshot(snapshots, task, {'pkg/x.py': 'x = 1\ny = 2\n', 'pkg/other.py': 'z = 3\n'})
    gold = tmp_path / 'gold.jsonl'
    gold.write_text(''.join(json.dumps({'instance_id': t, 'patch': p}) + '\n' for t, p in GOLD.items()))
    grep_one = cmd("git grep -nF 'f12' pkg", 'pkg/core.py:12:def f12(): return 12  # core\n')
    write_run(runs, 'run-a', [('t1', False, {}), ('t2', False, {}), ('t3', True, {}), ('t4', False, {}),
                              ('t5', False, {})], [
        # t1: one grep line is no evidence; the read of lines 10 to 20 is; the edit is asked at call 9.
        *session_calls('t1', [grep_one, cmd('ls'), read('pkg/core.py', 10, 20), cmd('a'), cmd('b'), cmd('c'),
                              cmd('d'), cmd('e'), cmd('f'), edit('pkg/core.py'), cmd('g')], compaction_at=3),
        # t2: a scratch file is no source edit; the sed range at call 5 shows the insertion point.
        *session_calls('t2', [cmd('ls'), write('scratch.py'), cmd('a'), cmd('b'), cmd('c'),
                              cmd("sed -n '5,9p' pkg/mod.py", 'mod_line_5 = 5\n'), cmd('d'), cmd('e'), cmd('f'),
                              cmd('g'), cmd('h'), cmd('i')]),
        *session_calls('t3', [cmd('ls'), read('pkg/calc.py', 1, 7), cmd('a'), cmd('b'), cmd('c'), cmd('d')]),
        *session_calls('t4', [cmd('ls'), cmd('a'), cmd('b'), cmd('c'), cmd('d'), cmd('e')]),
        *session_calls('t5', [read('pkg/x.py', 1, 2), cmd('a'), cmd('b')]),
    ])
    script = "python3 - <<'EOF'\np = 'pkg/mod.py'\nopen(p, 'w').write(open(p).read().replace('7', '8'))\nEOF"
    write_run(runs, 'run-b', [('t1', False, {}), ('t2', False, {}), ('t3', False, {}), ('t6', False, {})], [
        # t1: located at call 1, edited at call 2, so no call from 4 on is a state.
        *session_calls('t1', [cmd('ls'), read('pkg/core.py', 1, 30), edit('pkg/core.py'), cmd('a'), cmd('b'),
                              cmd('c'), cmd('d')]),
        # t2: a script that writes the source file counts as an edit.
        *session_calls('t2', [cmd('ls'), read('pkg/mod.py', 1, 12), cmd('a'), cmd(script), cmd('b'), cmd('c')]),
        # t3: two original lines of the changed place in a grep output that names the file.
        *session_calls('t3', [cmd('ls'), cmd("git grep -n 'total' pkg", 'pkg/calc.py:3:    total = compute(a, b)\n'
                                             'pkg/calc.py:4:    return total * 2\n'),
                              cmd('a'), cmd('b'), edit('pkg/calc.py', status='error'), cmd('c')]),
        *session_calls('t6', [cmd('ls'), read('pkg/other.py', 1, 1), cmd('a'), cmd('b'), cmd('c'), cmd('d'),
                              cmd('e')]),
    ])
    return {'tmp': tmp_path, 'runs': runs, 'snapshots': snapshots, 'gold': gold}


def states(world, capsys, *extra):
    out = world['tmp'] / 'branch' / 'states.jsonl'
    assert bs.main(['states', 'run-a', 'run-b', '--out', str(out), '--gold', str(world['gold']), '--snapshots',
                    str(world['snapshots']), '--runs-dir', str(world['runs']), *extra]) == 0
    return out, [json.loads(line) for line in out.read_text().splitlines()], capsys.readouterr().out


def test_reference_regions_give_the_changed_places_of_existing_source_files():
    patch = ('diff --git a/pkg/a.py b/pkg/a.py\nindex 1..2 100644\n--- a/pkg/a.py\n+++ b/pkg/a.py\n'
             '@@ -10,7 +10,7 @@ def head():\n context line ten\n context line eleven\n the line above it\n'
             '-removed line thirteen\n+added line\n the line below it\n context line fifteen\n context line sixteen\n'
             '@@ -40,4 +40,6 @@\n before the insertion\n+new one\n+new two\n after the insertion\n short\n more text\n'
             'diff --git a/tests/test_a.py b/tests/test_a.py\n--- a/tests/test_a.py\n+++ b/tests/test_a.py\n'
             '@@ -1 +1 @@\n-old test line\n+new test line\n'
             'diff --git a/pkg/new.py b/pkg/new.py\nnew file mode 100644\n--- /dev/null\n+++ b/pkg/new.py\n'
             '@@ -0,0 +1 @@\n+brand new line\n')
    regions = bs.reference_regions(patch)
    assert list(regions) == ['pkg/a.py']
    # A replaced line is its own range; an insertion is the two original lines around it.
    assert regions['pkg/a.py']['ranges'] == [(13, 13), (40, 41)]
    assert regions['pkg/a.py']['lines'] == {'removed line thirteen', 'the line above it', 'the line below it',
                                            'before the insertion', 'after the insertion'}


def test_a_removed_line_that_looks_like_a_file_header_stays_in_its_hunk():
    patch = ('diff --git a/pkg/a.py b/pkg/a.py\n--- a/pkg/a.py\n+++ b/pkg/a.py\n@@ -3,3 +3,2 @@\n keep the first\n'
             '--- /dev/null is text here\n keep the last\n')
    assert bs.reference_regions(patch)['pkg/a.py']['ranges'] == [(4, 4)]


def result(step):
    name, args, answer = step
    return {'name': name, 'args': args, **bs.read_result(json.dumps(answer))}


@pytest.mark.parametrize('step,found', [
    (read('pkg/core.py', 1, 12), {'file': 'pkg/core.py', 'by': 'range', 'tool': 'read_file', 'lines': [1, 12]}),
    (read('/workspace/pkg/core.py', 12, 40), {'file': 'pkg/core.py', 'by': 'range', 'tool': 'read_file',
                                             'lines': [12, 40]}),
    (read('pkg/core.py', 13, 40), None),
    (read('pkg/other.py', 1, 40), None),
    (cmd("sed -n '5,12p' ./pkg/core.py | head"), {'file': 'pkg/core.py', 'by': 'range', 'tool': 'sed',
                                                'lines': [5, 12]}),
    (cmd("sed -n '5,12p' pkg/core.py", ''), None),
    (cmd("sed -n '13,20p' pkg/core.py"), None),
    (cmd('cat -n pkg/core.py', '    11\tdef f11(): return 11  # core\n    12\tdef f12(): return 12  # core\n'),
     {'file': 'pkg/core.py', 'by': 'text', 'tool': 'run_command'}),
    (cmd('git grep -n f1', 'pkg/core.py:12:def f12(): return 12  # core\npkg/core.py-13-def f13(): return 13  # core'),
     {'file': 'pkg/core.py', 'by': 'text', 'tool': 'run_command'}),
    # One original line is not enough, and neither are two when nothing names the file.
    (cmd('cat pkg/core.py', 'def f12(): return 12  # core\n'), None),
    (cmd('cat x', 'def f11(): return 11  # core\ndef f12(): return 12  # core\n'), None),
])
def test_located_by_a_read_range_or_by_two_original_lines(step, found):
    regions = bs.reference_regions(GOLD['t1'])
    assert regions['pkg/core.py']['ranges'] == [(12, 12)]
    assert bs.located([result(step)], regions) == found


def key_of(out):
    return json.loads((out.parent / 'states.key.NOT-UPLOADED.json').read_text())


def test_states_are_the_located_calls_without_an_earlier_source_edit(world, capsys):
    out, rows, text = states(world, capsys)
    assert [r['id'] for r in rows] == ['s0001', 's0002', 's0003', 's0004', 's0005']
    named = [(s['run'], s['task'], s['sample'], s['k']) for s in key_of(out)['states'].values()]
    assert named == [('run-a', 't1', 0, 4), ('run-a', 't1', 0, 8), ('run-a', 't2', 0, 6), ('run-a', 't2', 0, 10),
                     ('run-b', 't3', 0, 4)]
    first = rows[0]
    # k counts agent calls; the compaction row before step 3 moves the row number of call 4 to 5.
    assert (first['task'], first['k'], first['call'], first['seconds']) == ('t1', 4, 5, 40.0)
    assert first['prompt_tokens'] == 1400 and first['recorded_next'] == ['run_command']
    assert rows[1]['recorded_next'] == ['run_command'] and rows[1]['seconds'] == 80.0
    lines = text.splitlines()
    assert lines[0] == '8 failed sessions in 2 runs:'
    assert {' '.join(line.split()[1:]): int(line.split()[0]) for line in lines[1:6]} == {
        'states': 3, 'a source edit came first': 2, 'code not located by call 16': 1, 'fewer than 5 calls': 1,
        'no changed place in an existing source file of the reference patch': 1}
    assert '5 states from 3 sessions of 3 tasks' in text
    table = [line.split() for line in lines[lines.index('5 states from 3 sessions of 3 tasks') + 2:][:2]]
    assert table == [['0', '4', '2', '2'], ['1', '1', '1', '1']]
    assert 'located by range 4, by text 1' in text and 'median prompt tokens 1600' in text


def test_a_state_holds_the_recorded_request_its_tools_and_its_parameters(world, capsys):
    _, rows, _ = states(world, capsys)
    state = rows[0]
    assert [m['role'] for m in state['messages']] == ['system', 'user'] + ['assistant', 'tool'] * 4
    assert state['messages'][1]['content'] == 'issue of t1'
    assert json.loads(state['messages'][-1]['content'])['stdout'] == 'out'
    assert state['messages'][-2]['tool_calls'][0]['function']['arguments'] == '{"command": "a"}'
    assert state['tools'] == TOOLS and state['params'] == PARAMS and state['model'] == 'g31base'
    assert state['append'] == bs.DEFAULT_APPEND
    _, rows, text = states(world, capsys, '--no-append')
    assert rows[0]['append'] is None and 'appended user message: none' in text
    _, rows, _ = states(world, capsys, '--append-text', 'Edit now.')
    assert rows[0]['append'] == 'Edit now.'


def test_states_file_names_no_run_no_reference_text_and_no_verdict_and_the_key_holds_them(world, capsys):
    out, rows, _ = states(world, capsys)
    text = out.read_text()
    assert 'GOLDFIX' not in text and 'GOLDTEST' not in text and 'resolved' not in text
    # The file goes to the rented server: its ids are opaque and no row names a run.
    assert 'run-a' not in text and 'run-b' not in text and all('run' not in r for r in rows)
    key = key_of(out)
    assert key['kind'] == 'branch-states' and key['runs'] == ['run-a', 'run-b']
    assert key['tasks']['t3'] == {'runs_ran': 2, 'runs_resolved': 1}
    assert key['tasks']['t1'] == {'runs_ran': 2, 'runs_resolved': 0}
    assert key['states']['s0003'] == {'task': 't2', 'run': 'run-a', 'sample': 0, 'k': 6, 'call': 6, 'located': {
        'file': 'pkg/mod.py', 'by': 'range', 'tool': 'sed', 'lines': [5, 9]}}
    assert key['states']['s0005']['located']['by'] == 'text' and key['states']['s0005']['run'] == 'run-b'


def test_tool_declarations_must_hash_to_the_name_of_their_file(world, capsys):
    tools = world['runs'] / 'run-a' / 'output' / ARM / 'tools' / f'{TOOLS_SHA}.json'
    tools.write_text(json.dumps(TOOLS[:2]))
    with pytest.raises(SystemExit, match='not the one its name gives'):
        states(world, capsys)


def test_at_most_three_sessions_of_a_task(world, capsys, monkeypatch):
    monkeypatch.setattr(bs, 'SESSIONS_PER_TASK', 1)
    write_run(world['runs'], 'run-c', [('t1', False, {})], session_calls('t1', [
        cmd('ls'), read('pkg/core.py', 1, 30), cmd('a'), cmd('b'), cmd('c'), cmd('d')]))
    out = world['tmp'] / 'capped.jsonl'
    assert bs.main(['states', 'run-a', 'run-c', '--out', str(out), '--gold', str(world['gold']), '--snapshots',
                    str(world['snapshots']), '--runs-dir', str(world['runs'])]) == 0
    assert 'task already has 1 sessions' in capsys.readouterr().out
    key = json.loads((world['tmp'] / 'capped.key.NOT-UPLOADED.json').read_text())
    assert {s['run'] for s in key['states'].values()} == {'run-a'}


@pytest.mark.parametrize('command,edits', [
    ("sed -i 's/a/b/' pkg/core.py", True),
    ("cd pkg && sed -i 's/a/b/' core.py", True),
    ("cd ./pkg; perl -pi -e 's/a/b/' core.py", True),
    ("python3 -c \"f = open('pkg/core.py', 'w'); f.writelines(['x'])\"", True),
    ('cp /tmp/new.py pkg/core.py', True),
    ('mv pkg/core.py pkg/old.py', True),
    ('git checkout HEAD~1', True),
    ('git stash', True),
    ("sed -n '1,9p' pkg/core.py", False),
    ('cd pkg && ls && cat core.py', False),
    # A writing form on a file that is no source file of the snapshot.
    ("cd docs && sed -i 's/a/b/' core.py", False),
    ("sed -i 's/a/b/' notes.txt", False),
    ('python3 -c "import pkg.core; print(1)"', False),
])
def test_a_command_that_writes_a_source_file_or_moves_the_tree_counts_as_an_edit(command, edits):
    assert bs.source_edit(result(cmd(command)), {'pkg/core.py', 'pkg/mod.py'}) is edits


FILE = 'def area(w, h):\n    return w * h\n\n\ndef name():\n    return "core"\n'


@pytest.mark.parametrize('old,new,multiple,expected,how', [
    ('return w * h', 'return abs(w * h)', False, FILE.replace('w * h\n', 'abs(w * h)\n'), 'exact'),
    # Whole lines compared without indentation; the new lines take the indentation of the matched block.
    ('return w * h   ', 'area = abs(w * h)\nreturn area', False,
     FILE.replace('    return w * h\n', '    area = abs(w * h)\n    return area\n'), 'flexible'),
    # Tokens with other spacing than the file's.
    ('return w*h', 'return h * w', False, FILE.replace('return w * h', 'return h * w'), 'regex'),
    # One layer of JSON escapes left in the argument.
    ('return \\"core\\"', 'return \\"kernel\\"', False, FILE.replace('"core"', '"kernel"'), 'unescaped'),
    ('return', 'yield', True, FILE.replace('return', 'yield'), 'exact'),
    ('return', 'yield', False, None, 'exact match in 2 places'),
    ('return nothing', 'x', False, None, 'old_string not found'),
    ('', 'x', False, None, 'old_string is empty'),
    ('return w * h', 'return w * h', False, None, 'old_string equals new_string'),
])
def test_apply_edit_follows_the_tiers_of_the_harness(old, new, multiple, expected, how):
    assert bs.apply_edit(FILE, old, new, multiple) == (expected, how)


@pytest.mark.parametrize('old,new,multiple', [
    ('return w * h', 'return abs(w * h)', False),
    ('return w * h   ', 'area = abs(w * h)\nreturn area', False),
    ('    return w * h\n\n\ndef name():', 'return 0\n\ndef name():', False),
    ('def area(w, h):\n  return w * h', 'def area(w, h=1):\n      return w * h', False),
    ('return w*h', 'return h * w', False),
    ('def area( w,h ) :', 'def area(w, h=2):\n    """Area."""', False),
    ('return \\"core\\"', 'return \\"kernel\\"', False),
    ('return \\\\"core\\\\"', 'return \\\\"kernel\\\\"', False),
    ('    return w * h\\n', '    return 0\\n', False),
    ('return', 'yield', True),
    ('return', 'yield', False),
    ('return w * h', '', False),
    ('def name():\n    return "core"\n', '', False),
    ('return nothing', 'x', False),
    ('', 'x', False),
    ('return w * h', 'return w * h', False),
    ('RETURN w * h', 'x', False),
])
@pytest.mark.parametrize('content', [FILE, FILE.replace('\n', '\r\n'), FILE.rstrip('\n'),
                                     FILE + '\x0c\ndef area2(w, h):\n    return w * h\n'])
def test_apply_edit_gives_what_the_harness_own_function_gives(content, old, new, multiple):
    # The package the harness edits with, as installed for tools/pack.py; nothing is installed for this test.
    core = pytest.importorskip('adk_eval_core.editing')
    theirs = core.apply_replacement(content, old, new, allow_multiple=multiple)
    ours, how = bs.apply_edit(content, old, new, multiple)
    if theirs.error_message:
        assert ours is None
    else:
        assert (ours, how) == (theirs.new_content, theirs.strategy)


def git_apply(tmp_path, path, old, patch):
    if shutil.which('git') is None:
        pytest.skip('no git')
    target = tmp_path / path
    target.parent.mkdir(parents=True, exist_ok=True)
    if old is not None:
        target.write_bytes(old.encode())
    (tmp_path / 'p.patch').write_bytes(patch.encode())
    subprocess.run(['git', 'apply', 'p.patch'], cwd=tmp_path, check=True, capture_output=True)
    return target.read_bytes().decode()


@pytest.mark.parametrize('old,new', [
    (FILE, FILE.replace('w * h\n', 'abs(w * h)\n')),
    (None, 'X = 1\nY = 2\n'),
    # No newline at the end before, after, or both; a form feed is no line end for git.
    ('a = 1\nb = 2', 'a = 1\nb = 3\n'),
    ('a = 1\nb = 2\n', 'a = 1\nb = 3'),
    ('a = 1\nb = 2', 'a = 0\nb = 2'),
    ('a = 1\n\x0c\nb = 2\n', 'a = 1\n\x0c\nb = 3\n'),
    ('a = 1\r\nb = 2\r\n', 'a = 1\r\nb = 3\r\n'),
])
def test_git_diff_is_a_patch_that_git_applies(tmp_path, old, new):
    patch = bs.git_diff('pkg/core.py', old, new)
    assert patch.startswith('diff --git a/pkg/core.py b/pkg/core.py\n')
    assert ('new file mode 100644\n--- /dev/null\n' in patch) == (old is None)
    assert git_apply(tmp_path, 'pkg/core.py', old, patch) == new


def tool_message(*calls, content=None):
    return {'role': 'assistant', 'content': content, 'reasoning_content': 'thought', 'tool_calls': [
        {'type': 'function', 'id': f'x{i}', 'function': {'name': name, 'arguments': json.dumps(args)}}
        for i, (name, args) in enumerate(calls)]}


def edit_call(path, old, new):
    return 'edit_file', {'filepath': path, 'old_string': old, 'new_string': new}


@pytest.fixture
def sampled(tmp_path):
    snapshots = tmp_path / 'snapshots'
    write_snapshot(snapshots, 't1', {'pkg/core.py': FILE, 'tests/test_core.py': 'old = 1\n', 'pkg/empty.py': '',
                                     'pkg/latin.py': b'name = "caf\xe9"\nvalue = 1\n'})
    write_snapshot(snapshots, 't2', {'pkg/mod.py': MOD})
    folder = tmp_path / 'branch'
    folder.mkdir()
    states_file = folder / 'states.jsonl'
    # The states file names no task of its own here: patches takes what a state is from the key.
    states_file.write_text(''.join(json.dumps({'id': i}) + '\n' for i in 'ABCD'))
    (folder / 'states.key.NOT-UPLOADED.json').write_text(json.dumps({
        'kind': 'branch-states', 'tasks': {'t1': {'runs_ran': 3, 'runs_resolved': 0},
                                           't2': {'runs_ran': 3, 'runs_resolved': 1}},
        'states': {i: {'task': task, 'run': run, 'sample': 0, 'k': k, 'call': k}
                   for i, task, run, k in (('A', 't1', 'run-a', 4), ('B', 't1', 'run-b', 8), ('C', 't2', 'run-a', 5),
                                           ('D', 't2', 'run-b', 6))}}))
    area = edit_call('pkg/core.py', 'return w * h', 'return abs(w * h)')
    core = edit_call('pkg/core.py', 'return "core"', 'return "kernel"')
    rows = [
        ('A', 0, tool_message(area)),
        # The same change through the flexible tier and another spelling of the path: one patch with sample 0.
        ('A', 1, tool_message(edit_call('/workspace/pkg/core.py', 'return w * h  ', 'return abs(w * h)'))),
        ('A', 2, tool_message(core, ('run_command', {'command': 'pytest'}))),
        ('A', 3, tool_message(edit_call('pkg/core.py', 'return nothing', 'x'))),
        ('A', 4, {'role': 'assistant', 'content': 'I will edit the file.'}),
        ('A', 5, tool_message(('run_command', {'command': 'ls'}), area)),
        ('A', 6, tool_message(edit_call('tests/test_core.py', 'old = 1', 'old = 2'))),
        ('A', 7, tool_message(('write_file', {'filepath': 'pkg/extra.py', 'content': 'X = 1\n'}))),
        ('A', 8, tool_message(edit_call('pkg/empty.py', 'a', 'b'))),
        # The patch would hold the first line as context, with a byte that is not UTF-8.
        ('A', 9, tool_message(edit_call('pkg/latin.py', 'value = 1', 'value = 2'))),
        ('A', 10, tool_message(edit_call('pkg/missing.py', 'a', 'b'))),
        ('A', 11, {'role': 'assistant', 'content': None, 'reasoning_content': 'a long thought'}, 'length'),
        ('B', 0, tool_message(area)),
        ('C', 0, tool_message(('write_file', {'filepath': 'pkg/mod.py', 'content': 'mod_line_1 = 0\n'}))),
    ]
    lines = [json.dumps({'state': s, 'sample': i, 'message': m, 'finish_reason': (more or ['tool_calls'])[0]})
             for s, i, m, *more in rows]
    # A line cut by a stop, as the sampler closes it before its next row.
    lines.insert(3, '{"state": "A", "sample": 12, "mess')
    # A failed request and its later answer: the line with a message counts.
    lines.insert(0, json.dumps({'state': 'B', 'sample': 1, 'error': 'TimeoutError', 'status': None}))
    lines.append(json.dumps({'state': 'B', 'sample': 1, 'message': tool_message(core)}))
    samples = folder / 'samples.jsonl'
    samples.write_text('\n'.join(lines) + '\n')
    return {'tmp': tmp_path, 'snapshots': snapshots, 'states': states_file, 'samples': samples, 'folder': folder}


def patches(sampled, capsys, *extra):
    out = sampled['folder'] / 'upload'
    if out.exists():
        shutil.rmtree(out)
    assert bs.main(['patches', '--states', str(sampled['states']), '--samples', str(sampled['samples']), '--out',
                    str(out), '--snapshots', str(sampled['snapshots']), *extra]) == 0
    key = json.loads((sampled['folder'] / 'upload.key.NOT-UPLOADED.json').read_text())
    return out, key, capsys.readouterr().out


def test_patches_are_the_distinct_applied_edits_of_a_task_numbered_from_zero(sampled, capsys):
    out, key, text = patches(sampled, capsys)
    assert sorted(p.name for p in out.iterdir()) == ['t1.s0.patch', 't1.s1.patch', 't1.s2.patch', 't2.s0.patch',
                                                     'tasks.samples1.txt', 'tasks.samples3.txt']
    assert (out / 't1.s0.patch').read_text() == bs.git_diff('pkg/core.py', FILE, FILE.replace('w * h\n',
                                                                                              'abs(w * h)\n'))
    assert 'new file mode' in (out / 't1.s2.patch').read_text()
    assert (out / 'tasks.samples1.txt').read_text() == 't2\n' and (out / 'tasks.samples3.txt').read_text() == 't1\n'
    by_place = {(e['task'], e['sample']): e for e in key['patches']}
    assert by_place[('t1', 0)]['from'] == [{'state': 'A', 'samples': [0, 1]}, {'state': 'B', 'samples': [0]}]
    assert by_place[('t1', 1)]['from'] == [{'state': 'A', 'samples': [2]}, {'state': 'B', 'samples': [1]}]
    assert by_place[('t1', 2)]['from'] == [{'state': 'A', 'samples': [7]}]
    assert all(e['repeat_of'] is None for e in key['patches'])
    data = (out / 't1.s1.patch').read_bytes()
    assert by_place[('t1', 1)]['sha256'] == hashlib.sha256(data).hexdigest()
    assert key['states']['A'] == {'task': 't1', 'name': 'run-a.t1.s0.k4', 'samples': 12, 'length': 1,
                                  'edits_asked': 8, 'applied': 4, 'patches': [0, 1, 2]}
    assert key['states']['D'] == {'task': 't2', 'name': 'run-b.t2.s0.k6', 'samples': 0, 'length': 0,
                                  'edits_asked': 0, 'applied': 0, 'patches': []}
    assert key['tasks']['t2']['runs_resolved'] == 1 and key['kind'] == 'branch-test'
    assert ('4 states, 3 with samples, 1 not sampled; 15 samples; 1 lines of the samples file are not readable'
            in text)
    # An answer cut in its thought is not an answer that chose no tool.
    assert 'answers at the length limit: 1, 1 of them without a tool call' in text
    assert 'on a non-test Python source file): 11' in text and 'edits that apply: 7' in text
    reasons = {' '.join(line.split()[1:]): int(line.split()[0]) for line in text.splitlines()
               if line.startswith('  ')}
    assert reasons == {'applies': 7, 'old_string not found': 1, 'no tool call': 1, 'another tool first': 1,
                       'not a non-test Python source file': 1, 'the file is empty': 1,
                       'the file is not UTF-8 at the edit': 1, 'the file is not in the snapshot': 1,
                       'cut at the length limit before a tool call': 1}
    # The state without a sample is in no figure.
    assert 'distinct patches per sampled state: 6 in all, median 2, largest 3; states with a patch: 3' in text
    assert 'distinct patches per task (the files written): 4 of 2 tasks, and 0 repeats' in text


def test_one_list_fills_the_shorter_task_with_repeats_of_its_own_patches(sampled, capsys):
    out, key, text = patches(sampled, capsys, '--max-lists', '1')
    assert (out / 'tasks.samples3.txt').read_text() == 't1\nt2\n' and not (out / 'tasks.samples1.txt').exists()
    assert (out / 't2.s2.patch').read_bytes() == (out / 't2.s0.patch').read_bytes()
    repeats = [(e['task'], e['sample'], e['repeat_of'], e['from']) for e in key['patches']
               if e['repeat_of'] is not None]
    assert repeats == [('t2', 1, 0, []), ('t2', 2, 0, [])]
    assert '4 of 2 tasks, and 2 repeats' in text and 'run with --samples 3 (6 sessions)' in text


def test_patches_refuse_samples_of_states_the_file_does_not_hold(sampled, capsys):
    with sampled['samples'].open('a') as f:
        f.write(json.dumps({'state': 'Z', 'sample': 0, 'message': tool_message()}) + '\n')
    with pytest.raises(SystemExit, match='states that --states does not hold: Z'):
        patches(sampled, capsys)
    with sampled['states'].open('a') as f:
        f.write(json.dumps({'id': 'Z'}) + '\n')
    with pytest.raises(SystemExit, match='the states key does not hold Z'):
        patches(sampled, capsys)


def test_a_file_that_is_not_utf8_is_read_as_the_harness_reads_it(tmp_path):
    # edit_file decodes with errors='replace'; an edit far from the bad byte gives a patch without it.
    data = b'# caf\xe9\n' + b'\n' * 5 + b'value = 1\n'
    write_snapshot(tmp_path, 't1', {'pkg/latin.py': data})
    snapshots = bs.Snapshots(tmp_path)
    assert snapshots.read('t1', 'pkg/latin.py').startswith('# caf�\n')
    assert ('t1', 'pkg/latin.py') in snapshots.lossy
    diff, reason, asked = bs.sample_patch('t1', tool_message(edit_call('pkg/latin.py', 'value = 1', 'value = 2')),
                                          snapshots)
    assert (reason, asked) == ('applies', True) and '�' not in diff
    if shutil.which('git'):
        # The patch leaves the bad byte as it is, where the harness would have written U+FFFD.
        target = tmp_path / 'work'
        (target / 'pkg').mkdir(parents=True)
        (target / 'pkg' / 'latin.py').write_bytes(data)
        (target / 'p.patch').write_text(diff)
        subprocess.run(['git', 'apply', 'p.patch'], cwd=target, check=True, capture_output=True)
        assert (target / 'pkg' / 'latin.py').read_bytes() == data.replace(b'value = 1', b'value = 2')
    near = bs.sample_patch('t1', tool_message(edit_call('pkg/latin.py', '# caf', '# tea')), snapshots)
    assert near == (None, 'the file is not UTF-8 at the edit', True)


def verify_run(runs, label, sessions):
    out = runs / label / 'output' / 'verify-only'
    out.mkdir(parents=True)
    (out / 'sessions.jsonl').write_text(''.join(json.dumps(
        {'task': task, 'sample': sample, 'resolved': resolved, 'skipped': None, 'verify_only': True, **more}) + '\n'
        for task, sample, resolved, more in sessions))
    (out / 'calls.jsonl').write_text('')


def test_report_reads_states_and_samples_by_the_resolved_count_of_their_task(sampled, capsys):
    out, key, _ = patches(sampled, capsys, '--max-lists', '1')
    sha = {(e['task'], e['sample']): e['sha256'] for e in key['patches']}
    runs = sampled['tmp'] / 'runs'
    verify_run(runs, 'ver', [
        ('t1', 0, False, {'start_patch_sha256': sha[('t1', 0)]}), ('t1', 1, True, {}),
        ('t1', 2, None, {'skipped': 'start_patch'}), ('t2', 0, True, {}), ('t2', 1, True, {}), ('t2', 2, False, {})])
    key_path = sampled['folder'] / 'upload.key.NOT-UPLOADED.json'
    r = bs.branch_reading(key, runs, ['ver'])
    # D was never sampled: it is no state of the reading, only a count.
    assert {s: (v['verified_patches'], v['verified_samples']) for s, v in r['states'].items()} == {
        'A': (1, 1), 'B': (1, 1), 'C': (1, 1)}
    assert r['not_sampled'] == 1
    assert (r['verified'], r['failed'], r['skipped'], r['no_session'], r['patches']) == (2, 1, 1, 0, 4)
    assert (r['repeats'], r['repeats_agree']) == (2, 1)
    assert bs.main(['report', '--key', str(key_path), '--verify', 'ver', '--runs-dir', str(runs)]) == 0
    text = capsys.readouterr().out
    lines = [line.split() for line in text.splitlines()]
    assert lines[0] == ['state', 'samples', 'cut', 'asked', 'apply', 'patches', 'verified', 'any']
    assert lines[1] == ['A', 'run-a.t1.s0.k4', '12', '1', '8', '4', '3', '1', 'yes']
    assert lines[3] == ['C', 'run-a.t2.s0.k5', '1', '0', '1', '1', '1', '1', 'yes'] and lines[4] == []
    assert '3 states with samples; 1 states of the key were not sampled and are in no figure' in text
    assert 'samples: 15, 1 at the length limit, 11 asked for an edit of a source file, 7 apply' in text
    assert ('patches: 2 verified, 1 failed, 1 skipped by the kernel, 0 without a session, of 4; repeats that agree '
            'with their first run: 1 of 2') in text
    table = [' '.join(line) for line in lines[-3:]]
    # Shares are over the sampled states: the unsampled state of task t2 does not halve its row.
    assert table == ['0 2 2 of 2 (100.0%) 1 14 2 of 14 (14.3%)', '1 1 1 of 1 (100.0%) 1 1 1 of 1 (100.0%)',
                     'all 3 3 of 3 (100.0%) 2 15 3 of 15 (20.0%)']


def slip(path='pkg/core.py'):
    # What the harness records when the model closes new_string with a backtick: no old_string, a stray name.
    args = {'new_string': 'return 2\n`,old_string:', 'def f1()': ' return 1\n`'}
    if path:
        args['filepath'] = path
    return 'edit_file', args, {'error': 'Invoking `edit_file()` failed as the following mandatory input parameters '
                                        'are not present:\nold_string'}


@pytest.fixture
def slipped(tmp_path):
    runs = tmp_path / 'runs'
    write_run(runs, 'run-a', [('t1', False, {}), ('t2', True, {})], [
        # The first slip is at call 2; the later ones of the session are not taken.
        *session_calls('t1', [cmd('ls'), read('pkg/core.py', 1, 9), slip(), slip(), edit('pkg/core.py')]),
        *session_calls('t2', [cmd('ls'), edit('pkg/mod.py'), cmd('a')]),
    ])
    write_run(runs, 'run-b', [('t1', True, {}), ('t3', None, {'skipped': 'install'})], [
        *session_calls('t1', [cmd('ls'), slip(path=None), cmd('a')]),
        *session_calls('t3', [slip()]),
    ])
    return tmp_path, runs


def test_slips_are_the_first_edit_call_of_a_session_without_old_string_or_filepath(slipped, capsys):
    tmp_path, runs = slipped
    out = tmp_path / 'slip' / 'slips.jsonl'
    assert bs.main(['slips', 'run-a', 'run-b', '--out', str(out), '--runs-dir', str(runs)]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r['id'], r['task'], r['k'], r['append']) for r in rows] == [('e0001', 't1', 2, None),
                                                                        ('e0002', 't1', 1, None)]
    # The request is the one the slipped call answered: it ends with the answer to the call before.
    assert [m['role'] for m in rows[0]['messages']] == ['system', 'user', 'assistant', 'tool', 'assistant', 'tool']
    assert json.loads(rows[0]['messages'][-1]['content'])['filepath'] == 'pkg/core.py'
    assert rows[0]['tools'] == TOOLS and rows[0]['params'] == PARAMS and rows[0]['recorded_next'] == ['edit_file']
    assert 'run-a' not in out.read_text() and 'run-b' not in out.read_text()
    key = json.loads((out.parent / 'slips.key.NOT-UPLOADED.json').read_text())
    assert key['kind'] == 'branch-states' and key['states'] == {
        'e0001': {'task': 't1', 'run': 'run-a', 'sample': 0, 'k': 2, 'call': 2, 'slip': 'no old_string'},
        'e0002': {'task': 't1', 'run': 'run-b', 'sample': 0, 'k': 1, 'call': 1,
                  'slip': 'no filepath and no old_string'}}
    text = capsys.readouterr().out
    # The skipped session of t3 did not run, so its recorded call is no state.
    assert '3 sessions in 2 runs; 2 have an edit_file call that slipped, of 1 tasks' in text
    assert 'per run: run-a 1, run-b 1' in text


@pytest.mark.parametrize('args,found', [
    ({'filepath': 'a.py', 'old_string': 'x', 'new_string': 'y'}, None),
    ({'filepath': 'a.py', 'new_string': 'y`,old_string:', 'x': 'z'}, 'no old_string'),
    ({'old_string': 'x', 'new_string': 'y'}, 'no filepath'),
    ({'filepath': 'a.py', 'old_string': 'x', 'new_string': 'y\n` , old_string :\n'},
     'new_string ends with a backtick and ,old_string:'),
    ({'filepath': 'a.py', 'old_string': 'x', 'new_string': 'see `a`, old_string: is text here'}, None),
    ({}, 'no filepath and no old_string'),
])
def test_an_edit_call_slips_when_it_lacks_a_name_or_its_new_string_ends_with_the_next_name(args, found):
    assert bs.edit_slip(args) == found


def test_slip_report_counts_well_formed_and_slipped_edit_calls_per_temperature(tmp_path, capsys):
    good = tool_message(edit_call('pkg/core.py', 'a', 'b'))
    bad = tool_message(('edit_file', {'filepath': 'pkg/core.py', 'new_string': 'b`,old_string:', 'a': ''}))
    tail = tool_message(edit_call('pkg/core.py', 'a', 'b\n`,old_string:'))
    half = tool_message(('edit_file', {'filepath': 'pkg/core.py', 'old_string': 'a'}))
    other = tool_message(('run_command', {'command': 'ls'}))
    files = []
    for name, temperature, messages in (('cold', 0.2, [good, good, bad, other]), ('warm', 1.0, [bad, tail, half]),
                                        ('old', None, [good])):
        path = tmp_path / f'{name}.jsonl'
        rows = [{'state': 'e0001', 'sample': i, 'message': m, 'finish_reason': 'tool_calls'}
                for i, m in enumerate(messages)]
        for row in rows:
            if temperature is not None:
                row['temperature'] = temperature
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows) + '{"state": "e0001", "sam')
        files.append(str(path))
    assert bs.main(['slip-report', '--samples', *files]) == 0
    text = capsys.readouterr().out
    assert f'{files[0]}: 4 answers, 1 lines not readable' in text
    table = {line.split()[0]: ' '.join(line.split()[1:]) for line in text.splitlines()[-3:]}
    # samples, at the length limit, asked edit_file, well formed, repeat the slip, other
    assert table == {'0.2': '4 0 3 2 of 3 (66.7%) 1 of 3 (33.3%) 0', '1': '3 0 3 0 of 3 (0.0%) 2 of 3 (66.7%) 1',
                     'not': 'recorded 1 0 1 1 of 1 (100.0%) 0 of 1 (0.0%) 0'}
