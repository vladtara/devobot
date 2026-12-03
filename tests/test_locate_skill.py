import ast
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CANDIDATES = ROOT / 'candidates'
SKILL = CANDIDATES / 'bench-loc5' / 'skills' / 'locate'
SCRIPT = SKILL / 'scripts' / 'locate.py'
CALL = 'run_skill_script with skill_name "locate", file_path "scripts/locate.py" and args '
TITLE = 'compression_wrapper should return file_obj when NO_COMPRESSION is given'


def load():
    # Compiled from the text, so that no __pycache__ lands in the candidate folder: pack refuses .pyc files.
    module = types.ModuleType('locate_skill')
    exec(compile(SCRIPT.read_text(), str(SCRIPT), 'exec'), module.__dict__)
    return module


loc = load()


def make(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def cli(repo: Path, *args: str) -> str:
    done = subprocess.run([sys.executable, '-I', str(SCRIPT), *args], cwd=repo, capture_output=True, text=True,
                          timeout=60)
    assert done.returncode == 0 and done.stderr == '', done.stderr
    return done.stdout


WRAP = '''"""Compression helpers."""
NO_COMPRESSION = 'disable'


def unrelated(value):
    return value


def compression_wrapper(
    file_obj,
    mode,
):
    """Wrap a file object.

Flush-left docstring text that must not end the block.
    """
    if mode == NO_COMPRESSION:
        return file_obj
    return _handle(file_obj, mode)


class Registry:
    def register(self, extension, callback):
        self.callbacks[extension] = callback
'''
REPO = {
    'pkg/__init__.py': '',
    'pkg/compression.py': WRAP,
    'pkg/opener.py': 'from pkg import compression\n\n\ndef open_stream(raw, mode):\n    binary = raw\n'
                     '    return compression.compression_wrapper(binary, mode)\n',
    'pkg/other.py': 'def helper():\n    return 1\n',
    'tests/test_compression.py': 'from pkg.compression import compression_wrapper\n\n\n'
                                 'def test_wrapper_passes_plain_files():\n    raw = object()\n'
                                 "    assert compression_wrapper(raw, 'disable') is raw\n",
    'tests/helpers.py': 'def compression_wrapper_fixture():\n    return None\n',
    'docs/conf.py': 'compression_wrapper = 1\n',
    'examples/demo.py': 'compression_wrapper = 1\n',
    'vendor/lib.py': 'compression_wrapper = 1\n',
    'build/lib/pkg/compression.py': WRAP,
    '.tox/py/lib.py': 'compression_wrapper = 1\n',
    '.adk_exec_0123abcd.py': 'compression_wrapper = 1\n',
    'pkg/test_inline.py': 'compression_wrapper = 1\n',
    'pkg/conftest.py': 'compression_wrapper = 1\n',
}


@pytest.fixture
def repo(tmp_path):
    return make(tmp_path / 'repo', REPO)


def test_identifiers_are_split_and_also_kept_whole():
    assert loc.expand('get_HTTPResponse') == ['get_httpresponse', 'get', 'http', 'response']
    assert loc.expand('__init__') == ['init']
    assert loc.expand('parse2') == ['parse2', 'parse']
    assert loc.expand('x') == ()


def test_the_query_drops_comments_and_common_words_and_caps_each_term_at_three():
    query = loc.build_query('Bring back the compression_wrapper', 'the wrapper <!-- hidden template text --> wrapper '
                                                               'wrapper wrapper with filename')
    assert query == {'bring': 3, 'back': 3, 'compression_wrapper': 3, 'compression': 3, 'wrapper': 3, 'filename': 1}
    assert 'hidden' not in query and 'the' not in query and 'with' not in query
    assert loc.build_query('The of and', '') == {}


def test_the_walk_leaves_out_the_directories_and_test_modules_of_the_method(repo):
    os.symlink(repo / 'pkg' / 'other.py', repo / 'pkg' / 'linked.py')
    os.symlink(repo / 'pkg', repo / 'alias')
    sources, tests = loc.walk(str(repo))
    assert sources == ['pkg/__init__.py', 'pkg/compression.py', 'pkg/opener.py', 'pkg/other.py']
    assert tests == ['pkg/conftest.py', 'pkg/test_inline.py', 'tests/helpers.py', 'tests/test_compression.py']


def test_only_directories_named_as_tests_are_test_directories(tmp_path):
    repo = make(tmp_path, {'tests_3_8/__init__.py': '', 'tests_3_8/test_a.py': '', 'pkg/test.py': '',
                           'pkg/run_tests.py': '', 'testing/util.py': '', '.github/scripts/update.py': ''})
    sources, tests = loc.walk(str(repo))
    assert sources == ['.github/scripts/update.py', 'pkg/run_tests.py', 'pkg/test.py', 'tests_3_8/__init__.py']
    assert tests == ['testing/util.py', 'tests_3_8/test_a.py']


def test_the_ranking_puts_the_matching_file_first_and_breaks_ties_by_name(tmp_path):
    same = 'def render(table):\n    return table\n'
    repo = make(tmp_path, {'b/alpha.py': same, 'a/alpha.py': same, 'zeta.py': 'x = 1\n', 'empty.py': 'y = 2\n',
                           'render.py': 'value = 3\n'})
    ranked = cli(repo, '--title', 'render the table', '--paths', '0').splitlines()
    assert ranked == ['a/alpha.py', 'b/alpha.py', 'render.py', 'empty.py', 'zeta.py']
    assert cli(repo, '--title', 'render the table', '--paths', '2').splitlines() == ranked[:2]


def test_a_path_term_counts_five_times(tmp_path):
    filler = 'def other_name(value):\n    return value\n' * 3
    repo = make(tmp_path, {'pkg/scheduler.py': filler, 'pkg/misc.py': filler + '# scheduler\n'})
    assert cli(repo, 'scheduler', '--paths', '0').splitlines() == ['pkg/scheduler.py', 'pkg/misc.py']


def test_a_file_over_one_mebibyte_is_not_ranked(tmp_path):
    repo = make(tmp_path, {'small.py': 'def marker_term():\n    pass\n',
                           'huge.py': 'marker_term = 1\n' + '# pad\n' * 200_000})
    assert (repo / 'huge.py').stat().st_size > loc.MAX_BYTES
    assert cli(repo, 'marker_term', '--paths', '0').splitlines() == ['small.py']


def test_definitions_are_found_by_indentation_even_in_a_file_that_does_not_parse():
    lines = (WRAP + '\n\ndef broken(:\n    return compression_wrapper(\n').splitlines()
    blocks = {b[3]: b for b in loc.definitions(lines)}
    start, end = blocks['compression_wrapper'][:2]
    assert lines[start].startswith('def compression_wrapper(') and lines[end] == '    return _handle(file_obj, mode)'
    assert blocks['unrelated'][:2] == [4, 5]
    assert blocks['register'][5] == 'Registry' and blocks['Registry'][5] is None
    assert blocks['Registry'][1] == blocks['register'][1]
    assert 'broken' in blocks


def test_default_output_gives_path_line_range_and_excerpt_of_the_best_definition(repo):
    out = cli(repo, TITLE).splitlines()
    assert out[0] == 'locate: 4 of 4 source files, best match first'
    assert out[1] == '1. pkg/compression.py:9-19 def compression_wrapper'
    source = WRAP.splitlines()
    for line in out[2:]:
        if line.startswith('  ') and '| ' in line:
            number, text = line.strip().split('| ', 1)
            assert source[int(number) - 1].rstrip() == text
        else:
            break
    assert [line.split('| ')[1] for line in out[2:5]] == ['def compression_wrapper(', '    file_obj,', '    mode,']
    assert any(line.startswith('2. pkg/opener.py:4-6 def open_stream') for line in out)
    assert out[-4:] == ['3. pkg/other.py:1-2 def helper', '      1| def helper():', '      2|     return 1',
                        '4. pkg/__init__.py (no title word in this file)']
    assert not any('caller of' in line or 'test of' in line for line in out)


def test_a_method_is_named_with_its_class_and_at_most_five_files_are_listed(tmp_path):
    files = {f'pkg/mod{n}.py': 'class Table:\n    def render(self, width):\n        return width\n' for n in range(8)}
    out = cli(make(tmp_path, files), 'Table render width')
    headings = [line for line in out.splitlines() if line[:1].isdigit()]
    assert len(headings) == 5 and headings[0] == '1. pkg/mod0.py:1-3 class Table'
    long = 'class Table:\n    limit = 3\n\n    def render(self, width):\n        return width\n' \
           + '\n    def pad(self):\n        return 0\n' * 30
    out = cli(make(tmp_path / 'one', {'pkg/table.py': long}), 'render width')
    assert '1. pkg/table.py:4-5 def Table.render' in out


def test_a_file_without_a_matching_definition_shows_module_level_lines(tmp_path):
    repo = make(tmp_path, {'settings.py': 'import os\n\n' + 'A = 1\n' * 20 + 'RETRY_LIMIT = 5\n' + 'B = 2\n' * 20})
    out = cli(repo, 'retry limit').splitlines()
    assert out[1].startswith('1. settings.py:') and out[1].endswith('(module level)')
    assert any(line.endswith('| RETRY_LIMIT = 5') for line in out)


def test_a_file_matched_by_its_path_alone_shows_its_outermost_definitions(tmp_path):
    repo = make(tmp_path, {'pkg/scheduler.py': 'import os\n\n\nclass Runner:\n    def start(self):\n'
                                               '        return 1\n\n\ndef main():\n    return Runner()\n'})
    assert cli(repo, 'scheduler').splitlines()[1:] == [
        '1. pkg/scheduler.py (title words in the path only)', '      4| class Runner:',
        '      5|     def start(self):', '       ...', '      9| def main():']


def test_evidence_mode_adds_a_caller_in_another_file_and_an_existing_test(repo):
    out = cli(repo, '--title', TITLE, '--mode', 'evidence').splitlines()
    caller = out.index('  caller of compression_wrapper: pkg/opener.py:6 in def open_stream')
    assert out[caller + 1] == '        4| def open_stream(raw, mode):'
    assert '        6|     return compression.compression_wrapper(binary, mode)' in out[caller:caller + 5]
    test = out.index('  test of compression_wrapper: tests/test_compression.py:6 '
                     'in def test_wrapper_passes_plain_files')
    assert "        6|     assert compression_wrapper(raw, 'disable') is raw" in out[test:test + 6]
    assert caller < test < out.index(next(line for line in out if line.startswith('2. ')))


def test_evidence_mode_prints_nothing_for_evidence_it_cannot_find(tmp_path):
    repo = make(tmp_path, {'pkg/solo.py': 'def lonely_function(value):\n    return lonely_function(value - 1)\n',
                           'pkg/note.py': '# lonely_function(1) is only named in a comment\n'})
    out = cli(repo, 'lonely function', 'evidence')
    assert '1. pkg/solo.py:1-2 def lonely_function' in out
    assert 'caller of' not in out and 'test of' not in out


def test_a_dunder_method_is_looked_up_by_its_class_and_a_method_by_its_attribute_call(tmp_path):
    repo = make(tmp_path, {
        'pkg/shape.py': 'class Polygon:\n    def __init__(self, corners):\n        self.corners = corners\n\n'
                        '    def area_of_polygon(self):\n        return 0\n',
        'pkg/build.py': 'from pkg.shape import Polygon\n\n\ndef make():\n    return Polygon([1, 2])\n',
        'pkg/use.py': 'def area_of_polygon():\n    return 1\n\n\ndef total(shape):\n'
                      '    return shape.area_of_polygon()\n'})
    assert '  caller of Polygon: pkg/build.py:5 in def make' in cli(repo, 'init corners', 'evidence')
    assert '  caller of area_of_polygon: pkg/use.py:6 in def total' in cli(repo, 'area_of_polygon', 'evidence')


def test_output_stays_inside_the_character_limits(tmp_path):
    wide = 'value = compute_total(' + ', '.join(f'argument_number_{n}' for n in range(40)) + ')'
    body = 'def compute_total(first, second):\n' + f'    {wide}\n' * 40
    body += ''.join(f'def helper_{n}(first, second):\n' + f'    {wide}\n' * 40 for n in range(30))
    files = {f'very/long/package/path/number/{n}/module_with_a_long_name_{n}.py': body for n in range(12)}
    files['tests/test_module.py'] = 'def test_compute_total():\n' + f'    {wide}\n' * 50
    repo = make(tmp_path, files)
    default = cli(repo, 'compute_total first second')
    evidence = cli(repo, 'compute_total first second', 'evidence')
    assert 1000 < len(default) <= loc.LIMIT and len(default) < len(evidence) <= loc.EVIDENCE_LIMIT
    assert max(len(line) for line in evidence.splitlines() if '| ' in line) <= loc.MAX_COLS + 11
    assert 'caller of' in evidence and 'test of' in evidence


@pytest.mark.parametrize('args', [
    ['Bring back compression_wrapper'],
    ['--title', 'Bring back compression_wrapper'],
    ['-t', 'Bring back compression_wrapper'],
    ['--', 'Bring back compression_wrapper'],
    ['--issue', 'Bring back compression_wrapper'],
    ['--title', 'Bring back compression_wrapper', '--mode', 'default'],
    ['--title', 'Bring back compression_wrapper', '--evidence', 'False'],
])
def test_every_form_of_the_call_reaches_the_same_default_search(repo, args):
    assert cli(repo, *args) == cli(repo, 'Bring back compression_wrapper')


@pytest.mark.parametrize('args', [
    ['Bring back compression_wrapper', 'evidence'],
    ['--title', 'Bring back compression_wrapper', '--mode', 'evidence'],
    ['--mode', 'evidence', '--title', 'Bring back compression_wrapper'],
    ['--title', 'Bring back compression_wrapper', '--evidence', 'True'],
    ['--title', 'Bring back compression_wrapper', '--evidence'],
    ['--evidence', 'Bring back compression_wrapper'],
    ['-t', 'Bring back compression_wrapper', '-m', 'evidence'],
    ['--', 'Bring back compression_wrapper', 'evidence'],
])
def test_every_form_of_the_evidence_call_turns_evidence_on(repo, args):
    out = cli(repo, *args)
    assert out == cli(repo, 'Bring back compression_wrapper', 'evidence') and 'caller of' in out


def test_more_issue_text_joins_the_query(repo):
    assert cli(repo, '--title', 'Crash on open', '--paths', '1') == 'pkg/opener.py\n'
    assert cli(repo, '--title', 'Crash on open', '--text', 'register the extension callback in the Registry',
               '--paths', '1') == 'pkg/compression.py\n'


@pytest.mark.parametrize('args', [[], [''], ['the of and'], ['zzzunknownterm'], ['--root', '/nonexistent/dir', 'x1'],
                                  ['--paths'], ['--title']])
def test_no_result_is_one_line_and_never_a_traceback(repo, args):
    out = cli(repo, *args)
    assert out.startswith('locate: no result') and out.count('\n') == 1


def test_an_empty_repository_and_unreadable_content_give_no_traceback(tmp_path):
    assert cli(tmp_path, 'anything at all').startswith('locate: no result')
    (tmp_path / 'blob.py').write_bytes(b'\xff\xfe\x00 marker_term \x00' * 50)
    (tmp_path / 'dir.py').mkdir()
    (tmp_path / 'tabs.py').write_text('def marker_term(\n\t\tvalue):\n\t"""Open\n\ttext\n')
    out = cli(tmp_path, 'marker_term', 'evidence')
    assert out.startswith('locate: 2 of 2 source files') and 'tabs.py:1-4 def marker_term' in out


def test_an_internal_error_becomes_one_line(monkeypatch, capsys):
    module = load()

    def boom(root):
        raise RuntimeError('disk fell over')
    monkeypatch.setattr(module, 'walk', boom)
    monkeypatch.setattr(sys, 'argv', ['locate.py', 'some title'])
    module.main()
    assert capsys.readouterr().out == 'locate: no result (RuntimeError)\n'


def test_the_scan_stops_at_its_deadline_and_says_so(repo, monkeypatch, capsys):
    module = load()
    monkeypatch.setattr(module, 'SCAN_SECONDS', -1.0)
    monkeypatch.setattr(sys, 'argv', ['locate.py', '--root', str(repo), 'compression_wrapper'])
    module.main()
    assert capsys.readouterr().out.startswith('locate: no result')
    scored, _, late = module.rank(str(repo), ['pkg/compression.py', 'pkg/opener.py'],
                                  {'compression_wrapper': 3}, 0.0)
    assert late and scored == []


def test_non_ascii_text_is_written_to_an_ascii_terminal(tmp_path):
    repo = make(tmp_path, {'mod.py': 'def greet_user():\n    return "grüße"\n'})
    done = subprocess.run([sys.executable, '-I', str(SCRIPT), 'greet user'], cwd=repo, capture_output=True,
                          env={'PYTHONIOENCODING': 'ascii', 'LC_ALL': 'C', 'PATH': os.environ.get('PATH', '')})
    assert done.returncode == 0 and done.stderr == b'' and b'def greet_user' in done.stdout


def test_the_script_is_plain_old_python_with_standard_library_imports_only():
    tree = ast.parse(SCRIPT.read_text(), feature_version=(3, 6))
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert imported == {'bisect', 'collections', 'math', 'os', 're', 'sys', 'time'}
    assert not [node for node in ast.walk(tree) if isinstance(node, (ast.ImportFrom, ast.AnnAssign))]
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                and (node.returns or any(arg.annotation for arg in node.args.args))]


def test_the_script_finds_the_repository_through_the_harness_wrapper(repo):
    """run_skill_script unpacks the skill into a temp dir and runs the script from there, with the wrapper file in
    the repository root: the search must still cover the repository and must not list the wrapper."""
    toolset = pytest.importorskip('google.adk.tools.skill_toolset')
    skills = pytest.importorskip('google.adk.skills')
    skill = skills.load_skill_from_dir(SKILL)
    assert skill.name == 'locate' and skill.resources.list_scripts() == ['locate.py']
    executor = toolset._SkillScriptCodeExecutor(None, 120)
    code = executor._build_wrapper_code(
        skill, 'scripts/locate.py', {'title': TITLE, 'mode': 'evidence'})
    wrapper = repo / '.adk_exec_deadbeef.py'
    wrapper.write_text(code)
    done = subprocess.run([sys.executable, str(wrapper)], cwd=repo, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and done.stderr == ''
    assert done.stdout.rstrip('\n') == cli(repo, TITLE, 'evidence').rstrip('\n')
    assert '1. pkg/compression.py:9-19 def compression_wrapper' in done.stdout and '.adk_exec_' not in done.stdout
    as_list = executor._build_wrapper_code(skill, 'locate.py', [TITLE])
    wrapper.write_text(as_list)
    listed = subprocess.run([sys.executable, str(wrapper)], cwd=repo, capture_output=True, text=True, timeout=60)
    assert listed.stdout == cli(repo, TITLE)


@pytest.mark.parametrize('name,args', [
    ('bench-loc5', '{"title": "<the first line of the issue>"};'),
    ('bench-loc5ev', '{"title": "<the first line of the issue>", "mode": "evidence"};'),
])
def test_each_candidate_is_the_base_config_plus_the_skill_and_its_prompt_lines(name, args):
    base, folder = CANDIDATES / 'v3-cap39', CANDIDATES / name
    files = sorted(str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file())
    assert files == ['agent.yaml', 'configs/sampling.yaml', 'eval_config.yaml', 'prompts/system.md',
                     'skills/locate/SKILL.md', 'skills/locate/scripts/locate.py']
    for same in ('configs/sampling.yaml', 'eval_config.yaml'):
        assert (folder / same).read_bytes() == (base / same).read_bytes()
    for shared in ('skills/locate/SKILL.md', 'skills/locate/scripts/locate.py'):
        assert (folder / shared).read_bytes() == (SKILL.parent.parent / shared).read_bytes()
    agent = (folder / 'agent.yaml').read_text()
    assert agent.replace('skills:\n  - skills/locate\n', '') == (base / 'agent.yaml').read_text()
    old = (base / 'prompts' / 'system.md').read_text().splitlines()
    new = (folder / 'prompts' / 'system.md').read_text().splitlines()
    changed = [n for n, (a, b) in enumerate(zip(old, new)) if a != b]
    assert len(old) == len(new) and changed == ([12] if name == 'bench-loc5' else [12, 13])
    assert new[12].startswith('2. Locate. Your first tool call is ' + CALL + args)
    assert new[12].endswith(old[12].removeprefix('2. Locate. '))
    assert chr(0x2014) not in ''.join(new) + agent + (folder / 'skills/locate/SKILL.md').read_text()
    if name == 'bench-loc5ev':
        assert 'the old behaviour that must keep working' in new[13]
        assert 'the new behaviour the issue asks for' in new[13]
        assert new[13].endswith(old[13].removeprefix('3. Edit early. '))
