import ast
import hashlib
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CANDIDATES = ROOT / 'candidates'
FOLDER = CANDIDATES / 'bench-reviewcheck'
SKILL = FOLDER / 'skills' / 'check'
SCRIPT = SKILL / 'scripts' / 'check.py'
TAG = '_swegemma_baseline'

CALC = 'def add(a, b):\n    return a + b\n\n\ndef twice(a):\n    return add(a, a)\n'
TESTS = ('from pkg.calc import add, twice\n\n\ndef test_add():\n    assert add(1, 2) == 3\n\n\n'
         'def test_twice():\n    assert twice(2) == 4\n')
BASE = {'pkg/__init__.py': '', 'pkg/calc.py': CALC, 'pkg/other.py': 'def lonely():\n    return 1\n',
        'tests/test_calc.py': TESTS, '.gitignore': '*.log\n'}


def load():
    # Compiled from the text, so that no __pycache__ lands in the candidate folder: pack refuses .pyc files.
    module = types.ModuleType('check_skill')
    exec(compile(SCRIPT.read_text(), str(SCRIPT), 'exec'), module.__dict__)
    return module


chk = load()


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(['git', '-C', str(repo), '-c', 'user.name=t', '-c', 'user.email=t@example.com',
                           '-c', 'commit.gpgsign=false', *args], capture_output=True, text=True, check=True)
    return done.stdout


def write(repo: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def make(tmp_path: Path, files: dict[str, str] | None = None, tag: bool = True) -> Path:
    repo = tmp_path / 'repo'
    repo.mkdir()
    git(repo, 'init', '-q')
    write(repo, BASE if files is None else files)
    git(repo, 'add', '-A')
    git(repo, 'commit', '-q', '-m', 'baseline')
    if tag:
        git(repo, 'tag', TAG)
    return repo


def cli(repo: Path, *args: str) -> str:
    done = subprocess.run([sys.executable, str(SCRIPT), *args], cwd=repo, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0 and done.stderr == '', done.stderr
    return done.stdout


def state(repo: Path) -> dict:
    """Everything the script must leave alone: git's view of the tree, every file outside .git, the worktrees."""
    files = {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(repo.rglob('*')) if p.is_file() and '.git' not in p.relative_to(repo).parts}
    folders = sorted(str(p.relative_to(repo)) for p in repo.rglob('*')
                     if p.is_dir() and '.git' not in p.relative_to(repo).parts)
    return {'status': git(repo, 'status', '--porcelain', '--untracked-files=all', '--ignored'),
            'files': files, 'folders': folders, 'worktrees': git(repo, 'worktree', 'list'),
            'registered': (repo / '.git' / 'worktrees').exists(), 'head': git(repo, 'rev-parse', 'HEAD'),
            'stash': git(repo, 'stash', 'list')}


@pytest.fixture
def repo(tmp_path):
    return make(tmp_path)


def test_a_clean_tree_has_no_source_change(repo):
    assert cli(repo) == 'CHANGED: no source change yet against _swegemma_baseline\nVERDICT: no source change\n'
    write(repo, {'tests/test_calc.py': TESTS + '\n\ndef test_more():\n    assert add(0, 0) == 0\n',
                 'tests/test_new.py': 'def test_x():\n    assert True\n', 'conftest.py': 'import pytest\n',
                 'notes.txt': 'text\n'})
    assert cli(repo).endswith('VERDICT: no source change\n')


def test_without_the_tag_the_baseline_is_head(tmp_path):
    repo = make(tmp_path, tag=False)
    assert cli(repo) == 'CHANGED: no source change yet against HEAD\nVERDICT: no source change\n'
    write(repo, {'pkg/calc.py': CALC.replace('a + b', 'a - b')})
    out = cli(repo)
    assert out.startswith('CHANGED against HEAD: 1 source file\n  pkg/calc.py\n')
    assert out.endswith('VERDICT: 2 tests fail only with your change\n')


def test_a_change_that_keeps_the_tests_green_finds_no_failure(repo):
    write(repo, {'pkg/calc.py': CALC.replace('return add(a, a)', 'return 2 * a')})
    assert cli(repo).splitlines() == [
        'CHANGED against _swegemma_baseline: 1 source file', '  pkg/calc.py', 'IMPORT',
        '  PASS pkg/calc.py', 'TESTS: pytest tests/test_calc.py',
        cli(repo).splitlines()[5], 'VERDICT: no failure found in 2 tests of 1 files']
    assert cli(repo).splitlines()[5].startswith('  exit status 0; 2 passed in ')


def test_a_broken_import_is_named_with_its_error_and_place_and_stops_the_tests(repo):
    write(repo, {'pkg/calc.py': 'import os\nfrom pkg.other import missing_name\n' + CALC})
    out = cli(repo).splitlines()
    assert out[3] == ("  FAIL pkg/calc.py at pkg/calc.py:2: ImportError: cannot import name 'missing_name' from "
                      "'pkg.other' (pkg/other.py)")
    assert out[4:] == ['TESTS: not run, the import has to work first', 'VERDICT: import broken']


def test_a_syntax_error_is_an_import_failure_without_running_the_file(repo):
    write(repo, {'pkg/calc.py': 'def add(a, b:\n    return a + b\n'})
    out = cli(repo).splitlines()
    assert out[3].startswith('  FAIL pkg/calc.py at pkg/calc.py:1: SyntaxError: ')
    assert out[-1] == 'VERDICT: import broken'


def test_a_new_untracked_file_is_checked_and_a_broken_one_counts(repo):
    write(repo, {'pkg/extra.py': 'from pkg.calc import nothing_there\n', 'debug.log': 'ignored\n'})
    out = cli(repo).splitlines()
    assert out[:2] == ['CHANGED against _swegemma_baseline: 1 source file', '  pkg/extra.py (new)']
    assert out[3].startswith('  FAIL pkg/extra.py at pkg/extra.py:1: ImportError: cannot import name ')
    assert out[-1] == 'VERDICT: import broken'


def test_an_import_that_already_failed_before_the_change_is_not_blamed_on_it(tmp_path):
    old = 'import module_that_is_not_installed_anywhere\n\n\ndef area(side):\n    return side * side\n'
    repo = make(tmp_path, {'pkg/__init__.py': '', 'pkg/shape.py': old,
                           'tests/test_shape.py': 'from pkg.shape import area\n\n\ndef test_area():\n'
                                                  '    assert area(2) == 4\n'})
    write(repo, {'pkg/shape.py': old.replace('side * side', 'side ** 2')})
    out = cli(repo).splitlines()
    assert out[3].startswith('  FAIL pkg/shape.py (also fails before your change) at pkg/shape.py:1: '
                             'ModuleNotFoundError')
    assert out[4] == 'TESTS: pytest tests/test_shape.py'
    assert any(line.startswith('  ERROR tests/test_shape.py (also fails before your change)') for line in out)
    assert out[-1] == 'VERDICT: no test fails only with your change, 1 also fail before it'


def test_a_regression_in_an_existing_test_is_marked_as_coming_from_the_change(repo):
    write(repo, {'pkg/calc.py': CALC.replace('return add(a, a)', 'return add(a, a) + 1')})
    out = cli(repo).splitlines()
    assert out[4] == 'TESTS: pytest tests/test_calc.py'
    assert out[5].startswith('  exit status 1; 1 failed, 1 passed in ')
    assert out[6] == '  FAILED tests/test_calc.py::test_twice (fails only with your change) - assert 5 == 4'
    assert out[7:] == ['VERDICT: 1 test fails only with your change']


def test_a_test_that_fails_before_and_after_is_told_apart_from_a_regression(tmp_path):
    files = dict(BASE)
    files['tests/test_calc.py'] = TESTS + '\n\ndef test_known_bug():\n    assert add(1, 1) == 3\n'
    repo = make(tmp_path, files)
    write(repo, {'pkg/calc.py': CALC.replace('return add(a, a)', 'return a + a')})
    out = cli(repo).splitlines()
    assert out[6:] == ['  FAILED tests/test_calc.py::test_known_bug (also fails before your change) - '
                       'assert 2 == 3', 'VERDICT: no test fails only with your change, 1 also fail before it']
    write(repo, {'pkg/calc.py': CALC.replace('a + b', 'a - b')})
    out = cli(repo).splitlines()
    assert [line.split(' - ')[0] for line in out[6:9]] == [
        '  FAILED tests/test_calc.py::test_add (fails only with your change)',
        '  FAILED tests/test_calc.py::test_twice (fails only with your change)',
        '  FAILED tests/test_calc.py::test_known_bug (also fails before your change)']
    assert out[-1] == 'VERDICT: 2 tests fail only with your change'


def test_a_src_layout_is_imported_and_tested_from_its_source_directory(tmp_path):
    repo = make(tmp_path, {'src/pkg/__init__.py': '', 'src/pkg/calc.py': CALC, 'tests/test_calc.py': TESTS,
                           'pytest.ini': '[pytest]\npython_files = test_*.py\n'})
    write(repo, {'src/pkg/calc.py': CALC.replace('a + b', 'a - b')})
    out = cli(repo).splitlines()
    assert out[1:4] == ['  src/pkg/calc.py', 'IMPORT', '  PASS src/pkg/calc.py']
    assert out[-1] == 'VERDICT: 2 tests fail only with your change'
    write(repo, {'src/pkg/calc.py': CALC + '\n\ndef thrice(a):\n    return 3 * a\n'})
    assert cli(repo).splitlines()[-1] == 'VERDICT: no failure found in 2 tests of 1 files'


def test_a_change_no_test_file_names_gives_no_related_test(repo):
    write(repo, {'pkg/other.py': 'def lonely():\n    return 2\n'})
    assert cli(repo).splitlines()[3:] == ['  PASS pkg/other.py',
                                          'TESTS: no existing test file imports or names the changed code',
                                          'VERDICT: no related test file found']


def test_scripts_and_files_outside_a_package_are_not_imported(repo):
    write(repo, {'setup.py': 'raise SystemExit("setup must not run")\n',
                 'tools/helper.py': 'raise SystemExit("helper must not run")\n',
                 'pkg/bad-name.py': 'x = 1\n', 'pkg/__main__.py': 'raise SystemExit("main must not run")\n'})
    out = cli(repo).splitlines()
    assert out[0] == 'CHANGED against _swegemma_baseline: 4 source files'
    assert sorted(out[6:10]) == [
        '  SKIP pkg/__main__.py: a script or a file outside a package, not imported',
        '  SKIP pkg/bad-name.py: its name is not a module name, not imported',
        '  SKIP setup.py: a script or a file outside a package, not imported',
        '  SKIP tools/helper.py: a script or a file outside a package, not imported']
    assert out[-1] == 'VERDICT: no related test file found'


def test_a_deleted_source_file_is_a_change(repo):
    (repo / 'pkg' / 'other.py').unlink()
    out = cli(repo).splitlines()
    assert out[:3] == ['CHANGED against _swegemma_baseline: 1 source file', '  pkg/other.py (deleted)', 'IMPORT']
    assert out[-1] == 'VERDICT: no related test file found'


def test_test_files_are_chosen_by_import_name_and_touched_names_and_only_existing_ones(tmp_path):
    files = dict(BASE)
    files.update({
        'tests/test_names.py': 'import pkg\n\n\ndef test_by_name():\n    assert pkg.calc.twice(1) == 2\n',
        'tests/test_unrelated.py': 'def test_nothing():\n    assert True\n',
        'tests/test_edited.py': TESTS, 'tests/helpers.py': 'from pkg.calc import add\n',
        'docs/test_calc.py': TESTS, 'pkg/sub/__init__.py': '', 'pkg/sub/deep.py': 'def far():\n    return 0\n',
        'tests/test_member.py': 'from pkg.sub import deep\n\n\ndef test_far():\n    assert deep.far() == 0\n'})
    repo = make(tmp_path, files)
    write(repo, {'pkg/calc.py': CALC.replace('return add(a, a)', 'return 2 * a'),
                 'tests/test_edited.py': TESTS + '\n', 'tests/test_fresh.py': TESTS})
    assert 'TESTS: pytest tests/test_calc.py tests/test_names.py\n' in cli(repo)
    write(repo, {'pkg/calc.py': CALC, 'pkg/sub/deep.py': 'def far():\n    return 0\n\n\nSPARE = 1\n'})
    assert 'TESTS: pytest tests/test_member.py\n' in cli(repo)
    targets = chk.pick_tests(str(repo), TAG, [('pkg/calc.py', 'changed')], ['twice'], chk.Clock())
    assert targets == ['tests/test_calc.py', 'tests/test_names.py']


def test_module_names_follow_packages_and_source_directories(tmp_path):
    write(tmp_path, {'pkg/__init__.py': '', 'pkg/sub/__init__.py': '', 'pkg/sub/mod.py': '', 'top.py': '',
                     'src/lib/__init__.py': '', 'src/lib/core.py': '', 'scripts/run.py': '',
                     'space/inner/mod.py': ''})
    root = str(tmp_path)
    assert chk.module_of(root, 'pkg/sub/mod.py') == ('pkg.sub.mod', '')
    assert chk.module_of(root, 'pkg/sub/__init__.py') == ('pkg.sub', '')
    assert chk.module_of(root, 'top.py') == ('top', '')
    assert chk.module_of(root, 'src/lib/core.py') == ('lib.core', 'src')
    assert chk.module_of(root, 'scripts/run.py')[0] is None
    assert chk.module_of(root, 'space/inner/mod.py')[0] is None
    assert chk.module_of(root, 'setup.py')[0] is None


def test_touched_names_come_from_the_changed_lines_and_from_new_files(repo):
    body = ('class Shape:\n    def area(self):\n        return 1\n\n    def edge_count(self):\n        return 4\n\n\n'
            'def helper_one():\n    return 1\n')
    write(repo, {'pkg/shape.py': body})
    git(repo, 'add', '-A')
    git(repo, 'commit', '-q', '-m', 'shape')
    git(repo, 'tag', '-f', TAG)
    write(repo, {'pkg/shape.py': body.replace('return 4', 'return 5'), 'pkg/fresh.py': 'def brand_new():\n    pass\n'})
    rows = chk.changed_files(str(repo), TAG, chk.Clock())
    assert rows == [('pkg/fresh.py', 'new'), ('pkg/shape.py', 'changed')]
    assert chk.touched_names(str(repo), TAG, rows, chk.Clock()) == ['edge_count', 'Shape', 'brand_new']
    assert chk.enclosing(body.splitlines(), 2) == ['area', 'Shape']
    assert chk.enclosing(body.splitlines(), 9) == ['helper_one']


def test_ids_without_their_directory_are_put_back_on_the_repository_path(repo):
    files = ['tests/test_calc.py']
    assert chk.full_id(str(repo), files, 'test_calc.py::test_add') == 'tests/test_calc.py::test_add'
    assert chk.full_id(str(repo), files, 'tests/test_calc.py::test_add') == 'tests/test_calc.py::test_add'
    assert chk.full_id(str(repo), files, 'test_calc.py') == 'tests/test_calc.py'
    assert chk.full_id(str(repo), files, 'elsewhere.py::test_x') == 'elsewhere.py::test_x'


def run_main(module, repo, monkeypatch, capsys) -> tuple[str, float]:
    monkeypatch.chdir(repo)
    monkeypatch.setattr(sys, 'argv', ['check.py'])
    started = time.perf_counter()
    module.main()
    return capsys.readouterr().out, time.perf_counter() - started


def test_a_slow_test_is_stopped_at_the_time_limit(repo, monkeypatch, capsys):
    write(repo, {'pkg/calc.py': 'import time\n' + CALC.replace('return a + b', 'time.sleep(60)\n    return a + b')})
    module = load()
    monkeypatch.setattr(module, 'TEST_SECONDS', 2.0)
    before = state(repo)
    out, seconds = run_main(module, repo, monkeypatch, capsys)
    assert out.splitlines()[4:] == ['TESTS: pytest tests/test_calc.py',
                                    '  stopped at the time limit of 2 s, no result',
                                    'VERDICT: tests did not finish in 2 s']
    assert seconds < 15 and state(repo) == before


def test_a_slow_import_is_skipped_at_its_time_limit(repo, monkeypatch, capsys):
    write(repo, {'pkg/other.py': 'import time\ntime.sleep(60)\n'})
    module = load()
    monkeypatch.setattr(module, 'IMPORT_SECONDS', 1.0)
    out, seconds = run_main(module, repo, monkeypatch, capsys)
    assert out.splitlines()[3] == '  SKIP pkg/other.py: the import did not end in 1 s'
    assert seconds < 15


def test_the_whole_run_ends_at_its_own_deadline(repo, monkeypatch, capsys):
    write(repo, {'pkg/calc.py': 'import time\n' + CALC.replace('return a + b', 'time.sleep(60)\n    return a + b')})
    module = load()
    monkeypatch.setattr(module, 'WORK_SECONDS', 3.0)
    out, seconds = run_main(module, repo, monkeypatch, capsys)
    assert out.splitlines()[-1] in ('VERDICT: tests did not finish in 2 s', 'VERDICT: tests did not finish in 3 s')
    assert seconds < 15


def test_the_alarm_ends_a_step_that_ignores_its_limit_and_the_checkout_is_still_removed(repo, monkeypatch, capsys):
    write(repo, {'pkg/calc.py': CALC.replace('a + b', 'a - b')})
    module = load()
    compare = module.compare

    def hang(*args):
        compare(*args)
        time.sleep(30)
    monkeypatch.setattr(module, 'compare', hang)
    monkeypatch.setattr(module, 'WORK_ALARM_SECONDS', 4)
    before = state(repo)
    out, seconds = run_main(module, repo, monkeypatch, capsys)
    assert out == 'check: no result (RuntimeError: time limit)\n' and seconds < 15
    assert state(repo) == before


def test_the_baseline_comparison_gives_up_and_keeps_the_plain_list(repo, monkeypatch, capsys):
    write(repo, {'pkg/calc.py': CALC.replace('a + b', 'a - b')})
    module = load()
    monkeypatch.setattr(module, 'BASE_MIN_SECONDS', 10_000.0)
    before = state(repo)
    out, _ = run_main(module, repo, monkeypatch, capsys)
    lines = out.splitlines()
    assert lines[6] == '  baseline comparison not available'
    assert [line.split(' - ')[0] for line in lines[7:9]] == ['  FAILED tests/test_calc.py::test_add',
                                                             '  FAILED tests/test_calc.py::test_twice']
    assert lines[-1] == 'VERDICT: 2 tests fail, baseline comparison not available' and state(repo) == before
    module = load()
    monkeypatch.setattr(module, 'BASE_TEST_SECONDS', 0.0)
    out, _ = run_main(module, repo, monkeypatch, capsys)
    assert out.splitlines()[-1] == 'VERDICT: 2 tests fail, baseline comparison not available'
    assert state(repo) == before


def test_output_stays_under_the_character_limit_and_keeps_the_verdict(tmp_path):
    files = dict(BASE)
    names = [f'module_with_a_rather_long_name_number_{n}' for n in range(12)]
    for name in names:
        files[f'pkg/deeply/nested/package/{name}.py'] = 'def value():\n    return 1\n'
    files['pkg/deeply/__init__.py'] = files['pkg/deeply/nested/__init__.py'] = ''
    files['pkg/deeply/nested/package/__init__.py'] = ''
    long = ' '.join(['a rather long failure message'] * 12)
    files['tests/test_values.py'] = ''.join(
        f'from pkg.deeply.nested.package import {name}\n' for name in names) + ''.join(
        f'\n\ndef test_value_of_module_{n}_{i}():\n    assert {name}.value() == 1, "{long}"\n'
        for n, name in enumerate(names) for i in range(3))
    repo = make(tmp_path, files)
    write(repo, {f'pkg/deeply/nested/package/{name}.py': 'def value():\n    return 2\n' for name in names})
    out = cli(repo)
    lines = out.splitlines()
    assert 1500 < len(out) <= chk.LIMIT and max(len(line) for line in lines) <= chk.MAX_COLS
    assert lines[0] == 'CHANGED against _swegemma_baseline: 12 source files' and '  6 more' in lines
    assert '  7 more files not checked' in lines and '  28 more failing tests not listed' in lines
    assert sum(line.startswith('  FAILED ') for line in lines) == 8
    assert lines[-1] == 'VERDICT: 30 tests fail only with your change'
    done = subprocess.run([sys.executable, '-c', 'import sys, types; m = types.ModuleType("c"); '
                           'exec(compile(open(sys.argv[1]).read(), sys.argv[1], "exec"), m.__dict__); '
                           'm.LIMIT = 900; m.main()', str(SCRIPT)], cwd=repo, capture_output=True, text=True)
    assert len(done.stdout) <= 901 and done.stdout.splitlines()[-2:] == [
        '  (output cut)', 'VERDICT: 30 tests fail only with your change']


def test_the_working_tree_is_untouched_by_every_step(tmp_path):
    files = dict(BASE)
    files['tests/test_calc.py'] = TESTS + '\n\ndef test_known_bug():\n    assert add(1, 1) == 3\n'
    repo = make(tmp_path, files)
    write(repo, {'pkg/calc.py': CALC.replace('a + b', 'a - b'), 'pkg/extra.py': 'VALUE = 1\n',
                 'scratch.txt': 'untracked\n', 'debug.log': 'ignored\n'})
    git(repo, 'add', 'pkg/extra.py')
    before = state(repo)
    out = cli(repo)
    assert 'fails only with your change' in out and 'also fails before your change' in out
    after = state(repo)
    assert after == before and not after['registered']
    assert after['worktrees'].count('\n') == 1 and not any('__pycache__' in name for name in after['folders'])
    assert not [name for name in after['folders'] if name.startswith('.pytest_cache')]


def test_outside_a_git_repository_the_result_is_one_line(tmp_path):
    write(tmp_path, {'pkg/calc.py': CALC})
    out = cli(tmp_path)
    assert out.startswith('check: no result (RuntimeError: git: ') and out.count('\n') == 1


def test_an_internal_error_becomes_one_line_and_arguments_are_ignored(repo, monkeypatch, capsys):
    assert cli(repo, '--anything', 'at all', 'evidence', '--') == cli(repo)
    module = load()

    def boom(root, ref, clock):
        raise ValueError('index fell over')
    monkeypatch.setattr(module, 'changed_files', boom)
    out, _ = run_main(module, repo, monkeypatch, capsys)
    assert out == 'check: no result (ValueError: index fell over)\n'


def test_the_script_is_plain_old_python_with_standard_library_imports_only():
    tree = ast.parse(SCRIPT.read_text(), feature_version=(3, 6))
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert imported == {'os', 're', 'shutil', 'signal', 'subprocess', 'sys', 'tempfile', 'time', 'warnings'}
    assert not [node for node in ast.walk(tree) if isinstance(node, (ast.ImportFrom, ast.AnnAssign))]
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                and (node.returns or any(arg.annotation for arg in node.args.args))]
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    assert not [kw.arg for call in calls for kw in call.keywords if kw.arg in ('capture_output', 'text')]


def test_the_script_runs_through_the_harness_wrapper(repo):
    """run_skill_script runs the script from a temp dir with its wrapper file in the repository root: the check
    must still find the repository, and the wrapper is not a changed source file."""
    toolset = pytest.importorskip('google.adk.tools.skill_toolset')
    skills = pytest.importorskip('google.adk.skills')
    skill = skills.load_skill_from_dir(SKILL)
    assert skill.name == 'check' and skill.resources.list_scripts() == ['check.py']
    executor = toolset._SkillScriptCodeExecutor(None, 120)
    wrapper = repo / '.adk_exec_deadbeef.py'
    wrapper.write_text(executor._build_wrapper_code(skill, 'scripts/check.py', None))
    clean = subprocess.run([sys.executable, str(wrapper)], cwd=repo, capture_output=True, text=True, timeout=120)
    assert clean.returncode == 0 and clean.stderr == ''
    assert clean.stdout == 'CHANGED: no source change yet against _swegemma_baseline\nVERDICT: no source change\n'
    write(repo, {'pkg/calc.py': CALC.replace('return add(a, a)', 'return add(a, a) + 1')})
    wrapper.write_text(executor._build_wrapper_code(skill, 'check.py', {'verbose': 'true'}))
    done = subprocess.run([sys.executable, str(wrapper)], cwd=repo, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and done.stderr == ''
    lines = done.stdout.splitlines()
    assert lines[:2] == ['CHANGED against _swegemma_baseline: 1 source file', '  pkg/calc.py']
    assert lines[-1] == 'VERDICT: 1 test fails only with your change'
    wrapper.unlink()
    assert [line for n, line in enumerate(lines) if n != 5] == [
        line for n, line in enumerate(cli(repo).splitlines()) if n != 5]


def test_the_candidate_is_the_review_config_plus_the_skill_and_one_prompt_line():
    base = CANDIDATES / 'bench-review'
    files = sorted(str(p.relative_to(FOLDER)) for p in FOLDER.rglob('*') if p.is_file())
    assert files == ['agent.yaml', 'configs/sampling.yaml', 'eval_config.yaml', 'prompts/system.md',
                     'skills/check/SKILL.md', 'skills/check/scripts/check.py']
    for same in ('configs/sampling.yaml', 'eval_config.yaml'):
        assert (FOLDER / same).read_bytes() == (base / same).read_bytes()
    agent = (FOLDER / 'agent.yaml').read_text()
    assert agent.replace('skills:\n  - skills/check\n', '') == (base / 'agent.yaml').read_text()
    old = (base / 'prompts' / 'system.md').read_text().splitlines()
    new = (FOLDER / 'prompts' / 'system.md').read_text().splitlines()
    assert len(old) == len(new) and [n for n, (a, b) in enumerate(zip(old, new)) if a != b] == [11]
    assert new[11].startswith('1. Read the patch. Your first tool call is run_skill_script with skill_name "check" '
                              'and file_path "scripts/check.py", with no other argument;')
    assert 'Your second tool call is git add -N . && git diff in run_command;' in new[11]
    assert 'import broken' in new[11] and 'fail only with your change' in new[11]
    text = ''.join(new) + agent + (SKILL / 'SKILL.md').read_text() + SCRIPT.read_text()
    assert chr(0x2014) not in text
