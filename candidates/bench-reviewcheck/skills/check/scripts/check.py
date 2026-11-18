"""Check the patch in the working tree against what the repository itself can show.

  check.py        (arguments are ignored)

Prints, in this order:
  CHANGED  the Python source files, tests left out, that differ from the baseline (the git tag
           _swegemma_baseline, or HEAD when the tag is missing), new untracked files included
  IMPORT   per changed file a syntax check and an import of its module from the repository root
  TESTS    up to three existing test files around the changed modules, run by pytest in one process, with its
           exit status, its summary line and up to eight failing tests; each failing test is run again in a
           checkout of the baseline outside the repository and marked as failing only with the change or also
           before it
  VERDICT  one line

Standard library only. It writes nothing into the repository: bytecode and the pytest cache are off, the baseline
checkout is a git worktree under the system temp directory and is removed with its registration. It never fails:
on any error it prints one line and exits 0. Every step has its own time limit inside one limit for the whole
run. No annotations and no syntax newer than Python 3.6, because the sandbox interpreter is the repository's own.
"""
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import warnings

# The harness ends a tool call at 120 s. The work stops at 60 s, an alarm ends it at 63 s if a step ignored its
# limit, and removing the baseline checkout gets at most 11 s more, so the script is over before 75 s.
WORK_SECONDS = 60.0
WORK_ALARM_SECONDS = 63
CLEAN_ALARM_SECONDS = 11
KILL_GRACE_SECONDS = 2.0
GIT_SECONDS = 8.0
IMPORT_SECONDS = 8.0
IMPORT_STEP_SECONDS = 15.0
SELECT_SECONDS = 4.0
TEST_SECONDS = 30.0
WORKTREE_SECONDS = 8.0
BASE_TEST_SECONDS = 20.0
BASE_MIN_SECONDS = 6.0
CLEAN_SECONDS = 3.0
# Tool output goes into the model's prompt.
LIMIT = 2500
MAX_COLS = 150
MAX_CHANGED = 6
MAX_IMPORTS = 5
MAX_TEST_FILES = 3
MAX_FAILS = 8
MAX_COMPARED = 30
MAX_BYTES = 1 << 20
MAX_TEST_FILES_READ = 4000

TAG = '_swegemma_baseline'
WRAPPER_PREFIX = '.adk_exec_'
TEST_DIRS = frozenset(('test', 'tests', 'testing'))
SKIP_DIRS = frozenset((
    'doc', 'docs', 'documentation', 'example', 'examples', 'vendor', 'vendored', '_vendor', 'third_party',
    'build', '_build', 'dist', 'node_modules', 'site-packages', '__pycache__', 'venv', '.venv', '.git', '.hg',
    '.svn', '.tox', '.nox', '.eggs', '.mypy_cache', '.pytest_cache', '.ruff_cache', '.ipynb_checkpoints'))
IMPORT_ROOTS = ('', 'src', 'lib', 'python')
# Importing these runs a program instead of defining a module.
SCRIPTS = frozenset(('setup', '__main__', 'conftest'))
IMPORT_CODE = 'import importlib, sys; importlib.import_module(sys.argv[1])'

IDENT_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
DEF_RE = re.compile(r'^([ \t]*)(?:async[ \t]+)?(?:def|class)[ \t]+([A-Za-z_][A-Za-z0-9_]*)')
HUNK_RE = re.compile(r'^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@')
FRAME_RE = re.compile(r'File "([^"<][^"]*)", line (\d+)')
RESULT_RE = re.compile(r'^(FAILED|ERROR|PASSED) (\S.*)$')
COUNT_RE = re.compile(r'(\d+) (passed|failed|errors?|skipped|xfailed|xpassed|deselected)\b')


class Clock(object):
    def __init__(self):
        self.end = time.time() + WORK_SECONDS

    def left(self):
        return self.end - time.time()

    def limit(self, wanted):
        return max(0.0, min(wanted, self.left()))


def workspace():
    # run_skill_script unpacks the skill into a temp dir and changes into it before running this file; the frame
    # of its wrapper still holds the directory the sandbox started in, which is the repository.
    frame = sys._getframe()
    while frame is not None:
        origin = frame.f_locals.get('_orig_cwd')
        if isinstance(origin, str) and os.path.isdir(origin):
            return origin
        frame = frame.f_back
    if sys.argv and sys.argv[0].startswith('scripts/') and os.path.isdir('/workspace'):
        return '/workspace'
    return os.getcwd()


def run(cmd, cwd, limit, env=None):
    """Exit status, stdout and stderr. The status is None when the time limit ended the run and -1 when it could
    not start."""
    if limit < 0.5:
        return None, '', ''
    try:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, start_new_session=True)
    except OSError as error:
        return -1, '', str(error)
    status = None
    try:
        out, err = proc.communicate(timeout=limit)
        status = proc.returncode
    except subprocess.TimeoutExpired:
        # The whole group: a test run may have children that would outlive it and keep the pipes open.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            out, err = proc.communicate(timeout=KILL_GRACE_SECONDS)
        except Exception:
            out, err = b'', b''
    finally:
        # Also reached when the last-resort alarm interrupts the wait: no child may outlive this script.
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
    return status, out.decode('utf-8', 'replace'), err.decode('utf-8', 'replace')


def git(root, args, limit):
    env = dict(os.environ)
    # Without optional locks a status or diff does not rewrite the index.
    env.update({'GIT_OPTIONAL_LOCKS': '0', 'GIT_TERMINAL_PROMPT': '0', 'LC_ALL': 'C'})
    return run(['git', '-C', root, '-c', 'core.quotepath=false', '-c', 'core.hooksPath=/dev/null'] + args, None,
               limit, env)


def child_env(tree, first, scratch):
    """Environment of an import or a test run in `tree`: that tree first on the import path, nothing written."""
    env = dict(os.environ)
    paths = [first] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else [])
    env.update({'PYTHONPATH': os.pathsep.join(paths), 'PYTHONDONTWRITEBYTECODE': '1', 'COLUMNS': '200',
                'NO_COLOR': '1', 'COVERAGE_FILE': os.path.join(scratch, 'coverage'),
                'HYPOTHESIS_STORAGE_DIRECTORY': os.path.join(scratch, 'hypothesis')})
    return env


def last_line(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ''


def cut(text):
    text = text.rstrip()
    return text if len(text) <= MAX_COLS else text[:MAX_COLS - 4] + ' ...'


def is_test_path(path):
    parts = path.lower().split('/')
    name = parts[-1]
    return (any(part in TEST_DIRS for part in parts[:-1]) or name.startswith('test_')
            or name.endswith('_test.py') or name in ('tests.py', 'conftest.py'))


def read_text(root, path):
    try:
        full = os.path.join(root, path)
        if os.path.getsize(full) > MAX_BYTES:
            return None
        with open(full, 'rb') as handle:
            return handle.read(MAX_BYTES).decode('utf-8', 'replace')
    except OSError:
        return None


def changed_files(root, ref, clock):
    """[(path, state)] of the Python source files that differ from the baseline; state is changed, new or
    deleted. None when git cannot say."""
    status, out, _ = git(root, ['diff', '--name-status', '--no-renames', '-z', ref, '--'], clock.limit(GIT_SECONDS))
    if status != 0:
        return None
    rows = {}
    parts = out.split('\0')
    for i in range(0, len(parts) - 1, 2):
        rows[parts[i + 1]] = {'A': 'new', 'D': 'deleted'}.get(parts[i][:1], 'changed')
    status, out, _ = git(root, ['ls-files', '--others', '--exclude-standard', '-z'], clock.limit(GIT_SECONDS))
    if status == 0:
        for path in out.split('\0'):
            if path:
                rows[path] = 'new'
    return sorted((path, state) for path, state in rows.items()
                  if path.endswith('.py') and not is_test_path(path)
                  and not os.path.basename(path).startswith(WRAPPER_PREFIX))


def module_of(root, path):
    """Dotted module name and the directory it is imported from (relative to the root), or None and the reason
    the file is not imported."""
    parts = path.split('/')
    name = parts[-1][:-3]
    folder = parts[:-1]
    top = len(folder)
    while top > 0 and os.path.isfile(os.path.join(root, *(folder[:top] + ['__init__.py']))):
        top -= 1
    base = '/'.join(folder[:top])
    names = folder[top:] + ([] if name == '__init__' else [name])
    if name in SCRIPTS or base not in IMPORT_ROOTS or not names:
        return None, 'a script or a file outside a package, not imported'
    if not all(IDENT_RE.match(part) for part in names):
        return None, 'its name is not a module name, not imported'
    return '.'.join(names), base


def syntax_error(text, path):
    """None when the text compiles, else the place and the error."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            compile(text, path, 'exec', dont_inherit=True)
    except SyntaxError as error:
        return 'at %s:%s: SyntaxError: %s' % (path, error.lineno, error.msg)
    except Exception as error:
        return 'at %s: %s: %s' % (path, type(error).__name__, error)
    return None


def import_error(tree, base, module, scratch, clock):
    """None when the module imports in `tree`, else the place the error points to and its last line. The string
    'slow' when the import did not end in time."""
    first = os.path.join(tree, base) if base else tree
    status, _, err = run([sys.executable, '-B', '-c', IMPORT_CODE, module], tree, clock.limit(IMPORT_SECONDS),
                         child_env(tree, first, scratch))
    if status == 0:
        return None
    if status is None:
        return 'slow'
    real = os.path.realpath(tree) + os.sep
    inside = []
    for name, number in FRAME_RE.findall(err):
        full = os.path.realpath(name if os.path.isabs(name) else os.path.join(tree, name))
        if full.startswith(real):
            inside.append('%s:%s' % (full[len(real):], number))
    message = (last_line(err) or 'exit status %s' % status).replace(real, '')
    return ('at %s: ' % inside[-1] if inside else '') + message


class Baseline(object):
    """A checkout of the baseline outside the repository, made on first use."""

    def __init__(self, root, ref, clock):
        self.root, self.ref, self.clock = root, ref, clock
        self.scratch = tempfile.mkdtemp(prefix='check_')
        self.tree = None
        self.asked = False

    def open(self):
        if self.asked:
            return self.tree
        self.asked = True
        if self.clock.left() < BASE_MIN_SECONDS:
            return None
        target = os.path.join(self.scratch, 'baseline')
        status, _, _ = git(self.root, ['worktree', 'add', '--detach', target, self.ref],
                           self.clock.limit(WORKTREE_SECONDS))
        if status == 0 and os.path.isdir(target):
            self.tree = target
        return self.tree

    def close(self):
        # Fixed limits, not the clock: the registration has to go even when the work ran out of time. Each step
        # stands alone, so one that fails does not keep the next from running.
        target = os.path.join(self.scratch, 'baseline')
        steps = [lambda: shutil.rmtree(self.scratch, ignore_errors=True)]
        if self.asked:
            steps.insert(0, lambda: git(self.root, ['worktree', 'remove', '--force', target], CLEAN_SECONDS))
            steps.append(lambda: git(self.root, ['worktree', 'prune'], CLEAN_SECONDS))
        for step in steps:
            try:
                step()
            except BaseException:
                pass


def check_imports(root, ref, rows, base, clock):
    """Report lines, and how many changed files are broken by the change."""
    lines = ['IMPORT']
    broken = 0
    end = time.time() + IMPORT_STEP_SECONDS
    present = [(path, state) for path, state in rows if state != 'deleted']
    for path, state in present[:MAX_IMPORTS]:
        if time.time() > end or clock.left() < 1:
            lines.append('  not checked, out of time: %s' % path)
            continue
        text = read_text(root, path)
        problem = syntax_error(text, path) if text is not None else None
        module, where = module_of(root, path)
        before = None
        if problem and state == 'changed':
            status, old, _ = git(root, ['show', '%s:%s' % (ref, path)], clock.limit(GIT_SECONDS))
            before = bool(status == 0 and syntax_error(old, path))
        elif not problem and module:
            problem = import_error(root, where, module, base.scratch, clock)
            if problem == 'slow':
                lines.append(cut('  SKIP %s: the import did not end in %d s' % (path, IMPORT_SECONDS)))
                continue
            if problem and state == 'changed' and base.open():
                old = import_error(base.tree, where, module, base.scratch, clock)
                before = None if old == 'slow' else bool(old)
        elif not problem:
            lines.append(cut('  SKIP %s: %s' % (path, where)))
            continue
        if not problem:
            lines.append(cut('  PASS %s' % path))
        elif before:
            lines.append(cut('  FAIL %s (also fails before your change) %s' % (path, problem)))
        else:
            broken += 1
            note = '' if before is False or state == 'new' else ' (baseline comparison not available)'
            lines.append(cut('  FAIL %s%s %s' % (path, note, problem)))
    if len(present) > MAX_IMPORTS:
        lines.append('  %d more files not checked' % (len(present) - MAX_IMPORTS))
    return lines, broken


def enclosing(lines, at):
    """Names of the definitions the line sits in, innermost first."""
    names = []
    bound = None
    for i in range(min(at, len(lines) - 1), -1, -1):
        line = lines[i]
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        if bound is None:
            bound = indent + 1
        if indent < bound:
            bound = indent
            match = DEF_RE.match(line)
            if match:
                names.append(match.group(2))
            if indent == 0:
                break
    return names


def touched_names(root, ref, rows, clock):
    """Names of the functions and classes the change touches, for finding tests that mention them."""
    names = []
    modified = [path for path, state in rows if state == 'changed']
    if modified:
        status, out, _ = git(root, ['diff', '-U0', '--no-renames', '--no-color', ref, '--'] + modified,
                             clock.limit(GIT_SECONDS))
        lines = []
        for line in out.splitlines() if status == 0 else []:
            hunk = HUNK_RE.match(line)
            if line.startswith('+++ b/'):
                lines = (read_text(root, line[6:]) or '').splitlines()
            elif hunk:
                start, count = int(hunk.group(1)), int(hunk.group(2) or 1)
                for at in range(start, start + min(max(count, 1), 200)):
                    names.extend(enclosing(lines, at - 1))
            elif line[:1] in '+-' and line[:3] not in ('+++', '---'):
                match = DEF_RE.match(line[1:])
                if match:
                    names.append(match.group(2))
    for path, state in rows:
        if state == 'new':
            for line in (read_text(root, path) or '').splitlines():
                match = DEF_RE.match(line)
                if match:
                    names.append(match.group(2))
    kept = []
    for name in names:
        if len(name) >= 4 and not name.startswith('__') and name not in kept:
            kept.append(name)
    return kept[:12]


def test_files(root, clock):
    """Test modules of the repository as sorted relative paths."""
    found = []
    stack = ['']
    end = time.time() + SELECT_SECONDS
    while stack and time.time() < end and clock.left() > 1 and len(found) < MAX_TEST_FILES_READ:
        rel = stack.pop()
        try:
            entries = list(os.scandir(os.path.join(root, rel) if rel else root))
        except OSError:
            continue
        for entry in entries:
            name = entry.name
            path = rel + '/' + name if rel else name
            if entry.is_symlink():
                continue
            if entry.is_dir(follow_symlinks=False):
                if name.lower() not in SKIP_DIRS and not name.endswith('.egg-info'):
                    stack.append(path)
            elif name.endswith('.py') and (name.startswith('test_') or name.endswith('_test.py')
                                           or name == 'tests.py'):
                found.append(path)
    return sorted(found)


def pick_tests(root, ref, rows, names, clock):
    """Up to three existing, unchanged test files that exercise the changed modules, best first."""
    status, out, _ = git(root, ['ls-tree', '-r', '--name-only', '-z', ref], clock.limit(GIT_SECONDS))
    tracked = set(out.split('\0')) if status == 0 else set()
    status, out, _ = git(root, ['diff', '--name-only', '-z', ref, '--'], clock.limit(GIT_SECONDS))
    edited = set(out.split('\0')) if status == 0 else set()
    targets = []
    for path, state in rows:
        module = module_of(root, path)[0]
        stem = path.split('/')[-2 if path.endswith('/__init__.py') else -1]
        stem = stem[:-3] if stem.endswith('.py') else stem
        imports = None
        if module:
            forms = [r'^[ \t]*(?:from|import)[ \t]+%s\b' % re.escape(module)]
            if '.' in module:
                parent, leaf = module.rsplit('.', 1)
                forms.append(r'^[ \t]*from[ \t]+%s[ \t]+import[ \t]+[^\n]*\b%s\b' % (re.escape(parent),
                                                                                    re.escape(leaf)))
            imports = re.compile('|'.join(forms), re.M)
        targets.append((module, stem.lower(), imports))
    mention = re.compile(r'\b(?:%s)\b' % '|'.join(re.escape(n) for n in names)) if names else None
    scored = []
    end = time.time() + SELECT_SECONDS
    for path in test_files(root, clock):
        if path not in tracked or path in edited or time.time() > end:
            continue
        text = read_text(root, path)
        if not text:
            continue
        base = os.path.basename(path).lower()
        score = 0
        for module, stem, imports in targets:
            if imports is not None and imports.search(text):
                score += 4
            elif module and '.' in module and module in text:
                score += 2
            if base in ('test_%s.py' % stem, '%s_test.py' % stem):
                score += 3
        if mention is not None:
            score += 2 * min(3, len(set(mention.findall(text))))
        if score >= 2:
            scored.append((-score, path))
    return [path for _, path in sorted(scored)[:MAX_TEST_FILES]]


def run_pytest(tree, targets, scratch, limit, report):
    """One pytest process over the targets. The status is None when the time limit ended it."""
    first = os.pathsep.join([tree] + ([os.path.join(tree, 'src')] if os.path.isdir(os.path.join(tree, 'src'))
                                      else []))
    cmd = [sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--color=no', '--tb=no',
           '-r' + report] + targets
    status, out, err = run(cmd, tree, limit, child_env(tree, first, scratch))
    result = {'status': status, 'summary': '', 'fails': [], 'passed': set(), 'counts': {},
              'note': last_line(err) or last_line(out)}
    for line in out.splitlines():
        match = RESULT_RE.match(line.rstrip())
        if match and match.group(1) == 'PASSED':
            result['passed'].add(match.group(2).split(' - ')[0].strip())
        elif match:
            name, _, reason = match.group(2).partition(' - ')
            result['fails'].append((match.group(1), name.strip(), reason.strip()))
        elif COUNT_RE.search(line) or 'no tests ran' in line:
            result['summary'] = line.strip(' =')
    for number, kind in COUNT_RE.findall(result['summary']):
        result['counts'][kind.rstrip('s') if kind.startswith('error') else kind] = int(number)
    return result


def full_id(root, files, name):
    """The test id with its file path from the repository root. Without a pytest configuration file the ids of
    a run are relative to the directory of the test files."""
    path, sep, rest = name.partition('::')
    if os.path.exists(os.path.join(root, path)):
        return name
    matches = [f for f in files if f == path or f.endswith('/' + path)]
    return matches[0] + sep + rest if len(matches) == 1 else name


def compare(root, files, fails, base, clock):
    """For each failing test id: True when it fails only with the change, False when it also fails in the
    baseline checkout. None when the comparison could not be made."""
    ids = []
    for _, name, _ in fails[:MAX_COMPARED]:
        name = full_id(root, files, name)
        if name not in ids:
            ids.append(name)
    if clock.left() < BASE_MIN_SECONDS or not base.open():
        return None
    before = run_pytest(base.tree, ids, base.scratch, clock.limit(BASE_TEST_SECONDS), 'fEp')
    # 0 all passed, 1 some failed, 2 stopped by a collection error; anything else means the tests did not run.
    if before['status'] not in (0, 1, 2) or not before['summary']:
        return None
    failing = set(full_id(root, files, name) for _, name, _ in before['fails'])
    passing = set(full_id(root, files, name) for name in before['passed'])
    marks = {}
    for name in ids:
        inside = name + '::'
        if name in failing:
            marks[name] = False
        elif name in passing or ('::' not in name and any(p.startswith(inside) for p in passing | failing)):
            marks[name] = True
    return marks


def check_tests(root, ref, rows, base, clock):
    """Report lines and the verdict of the test step."""
    files = pick_tests(root, ref, rows, touched_names(root, ref, rows, clock), clock)
    if not files:
        return ['TESTS: no existing test file imports or names the changed code'], 'no related test file found'
    lines = [cut('TESTS: pytest %s' % ' '.join(files))]
    limit = clock.limit(TEST_SECONDS)
    result = run_pytest(root, files, base.scratch, limit, 'fE')
    if result['status'] is None:
        lines.append('  stopped at the time limit of %d s, no result' % round(limit))
        return lines, 'tests did not finish in %d s' % round(limit)
    if not result['summary']:
        lines.append(cut('  exit status %s, pytest did not run: %s' % (result['status'], result['note'])))
        return lines, 'tests did not run'
    lines.append(cut('  exit status %s; %s' % (result['status'], result['summary'])))
    fails = result['fails']
    counts = result['counts']
    if not fails and result['status'] == 0:
        return lines, 'no failure found in %d tests of %d files' % (counts.get('passed', 0), len(files))
    if not fails:
        return lines, 'tests did not run'
    marks = compare(root, files, fails, base, clock)
    if marks is None:
        lines.append('  baseline comparison not available')
    rated = []
    for kind, name, reason in fails:
        mark = None if marks is None else marks.get(full_id(root, files, name))
        rated.append(({True: 0, None: 1, False: 2}[mark], kind, name, reason, mark))
    for _, kind, name, reason, mark in sorted(rated, key=lambda item: item[0])[:MAX_FAILS]:
        note = {True: ' (fails only with your change)', False: ' (also fails before your change)', None: ''}[mark]
        lines.append(cut('  %s %s%s%s' % (kind, name, note, ' - ' + reason if reason else '')))
    if len(fails) > MAX_FAILS:
        lines.append('  %d more failing tests not listed' % (len(fails) - MAX_FAILS))
    total = len(fails)
    if marks is None:
        return lines, '%d test%s, baseline comparison not available' % (total, ' fails' if total == 1 else 's fail')
    only = sum(1 for item in rated if item[4] is True)
    unknown = sum(1 for item in rated if item[4] is None)
    if only:
        return lines, '%d test%s only with your change' % (only, ' fails' if only == 1 else 's fail')
    if unknown:
        return lines, '%d test%s, baseline comparison not available' % (unknown,
                                                                       ' fails' if unknown == 1 else 's fail')
    return lines, 'no test fails only with your change, %d also fail before it' % total


def report(clock, holder):
    """Report lines and the verdict."""
    root = workspace()
    status, out, err = git(root, ['rev-parse', '--show-toplevel'], clock.limit(GIT_SECONDS))
    if status != 0 or not out.strip():
        raise RuntimeError('git: ' + (last_line(err) or 'not a repository'))
    root = out.strip()
    status, _, _ = git(root, ['rev-parse', '--verify', '--quiet', TAG + '^{commit}'], clock.limit(GIT_SECONDS))
    ref = TAG if status == 0 else 'HEAD'
    rows = changed_files(root, ref, clock)
    if rows is None:
        raise RuntimeError('git: cannot compare with ' + ref)
    if not rows:
        return ['CHANGED: no source change yet against %s' % ref], 'no source change'
    lines = ['CHANGED against %s: %d source file%s' % (ref, len(rows), '' if len(rows) == 1 else 's')]
    for path, state in rows[:MAX_CHANGED]:
        lines.append(cut('  %s%s' % (path, '' if state == 'changed' else ' (%s)' % state)))
    if len(rows) > MAX_CHANGED:
        lines.append('  %d more' % (len(rows) - MAX_CHANGED))
    base = holder[0] = Baseline(root, ref, clock)
    found, broken = check_imports(root, ref, rows, base, clock)
    lines.extend(found)
    if broken:
        return lines + ['TESTS: not run, the import has to work first'], 'import broken'
    found, verdict = check_tests(root, ref, rows, base, clock)
    return lines + found, verdict


def stop(signum, frame):
    raise RuntimeError('time limit')


def alarm(seconds):
    try:
        signal.signal(signal.SIGALRM, stop)
        signal.alarm(seconds)
    except Exception:
        pass


def main():
    holder = [None]
    alarm(WORK_ALARM_SECONDS)
    try:
        lines, verdict = report(Clock(), holder)
        verdict = 'VERDICT: ' + verdict
        body = '\n'.join(lines)
        room = LIMIT - len(verdict) - 1
        if len(body) > room:
            body = body[:room - 30].rsplit('\n', 1)[0] + '\n  (output cut)'
        text = body + '\n' + verdict
    except BaseException as error:
        text = cut('check: no result (%s: %s)' % (type(error).__name__, error))
    try:
        alarm(CLEAN_ALARM_SECONDS)
        if holder[0] is not None:
            holder[0].close()
    except BaseException:
        pass
    try:
        alarm(0)
        encoding = sys.stdout.encoding or 'utf-8'
        sys.stdout.write(text.encode(encoding, 'backslashreplace').decode(encoding, 'replace') + '\n')
        sys.stdout.flush()
    except BaseException:
        pass


if __name__ == '__main__':
    main()
