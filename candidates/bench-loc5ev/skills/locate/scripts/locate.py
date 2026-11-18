"""Rank the Python source files of the repository against an issue title.

  locate.py TITLE [evidence]
  locate.py --title TITLE [--text MORE_ISSUE_TEXT] [--mode evidence] [--root DIR] [--paths N]

Prints up to five paths, best first, each with the line range and an excerpt of the definition in that file that
matches best. In evidence mode it adds, for the definitions of the first two files, one caller in another source
file and one existing test that uses it. --paths N prints only the first N paths of the ranking (0 for the whole
ranking), one a line, for checking the ranking offline.

The ranking is BM25 (k1 1.2, b 0.75) over the Python files of at most 1 MiB outside test, documentation, example,
vendor, build and environment directories, test modules left out. Identifiers are split and also kept whole, a path
counts as five copies of its terms, and ties go to the alphabetically first path. The query is the issue text
without HTML comments plus two more copies of the title, without common words, each term counted at most three
times.

Read-only and standard library only. It never fails: on any error it prints one line and exits 0. No annotations
and no syntax newer than Python 3.6, because the sandbox interpreter is the repository's own.
"""
import bisect
import collections
import math
import os
import re
import sys
import time

MAX_BYTES = 1 << 20
K1 = 1.2
B = 0.75
PATH_COPIES = 5
QUERY_CAP = 3
TOP = 5
# Tool output goes into the model's prompt, so both modes have a hard ceiling in characters.
LIMIT = 3000
EVIDENCE_LIMIT = 6000
MAX_COLS = 88
FIRST_LINES = 7
OTHER_LINES = 4
CALLER_LINES = 4
TEST_LINES = 6
EVIDENCE_FOR = 2
# Every second here is taken from the session's time cap.
SCAN_SECONDS = 8.0
EVIDENCE_SECONDS = 3.0

TEST_DIRS = frozenset(('test', 'tests', 'testing'))
SKIP_DIRS = frozenset((
    'doc', 'docs', 'documentation', 'example', 'examples', 'vendor', 'vendored', '_vendor', 'third_party',
    'build', '_build', 'dist', 'node_modules', 'site-packages', '__pycache__', 'venv', '.venv', '.git', '.hg',
    '.svn', '.tox', '.nox', '.eggs', '.mypy_cache', '.pytest_cache', '.ruff_cache', '.ipynb_checkpoints'))
# The harness keeps its wrapper for this script in the repository root while the script runs.
WRAPPER_PREFIX = '.adk_exec_'
STOP = frozenset('''
a about above after again all also am an and any are as at be because been before being below between both but by
can cannot could did do does doing done down during each else few for from further had has have having he her here
hers him his how i if in into is it its itself just let like may me might more most must my no nor not now of off
on once one only or other our ours out over own same she should so some such than that the their theirs them then
there these they this those through to too under until up us very was we were what when where which while who whom
why will with would you your yours
'''.split())

IDENT_RE = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')
PART_RE = re.compile(r'[A-Z]+(?![a-z])|[A-Z]?[a-z]+')
DEF_RE = re.compile(r'^([ \t]*)(?:async[ \t]+)?(def|class)[ \t]+([A-Za-z_][A-Za-z0-9_]*)')
COMMENT_RE = re.compile(r'<!--.*?-->', re.S)
STRING_RE = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|#.*')
FALSE_WORDS = frozenset(('', '0', 'false', 'no', 'none', 'off', 'default'))


def expand(ident):
    """The whole name in lower case, then its parts: get_HTTPResponse gives get_httpresponse, get, http, response."""
    whole = ident.strip('_').lower()
    if len(whole) < 2:
        return ()
    out = [whole]
    for part in PART_RE.findall(ident):
        part = part.lower()
        if len(part) > 1 and part != whole:
            out.append(part)
    return out


def build_query(title, text):
    counts = {}
    body = COMMENT_RE.sub(' ', text or '')
    for ident in IDENT_RE.findall(' '.join((body, title, title, title))):
        for token in expand(ident):
            if token not in STOP:
                counts[token] = min(QUERY_CAP, counts.get(token, 0) + 1)
    return counts


def is_test_module(name):
    low = name.lower()
    return low.startswith('test_') or low.endswith('_test.py') or low in ('tests.py', 'conftest.py')


def walk(root):
    """Source files and test files as sorted paths relative to the root. Links are not followed."""
    sources, tests = [], []
    stack = [('', False)]
    while stack:
        rel, in_tests = stack.pop()
        try:
            entries = list(os.scandir(os.path.join(root, rel) if rel else root))
        except OSError:
            continue
        for entry in entries:
            name = entry.name
            if entry.is_symlink() or name.startswith(WRAPPER_PREFIX):
                continue
            path = rel + '/' + name if rel else name
            if entry.is_dir(follow_symlinks=False):
                low = name.lower()
                if low in SKIP_DIRS or low.endswith('.egg-info'):
                    continue
                stack.append((path, in_tests or low in TEST_DIRS))
            elif name.endswith('.py'):
                if in_tests or is_test_module(name):
                    tests.append(path)
                else:
                    sources.append(path)
    sources.sort()
    tests.sort()
    return sources, tests


def read_text(root, path):
    full = os.path.join(root, path)
    try:
        if os.path.getsize(full) > MAX_BYTES:
            return None
        with open(full, 'rb') as handle:
            return handle.read(MAX_BYTES).decode('utf-8', 'replace')
    except OSError:
        return None


def count_terms(idents, query, cache):
    """Token count of the identifiers and how often each query term occurs among them."""
    length = 0
    hits = {}
    for ident, n in collections.Counter(idents).items():
        known = cache.get(ident)
        if known is None:
            tokens = expand(ident)
            known = cache[ident] = (len(tokens), tuple(t for t in tokens if t in query))
        length += n * known[0]
        for token in known[1]:
            hits[token] = hits.get(token, 0) + n
    return length, hits


def bm25(query, idf, hits, length, average):
    norm = K1 * (1 - B + B * length / average) if average else K1
    total = 0.0
    for token, tf in hits.items():
        total += query[token] * idf[token] * tf * (K1 + 1) / (tf + norm)
    return total


def rank(root, sources, query, deadline):
    """[(score, path)] best first, the idf of each query term, and whether the scan ran out of time."""
    cache = {}
    docs = []
    df = dict.fromkeys(query, 0)
    late = False
    for path in sources:
        if time.time() > deadline:
            late = True
            break
        text = read_text(root, path)
        if text is None:
            continue
        length, hits = count_terms(IDENT_RE.findall(text), query, cache)
        path_length, path_hits = count_terms(IDENT_RE.findall(path[:-3]), query, cache)
        length += PATH_COPIES * path_length
        for token, n in path_hits.items():
            hits[token] = hits.get(token, 0) + PATH_COPIES * n
        for token in hits:
            df[token] += 1
        docs.append((path, length, hits))
    count = len(docs)
    idf = {t: math.log(1 + (count - df[t] + 0.5) / (df[t] + 0.5)) for t in query}
    average = sum(d[1] for d in docs) / float(count) if count else 0.0
    scored = [(bm25(query, idf, hits, length, average), path) for path, length, hits in docs]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return scored, idf, late


def open_quote(line):
    """The triple quote a line leaves open, if any."""
    first = min((p for p in (line.find('"""'), line.find("'''")) if p >= 0), default=-1)
    if first < 0:
        return None
    quote = line[first:first + 3]
    return quote if line.count(quote) % 2 else None


def bracket_delta(line):
    bare = STRING_RE.sub('', line)
    return sum(bare.count(c) for c in '([{') - sum(bare.count(c) for c in ')]}')


def definitions(lines):
    """[start, end, kind, name, indent, class name or None] with 0-based inclusive line numbers.

    Found by indentation, not with ast: the sandbox interpreter may be too old or too new for the repository's
    syntax, and a file that does not parse still has to give an excerpt.
    """
    found = []
    stack = []
    quote = None
    depth = 0
    held = 0
    last = -1
    for i, line in enumerate(lines):
        if quote:
            if line.count(quote) % 2:
                quote = None
            last = i
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        if depth > 0 and held < 200:
            held += 1
            depth = max(0, depth + bracket_delta(stripped))
            quote = open_quote(stripped)
            last = i
            continue
        indent = len(line) - len(line.lstrip())
        while stack and stack[-1][4] >= indent:
            block = stack.pop()
            block[1] = last
            found.append(block)
        match = DEF_RE.match(line)
        if match:
            owner = stack[-1][3] if stack and stack[-1][2] == 'class' else None
            stack.append([i, i, match.group(2), match.group(3), indent, owner])
        depth = max(0, bracket_delta(stripped))
        held = 0
        quote = open_quote(stripped)
        last = i
    for block in stack:
        block[1] = last
        found.append(block)
    found.sort()
    return found


def line_hits(lines, query, cache):
    """Per line: its token count and the query terms on it; plus the numbers of the lines that have any."""
    lengths, terms, marked = [], [], []
    for i, line in enumerate(lines):
        length, hits = count_terms(IDENT_RE.findall(line), query, cache)
        lengths.append(length)
        terms.append(hits)
        if hits:
            marked.append(i)
    return lengths, terms, marked


def best_definition(lines, query, idf, cache):
    """The definition that matches the query best (None when no definition holds a query term), the query terms
    of each line, and all definitions."""
    blocks = definitions(lines)
    lengths, terms, marked = line_hits(lines, query, cache)
    if not blocks:
        return None, terms, blocks
    prefix = [0]
    for length in lengths:
        prefix.append(prefix[-1] + length)
    rows = []
    for block in blocks:
        hits = {}
        for i in marked[bisect.bisect_left(marked, block[0]):bisect.bisect_right(marked, block[1])]:
            for token, n in terms[i].items():
                hits[token] = hits.get(token, 0) + n
        name_length, name_hits = count_terms([block[3]], query, cache)
        for token, n in name_hits.items():
            hits[token] = hits.get(token, 0) + PATH_COPIES * n
        rows.append((block, hits, prefix[block[1] + 1] - prefix[block[0]] + PATH_COPIES * name_length))
    average = sum(row[2] for row in rows) / float(len(rows))
    best, best_score = None, 0.0
    for block, hits, length in rows:
        score = bm25(query, idf, hits, length, average)
        if score > best_score:
            best, best_score = block, score
    return best, terms, blocks


def window(start, end, size, terms, idf):
    """The run of at most `size` lines in start..end whose lines hold the rarest query terms; the first on a tie."""
    if end - start + 1 <= size:
        return start, end
    weights = [sum(idf[t] for t in terms[i]) for i in range(start, end + 1)]
    total = sum(weights[:size])
    best, best_at = total, 0
    for at in range(1, len(weights) - size + 1):
        total += weights[at + size - 1] - weights[at - 1]
        if total > best + 1e-9:
            best, best_at = total, at
    return start + best_at, start + best_at + size - 1


def trimmed(lines, numbers):
    numbers = list(numbers)
    while len(numbers) > 1 and not lines[numbers[-1]].strip():
        numbers.pop()
    return numbers


def numbered(lines, numbers, pad):
    out = []
    previous = None
    for i in trimmed(lines, numbers):
        if previous is not None and i != previous + 1:
            out.append(pad + '     ...')
        text = lines[i].rstrip().expandtabs(4)
        if len(text) > MAX_COLS:
            text = text[:MAX_COLS - 4] + ' ...'
        out.append('%s%5d| %s' % (pad, i + 1, text))
        previous = i
    return out


def describe(root, path, query, idf, cache, size):
    """Heading and excerpt lines for one ranked file, and the definition they show (None for module level)."""
    lines = (read_text(root, path) or '').splitlines()
    if not lines:
        return [path], None
    block, terms, blocks = best_definition(lines, query, idf, cache)
    if block is None and any(terms):
        first, last = window(0, len(lines) - 1, size, terms, idf)
        shown = trimmed(lines, range(first, last + 1))
        return ['%s:%d-%d (module level)' % (path, shown[0] + 1, shown[-1] + 1)] + numbered(lines, shown, '  '), None
    if block is None:
        # Only the path matched: the outermost definitions say more about the file than its first lines.
        outline = sorted(b[0] for b in sorted(blocks, key=lambda b: (b[4], b[0]))[:size])
        return ['%s (title words in the path only)' % path] + numbered(
            lines, outline or range(min(size, len(lines))), '  '), None
    start, end = block[0], block[1]
    name = block[5] + '.' + block[3] if block[5] else block[3]
    heading = '%s:%d-%d %s %s' % (path, start + 1, end + 1, block[2], name)
    if end - start + 1 <= size:
        shown = list(range(start, end + 1))
    else:
        # A signature that runs over several lines is shown whole where it fits: it is what callers depend on.
        head = start
        depth = bracket_delta(lines[start])
        while depth > 0 and head < start + size // 2 - 1:
            head += 1
            depth += bracket_delta(lines[head])
        first, last = window(head + 1, end, size - (head - start + 1), terms, idf)
        shown = list(range(start, head + 1)) + list(range(first, last + 1))
    return [heading] + numbered(lines, shown, '  '), block


def use_pattern(block):
    """What a use of the definition looks like, and the name to report."""
    name, kind, owner = block[3], block[2], block[5]
    if kind == 'def' and owner and name.startswith('__') and name.endswith('__'):
        name, kind, owner = owner, 'class', None
    if kind == 'def' and owner:
        return re.compile(r'\.' + re.escape(name) + r'\s*\('), name
    return re.compile(r'(?<![A-Za-z0-9_])' + re.escape(name) + r'\s*\('), name


def find_use(root, paths, pattern, name, deadline):
    """The first use of the name in the given files: path, lines, line number and the enclosing definition."""
    own = re.compile(r'\s*(?:async\s+)?(?:def|class)\s+' + re.escape(name) + r'\b')
    for path in paths:
        if time.time() > deadline:
            return None
        text = read_text(root, path)
        if not text or not pattern.search(text):
            continue
        lines = text.splitlines()
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith('#') or own.match(line) or not pattern.search(line):
                continue
            indent = len(line) - len(line.lstrip())
            for j in range(i - 1, -1, -1):
                match = DEF_RE.match(lines[j])
                if match and len(match.group(1)) < indent:
                    return path, lines, i, j
            return path, lines, i, None
    return None


def show_use(label, name, found, size):
    path, lines, at, owner = found
    first = max(at - 1, 0 if owner is None else owner + 1)
    shown = list(range(first, min(len(lines), first + size - (owner is not None))))
    where = ''
    if owner is not None:
        match = DEF_RE.match(lines[owner])
        where = ' in %s %s' % (match.group(2), match.group(3))
        shown = [owner] + shown
    return ['  %s of %s: %s:%d%s' % (label, name, path, at + 1, where)] + numbered(lines, shown, '    ')


def test_order(tests, source):
    """Tests named after the source module first, then those that mention it, then the rest."""
    stem = os.path.basename(source)[:-3].lower()
    exact = ('test_%s.py' % stem, '%s_test.py' % stem, 'tests_%s.py' % stem)

    def key(path):
        base = os.path.basename(path).lower()
        return (0 if base in exact else 1 if stem in base else 2, path)
    return sorted(tests, key=key)


def evidence(root, block, source, ranked, tests, deadline):
    pattern, name = use_pattern(block)
    out = []
    caller = find_use(root, [p for p in ranked if p != source], pattern, name, deadline)
    if caller:
        out.extend(show_use('caller', name, caller, CALLER_LINES))
    test = find_use(root, test_order(tests, source), pattern, name, deadline)
    if test:
        out.extend(show_use('test', name, test, TEST_LINES))
    return out


def workspace(explicit):
    if explicit:
        return explicit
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


def parse_args(argv):
    """Title, further text, evidence flag, root and path count from any of the forms the tool call can take.

    A list gives bare words, an object gives --key value pairs, short options give -k value, and positional
    arguments follow a bare --. The value of a key this script does not know is taken as issue text, so a call
    with a wrong key still searches.
    """
    opts = {'title': '', 'text': [], 'evidence': False, 'root': None, 'paths': None}
    bare = []
    i = 0
    while i < len(argv):
        arg = str(argv[i])
        i += 1
        if arg == '--':
            bare.extend(str(a) for a in argv[i:])
            break
        if not arg.startswith('-') or len(arg) < 2 or ' ' in arg:
            bare.append(arg)
            continue
        key = arg.lstrip('-').lower().replace('-', '_')
        if '=' in key:
            key, value = key.split('=', 1)[0], arg.split('=', 1)[1]
        elif i < len(argv) and not (str(argv[i]).startswith('--') and ' ' not in str(argv[i])):
            value = str(argv[i])
            i += 1
        else:
            value = 'true'
        if key in ('title', 't', 'issue_title'):
            opts['title'] = (opts['title'] + ' ' + value).strip()
        elif key in ('evidence', 'e', 'mode', 'm'):
            low = value.strip().lower()
            opts['evidence'] = low not in FALSE_WORDS
            if key in ('evidence', 'e') and ' ' in value.strip():
                opts['text'].append(value)
        elif key in ('root', 'r'):
            opts['root'] = value
        elif key in ('paths', 'p'):
            opts['paths'] = int(value) if value.isdigit() else 0
        else:
            opts['text'].append(value)
    if bare and bare[-1].strip().lower() == 'evidence':
        opts['evidence'] = True
        bare.pop()
    if bare and not opts['title']:
        opts['title'] = bare.pop(0)
    opts['text'] = '\n'.join(opts['text'] + bare)
    if not opts['title']:
        opts['title'], opts['text'] = opts['text'], ''
    return opts


def run(argv):
    opts = parse_args(argv)
    root = workspace(opts['root'])
    query = build_query(opts['title'], opts['text'])
    if not query:
        return 'locate: no result (no search terms in the title)'
    started = time.time()
    sources, tests = walk(root)
    scored, idf, late = rank(root, sources, query, started + SCAN_SECONDS)
    if not scored or scored[0][0] <= 0:
        return 'locate: no result (no source file matches the title)'
    ranked = [path for score, path in scored]
    matched = sum(1 for score, path in scored if score > 0)
    if opts['paths'] is not None:
        return '\n'.join(ranked[:opts['paths']] if opts['paths'] else ranked)
    limit = EVIDENCE_LIMIT if opts['evidence'] else LIMIT
    out = ['locate: %d of %d source files, best match first%s' % (
        min(TOP, len(ranked)), len(scored), ' (scan cut short)' if late else '')]
    cache = {}
    deadline = time.time() + EVIDENCE_SECONDS
    for position, path in enumerate(ranked[:TOP]):
        if position >= matched:
            out.append('%d. %s (no title word in this file)' % (position + 1, path))
            continue
        size = OTHER_LINES if position else FIRST_LINES
        shown, block = describe(root, path, query, idf, cache, size)
        out.append('%d. %s' % (position + 1, shown[0]))
        out.extend(shown[1:])
        if opts['evidence'] and block is not None and position < EVIDENCE_FOR:
            out.extend(evidence(root, block, path, ranked, tests, deadline))
    text = '\n'.join(out)
    if len(text) > limit:
        text = text[:limit].rsplit('\n', 1)[0]
    return text


def main():
    try:
        text = run(sys.argv[1:])
    except BaseException as error:
        text = 'locate: no result (%s)' % type(error).__name__
    try:
        encoding = sys.stdout.encoding or 'utf-8'
        sys.stdout.write(text.encode(encoding, 'backslashreplace').decode(encoding, 'replace') + '\n')
        sys.stdout.flush()
    except BaseException:
        pass


if __name__ == '__main__':
    main()
