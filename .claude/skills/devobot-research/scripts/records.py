"""Loaders for devobot run records, for free readings. Read-only.

Import from a script run in the repository root:
    import sys; sys.path.insert(0, '.claude/skills/devobot-research/scripts'); import records as R
or run `python3 -I .claude/skills/devobot-research/scripts/records.py LABEL` for a one-line summary per session.
"""
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path('/home/kreng/dev/devobot')
DATA = Path('/home/kreng/data')


# Task data. tasks_pr.jsonl of the train (pool) and fresh sets carries an EMPTY `patch`;
# the reference patch is only in gold.jsonl. The public competition file has it inline.
def tasks():
    out = {}
    for path in (DATA / 'train/tasks_pr.jsonl', DATA / 'fresh/tasks_pr.jsonl', DATA / 'gemma4/tasks.jsonl'):
        for line in open(path):
            r = json.loads(line)
            out.setdefault(r['instance_id'], r)
    for path in (DATA / 'train/gold.jsonl', DATA / 'fresh/gold.jsonl'):
        for line in open(path):
            g = json.loads(line)
            if g['instance_id'] in out and g.get('patch'):
                out[g['instance_id']]['patch'] = g['patch']
    return out


def is_test_path(path):
    parts = path.split('/')
    base = parts[-1]
    return (any(p in ('tests', 'test', 'testing') for p in parts[:-1]) or base.startswith('test_')
            or base.endswith('_test.py') or base == 'conftest.py')


def source_files(patch):
    files = re.findall(r'^diff --git a/(\S+) b/', patch or '', re.M)
    return {f for f in files if f.endswith('.py') and not is_test_path(f)}


def new_files(patch):
    out = set()
    for block in re.split(r'^diff --git ', patch or '', flags=re.M)[1:]:
        m = re.match(r'a/(\S+) b/', block)
        if m and re.search(r'^new file mode', block, re.M):
            out.add(m.group(1))
    return out


def added_tests(test_patch):
    names = set(re.findall(r'^\+\s*(?:async\s+)?def (test\w*)', test_patch or '', re.M))
    return names | set(re.findall(r'^@@ .*?def (test\w*)', test_patch or '', re.M))


def failures(log):
    """(kind, test name, error type, message) per FAILED/ERROR line of pytest's short summary."""
    out = []
    for m in re.finditer(r'^(FAILED|ERROR) (\S+)(?: - (.*))?$', log or '', re.M):
        node, msg = m.group(2), m.group(3) or ''
        name = re.sub(r'\[.*$', '', node.split('::')[-1]) if '::' in node else ''
        out.append((m.group(1), name, msg.split(':')[0].strip(), msg))
    return out


# Kaggle GPU kernel runs: results/kaggle/<label>/output/
def kaggle_dir(label):
    return ROOT / 'results/kaggle' / label / 'output'


def kaggle_rows(label):
    """report.json rows: id, resolved, duration_s, tool_calls, end ('submit' or 'time_cap'), no_edit, ..."""
    r = json.load(open(kaggle_dir(label) / 'report.json'))
    rows = r.get('results') or r.get('tasks') or r
    return rows.get('rows') if isinstance(rows, dict) else rows


def kaggle_patch(label, task):
    p = kaggle_dir(label) / 'results/patches' / f'{task}.patch'
    return p.read_text() if p.exists() else ''


def kaggle_log(label, task):
    p = kaggle_dir(label) / 'results/test_outputs' / f'{task}.log'
    return p.read_text(errors='replace') if p.exists() else ''


def kaggle_steps(label, task):
    """Agent steps of the trace: message, tool_calls (literal string), observation (literal string)."""
    t = json.load(open(kaggle_dir(label) / 'results/traces' / f'trace_{task}.json'))
    return [s for s in t['steps'] if s.get('source') == 'agent']


def step_calls(step):
    tc = step.get('tool_calls')
    if not tc:
        return []
    return ast.literal_eval(tc) if isinstance(tc, str) else tc


# Rented-bench runs: results/teacher/<label>/output/<arm>/
def bench_dir(label):
    dirs = sorted((ROOT / 'results/teacher' / label / 'output').glob('*/sessions.jsonl'))
    if not dirs:
        raise FileNotFoundError(f'no sessions.jsonl under results/teacher/{label}/output/')
    return dirs[0].parent


def bench_sessions(label):
    return [json.loads(l) for l in open(bench_dir(label) / 'sessions.jsonl') if l.strip()]


def bench_calls(label):
    """calls.jsonl: one model call per line; `messages` holds only the messages new since the previous call."""
    return [json.loads(l) for l in open(bench_dir(label) / 'calls.jsonl') if l.strip()]


def call_tool_calls(call):
    tc = (call.get('response_record') or {}).get('tool_calls')
    if isinstance(tc, str):
        return ast.literal_eval(tc) if tc.strip() else []
    return tc or []


if __name__ == '__main__':
    label = sys.argv[1]
    if (ROOT / 'results/kaggle' / label).exists():
        for x in kaggle_rows(label):
            print(x['id'], 'resolved' if x['resolved'] else '-', round(x['duration_s']), 's', x['tool_calls'], 'calls', x.get('end'))
    else:
        for s in bench_sessions(label):
            print(s['task'], 'resolved' if s.get('resolved') else '-', round(s.get('seconds') or 0), 's', s.get('tool_calls'), 'calls')
