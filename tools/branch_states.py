"""'Edit now' branch test: states where a failed session had read the code to change and not edited, the patches
of next steps sampled there, and the reading of their verification. And an edit-slip replay: states where a
session's edit_file call arrived without old_string.

  python tools/branch_states.py states LABEL [LABEL ...] --out FILE [--key FILE] [--append-text TEXT | --no-append]
      [--gold FILE] [--snapshots DIR] [--runs-dir DIR]
  python tools/branch_states.py patches --states FILE --samples FILE --out DIR [--key FILE] [--states-key FILE]
      [--max-lists 4] [--snapshots DIR]
  python tools/branch_states.py report --key FILE --verify LABEL [LABEL ...] [--runs-dir DIR]
  python tools/branch_states.py slips LABEL [LABEL ...] --out FILE [--key FILE] [--runs-dir DIR]
  python tools/branch_states.py slip-report --samples FILE [FILE ...]

states reads each LABEL as tools/bench_report.py does and takes its failed sessions: ran, not resolved. The calls
of a session are its agent calls in order, k counting them from 0 (a compaction call is none). Call k is a state
when all of this holds:

  1. 4 <= k <= 16, and the request of call k ends with a tool result.
  2. Located: the request of call k (what the model sees, so not what a compaction dropped) holds an answered
     tool call on a file F that the reference patch changes, F a non-test Python source file that exists before
     the patch, in one of two ways. By range: a read_file answer with status ok on F whose start_line to end_line,
     or a run_command with `sed -n 'A,Bp' F` and some output, whose A to B, shares a line with a changed place of F.
     A changed place is the first to the last line a block of the reference patch removes, or for a block that
     only adds, the two original lines around the insertion. By text: the command or its output names F, or the
     read_file answer is on F, and the output holds, as whole lines, at least two different original lines of the
     changed places: the removed lines and the one original line above and below each block, each at least 8
     characters without its indentation. A line number or path prefix of grep -n or cat -n is taken off first.
     F is compared as written from the workspace root, with /workspace/ and ./ removed.
  3. No source edit before k: no earlier call asked for edit_file or write_file with an ok answer on a non-test
     Python source file of the pre-fix snapshot, no earlier run_command holds git checkout or git stash, and none
     both names such a file (from the root, or from the folder of a cd in the command) and holds a writing form:
     sed -i, perl -pi, .write(, .writelines(, write_text(, git apply, patch -p, a redirect into a .py file, tee,
     cp, mv. The command part is a cautious guess from the command text. A scratch file the session created is no
     source edit.

Per session the earliest such k and, when there is one, the first at k + 4 or later; at most 3 sessions per task,
in the order of the labels. The reference patch (--gold) is read for this choice only. FILE gets one JSON line per
state: id, task, sample, k, call (the row's number in calls.jsonl), seconds (start of call k since the start of
the session's first call), prompt_tokens (recorded usage), recorded_next (the tools the recorded call asked for),
and the request to replay: model, params (sent_params of the row, else params), tools, messages and append. The
id is opaque (s0001, s0002, ...): FILE goes to the rented server and names no run. messages are the recorded
request of call k, rebuilt from the rows' shared prefixes as tools/kaggle_teacher.py does. tools are the
declarations the call sent: the row's tools_sha256 names ARM/tools/<sha256>.json, and the content is hashed again
here. append is the text of one user message to put after messages, or null with --no-append; the harness puts its
own mid-session text there the same way, as a user message with string content (its continuation nudges in the
recorded requests). FILE holds no reference patch text and no verdict. The key (default FILE without its suffix
plus .key.NOT-UPLOADED.json) maps each id to its run, task, sample, k, call and what located it, and holds per
task in how many of the labels it resolved.

patches reads FILE for the ids, the states key for what they are, and the samples file of
tools/rent/branch_sample.py (JSON lines: state, sample, message, finish_reason; the last line of a state and
sample that has a message counts; a line that is no JSON object, such as one cut by a stop, is skipped and
counted). A sample asks for an edit when its first tool call is edit_file or write_file on a non-test Python
source file; later tool calls of the message are not used. An answer without a tool call is counted apart when it
ended at the length limit. The edit is applied in memory to the file of the pre-fix snapshot
(--snapshots/<task>.tgz, read member by member, nothing unpacked), which is the session's file because of rule 3.
edit_file follows the harness (swegemma 0.2.11 edit_file, adk_eval_core 0.1.0 apply_replacement): the file is
read as UTF-8 with other bytes replaced, must exist and not be empty, old_string must not be empty or equal
new_string, then four tiers in order, each refusing more than one match unless allow_multiple: exact text; whole
lines compared without trailing whitespace, then without indentation, the new lines re-indented to the matched
block; a regular expression of the old string's tokens with free whitespace, on whole lines; and the first two
again on old_string and new_string with one or two layers of JSON escapes removed. write_file replaces the file
or creates it. An edit that does not apply, or changes nothing, is counted with its reason; so is an edit whose
patch would hold a replaced byte of a file that is not UTF-8, because the patch could not name the file's bytes
(the harness would write the replacement character there). Identical diffs of a task are one patch. DIR, new or
empty, gets <task_id>.s<N>.patch with N from 0 per task and tasks.samples<M>.txt, each list one verify-only run
with --samples M; with more distinct patch counts than --max-lists, tasks share a list and the missing samples
repeat the task's own patches (repeat_of in the key), so no session starts without a start patch. The key
(default DIR.key.NOT-UPLOADED.json) maps task and N to the states and sample indexes, and carries per state its
name (run, task, sample, k) and counts, and the resolved counts of the states key.

report pairs the sessions of the verify-only runs with the key as tools/review_select.py does (the first session
of a patch counts, a second one is warned about) and prints per sampled state whether a sample verified, then the
states with a verifying sample, their share and their distinct tasks, split by how many of the recorded runs
resolved the task, and the same for samples. Only states with at least one sample are in a share or a table; the
states of the key that were not sampled are counted on a line of their own.

slips takes every session that ran and its first agent call whose first edit_file tool call lacks filepath or
old_string (or has a new_string that ends with a backtick and ',old_string:'): the model closed new_string with a
backtick instead of the string delimiter. It writes a states file of the same form, ids e0001 on, append null, the
request being the one that the slipped call answered, and a key of the same kind. slip-report reads samples files
made from it and prints per temperature (a field of each samples row) how many samples asked for edit_file, how
many of those calls are well formed and how many repeat the slip.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import posixpath
import re
import statistics
import sys
import tarfile
from pathlib import Path

import review_select as rs
from bench_report import EDIT_TOOLS, TEST_PATH, arm_dir
from kaggle_teacher import RUNS_DIR, read_rows, session_requests, tool_names

K_MIN, K_MAX = 4, 16
LATER = 4
STATES_PER_SESSION = 2
SESSIONS_PER_TASK = 3
MIN_LINE = 8
TEXT_LINES = 2
DEFAULT_APPEND = 'You have located the code. Your next tool call must be edit_file on the source file.'
TRAIN = Path('/home/kreng/data/train')
HUNK = re.compile(r'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@')
SED_RANGE = re.compile(r'''sed\s+-n\s+['"]?(\d+),(\d+)p['"]?\s+([^\s;|&<>]+)''')
NUMBERED = re.compile(r'^(?:[^\s:]+[:-])?\d+[:\-\t ]\s*(.*)$')
PATHED = re.compile(r'^[^\s:]+:(.*)$')
WRITE_COMMAND = re.compile(r'sed\s+(?:-\S+\s+)*-i|perl\s+(?:-\S+\s+)*-\S*i|\.write\(|\.writelines\(|write_text\('
                           r'|\bgit\s+apply\b|\bpatch\s+-p|>>?\s*\S+\.py\b|\btee\b|\bcp\s|\bmv\s')
TREE_COMMAND = re.compile(r'\bgit\s+(?:checkout|stash)\b')
CHANGE_DIR = re.compile(r'\bcd\s+([^\s;&|]+)')
SLIP_END = re.compile(r'`\s*,\s*old_string\s*:\s*$')


def workspace_path(path) -> str | None:
    """A tool's file argument as a path from the workspace root, or None when the harness would refuse it."""
    if not isinstance(path, str) or not path.strip():
        return None
    path = path.strip()
    if path.startswith('/workspace/'):
        path = path[len('/workspace/'):]
    path = posixpath.normpath(path)
    return None if path.startswith(('/', '..')) or path == '.' else path


def is_source(path: str) -> bool:
    return path.endswith('.py') and not TEST_PATH.search(path)


def add_blocks(region: dict, entries: list[tuple]) -> None:
    i = 0
    while i < len(entries):
        if entries[i][0] == ' ':
            i += 1
            continue
        j = i
        while j < len(entries) and entries[j][0] != ' ':
            j += 1
        removed = [e for e in entries[i:j] if e[0] == '-']
        around = ([entries[i - 1]] if i else []) + ([entries[j]] if j < len(entries) else [])
        if removed:
            region['ranges'].append((removed[0][1], removed[-1][1]))
        else:
            region['ranges'].append((max(1, entries[i][1] - 1), entries[i][1]))
        region['lines'].update(text.strip() for _, _, text in removed + around if len(text.strip()) >= MIN_LINE)
        i = j


def reference_regions(patch: str) -> dict[str, dict]:
    """Per non-test Python source file that exists before the reference patch: the line ranges of its changed
    places and the original lines of those places."""
    regions: dict[str, dict] = {}
    lines, i, path = patch.split('\n'), 0, None
    while i < len(lines):
        line = lines[i]
        i += 1
        name = re.match(r'diff --git a/(\S+) b/', line)
        if name:
            path = name.group(1) if is_source(name.group(1)) else None
            continue
        if line.startswith('--- /dev/null'):
            path = None
            continue
        hunk = HUNK.match(line)
        if not hunk or path is None:
            continue
        old_no = int(hunk.group(1))
        old_left, new_left = int(hunk.group(2) or 1), int(hunk.group(4) or 1)
        entries = []
        # The counts of the header end the hunk, so a removed line that starts with '-- ' is no file header.
        while i < len(lines) and (old_left > 0 or new_left > 0):
            kind, text = lines[i][:1], lines[i][1:]
            i += 1
            if kind == '\\':
                continue
            if kind == '+':
                entries.append(('+', old_no, text))
                new_left -= 1
                continue
            entries.append(('-' if kind == '-' else ' ', old_no, text))
            old_no += 1
            old_left -= 1
            new_left -= kind != '-'
        add_blocks(regions.setdefault(path, {'ranges': [], 'lines': set()}), entries)
    return {p: r for p, r in regions.items() if r['ranges']}


def arguments(value) -> dict:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def read_result(content) -> dict:
    if isinstance(content, list):
        content = ''.join(str(p.get('text', '')) for p in content if isinstance(p, dict))
    try:
        result = json.loads(content)
    except (TypeError, ValueError):
        result = None
    if not isinstance(result, dict):
        return {'ok': False, 'result': {}, 'text': content if isinstance(content, str) else ''}
    details = result.get('details') if isinstance(result.get('details'), dict) else {}
    text = '\n'.join(v for v in (result.get('content'), result.get('stdout'), details.get('stdout'))
                     if isinstance(v, str) and v)
    return {'ok': result.get('status') == 'ok', 'result': result, 'text': text}


def tool_results(messages: list[dict]) -> list[dict]:
    """Every answered tool call of a request: its name, arguments, whether the answer is ok, and its text."""
    asked, out = {}, []
    for message in messages:
        if message.get('role') == 'assistant':
            for call in message.get('tool_calls') or []:
                function = call.get('function') or {}
                asked[call.get('id')] = (function.get('name'), arguments(function.get('arguments')))
        elif message.get('role') == 'tool' and message.get('tool_call_id') in asked:
            name, args = asked[message['tool_call_id']]
            out.append({'name': name, 'args': args, **read_result(message.get('content'))})
    return out


def last_step(messages: list[dict]) -> list[dict]:
    """The last assistant message of a request and the answers after it: what the call before asked for."""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get('role') == 'assistant':
            return messages[i:]
    return []


def text_lines(text: str) -> set[str]:
    out = set()
    for line in text.split('\n'):
        line = line.strip()
        out.add(line)
        for pattern in (NUMBERED, PATHED):
            match = pattern.match(line)
            if match:
                out.add(match.group(1).strip())
    return out


def overlaps(start: int, end: int, ranges: list[tuple]) -> bool:
    return any(start <= high and low <= end for low, high in ranges)


def located(results: list[dict], regions: dict[str, dict]) -> dict | None:
    """The first answered tool call that shows a changed place of the reference patch, by range or by text."""
    for result in results:
        if result['name'] == 'read_file' and result['ok']:
            path = workspace_path(result['result'].get('filepath') or result['args'].get('filepath'))
            region = regions.get(path)
            start, end = result['result'].get('start_line'), result['result'].get('end_line')
            if region and isinstance(start, int) and isinstance(end, int) and overlaps(start, end, region['ranges']):
                return {'file': path, 'by': 'range', 'tool': 'read_file', 'lines': [start, end]}
            if region and len(region['lines'] & text_lines(result['text'])) >= TEXT_LINES:
                return {'file': path, 'by': 'text', 'tool': 'read_file'}
        elif result['name'] == 'run_command' and result['text'].strip():
            command = result['args'].get('command')
            command = command if isinstance(command, str) else ''
            for match in SED_RANGE.finditer(command):
                path = workspace_path(match.group(3).strip('\'"'))
                start, end = int(match.group(1)), int(match.group(2))
                if path in regions and overlaps(start, end, regions[path]['ranges']):
                    return {'file': path, 'by': 'range', 'tool': 'sed', 'lines': [start, end]}
            shown = None
            for path, region in regions.items():
                if path in command or path in result['text']:
                    shown = text_lines(result['text']) if shown is None else shown
                    if len(region['lines'] & shown) >= TEXT_LINES:
                        return {'file': path, 'by': 'text', 'tool': 'run_command'}
    return None


def source_edit(result: dict, tracked: set[str]) -> bool:
    """Whether an answered tool call changed a non-test Python source file of the snapshot, as far as it tells."""
    if result['name'] in EDIT_TOOLS:
        return bool(result['ok']) and workspace_path(result['args'].get('filepath')) in tracked
    if result['name'] == 'run_command':
        command = result['args'].get('command')
        if not isinstance(command, str):
            return False
        if TREE_COMMAND.search(command):
            return True
        if not WRITE_COMMAND.search(command):
            return False
        # After `cd pkg` a command names pkg/mod.py as mod.py.
        folders = [f + '/' for f in map(workspace_path, (d.strip('\'"') for d in CHANGE_DIR.findall(command))) if f]
        return any(path in command or any(path.startswith(f) and path[len(f):] in command for f in folders)
                   for path in tracked)
    return False


def call_start(call: dict) -> float | None:
    if call.get('end_ts') is None or call.get('latency_s') is None:
        return None
    return call['end_ts'] - call['latency_s']


def session_states(calls: list[dict], regions: dict[str, dict], tracked: set[str]) -> tuple[list[dict], str]:
    """The states of one session (k, the call row, what located it), and why there is none."""
    found, edited = [], False
    for k, call in enumerate(calls):
        if k > K_MAX:
            break
        if k:
            edited = any(source_edit(r, tracked) for r in tool_results(last_step(call['messages'])))
        if edited:
            break
        if k < K_MIN or len(found) >= STATES_PER_SESSION or (found and k < found[0]['k'] + LATER):
            continue
        if not call['messages'] or call['messages'][-1].get('role') != 'tool':
            continue
        evidence = located(tool_results(call['messages']), regions)
        if evidence:
            found.append({'k': k, 'call': call, 'evidence': evidence})
    if found:
        return found, 'states'
    if len(calls) <= K_MIN:
        return [], f'fewer than {K_MIN + 1} calls'
    return [], 'a source edit came first' if edited else f'code not located by call {K_MAX}'


def snapshot_members(snapshots: Path, task: str) -> dict[str, tarfile.TarInfo]:
    path = snapshots / f'{task}.tgz'
    try:
        with tarfile.open(path) as tar:
            members = {}
            for member in tar:
                name = workspace_path(member.name)
                if member.isfile() and name:
                    members[name] = member
            return members
    except (OSError, tarfile.TarError) as exc:
        raise SystemExit(f'{path}: {exc}')


def read_tools(arm: Path, sha: str | None, cache: dict) -> list | None:
    """The tool declarations a call sent, from the arm's tools folder, checked against the row's sha256."""
    if not sha:
        return None
    if (arm, sha) not in cache:
        path = arm / 'tools' / f'{sha}.json'
        try:
            tools = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            raise SystemExit(f'{path}: {exc}')
        found = hashlib.sha256(json.dumps(tools, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if found != sha:
            raise SystemExit(f'{path}: its content has sha256 {found}, not the one its name gives')
        cache[(arm, sha)] = tools
    return cache[(arm, sha)]


def read_gold(path: Path, tasks: set[str]) -> dict[str, str]:
    gold = {}
    try:
        with path.open(encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    if row.get('instance_id') in tasks:
                        gold[row['instance_id']] = row.get('patch') or ''
    except (OSError, ValueError) as exc:
        raise SystemExit(f'--gold {path}: {exc}')
    return gold


def states_key_path(states: Path) -> Path:
    return states.with_name(states.stem + rs.KEY_SUFFIX)


def load_runs(runs_dir: Path, specs: list[str]) -> list[tuple]:
    """Per run its label, arm folder, session rows and the agent calls of each session with their full requests."""
    runs = []
    for spec in specs:
        label, path = arm_dir(runs_dir, spec)
        by_session: dict[tuple, list[dict]] = {}
        for call in session_requests(read_rows(path / 'calls.jsonl')):
            if call.get('kind', 'agent') == 'agent':
                by_session.setdefault((call.get('task'), call.get('sample', 0)), []).append(call)
        for calls in by_session.values():
            calls.sort(key=lambda c: c.get('call', 0))
        runs.append((label, path, read_rows(path / 'sessions.jsonl'), by_session))
    return runs


def state_row(state_id: str, task: str, sample: int, k: int, calls: list[dict], tools: list,
              append: str | None) -> dict:
    """One line of a states file: nothing in it names the run or a verdict."""
    call = calls[k]
    start, starts = call_start(call), [t for t in map(call_start, calls) if t is not None]
    return {'id': state_id, 'task': task, 'sample': sample, 'k': k, 'call': call.get('call'),
            'seconds': round(start - min(starts), 1) if start is not None and starts else None,
            'prompt_tokens': (call.get('usage') or {}).get('prompt_tokens'), 'recorded_next': tool_names(call),
            'model': str(call.get('model') or '').split('/', 1)[-1],
            'params': call.get('sent_params') or call.get('params') or {}, 'tools': tools, 'append': append,
            'messages': call['messages']}


def call_tools(label: str, path: Path, task: str, call: dict, cache: dict) -> list:
    tools = read_tools(path, call.get('tools_sha256'), cache)
    if tools is None:
        raise SystemExit(f'{label} {task} call {call.get("call")}: the row names no tool declarations')
    return tools


def write_states(out: Path, key_path: Path, rows: list[dict], key: dict) -> None:
    if out.resolve() == key_path.resolve():
        raise SystemExit(f'the key {key_path} is the states file itself')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    key_path.write_text(json.dumps({'kind': 'branch-states', 'states_file': str(out.resolve()), **key}, indent=1)
                        + '\n')


def cmd_states(args: argparse.Namespace) -> int:
    key_path = args.key or states_key_path(args.out)
    append = None if args.no_append else args.append_text
    runs = load_runs(args.runs_dir, args.labels)
    resolved: dict[str, dict] = {}
    for _, _, sessions, _ in runs:
        for task in {s['task'] for s in sessions if not s.get('skipped')}:
            row = resolved.setdefault(task, {'runs_ran': 0, 'runs_resolved': 0})
            row['runs_ran'] += 1
            row['runs_resolved'] += any(s.get('resolved') for s in sessions
                                        if s['task'] == task and not s.get('skipped'))
    failed = [(label, path, s, by_session) for label, path, sessions, by_session in runs for s in sessions
              if not s.get('skipped') and not s.get('resolved')]
    gold = read_gold(args.gold, {s['task'] for _, _, s, _ in failed})
    regions, tracked, tools_cache = {}, {}, {}
    reasons: dict[str, int] = {}
    per_task: dict[str, int] = {}
    rows, key_states = [], {}
    for label, path, session, by_session in failed:
        task, sample = session['task'], session.get('sample', 0)
        if task not in regions:
            regions[task] = reference_regions(gold.get(task, ''))
        calls = by_session.get((task, sample), [])
        found: list[dict] = []
        if not regions[task]:
            reason = 'no changed place in an existing source file of the reference patch'
        elif per_task.get(task, 0) >= SESSIONS_PER_TASK:
            reason = f'task already has {SESSIONS_PER_TASK} sessions'
        else:
            if task not in tracked:
                tracked[task] = {p for p in snapshot_members(args.snapshots, task) if is_source(p)}
            found, reason = session_states(calls, regions[task], tracked[task])
        reasons[reason] = reasons.get(reason, 0) + 1
        if not found:
            continue
        per_task[task] = per_task.get(task, 0) + 1
        for state in found:
            # The id says nothing: the file goes to the server, the run and what located the state stay in the key.
            state_id = f's{len(rows) + 1:04d}'
            tools = call_tools(label, path, task, state['call'], tools_cache)
            rows.append(state_row(state_id, task, sample, state['k'], calls, tools, append))
            key_states[state_id] = {'task': task, 'run': label, 'sample': sample, 'k': state['k'],
                                    'call': state['call'].get('call'), 'located': state['evidence']}

    write_states(args.out, key_path, rows, {
        'runs': args.labels,
        'rule': {'k_min': K_MIN, 'k_max': K_MAX, 'later': LATER, 'states_per_session': STATES_PER_SESSION,
                 'sessions_per_task': SESSIONS_PER_TASK, 'min_line': MIN_LINE, 'text_lines': TEXT_LINES},
        'tasks': resolved, 'states': key_states})

    tasks = sorted({r['task'] for r in rows})
    print(f'{len(failed)} failed sessions in {len(args.labels)} runs:')
    for reason, n in sorted(reasons.items(), key=lambda item: -item[1]):
        print(f'  {n:4d}  {reason}')
    print(f'{len(rows)} states from {sum(per_task.values())} sessions of {len(tasks)} tasks')
    print('runs that resolved the task  states  sessions  tasks')
    for n in sorted({resolved[t]['runs_resolved'] for t in tasks}):
        own = [s for s in key_states.values() if resolved[s['task']]['runs_resolved'] == n]
        print(f'{n:27d}  {len(own):6d}  {len({(s["run"], s["task"], s["sample"]) for s in own}):8d}  '
              f'{len({s["task"] for s in own}):5d}')
    by = {how: sum(s['located']['by'] == how for s in key_states.values()) for how in ('range', 'text')}
    tokens = [r['prompt_tokens'] for r in rows if r['prompt_tokens'] is not None]
    seconds = [r['seconds'] for r in rows if r['seconds'] is not None]
    print(f'located by range {by["range"]}, by text {by["text"]}; the recorded call asked for an edit tool in '
          f'{sum(any(n in EDIT_TOOLS for n in r["recorded_next"]) for r in rows)} states')
    print(f'median prompt tokens {statistics.median(tokens) if tokens else "-"}, largest '
          f'{max(tokens) if tokens else "-"}; median seconds into the session '
          f'{statistics.median(seconds) if seconds else "-"}; median k '
          f'{statistics.median(r["k"] for r in rows) if rows else "-"}')
    print(f'appended user message: {json.dumps(append) if append else "none"}')
    print(f'{args.out}: {args.out.stat().st_size} bytes; key, not for upload: {key_path}')
    return 0


def edit_slip(args: dict) -> str | None:
    """What an edit_file call lacks, or None. The usual cause: the model closed new_string with a backtick, so
    the text ',old_string:' and the rest ended up inside it or under a wrong name."""
    missing = [name for name in ('filepath', 'old_string') if not isinstance(args.get(name), str)]
    if missing:
        return 'no ' + ' and no '.join(missing)
    if isinstance(args.get('new_string'), str) and SLIP_END.search(args['new_string']):
        return 'new_string ends with a backtick and ,old_string:'
    return None


def first_edit_call(tool_calls: list[dict]) -> dict | None:
    """The arguments of the first edit_file call among recorded or sampled tool calls."""
    for call in tool_calls:
        function = call.get('function') or call
        if function.get('name') == 'edit_file':
            return arguments(function.get('arguments'))
    return None


def cmd_slips(args: argparse.Namespace) -> int:
    key_path = args.key or states_key_path(args.out)
    rows, key_states, tools_cache = [], {}, {}
    sessions_ran, kinds = 0, {}
    for label, path, sessions, by_session in load_runs(args.runs_dir, args.labels):
        for session in sessions:
            if session.get('skipped'):
                continue
            sessions_ran += 1
            task, sample = session['task'], session.get('sample', 0)
            calls = by_session.get((task, sample), [])
            for k, call in enumerate(calls):
                edit = first_edit_call((call.get('response_record') or {}).get('tool_calls') or [])
                slip = edit_slip(edit) if edit is not None else None
                if slip is None:
                    continue
                state_id = f'e{len(rows) + 1:04d}'
                rows.append(state_row(state_id, task, sample, k, calls,
                                      call_tools(label, path, task, call, tools_cache), None))
                key_states[state_id] = {'task': task, 'run': label, 'sample': sample, 'k': k,
                                        'call': call.get('call'), 'slip': slip}
                kinds[slip] = kinds.get(slip, 0) + 1
                break
    write_states(args.out, key_path, rows, {'runs': args.labels, 'tasks': {}, 'states': key_states})
    print(f'{sessions_ran} sessions in {len(args.labels)} runs; {len(rows)} have an edit_file call that slipped, '
          f'of {len({r["task"] for r in rows})} tasks; one state per session, its first such call')
    for kind, n in sorted(kinds.items(), key=lambda item: -item[1]):
        print(f'  {n:4d}  {kind}')
    per_run: dict[str, int] = {}
    for state in key_states.values():
        per_run[state['run']] = per_run.get(state['run'], 0) + 1
    print('per run: ' + (', '.join(f'{run} {n}' for run, n in per_run.items()) or '-'))
    tokens = [r['prompt_tokens'] for r in rows if r['prompt_tokens'] is not None]
    print(f'median k {statistics.median(r["k"] for r in rows) if rows else "-"}; median prompt tokens '
          f'{statistics.median(tokens) if tokens else "-"}, largest {max(tokens) if tokens else "-"}')
    print(f'{args.out}: {args.out.stat().st_size} bytes; key, not for upload: {key_path}')
    return 0


def exact_tier(content: str, old: str, new: str, multiple: bool):
    count = content.count(old)
    if count == 0:
        return None
    if count > 1 and not multiple:
        return None, f'exact match in {count} places'
    return content.replace(old, new), 'exact'


def indented(lines: list[str], indent: str) -> list[str]:
    base = min((len(line) - len(line.lstrip()) for line in lines if line.strip()), default=0)
    return ['' if not line.strip() else indent + line[base:] for line in lines]


def flexible_tier(content: str, old: str, new: str, multiple: bool):
    # str.splitlines, as the harness: it also splits at form feeds and the other line boundaries of Python.
    current, old_lines, new_lines = content.splitlines(keepends=True), old.splitlines(), new.splitlines()
    if not old_lines:
        return None
    matches: list[int] = []
    for strip in (str.rstrip, str.strip):
        wanted, i = [strip(line) for line in old_lines], 0
        while i <= len(current) - len(old_lines):
            if [strip(line) for line in current[i:i + len(old_lines)]] == wanted:
                matches.append(i)
                i += len(old_lines)
            else:
                i += 1
        if matches:
            break
    if not matches:
        return None
    if len(matches) > 1 and not multiple:
        return None, f'flexible match in {len(matches)} places'
    sep = '\r\n' if '\r\n' in content else '\n'
    old_indent = min((len(line) - len(line.lstrip()) for line in old_lines if line.strip()), default=0)
    new_indent = min((len(line) - len(line.lstrip()) for line in new_lines if line.strip()), default=0)
    for at in reversed(matches):
        if new == '':
            current[at:at + len(old_lines)] = []
            continue
        window = current[at:at + len(old_lines)]
        filled = [line for line in window if line.strip()]
        least = min(filled, key=lambda line: len(line) - len(line.lstrip())) if filled else current[at]
        indent = re.match(r'^([ \t]*)', least).group(1) + ' ' * max(0, new_indent - old_indent)
        text = sep.join(indented(new_lines, indent))
        last = window[-1]
        if last.endswith('\r\n'):
            text = text if text.endswith('\r\n') else text.rstrip('\r\n') + '\r\n'
        elif last.endswith('\n'):
            text = text if text.endswith('\n') else text + '\n'
        elif text.endswith(('\r\n', '\n')):
            text = text.rstrip('\r\n')
        current[at:at + len(old_lines)] = text.splitlines(keepends=True)
    return ''.join(current), 'flexible'


TOKEN = re.compile(r'==|!=|<=|>=|->|:=|\+=|-=|\*\*|//|[():\[\]{},><=+\-*/]|\w+|\S+')


def regex_tier(content: str, old: str, new: str, multiple: bool):
    tokens = TOKEN.findall(old)
    if not tokens:
        return None
    parts = []
    for i, token in enumerate(tokens):
        if i:
            parts.append(r'\s+' if re.fullmatch(r'\w+', tokens[i - 1]) and re.fullmatch(r'\w+', token) else r'\s*')
        parts.append(re.escape(token))
    pattern = f'^([ \t]*){"".join(parts)}[ \t]*(?=\\r?\\n|$)'
    try:
        matches = list(re.finditer(pattern, content, flags=re.MULTILINE))
    except re.error:
        return None
    if not matches:
        return None
    if len(matches) > 1 and not multiple:
        return None, f'regex match in {len(matches)} places'
    new_lines, sep = new.splitlines(), '\r\n' if '\r\n' in content else '\n'
    return re.sub(pattern, lambda m: sep.join(indented(new_lines, m.group(1) or '')), content,
                  count=0 if multiple else 1, flags=re.MULTILINE), 'regex'


JSON_ESCAPES = {'"': '"', '\\': '\\', '/': '/', 'b': '\b', 'f': '\f', 'n': '\n', 'r': '\r', 't': '\t'}


def unescaped(text: str, pattern: str, full: bool = False) -> str:
    def one(match: re.Match) -> str:
        seq = match.group(1)
        if seq.startswith('u'):
            return chr(int(seq[1:], 16))
        return JSON_ESCAPES.get(seq, seq) if full else seq
    return re.sub(pattern, one, text)


def unescape_forms(text: str) -> list[str]:
    inline, full = r'\\(u[0-9a-fA-F]{4}|["\\])', r'\\(u[0-9a-fA-F]{4}|["\\/bfnrt])'
    once, whole = unescaped(text, inline), unescaped(text, full, True)
    return [unescaped(text, r'(?<!\\)\\(u[0-9a-fA-F]{4})'), once, unescaped(once, inline), whole,
            unescaped(whole, full, True)]


def unescaped_tier(content: str, old: str, new: str, multiple: bool):
    if '\\' not in old:
        return None
    seen = {old}
    for old_form, new_form in zip(unescape_forms(old), unescape_forms(new)):
        if not old_form or old_form in seen:
            continue
        seen.add(old_form)
        if old_form == new_form:
            continue
        for tier in (exact_tier, flexible_tier):
            done = tier(content, old_form, new_form, multiple)
            if done is not None:
                return (done[0], 'unescaped') if done[0] is not None else done
    return None


def apply_edit(content: str, old: str, new: str, multiple: bool = False) -> tuple[str | None, str]:
    """The harness's edit_file on a file's text: the new text and the tier that matched, or None and why not."""
    if not old:
        return None, 'old_string is empty'
    if old == new:
        return None, 'old_string equals new_string'
    for tier in (exact_tier, flexible_tier, regex_tier, unescaped_tier):
        done = tier(content, old, new, multiple)
        if done is not None:
            return done
    return None, 'old_string not found'


def split_lines(text: str) -> list[str]:
    # At '\n' only: git counts lines so, and str.splitlines would cut at a form feed.
    parts = text.split('\n')
    return [part + '\n' for part in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def git_diff(path: str, old: str | None, new: str) -> str:
    """A patch git apply takes: OLD to NEW for one file, OLD None for a file that does not exist."""
    head = [f'diff --git a/{path} b/{path}\n']
    head += ['new file mode 100644\n', '--- /dev/null\n'] if old is None else [f'--- a/{path}\n']
    head.append(f'+++ b/{path}\n')
    body = []
    for line in list(difflib.unified_diff(split_lines(old or ''), split_lines(new)))[2:]:
        body.append(line if line.endswith('\n') else line + '\n\\ No newline at end of file\n')
    return ''.join(head + body)


class Snapshots:
    """Files of the pre-fix snapshots, read from the archives into memory; nothing is unpacked or run."""

    def __init__(self, folder: Path):
        self.folder, self.members, self.texts, self.lossy = folder, {}, {}, set()

    def read(self, task: str, path: str) -> str | None:
        """The file's text as the harness's edit_file reads it (bytes that are not UTF-8 become U+FFFD), or None
        when the snapshot has no such file."""
        if task not in self.members:
            self.members[task] = snapshot_members(self.folder, task)
        if (task, path) not in self.texts:
            member, text = self.members[task].get(path), None
            if member is not None:
                with tarfile.open(self.folder / f'{task}.tgz') as tar:
                    data = tar.extractfile(member).read()
                text = data.decode('utf-8', errors='replace')
                if text.encode('utf-8') != data:
                    self.lossy.add((task, path))
            self.texts[(task, path)] = text
        return self.texts[(task, path)]


def sample_patch(task: str, message: dict, snapshots: Snapshots, finish_reason: str | None = None
                 ) -> tuple[str | None, str, bool]:
    """The patch of a sampled next step, or None and why not; and whether it asked for an edit of a source file."""
    calls = message.get('tool_calls') or []
    if not calls:
        cut = finish_reason == 'length'
        return None, 'cut at the length limit before a tool call' if cut else 'no tool call', False
    function = calls[0].get('function') or {}
    name, args = function.get('name'), arguments(function.get('arguments'))
    if name not in EDIT_TOOLS:
        return None, 'another tool first', False
    path = workspace_path(args.get('filepath'))
    if path is None or not is_source(path) or re.search(r'\s', path):
        return None, 'not a non-test Python source file', False
    old = snapshots.read(task, path)
    if name == 'edit_file':
        old_string, new_string, multiple = args.get('old_string'), args.get('new_string'), args.get('allow_multiple')
        if not isinstance(old_string, str) or not isinstance(new_string, str):
            return None, 'edit_file without old_string or new_string', True
        if not old:
            return None, 'the file is empty' if old == '' else 'the file is not in the snapshot', True
        multiple = multiple.strip().lower() in ('true', '1', 'yes') if isinstance(multiple, str) else bool(multiple)
        new, how = apply_edit(old, old_string, new_string, multiple)
        if new is None:
            return None, how, True
    else:
        new = args.get('content')
        if not isinstance(new, str):
            return None, 'write_file without content', True
    if new == (old or ''):
        return None, 'the edit changes nothing', True
    diff = git_diff(path, old, new)
    if (task, path) in snapshots.lossy and '\ufffd' in diff:
        # The harness writes U+FFFD back for such bytes; a patch cannot name the bytes it would replace.
        return None, 'the file is not UTF-8 at the edit', True
    return diff, 'applies', True


def read_jsonl(path: Path) -> tuple[list[dict], int]:
    """The rows of a JSON lines file and the number of lines that are no JSON object, such as a line cut by a
    stop in the middle of a write."""
    rows, bad = [], 0
    try:
        lines = path.read_text(errors='replace').splitlines()
    except OSError as exc:
        raise SystemExit(f'{path}: {exc}')
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        if isinstance(row, dict):
            rows.append(row)
        else:
            bad += 1
    return rows, bad


def read_samples(path: Path) -> tuple[dict[tuple, dict], int]:
    """The answer of each state and sample (its row: message, finish_reason, temperature), and the unreadable
    lines. The last line that has a message counts, so a retried request replaces its failed line."""
    rows, bad = read_jsonl(path)
    return {(row.get('state'), row.get('sample')): row for row in rows if isinstance(row.get('message'), dict)}, bad


def cmd_patches(args: argparse.Namespace) -> int:
    out = args.out
    key_path = args.key or rs.default_key(out)
    ids = [row.get('id') for row in read_jsonl(args.states)[0]]
    if not ids:
        raise SystemExit(f'--states {args.states}: no state')
    states_key = rs.read_key(args.states_key or states_key_path(args.states), 'branch-states')
    info = states_key['states']
    missing = [i for i in ids if i not in info]
    if missing:
        raise SystemExit(f'the states key does not hold {", ".join(map(str, missing[:5]))}: it is the key of '
                         'another states file')
    samples, bad = read_samples(args.samples)
    unknown = sorted({str(state) for state, _ in samples if state not in info})
    if unknown:
        raise SystemExit(f'--samples {args.samples}: states that --states does not hold: {", ".join(unknown[:5])}')
    snapshots = Snapshots(args.snapshots)
    per_task: dict[str, dict[str, dict]] = {}
    key_states, reasons = {}, {}
    for state_id in ids:
        state = info[state_id]
        task = state['task']
        own = sorted(i for s, i in samples if s == state_id)
        row = {'task': task, 'name': f'{state["run"]}.{task}.s{state["sample"]}.k{state["k"]}', 'samples': len(own),
               'length': 0, 'edits_asked': 0, 'applied': 0, 'patches': []}
        for i in own:
            answer = samples[(state_id, i)]
            row['length'] += answer.get('finish_reason') == 'length'
            diff, reason, asked = sample_patch(task, answer['message'], snapshots, answer.get('finish_reason'))
            row['edits_asked'] += asked
            reasons[reason] = reasons.get(reason, 0) + 1
            if diff is None:
                continue
            row['applied'] += 1
            task_patches = per_task.setdefault(task, {})
            patch = task_patches.setdefault(diff, {'sample': len(task_patches), 'from': {}})
            patch['from'].setdefault(state_id, []).append(i)
            if patch['sample'] not in row['patches']:
                row['patches'].append(patch['sample'])
        key_states[state_id] = row

    rs.prepare_out(out, key_path)
    lists = rs.sample_lists({task: len(p) for task, p in per_task.items()}, args.max_lists)
    entries, repeats = [], 0
    for level, tasks in lists.items():
        for task in tasks:
            own = sorted(per_task[task].items(), key=lambda item: item[1]['sample'])
            for n in range(level):
                diff, patch = own[n % len(own)]
                data = diff.encode('utf-8')
                (out / f'{task}.s{n}.patch').write_bytes(data)
                entry = {'task': task, 'sample': n, 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data),
                         'repeat_of': None if n < len(own) else patch['sample'],
                         'from': [] if n >= len(own) else
                         [{'state': s, 'samples': idx} for s, idx in patch['from'].items()]}
                repeats += entry['repeat_of'] is not None
                entries.append(entry)
    written = rs.write_lists(out, lists)
    key_path.write_text(json.dumps({
        'kind': 'branch-test', 'states_file': str(args.states.resolve()), 'samples_file': str(args.samples.resolve()),
        'start_dir': str(out.resolve()), 'lists': written, 'tasks': states_key['tasks'], 'states': key_states,
        'patches': entries}, indent=1) + '\n')

    sampled = [r for r in key_states.values() if r['samples']]
    per_state = [len(r['patches']) for r in sampled]
    print(f'{len(ids)} states, {len(sampled)} with samples, {len(ids) - len(sampled)} not sampled; '
          f'{sum(r["samples"] for r in sampled)} samples; {bad} lines of the samples file are not readable')
    print(f'answers at the length limit: {sum(r["length"] for r in sampled)}, '
          f'{reasons.get("cut at the length limit before a tool call", 0)} of them without a tool call')
    print(f'edits asked (first tool call edit_file or write_file on a non-test Python source file): '
          f'{sum(r["edits_asked"] for r in sampled)}')
    print(f'edits that apply: {sum(r["applied"] for r in sampled)}')
    for reason, n in sorted(reasons.items(), key=lambda item: -item[1]):
        print(f'  {n:5d}  {reason}')
    print(f'distinct patches per sampled state: {sum(per_state)} in all, median '
          f'{statistics.median(per_state) if per_state else "-"}, largest {max(per_state, default="-")}; states '
          f'with a patch: {sum(n > 0 for n in per_state)}')
    print(f'distinct patches per task (the files written): {len(entries) - repeats} of {len(per_task)} tasks, and '
          f'{repeats} repeats that fill a list')
    for name, n in written.items():
        level = name[len('tasks.samples'):-len('.txt')]
        print(f'{out / name}: {n} tasks, run with --samples {level} ({n * int(level)} sessions)')
    print(f'start patches in {out}; key, not for upload: {key_path}')
    return 0


def share(part: int, whole: int) -> str:
    return f'{part} of {whole} ({100 * part / whole:.1f}%)' if whole else f'{part} of 0'


def branch_reading(key: dict, runs_dir: Path, specs: list[str]) -> dict:
    """Per sampled state and per sample whether its patch verified, with the resolved count of its task. A state
    without a sample is in no figure: it was not asked."""
    paired, unknown = rs.pair_sessions(key['patches'], runs_dir, specs)
    first, doubles = rs.first_sessions(paired)
    verdicts = {place: None if session.get('skipped') else bool(session.get('resolved'))
                for place, (_, session, _) in first.items()}
    firsts = [e for e in key['patches'] if e['repeat_of'] is None]
    repeats = [(verdicts.get((e['task'], e['sample'])), verdicts.get((e['task'], e['repeat_of'])))
               for e in key['patches'] if e['repeat_of'] is not None]
    states = {}
    for state_id, row in key['states'].items():
        if row['samples']:
            states[state_id] = {**row, 'resolved_runs': (key['tasks'].get(row['task']) or {}).get('runs_resolved'),
                                'verified_patches': 0, 'verified_samples': 0}
    for entry in firsts:
        if verdicts.get((entry['task'], entry['sample'])):
            for source in entry['from']:
                states[source['state']]['verified_patches'] += 1
                states[source['state']]['verified_samples'] += len(source['samples'])
    return {'states': states, 'unknown': unknown, 'doubles': doubles,
            'not_sampled': len(key['states']) - len(states),
            'verified': sum(verdicts.get((e['task'], e['sample'])) is True for e in firsts),
            'failed': sum(verdicts.get((e['task'], e['sample'])) is False for e in firsts),
            'skipped': sum((e['task'], e['sample']) in verdicts and verdicts[(e['task'], e['sample'])] is None
                           for e in firsts),
            'no_session': sum((e['task'], e['sample']) not in verdicts for e in firsts), 'patches': len(firsts),
            'repeats': len(repeats), 'repeats_agree': sum(a is not None and a == b for a, b in repeats)}


def cmd_report(args: argparse.Namespace) -> int:
    key = rs.read_key(args.key, 'branch-test')
    r = branch_reading(key, args.runs_dir, args.verify)
    states = r['states']
    width = max([len(f'{i} {s["name"]}') for i, s in states.items()] + [5])
    print(f'{"state":{width}s}  samples  cut  asked  apply  patches  verified  any')
    for state_id, s in states.items():
        print(f'{state_id + " " + s["name"]:{width}s}  {s["samples"]:7d}  {s["length"]:3d}  {s["edits_asked"]:5d}  '
              f'{s["applied"]:5d}  {len(s["patches"]):7d}  {s["verified_patches"]:8d}  '
              f'{"yes" if s["verified_patches"] else "no"}')
    samples = sum(s['samples'] for s in states.values())
    print(f'\n{len(states)} states with samples; {r["not_sampled"]} states of the key were not sampled and are in '
          f'no figure')
    print(f'samples: {samples}, {sum(s["length"] for s in states.values())} at the length limit, '
          f'{sum(s["edits_asked"] for s in states.values())} asked for an edit of a source file, '
          f'{sum(s["applied"] for s in states.values())} apply')
    print(f'patches: {r["verified"]} verified, {r["failed"]} failed, {r["skipped"]} skipped by the kernel, '
          f'{r["no_session"]} without a session, of {r["patches"]}; repeats that agree with their first run: '
          f'{r["repeats_agree"]} of {r["repeats"]}')
    for line in r['doubles']:
        print(f'  WARNING, more than one verify-only session: {line}')
    for line in r['unknown']:
        print(f'  no key entry: {line}')
    groups = sorted({s['resolved_runs'] for s in states.values()}, key=lambda n: (n is None, n))
    print('\nruns that resolved the task  states  with a verifying sample  their tasks  samples  verifying samples')
    for n in [*groups, 'all']:
        own = [s for s in states.values() if n == 'all' or s['resolved_runs'] == n]
        good = [s for s in own if s['verified_patches']]
        print(f'{str(n):>27s}  {len(own):6d}  {share(len(good), len(own)):>23s}  '
              f'{len({s["task"] for s in good}):11d}  {sum(s["samples"] for s in own):7d}  '
              f'{share(sum(s["verified_samples"] for s in own), sum(s["samples"] for s in own)):>17s}')
    return 0


def cmd_slip_report(args: argparse.Namespace) -> int:
    groups: dict[str, dict] = {}
    for path in args.samples:
        answers, bad = read_samples(path)
        print(f'{path}: {len(answers)} answers, {bad} lines not readable')
        for answer in answers.values():
            temperature = answer.get('temperature')
            name = f'{temperature:g}' if isinstance(temperature, (int, float)) else 'not recorded'
            row = groups.setdefault(name, {'samples': 0, 'length': 0, 'edits': 0, 'well': 0, 'slips': 0})
            row['samples'] += 1
            row['length'] += answer.get('finish_reason') == 'length'
            edit = first_edit_call(answer['message'].get('tool_calls') or [])
            if edit is None:
                continue
            row['edits'] += 1
            slip = edit_slip(edit)
            row['slips'] += slip is not None
            row['well'] += slip is None and isinstance(edit.get('new_string'), str)
    print(f'{"temperature":>11s}  {"samples":>8s}  {"at the limit":>12s}  {"asked edit_file":>15s}  '
          f'{"well formed":>18s}  {"repeat the slip":>18s}  other')
    for name, row in sorted(groups.items()):
        other = row['edits'] - row['well'] - row['slips']
        print(f'{name:>11s}  {row["samples"]:8d}  {row["length"]:12d}  {row["edits"]:15d}  '
              f'{share(row["well"], row["edits"]):>18s}  {share(row["slips"], row["edits"]):>18s}  {other:5d}')
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('states', help='write the states file and its key')
    s.add_argument('labels', nargs='+', help='recorded runs, LABEL or LABEL:ARM')
    s.add_argument('--out', type=Path, required=True, help='the states file, JSON lines')
    s.add_argument('--key', type=Path, help=f'key file (default OUT without its suffix plus {rs.KEY_SUFFIX})')
    s.add_argument('--append-text', default=DEFAULT_APPEND, help='text of the user message put after the request')
    s.add_argument('--no-append', action='store_true', help='replay the recorded request as it is')
    s.add_argument('--gold', type=Path, default=TRAIN / 'gold.jsonl', help='reference patches, for the choice only')
    s.add_argument('--snapshots', type=Path, default=TRAIN / 'snapshots')
    s.add_argument('--runs-dir', type=Path, default=RUNS_DIR)
    s.set_defaults(fn=cmd_states)
    p = sub.add_parser('patches', help='turn sampled edits into start patches, task lists and a key')
    p.add_argument('--states', type=Path, required=True)
    p.add_argument('--samples', type=Path, required=True, help='the file tools/rent/branch_sample.py wrote')
    p.add_argument('--out', type=Path, required=True, help='new folder for --start-patches')
    p.add_argument('--key', type=Path, help=f'key file outside --out (default OUT{rs.KEY_SUFFIX})')
    p.add_argument('--states-key', type=Path, help='the key that states wrote (default: next to --states)')
    p.add_argument('--max-lists', type=int, default=4, help='most task lists, each one verify-only run')
    p.add_argument('--snapshots', type=Path, default=TRAIN / 'snapshots')
    p.set_defaults(fn=cmd_patches)
    r = sub.add_parser('report', help='read verify-only runs of the start patches against the key')
    r.add_argument('--key', type=Path, required=True)
    r.add_argument('--verify', nargs='+', required=True, metavar='LABEL', help='pulled verify-only runs')
    r.add_argument('--runs-dir', type=Path, default=RUNS_DIR)
    r.set_defaults(fn=cmd_report)
    e = sub.add_parser('slips', help='write a states file of the first slipped edit_file call of each session')
    e.add_argument('labels', nargs='+', help='recorded runs, LABEL or LABEL:ARM')
    e.add_argument('--out', type=Path, required=True, help='the states file, JSON lines')
    e.add_argument('--key', type=Path, help=f'key file (default OUT without its suffix plus {rs.KEY_SUFFIX})')
    e.add_argument('--runs-dir', type=Path, default=RUNS_DIR)
    e.set_defaults(fn=cmd_slips)
    q = sub.add_parser('slip-report', help='count the slips in samples of a slips file, per temperature')
    q.add_argument('--samples', type=Path, nargs='+', required=True, help='files tools/rent/branch_sample.py wrote')
    q.set_defaults(fn=cmd_slip_report)
    args = ap.parse_args(argv)
    if args.cmd == 'patches' and args.max_lists < 1:
        ap.error('--max-lists must be at least 1')
    return args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
