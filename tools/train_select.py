"""Turn teacher runs into a training file under the filters of gate G2.

  train_select.py build --run DIR --arm NAME [--run DIR --arm NAME ...] [--served DIR ...] --set NAME --template T \\
      --tokenizer TOK --budget-tokens B [--thoughts keep|drop] [--max-thought 2048] [--max-calls 40] \\
      [--max-window 32768] [--per-task 2] [--per-repo 16] [--heldout-share 0.05] [--seed 0] \\
      [--entry-request REQUEST_JSON] [--beside-text refuse|strip]
      [--self-distill [--bench-val FILE] [--targets full|actions|both]]
  train_select.py pair --a TRAIN.jsonl --b TRAIN_B.jsonl --tokenizer TOK

DIR is a pulled teacher run (results/teacher/<label>, whose arms lie under output/, or that output folder itself):
run_meta.json, and per arm calls.jsonl, sessions.jsonl, tools/<sha256>.json and results/s<sample>/task_results.jsonl.
Each session that ran is rendered with the served template and tokenizer (tools/train_render.py) and dropped for
the first reason of REASONS that holds, so each count is what that filter removes: not verified by the harness, a
network command, a repository or base commit of the session that is not its pool row's, the clauses of
tools/train_exclude.py on the pool row and the tool argument paths, an irregular session (a RenderError or template
error, a call whose arguments are not a JSON object of the declared parameters, or a call the kernel answered but
listed in unrecorded.jsonl), control text in what the model wrote, more agent calls than --max-calls, a thought
within THOUGHT_MARGIN tokens of --max-thought or above it (a thought cut at the thinking budget ends with a channel
close the model did not choose), labelled tokens above --budget-tokens, a window above --max-window tokens. The
rest is capped, shortest first, at --per-task sessions per task and --per-repo per repository, and whole
repositories go to the held-out file by a seeded hash. Text beside a tool call makes a session irregular; with
--beside-text strip it is removed from every answer and history before the render and is not read for control text,
and the counts of what was removed go to the record. Commands and tool paths are read from the responses and from
every assistant tool call in the rebuilt request histories, so the filters see each call a window can hold.

Writes <data-dir>/<set>/train.jsonl and heldout.jsonl (window records: token ids and labelled token ranges),
rows.jsonl (what train_exclude.py check reads), and <record-dir>/<set>.provenance.jsonl and <set>.select.json. It
refuses to write when the exclusion check blocks a row of rows.jsonl. With --entry-request (a saved first request of
the entry the adapter is for) it refuses when a session's system text or tool declarations differ from it, or when
the entry's thinking mode is not the one the windows are rendered with (--thoughts keep is thinking on). It refuses
a session id read twice. The frame is the system text without the task statement under its issue heading.

--served DIR reads the one served-<id> arm of a served run (tools/kaggle_teacher.py run --served-*). --self-distill
is for the base model's own resolved sessions (.docs/sdd/2026-11-17-selfdistill/plan.md): it needs
--entry-request, refuses to build when any session read is in a project of --bench-val (results/bench/bench-val.txt),
and drops a resolved session of another frame as 'frame' instead of refusing, and one whose agent calls were sent
with other sampling settings than the entry's first request (SAMPLING_KEYS) as 'sampling'. A call that matches a
rule of
SKIP_RULES stays in its window as context without loss (skip_calls), so text answers no longer make a session
irregular. On top of the filters above it drops a session with a thought cut at the budget that call was sent with,
a looped thought, or more than one edit the tool rejected. The caps then take sessions that called submit_patch
first, then the fastest, and count renamed projects as one (tools/bench_lists.py), as does the held-out split. The
build prints, per rule, the sessions and calls it kept as context in the written sessions.

--targets says which tokens of a trained call carry loss (the A/B of .docs/sdd/2026-11-17-selfdistill/plan.md, revised
2026-11-17): full, the whole answer, thought and call (the default, as before); actions, the call only, its thought
and the thought's markers kept as context; both, one selection written twice, A (full) as train.jsonl and
heldout.jsonl and B (actions) as train_b.jsonl and heldout_b.jsonl beside them, then checked by pair.

pair: proves that two window files are the same windows with other labels: the same rows in the same order with
equal input ids, B's labels are A's less the tokens of thoughts (a channel open marker through its close marker,
both included), no thought token is labelled in B, and every source-edit call labelled in A is labelled in B. It
prints the labelled-token counts of each and ends with 'pair: PASS' (exit 0) or 'pair: FAIL' (exit 1).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import jinja2

import bench_lists as bl
import devset_kernel as dk
import kaggle_teacher as kt
import train_exclude as te
import train_render as tr

REPO_ROOT = Path(__file__).resolve().parent.parent
POOL = REPO_ROOT / 'data' / 'train' / 'pool.jsonl'
MANIFEST = REPO_ROOT / 'data' / 'train' / 'manifest.json'
RECORD_DIR = REPO_ROOT / 'data' / 'train'
DATA_DIR = Path('/home/kreng/data/train')
BENCH_VAL = REPO_ROOT / 'results' / 'bench' / 'bench-val.txt'
SOURCE_DATASET = 'whitecircle/swe-rebench-v2-clean-python-tasks'
SET_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*')
REASONS = ('not-verified', 'frame', 'sampling', 'network', 'source-mismatch', 'no-repo', 'repo', 'project', 'commit',
           'pull', 'gold-equal', 'patch-package', 'licence', 'patch-size', 'package-path', 'irregular', 'control-text',
           'calls', 'thought', 'looped', 'rejected-edits', 'budget', 'window')
# The per-call rules of --self-distill, in the order that names a call matched by more than one.
SKIP_RULES = ('malformed', 'markup-answer', 'text-answer', 'typed-escape', 'rejected-edit', 'after-last-edit')
# Our token count of a thought cut at the budget can fall a few tokens short of the budget itself.
THOUGHT_MARGIN = 16
EPOCHS = 2
EDIT_TOOLS = ('edit_file', 'write_file')
SUBMIT_TOOL = 'submit_patch'
# Programs whose run after the fix is a check of it, not more reading.
CHECK_PROGRAMS = re.compile(r'(python[0-9.]*|pytest|py\.test|tox|nox)')
COMMAND_SEPARATORS = re.compile(r'&&|\|\||[;|\n]')
# The system text holds the task statement under this heading, and the agent framework appends its own line after.
ISSUE_HEADING = '\n# Issue\n'
AGENT_LINE = '\n\nYou are an agent.'
MAX_REJECTED_EDITS = 1
# The sampling settings an agent call must share with the entry's first request; extra_body keys are named with the
# prefix. A session sampled hotter, at another thinking budget or with another output limit is not the entry's own.
SAMPLING_KEYS = ('temperature', 'top_p', 'top_k', 'max_tokens', 'max_completion_tokens')
SAMPLING_EXTRA_KEYS = ('top_k', 'thinking_token_budget')
B_FILES = {'train.jsonl': 'train_b.jsonl', 'heldout.jsonl': 'heldout_b.jsonl'}


def harness_verdicts(arm_dir: Path) -> dict[tuple, bool]:
    verdicts = {}
    for path in sorted((arm_dir / 'results').glob('s*/task_results.jsonl')):
        sample = int(path.parent.name[1:])
        for row in kt.read_rows(path):
            verdicts[(row.get('instance_id'), sample)] = row.get('resolved') is True
    return verdicts


def unrecorded_counts(arm_dir: Path) -> Counter:
    """Calls per (task, sample) the kernel answered but could not record; later histories still hold them."""
    return Counter((row.get('task'), row.get('sample', 0)) for row in kt.read_rows(arm_dir / 'unrecorded.jsonl'))


def load_sessions(run: Path, arm: str) -> list[dict]:
    """The sessions of one arm that ran, each with its call rows, its rendered session and the harness verdict."""
    root = run / 'output' if (run / 'output').is_dir() else run
    try:
        meta = json.loads((root / 'run_meta.json').read_text())
        arms = meta['run_cfg']['arms']
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(f'{run}: no readable run_meta.json with run_cfg.arms: {e!r}')
    cfg = next((a for a in arms if a.get('name') == arm), None)
    if cfg is None:
        raise SystemExit(f'{run}: no arm {arm}; arms: {", ".join(a.get("name", "?") for a in arms)}')
    arm_dir = root / arm
    by_session: dict[tuple, list[dict]] = {}
    for call in kt.session_requests(kt.read_rows(arm_dir / 'calls.jsonl')):
        by_session.setdefault((call.get('task'), call.get('sample', 0)), []).append(call)
    tools = {path.stem: json.loads(path.read_text()) for path in sorted((arm_dir / 'tools').glob('*.json'))}
    verdicts = harness_verdicts(arm_dir)
    unrecorded = unrecorded_counts(arm_dir)
    sessions = []
    for row in kt.read_rows(arm_dir / 'sessions.jsonl'):
        if row.get('skipped'):
            continue
        key = (row['task'], row.get('sample', 0))
        calls = by_session.get(key, [])
        sessions.append({'id': f'{meta["label"]}/{arm}/{key[0]}/s{key[1]}', 'task': key[0], 'sample': key[1],
                         'repo': row.get('repo'), 'base_commit': row.get('base_commit'),
                         'resolved': verdicts.get(key) is True, 'label': meta['label'], 'arm': arm,
                         'model': cfg.get('model'), 'provider': cfg.get('provider'), 'calls': calls,
                         'unrecorded': unrecorded[key], 'session': tr.from_teacher_calls(calls, tools),
                         'seconds': row.get('seconds'), 'install_seconds': row.get('install_seconds')})
    return sessions


def served_arm(run: Path) -> str:
    """The one arm of a served run (tools/kaggle_teacher.py names it served-<model id>)."""
    root = run / 'output' if (run / 'output').is_dir() else run
    try:
        names = [a.get('name') for a in json.loads((root / 'run_meta.json').read_text())['run_cfg']['arms']]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(f'{run}: no readable run_meta.json with run_cfg.arms: {e!r}')
    served = [n for n in names if isinstance(n, str) and n.startswith('served-')]
    if len(served) != 1:
        raise SystemExit(f'{run}: no served arm, or more than one: {names}')
    return served[0]


def project_of(repo: str | None) -> str:
    """The project of a repository, with the renamed ones of tools/bench_lists.py counted as one."""
    return bl.family(repo or '')


def bench_val_projects(path: Path, pool: dict[str, dict]) -> set[str]:
    ids = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    missing = [i for i in ids if i not in pool]
    if not ids or missing:
        raise SystemExit(f'{path}: {"no task ids" if not ids else f"ids outside the pool: {missing[:3]}"}; '
                         'the projects to refuse are not known')
    return {project_of(pool[i]['repo']) for i in ids}


def written_texts(record: dict, thoughts: str = 'keep', beside: str = 'refuse') -> list[str]:
    """What the model wrote in one call and a window renders; arguments also decoded, since JSON may escape a
    control character. With BESIDE strip the text beside a tool call is neither rendered nor trained."""
    texts = [] if beside == 'strip' and record.get('tool_calls') else [record.get('content') or '']
    if thoughts == 'keep':
        texts.append(record.get('reasoning') or '')
    for call in record.get('tool_calls') or []:
        texts += [str(call.get('name')), str(call.get('arguments') or ''),
                  json.dumps(kt.tool_arguments(call), ensure_ascii=False)]
    return texts


def history_tool_calls(session: dict) -> list[dict]:
    """Every assistant tool call in the rebuilt request histories, as {name, arguments}, so a call that was answered
    but not recorded is read too."""
    found = []
    for call in session['calls']:
        for message in call.get('messages') or []:
            if message.get('role') != 'assistant':
                continue
            for tool_call in message.get('tool_calls') or []:
                function = tool_call.get('function') or {}
                raw = function.get('arguments')
                found.append({'name': function.get('name'),
                              'arguments': raw if isinstance(raw, str) or raw is None else json.dumps(raw)})
    return found


def beside_texts(session: dict) -> list[str]:
    """The non-blank text of each trained answer that also calls a tool, once per answer: what strip removes and
    refuse drops the session for."""
    records = [c['response_record'] for c in session['calls'] if c.get('kind', 'agent') == 'agent']
    return [r['content'] for r in records if r.get('finish_reason') != 'length' and r.get('tool_calls')
            and (r.get('content') or '').strip()]


def thought_budget(call: dict, default: int) -> int:
    """The thinking budget a call was sent with, else DEFAULT; a run's variant may have sent another one."""
    budget = ((call.get('params') or {}).get('extra_body') or {}).get('thinking_token_budget')
    return int(budget) if isinstance(budget, (int, float)) and not isinstance(budget, bool) else default


def looped(thought: str) -> bool:
    """The loop detector of the served-thought counts: at least 6 lines, and the second half repeats one line 3 or
    more times with at most half of its lines distinct."""
    lines = [line.strip() for line in thought.split('\n') if line.strip()]
    if len(lines) < 6:
        return False
    tail = Counter(lines[len(lines) // 2:])
    return tail.most_common(1)[0][1] >= 3 and len(tail) <= (len(lines) - len(lines) // 2) / 2


def agent_seconds(session: dict) -> float:
    """From the first model call's start to the last call's end: the session's own pace, without the install, the
    sandbox start or the harness's test run. The session row's seconds less its install when the calls carry no
    times."""
    spans = [(c['end_ts'] - c['latency_s'], c['end_ts']) for c in session['calls']
             if isinstance(c.get('end_ts'), (int, float)) and isinstance(c.get('latency_s'), (int, float))]
    if spans:
        return max(end for _, end in spans) - min(start for start, _ in spans)
    if isinstance(session.get('seconds'), (int, float)):
        return session['seconds'] - (session.get('install_seconds') or 0)
    return float('inf')


def session_facts(session: dict, windows: list[dict] | None, tokenizer, render_error: str | None = None,
                  thoughts: str = 'keep', beside: str = 'refuse', skip: dict | None = None,
                  max_thought: int = kt.THOUGHT_MAX) -> dict:
    """What the filters read of one session; the window fields stay None until the session is rendered. With SKIP
    (call index to rule) control text is read in the calls that are trained only."""
    agent = [(k, c) for k, c in enumerate(session['calls']) if c.get('kind', 'agent') == 'agent']
    records = [c['response_record'] for _, c in agent]
    trained = [c['response_record'] for k, c in agent if k not in (skip or {})]
    tool_calls = [c for r in records for c in r.get('tool_calls') or []] + history_tool_calls(session)
    arguments = [kt.tool_arguments(c) for c in tool_calls]
    count = lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids) if text else 0  # noqa: E731
    commands = [a['command'] for c, a in zip(tool_calls, arguments)
                if c.get('name') == 'run_command' and isinstance(a.get('command'), str)]
    paths = [value for a in arguments for key in kt.PATH_ARGUMENTS if isinstance(value := a.get(key), str)]
    lengths = [count(r.get('reasoning') or '') for r in records]
    facts = {
        'resolved': session['resolved'],
        'repo': session['repo'], 'base_commit': session['base_commit'],
        'agent_calls': len(records),
        'longest_thought': max(lengths, default=0),
        'cut_thoughts': sum(n >= thought_budget(c, max_thought) - THOUGHT_MARGIN for n, (_, c) in zip(lengths, agent)),
        'looped_thoughts': sum(looped(r.get('reasoning') or '') for r in records),
        'submitted': any(c.get('name') == SUBMIT_TOOL for r in records for c in r.get('tool_calls') or []),
        'agent_seconds': agent_seconds(session),
        # Each call reappears in every later history, so repeats are dropped.
        'commands': list(dict.fromkeys(commands)),
        'paths': list(dict.fromkeys(paths)),
        'control_text': any(s in text for r in trained for text in written_texts(r, thoughts, beside)
                            for s in tr.CONTROL_STRINGS),
        'render_error': render_error,
        'skipped': dict(Counter((skip or {}).values())),
        'rejected_edits': len(rejected_edit_calls(session['session'])),
        'windows': None, 'tokens': None, 'generated': None, 'longest_window': None,
    }
    if windows is not None:
        facts.update(windows=len(windows), tokens=sum(w['tokens'] for w in windows),
                     generated=sum(w['labelled'] for w in windows),
                     longest_window=max((w['tokens'] for w in windows), default=0))
    return facts


def declared_parameters(request: dict) -> dict[str, set]:
    return {t['function']['name']: set((t['function'].get('parameters') or {}).get('properties') or {})
            for t in request.get('tools') or [] if isinstance(t, dict) and 'function' in t}


def argument_problem(call: dict, declared: dict[str, set]) -> str | None:
    """Why a call's arguments are not a JSON object of its tool's declared parameters, or None."""
    name, raw = call['function']['name'], call['function'].get('arguments')
    try:
        values = json.loads(raw) if isinstance(raw, str) and raw else (raw or {})
    except ValueError:
        values = None
    if not isinstance(values, dict):
        return f'the arguments of {name} are not a JSON object'
    if name not in declared:
        return f'{name} is not a declared tool'
    unknown = sorted(set(values) - declared[name])
    return f'{name} has undeclared arguments {unknown}' if unknown else None


def trained_calls(session: tr.Session):
    """(index, request, response) of each call a window may train: agent calls not cut at the output limit."""
    for k, (request, response) in enumerate(zip(session.requests, session.responses)):
        kind = session.kinds[k] if k < len(session.kinds) else 'agent'
        if kind == 'agent' and response.get('finish_reason') != 'length':
            yield k, request, response


def check_arguments(session: tr.Session) -> None:
    """Raise RenderError for a call a window holds, trained or in the history of a trained request, whose arguments
    are not a JSON object of its tool's declared parameters."""
    for k, request, response in trained_calls(session):
        declared = declared_parameters(request)
        history = [c for m in request['messages'] if m.get('role') == 'assistant' for c in m.get('tool_calls') or []]
        for where, calls in ((f'call {k}', response['message'].get('tool_calls') or []),
                             (f'history of call {k}', history)):
            for call in calls:
                problem = argument_problem(call, declared)
                if problem:
                    raise tr.RenderError(f'{where}: {problem}')


def tool_results(session: tr.Session) -> dict[str, str]:
    """Tool results by tool call id, from every rebuilt history of the session."""
    found = {}
    for request in session.requests:
        for message in request['messages']:
            if message.get('role') == 'tool' and message.get('tool_call_id'):
                content = message.get('content')
                found[message['tool_call_id']] = content if isinstance(content, str) else json.dumps(content)
    return found


def is_rejected(result: str | None) -> bool:
    """A tool result that reports a failure: {"error": ...} or "status": "error"."""
    if not result:
        return False
    try:
        value = json.loads(result)
    except ValueError:
        return result.lstrip().startswith('{"error"') or '"status": "error"' in result
    return isinstance(value, dict) and ('error' in value or value.get('status') == 'error')


def call_arguments(call: dict) -> dict:
    return kt.tool_arguments({'arguments': call['function'].get('arguments')})


def rejected_edit_calls(session: tr.Session) -> set[int]:
    results = tool_results(session)
    return {k for k, _, response in trained_calls(session)
            for call in response['message'].get('tool_calls') or []
            if call['function']['name'] in EDIT_TOOLS and is_rejected(results.get(call.get('id')))}


def is_source_edit(call: dict) -> bool:
    path = str(call_arguments(call).get('filepath') or '')
    return (call['function']['name'] in EDIT_TOOLS and path.endswith('.py')
            and 'test' not in path.lower() and 'repro' not in path.lower())


def typed_escape(call: dict) -> bool:
    """An edit whose new text holds a typed \\" while the text it replaces has no backslash: the escape is the
    model's slip, not the file's."""
    args = call_arguments(call)
    new = str(args.get('new_string') or '') + str(args.get('content') or '')
    return call['function']['name'] in EDIT_TOOLS and '\\"' in new and '\\' not in str(args.get('old_string') or '')


def runs_a_check(call: dict) -> bool:
    """A run_command whose program, in any part of the command line, is Python or a test runner."""
    command = call_arguments(call).get('command')
    if call['function']['name'] != 'run_command' or not isinstance(command, str):
        return False
    for part in COMMAND_SEPARATORS.split(command):
        words = [w for w in part.split() if '=' not in w and w not in ('timeout', 'env', 'nice') and not
                 re.fullmatch(r'[0-9.]+[smh]?', w)]
        if words and CHECK_PROGRAMS.fullmatch(words[0].rsplit('/', 1)[-1]):
            return True
    return False


def skip_calls(session: dict) -> dict[int, str]:
    """The calls of a session that stay in their windows as context but carry no loss, each with the first rule of
    SKIP_RULES that holds: arguments that are not a JSON object of declared parameters, a text answer holding call
    markup, a text answer (the template drops its thought), an edit with typed escapes, an edit the tool rejected,
    and a call after the last source edit that is neither a Python or test run nor the first submit_patch."""
    rendered = session['session']
    rejected = rejected_edit_calls(rendered)
    calls = list(trained_calls(rendered))
    edits = [k for k, _, response in calls if k not in rejected
             and any(is_source_edit(c) for c in response['message'].get('tool_calls') or [])]
    last_edit = max(edits, default=None)
    skip, submitted = {}, False
    for k, request, response in calls:
        message = response['message']
        tool_calls = message.get('tool_calls') or []
        declared = declared_parameters(request)
        if any(argument_problem(c, declared) for c in tool_calls):
            skip[k] = 'malformed'
        elif not tool_calls and any(s in (message.get('content') or '') for s in tr.CONTROL_STRINGS):
            skip[k] = 'markup-answer'
        elif not tool_calls:
            skip[k] = 'text-answer'
        elif any(typed_escape(c) for c in tool_calls):
            skip[k] = 'typed-escape'
        elif k in rejected:
            skip[k] = 'rejected-edit'
        elif last_edit is not None and k > last_edit:
            first_submit = not submitted and any(c['function']['name'] == SUBMIT_TOOL for c in tool_calls)
            if not first_submit and not all(runs_a_check(c) for c in tool_calls):
                skip[k] = 'after-last-edit'
        if last_edit is not None and k > last_edit:
            submitted = submitted or any(c['function']['name'] == SUBMIT_TOOL for c in tool_calls)
    return skip


def render_windows(session: dict, template: str, thoughts: str, tokenizer, beside: str = 'refuse',
                   skip: dict | None = None, targets: str = 'full') -> list[dict]:
    """The window records of one session; raises RenderError when the session cannot be trained as it is. With
    SKIP (call index to rule) a malformed call stays as context, so the argument check is left to skip_calls."""
    if skip is None:
        check_arguments(session['session'])
    try:
        found = tr.windows(session['session'], template, thoughts, beside, skip=frozenset(skip or ()),
                           targets=targets)
    except json.JSONDecodeError as e:
        raise tr.RenderError(f'arguments in the history that are not JSON: {e}') from e
    except jinja2.TemplateError as e:
        raise tr.RenderError(f'the template refused the session: {e}') from e
    if not found:
        raise tr.RenderError('no call to train')
    return [tr.window_record(w, tokenizer, session=session['id'], window=i, repo=session['repo'])
            for i, w in enumerate(found)]


def source_reason(facts: dict, row: dict, blocks: te.Blocks) -> str | None:
    """The filters that need no render: the harness verdict, network commands, the session's own source against its
    pool row, and the exclusion rule."""
    if not facts['resolved']:
        return 'not-verified'
    if any(dk.uses_network(command) for command in facts['commands']):
        return 'network'
    if ((facts['repo'] or '').lower() != (row.get('repo') or '').lower()
            or facts['base_commit'] != row.get('base_commit')):
        return 'source-mismatch'
    return te.row_reason(row, blocks) or te.pool_reason(row) or te.paths_reason(facts['paths'], blocks)


def reject_reason(facts: dict, row: dict, blocks: te.Blocks, limits: dict) -> str | None:
    """The first reason of REASONS that drops the session, or None. limits max_thought None skips the thought filter."""
    reason = source_reason(facts, row, blocks)
    if reason is not None:
        return reason
    if facts['render_error'] is not None:
        return 'irregular'
    if facts['control_text']:
        return 'control-text'
    if facts['agent_calls'] > limits['max_calls']:
        return 'calls'
    if limits.get('own_budget'):
        # Each call against the budget it was sent with, so a variant's shorter budget is not missed.
        if facts['cut_thoughts']:
            return 'thought'
    elif limits['max_thought'] is not None and facts['longest_thought'] > limits['max_thought'] - THOUGHT_MARGIN:
        return 'thought'
    if limits.get('drop_looped') and facts['looped_thoughts']:
        return 'looped'
    if limits.get('max_rejected') is not None and facts['rejected_edits'] > limits['max_rejected']:
        return 'rejected-edits'
    if facts['generated'] > limits['budget_tokens']:
        return 'budget'
    if facts['longest_window'] > limits['max_window']:
        return 'window'
    return None


def shortest_first(entry: dict) -> tuple:
    return entry['facts']['generated'], entry['facts']['agent_calls'], entry['id']


def sd_order(entry: dict) -> tuple:
    """Sessions that called submit_patch first, then the fastest: the habit the retrain is for."""
    return not entry['facts']['submitted'], entry['facts']['agent_seconds'], entry['id']


def apply_caps(kept: list, per_task: int, per_repo: int, key=shortest_first, project=str.lower) -> list:
    """In the order of KEY (shortest generated part first, then fewer calls, then session id), at most per_task of a
    task and per_repo of a repository; PROJECT names the repository a cap counts."""
    out, tasks, repos = [], Counter(), Counter()
    for entry in sorted(kept, key=key):
        repo = project(entry['repo'])
        if tasks[entry['task']] < per_task and repos[repo] < per_repo:
            tasks[entry['task']] += 1
            repos[repo] += 1
            out.append(entry)
    return out


def split_heldout(kept: list, share: float, seed: int, project=str.lower) -> tuple[list, list]:
    """Whole repositories (as PROJECT names them; the lowercased name by default), in the order of a seeded hash of
    that name, each taken while it brings the held-out count closer to share of the sessions."""
    sizes = Counter(project(e['repo']) for e in kept)
    order = sorted(sizes, key=lambda repo: hashlib.sha256(f'{seed}:{repo}'.encode()).hexdigest())
    target, count, held = share * len(kept), 0, set()
    for repo in order:
        if count + sizes[repo] / 2 < target:
            held.add(repo)
            count += sizes[repo]
    return ([e for e in kept if project(e['repo']) not in held], [e for e in kept if project(e['repo']) in held])


def system_text(messages: list[dict]) -> str:
    parts = []
    for message in messages:
        if message.get('role') != 'system':
            continue
        content = message.get('content')
        if isinstance(content, list):
            content = ''.join(str(p.get('text', '')) for p in content if isinstance(p, dict))
        parts.append(content or '')
    return '\n'.join(parts)


def frame_text(text: str) -> str:
    """The system text without its task statement: the part up to the issue heading and the agent framework's
    line after the statement. A text without the heading is all frame."""
    if ISSUE_HEADING not in text:
        return text
    head_end = text.index(ISSUE_HEADING) + len(ISSUE_HEADING)
    tail_at = text.rfind(AGENT_LINE)
    return text[:head_end] + '<statement>' + (text[tail_at:] if tail_at >= head_end else '')


def declared_tools(tools: list | None) -> dict[str, str]:
    # Serialized in their own key order, because the template renders them in that order.
    return {t['function']['name']: json.dumps(t) for t in tools or [] if isinstance(t, dict) and 'function' in t}


def first_agent_request(session: dict) -> dict | None:
    rendered = session['session']
    return next((r for r, kind in zip(rendered.requests, rendered.kinds) if kind == 'agent'), None)


def same_frame(entry_request: dict, session: dict) -> list[str]:
    """Differences of the system text and the tool declarations between the entry's first request and the session's."""
    first = first_agent_request(session)
    if first is None:
        return ['the session has no agent request']
    diffs = []
    mine = frame_text(system_text(entry_request.get('messages') or []))
    theirs = frame_text(system_text(first['messages']))
    if mine != theirs:
        at = next((i for i, (a, b) in enumerate(zip(mine, theirs)) if a != b), min(len(mine), len(theirs)))
        diffs.append(f'system text differs at character {at}: entry {mine[at:at + 60]!r}, '
                     f'session {theirs[at:at + 60]!r}')
    entry_tools, session_tools = declared_tools(entry_request.get('tools')), declared_tools(first.get('tools'))
    for name in sorted(entry_tools.keys() | session_tools.keys()):
        if name not in session_tools:
            diffs.append(f'tool {name} is declared in the entry request only')
        elif name not in entry_tools:
            diffs.append(f'tool {name} is declared in the session only')
        elif entry_tools[name] != session_tools[name]:
            diffs.append(f'the declaration of tool {name} differs')
    if not diffs and list(entry_tools) != list(session_tools):
        diffs.append(f'the tools are declared in another order: entry {list(entry_tools)}, '
                     f'session {list(session_tools)}')
    return diffs


def sampling_of(params: dict | None) -> dict:
    params = params or {}
    extra = params.get('extra_body') or {}
    return {**{k: params.get(k) for k in SAMPLING_KEYS},
            **{f'extra_body.{k}': extra.get(k) for k in SAMPLING_EXTRA_KEYS}}


def sampling_differences(entry_request: dict, session: dict) -> list[str]:
    """The sampling settings in which any agent call of the session differs from the entry's first request."""
    want = sampling_of(entry_request.get('params'))
    found: dict[str, set] = {}
    for call in session['calls']:
        if call.get('kind', 'agent') != 'agent':
            continue
        for key, value in sampling_of(call.get('params')).items():
            if value != want[key]:
                found.setdefault(key, set()).add(json.dumps(value))
    return [f'{key} {", ".join(sorted(values))} where the entry sends {json.dumps(want[key])}'
            for key, values in found.items()]


def task_row(session: dict, pool: dict[str, dict]) -> dict:
    """The pool row of the session's task; a task outside the pool has no known licence, so the rule drops it."""
    if session['task'] in pool:
        return dict(pool[session['task']])
    return {'instance_id': session['task'], 'repo': session['repo'], 'base_commit': session['base_commit'],
            'license': None}


def check_reason(row: dict, blocks: te.Blocks) -> str | None:
    """What train_exclude.py check says of one line of rows.jsonl."""
    return te.row_reason(row, blocks) or te.pool_reason(row) or te.paths_reason(row.get('paths') or [], blocks)


def totals(entries: list) -> dict:
    return {'sessions': len(entries), 'repositories': len({e['repo'].lower() for e in entries}),
            'windows': sum(e['facts']['windows'] for e in entries),
            'tokens': sum(e['facts']['tokens'] for e in entries),
            'labelled': sum(e['facts']['generated'] for e in entries)}


def provenance(entry: dict, part: str, revision: str | None) -> dict:
    row, facts, session = entry['row'], entry['facts'], entry['session']
    return {'source_dataset': SOURCE_DATASET, 'source_revision': revision, 'row_id': row['instance_id'],
            'repo': row['repo'], 'license': row.get('license'), 'base_commit': row.get('base_commit'),
            'teacher_model': session['model'], 'teacher_provider': session['provider'],
            'run_label': session['label'], 'arm': session['arm'], 'session': entry['id'],
            'windows': facts['windows'], 'tokens': facts['tokens'], 'labelled': facts['generated'], 'set': part,
            'stripped_answers': len(entry['stripped'])}


def write_lines(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))


def sha256_file(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def thinking_refusal(entry_request: dict, entry_path: str, thoughts: str) -> bool:
    mode = lambda on: 'thinking on' if on else 'thinking off'  # noqa: E731
    entry_thinking = tr.thinking_of(entry_request.get('params'))
    if entry_thinking != (thoughts == 'keep'):
        print(f'{entry_path} runs with {mode(entry_thinking)}, but --thoughts {thoughts} renders the windows with '
              f'{mode(thoughts == "keep")}')
        print('refusing to build: the adapter would be trained on a frame it is not served with')
        return True
    return False


def frame_refusal(sessions: list[dict], entry_path: str, thoughts: str) -> bool:
    entry_request = json.loads(Path(entry_path).read_text())
    if thinking_refusal(entry_request, entry_path, thoughts):
        return True
    for session in sessions:
        if first_agent_request(session) is None:
            # Nothing of it is trained; the filters count it.
            continue
        diffs = same_frame(entry_request, session)
        if diffs:
            print(f'{session["id"]}: not the frame of {entry_path}')
            for diff in diffs:
                print(f'  {diff}')
            print('refusing to build: the adapter would be trained on a frame it is not served with')
            return True
    return False


def select(sessions: list[dict], pool: dict, blocks: te.Blocks, limits: dict, template: str, thoughts: str,
           tokenizer, beside: str = 'refuse', entry_request: dict | None = None,
           skipping: bool = False) -> tuple[list, Counter]:
    """The sessions that pass every filter, and the count per reason. With ENTRY_REQUEST a resolved session of
    another frame is dropped as 'frame', and one sampled under other settings as 'sampling'; with SKIPPING the calls
    of skip_calls stay untrained instead of making the session irregular. Each kept entry carries its skip map, so
    the same session can be rendered again with other targets."""
    kept, counts = [], Counter({reason: 0 for reason in REASONS})
    max_thought = limits['max_thought'] or kt.THOUGHT_MAX
    for session in sessions:
        row = task_row(session, pool)
        skip = skip_calls(session) if skipping else None
        options = {'thoughts': thoughts, 'beside': beside, 'skip': skip, 'max_thought': max_thought}
        facts = session_facts(session, None, tokenizer, **options)
        if facts['resolved'] and entry_request is not None and same_frame(entry_request, session):
            reason = 'frame'
        elif facts['resolved'] and entry_request is not None and sampling_differences(entry_request, session):
            reason = 'sampling'
        else:
            reason = source_reason(facts, row, blocks)
        windows = []
        if reason is None:
            # Rendering is the slow part, so it runs only for sessions the cheap filters keep.
            try:
                if session['unrecorded']:
                    # The rebuilt history may also have lost a turn, so the session is not what was served.
                    raise tr.RenderError(f'{session["unrecorded"]} calls answered but not recorded')
                windows = render_windows(session, template, thoughts, tokenizer, beside, skip)
                facts = session_facts(session, windows, tokenizer, **options)
            except tr.RenderError as e:
                facts = session_facts(session, [], tokenizer, render_error=str(e), **options)
            reason = reject_reason(facts, row, blocks, limits)
        if reason is not None:
            counts[reason] += 1
            continue
        # Under refuse a kept session has no such text, so the list is empty.
        kept.append({'id': session['id'], 'task': session['task'], 'repo': row['repo'], 'row': row,
                     'facts': facts, 'records': windows, 'session': session, 'stripped': beside_texts(session),
                     'skip': skip})
    return kept, counts


def bench_val_refusal(sessions: list[dict], path: Path, pool: dict) -> bool:
    """True, after printing them, when any session read is on a task of a bench-val project: that set is the
    reserved check, and an adapter that saw its projects could not be checked on it."""
    projects = bench_val_projects(path, pool)
    found = sorted({s['task'] for s in sessions if project_of(s['repo']) in projects})
    for task in found:
        print(f'{task} is in a project of {path}')
    if found:
        print(f'refusing to build: {len(found)} tasks of the reserved check set\'s projects were read')
    return bool(found)


def marker_regions(ids: list[int], opening: int, closing: int) -> list[tuple[int, int]]:
    """(start, end) token ranges from each OPENING id through its CLOSING id, both included; an opening that is
    never closed runs to the end."""
    regions, start = [], None
    for i, token in enumerate(ids):
        if token == opening and start is None:
            start = i
        elif token == closing and start is not None:
            regions.append((start, i + 1))
            start = None
    if start is not None:
        regions.append((start, len(ids)))
    return regions


def labelled_positions(spans) -> set[int]:
    return {i for a, b in spans for i in range(a, b)}


def pair_check(a_rows: list[dict], b_rows: list[dict], tokenizer) -> dict:
    """The proofs of pair (see the module text) over two window files, with the counts they rest on; 'problems'
    lists every failed proof, at most a few per kind."""
    marker = {name: tokenizer.token_to_id(name)
              for name in ('<|channel>', '<channel|>', '<|tool_call>', '<tool_call|>')}
    counts = Counter(a_labelled=0, b_labelled=0, a_thought=0, b_thought=0, a_edits=0, b_edits=0)
    problems: list[str] = []
    if len(a_rows) != len(b_rows):
        problems.append(f'A has {len(a_rows)} rows and B {len(b_rows)}')
    for i, (a, b) in enumerate(zip(a_rows, b_rows)):
        where = f'row {i + 1} ({a.get("session")} window {a.get("window")})'
        if (a.get('session'), a.get('window')) != (b.get('session'), b.get('window')):
            problems.append(f'{where}: B holds {b.get("session")} window {b.get("window")}')
            continue
        ids = a['input_ids']
        if ids != b['input_ids']:
            problems.append(f'{where}: the input ids differ')
            continue
        la, lb = labelled_positions(a['spans']), labelled_positions(b['spans'])
        thought = {j for s, e in marker_regions(ids, marker['<|channel>'], marker['<channel|>']) for j in range(s, e)}
        counts.update(a_labelled=len(la), b_labelled=len(lb), a_thought=len(la & thought),
                      b_thought=len(lb & thought))
        if lb & thought:
            problems.append(f'{where}: {len(lb & thought)} thought tokens are labelled in B')
        if lb - la:
            problems.append(f'{where}: {len(lb - la)} tokens are labelled in B and not in A')
        if (la - thought) - lb:
            problems.append(f'{where}: {len((la - thought) - lb)} tokens of A outside thoughts are not labelled in B')
        for start, end in marker_regions(ids, marker['<|tool_call>'], marker['<tool_call|>']):
            region = set(range(start, end))
            if not region <= la:
                continue
            text = tokenizer.decode(ids[start:end], skip_special_tokens=False)
            calls = tr.parse_raw_turn(text)['tool_calls']
            if not any(is_source_edit({'function': c}) for c in calls):
                continue
            counts['a_edits'] += 1
            if region <= lb:
                counts['b_edits'] += 1
            else:
                problems.append(f'{where}: the source edit at tokens {start} to {end} is labelled in A, not in B')
    return {'rows': min(len(a_rows), len(b_rows)), **counts, 'problems': problems}


def print_pair(name: str, result: dict) -> None:
    a, b = result['a_labelled'], result['b_labelled']
    print(f'pair {name}: {result["rows"]} rows side by side; labelled A {a}, B {b}; thought tokens labelled A '
          f'{result["a_thought"]} ({result["a_thought"] / a if a else 0:.1%} of A), B {result["b_thought"]}; source '
          f'edits labelled A {result["a_edits"]}, B {result["b_edits"]}')
    for problem in result['problems'][:10]:
        print(f'pair {name}: {problem}')


def cmd_pair(args: argparse.Namespace) -> int:
    tokenizer = tr.load_tokenizer(args.tokenizer)
    result = pair_check(te.read_jsonl(Path(args.a)), te.read_jsonl(Path(args.b)), tokenizer)
    print_pair(Path(args.a).name.removesuffix('.jsonl'), result)
    print('pair: FAIL' if result['problems'] else 'pair: PASS')
    return 1 if result['problems'] else 0


def skip_table(entries: list) -> dict:
    table = {}
    for rule in SKIP_RULES:
        calls = [e['facts']['skipped'].get(rule, 0) for e in entries]
        if any(calls):
            table[rule] = {'sessions': sum(1 for n in calls if n), 'calls': sum(calls)}
    return table


def cmd_build(args: argparse.Namespace) -> int:
    if len(args.run) != len(args.arm):
        raise SystemExit('give one --arm after each --run')
    sources = [*zip(args.run, args.arm), *((run, served_arm(Path(run))) for run in args.served)]
    if not sources:
        raise SystemExit('give at least one --run with its --arm, or a --served run')
    if args.self_distill and not args.entry_request:
        raise SystemExit('--self-distill needs --entry-request: only sessions of the entry\'s frame are its own')
    if args.targets != 'full' and not args.self_distill:
        raise SystemExit(f'--targets {args.targets} is for --self-distill only')
    if not SET_NAME.fullmatch(args.set):
        raise SystemExit(f'--set {args.set!r}: use letters, digits, dot, underscore, hyphen')
    template = Path(args.template).read_text()
    tokenizer = tr.load_tokenizer(args.tokenizer)
    pool = {row['instance_id']: row for row in te.read_jsonl(Path(args.pool))}
    blocks = te.load_blocks(te.read_packages())
    sessions = [s for run, arm in sources for s in load_sessions(Path(run), arm)]
    print(f'read {len(sessions)} sessions from ' + ', '.join(f'{run}:{arm}' for run, arm in sources))
    twice = sorted(i for i, n in Counter(s['id'] for s in sessions).items() if n > 1)
    if twice:
        for session_id in twice:
            print(f'session {session_id} is read more than once')
        print('refusing to build: a run is given twice, or once more as its output folder')
        return 1
    entry_request = None
    if args.self_distill:
        if bench_val_refusal(sessions, Path(args.bench_val), pool):
            return 1
        entry_request = json.loads(Path(args.entry_request).read_text())
        # Sessions of a variant's frame are dropped and counted, since served bench runs mix variants.
        if thinking_refusal(entry_request, args.entry_request, args.thoughts):
            return 1
    elif args.entry_request and frame_refusal(sessions, args.entry_request, args.thoughts):
        return 1
    limits = {'max_calls': args.max_calls, 'max_thought': args.max_thought if args.thoughts == 'keep' else None,
              'budget_tokens': args.budget_tokens, 'max_window': args.max_window}
    if args.self_distill:
        limits.update(own_budget=args.thoughts == 'keep', drop_looped=True, max_rejected=MAX_REJECTED_EDITS)
    kept, counts = select(sessions, pool, blocks, limits, template, args.thoughts, tokenizer, args.beside_text,
                          entry_request, skipping=args.self_distill)
    order = {'key': sd_order, 'project': project_of} if args.self_distill else {}
    capped = apply_caps(kept, args.per_task, args.per_repo, **order)
    train, heldout = split_heldout(capped, args.heldout_share, args.seed, **({'project': project_of}
                                                                            if args.self_distill else {}))
    parts = [(e, 'train') for e in train] + [(e, 'heldout') for e in heldout]
    rows = [{**{k: e['row'].get(k) for k in te.POOL_FIELDS}, 'paths': e['facts']['paths']} for e, _ in parts]
    for reason in REASONS:
        print(f'{reason} {counts[reason]}')
    print(f'caps removed {len(kept) - len(capped)} (at most {args.per_task} per task, {args.per_repo} per repository)')
    skipped = skip_table(capped)
    if args.self_distill:
        print(f'calls kept as context without loss in the {len(capped)} sessions after the caps: rule, sessions, calls')
        for rule in SKIP_RULES:
            row = skipped.get(rule, {'sessions': 0, 'calls': 0})
            print(f'{rule} {row["sessions"]} {row["calls"]}')
    stripped = {'sessions': sum(1 for e in capped if e['stripped']),
                'answers': sum(len(e['stripped']) for e in capped),
                'characters': sum(len(text) for e in capped for text in e['stripped'])}
    if args.beside_text == 'strip':
        print(f'stripped {stripped["answers"]} answers ({stripped["characters"]} characters) in '
              f'{stripped["sessions"]} kept sessions')
    blocked = [(row['instance_id'], reason) for row in rows if (reason := check_reason(row, blocks))]
    if blocked:
        for instance_id, reason in blocked:
            print(f'blocked {instance_id}: {reason}')
        print(f'refusing to write: the exclusion check blocks {len(blocked)} rows of rows.jsonl')
        return 1
    revision = json.loads(MANIFEST.read_text()).get('upstream', {}).get('revision')
    out = Path(args.data_dir) / args.set
    record_dir = Path(args.record_dir)
    # The selection is always made with full targets, so A and B hold the same sessions; B is rendered again.
    actions = {e['id']: render_windows(e['session'], template, args.thoughts, tokenizer, args.beside_text, e['skip'],
                                       targets='actions')
               for e in capped} if args.targets != 'full' else {}
    files = {'train.jsonl': [w for e in train for w in e['records']],
             'heldout.jsonl': [w for e in heldout for w in e['records']]}
    b_files = {B_FILES[name]: [w for e in part for w in actions[e['id']]]
               for name, part in (('train.jsonl', train), ('heldout.jsonl', heldout))} if actions else {}
    if args.targets == 'actions':
        files = {name: b_files[B_FILES[name]] for name in files}
    elif args.targets == 'both':
        files.update(b_files)
    for name, rows_of_file in files.items():
        write_lines(out / name, rows_of_file)
    write_lines(out / 'rows.jsonl', rows)
    write_lines(record_dir / f'{args.set}.provenance.jsonl', [provenance(e, part, revision) for e, part in parts])
    summary = {'all': totals(capped), 'train': totals(train), 'heldout': totals(heldout)}
    passes = EPOCHS * summary['train']['tokens']
    record = {'set': args.set, 'runs': [{'run': str(run), 'arm': arm} for run, arm in sources],
              'self_distill': args.self_distill, 'skipped': skipped,
              'template': args.template, 'template_sha256': sha256_file(args.template),
              'tokenizer_sha256': sha256_file(args.tokenizer), 'thoughts': args.thoughts,
              'beside_text': args.beside_text, 'stripped': stripped, 'limits': limits,
              'thought_margin': THOUGHT_MARGIN, 'per_task': args.per_task, 'per_repo': args.per_repo,
              'heldout_share': args.heldout_share, 'seed': args.seed, 'entry_request': args.entry_request,
              'sessions_read': len(sessions), 'counts': {reason: counts[reason] for reason in REASONS},
              'caps_removed': len(kept) - len(capped), **summary, 'token_passes': passes, 'epochs': EPOCHS}
    pairs = {}
    if args.self_distill:
        record['targets'] = args.targets
    if args.targets == 'both':
        pairs = {name.removesuffix('.jsonl'): pair_check(files[name], files[B_FILES[name]], tokenizer)
                 for name in B_FILES}
        record['pair'] = pairs
    (record_dir / f'{args.set}.select.json').write_text(json.dumps(record, indent=1) + '\n')
    print(f'kept {len(capped)} sessions in {summary["all"]["repositories"]} repositories')
    for part in ('train', 'heldout'):
        t = summary[part]
        print(f'{part}: {t["sessions"]} sessions, {t["repositories"]} repositories, {t["windows"]} windows, '
              f'{t["tokens"]} tokens, {t["labelled"]} labelled')
    print(f'token passes for {EPOCHS} epochs of train: {passes}')
    print(f'wrote {out}/{", ".join(files)}, rows.jsonl, {record_dir / args.set}.provenance.jsonl '
          f'and .select.json')
    if pairs:
        for name, result in pairs.items():
            print_pair(name, result)
        failed = any(result['problems'] for result in pairs.values())
        print('pair: FAIL' if failed else 'pair: PASS')
        return 1 if failed else 0
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build', help='select the sessions of teacher runs and write the training files')
    b.add_argument('--run', action='append', default=[], help='pulled teacher run; repeat with --arm')
    b.add_argument('--arm', action='append', default=[], help='arm of the --run before it')
    b.add_argument('--served', action='append', default=[],
                   help='pulled served run (results/teacher/<label>); its one served-<id> arm is read')
    b.add_argument('--self-distill', action='store_true',
                   help='the base model\'s own sessions: per-call skip rules, looped and twice-rejected sessions '
                        'dropped, each thought against its own budget, submit_patch then fastest first, renamed '
                        'projects as one, a refusal of bench-val projects; needs --entry-request')
    b.add_argument('--bench-val', default=str(BENCH_VAL), help='the reserved check set whose projects --self-distill '
                                                                'refuses')
    b.add_argument('--targets', choices=('full', 'actions', 'both'), default='full',
                   help='with --self-distill: loss on the whole answer (full), on the call only (actions), or both '
                        'sets from one selection, B as train_b.jsonl and heldout_b.jsonl, checked by pair')
    b.add_argument('--set', required=True, help='name of the set, for example pilot-v0')
    b.add_argument('--template', required=True, help='chat template the adapter is served with')
    b.add_argument('--tokenizer', required=True, help='served tokenizer.json')
    b.add_argument('--budget-tokens', type=int, required=True, help='largest labelled part of a kept session')
    b.add_argument('--thoughts', choices=('keep', 'drop'), default='keep',
                   help='drop for an entry served with thinking off; it also turns the thought filter off')
    b.add_argument('--beside-text', choices=('refuse', 'strip'), default='refuse',
                   help='text beside a tool call: refuse the session, or strip that text from every answer and '
                        'history; the adapter then learns never to write it')
    b.add_argument('--max-thought', type=int, default=kt.THOUGHT_MAX,
                   help=f'thinking budget; a thought within {THOUGHT_MARGIN} tokens of it or above drops the session')
    b.add_argument('--max-calls', type=int, default=40)
    b.add_argument('--max-window', type=int, default=32768)
    b.add_argument('--per-task', type=int, default=kt.TASK_CAP)
    b.add_argument('--per-repo', type=int, default=kt.REPO_CAP)
    b.add_argument('--heldout-share', type=float, default=0.05)
    b.add_argument('--seed', type=int, default=0)
    b.add_argument('--entry-request',
                   help='saved first request of the entry; refuse sessions of another frame or thinking mode')
    b.add_argument('--pool', default=str(POOL))
    b.add_argument('--data-dir', default=str(DATA_DIR), help='the windows and rows go to DATA_DIR/<set>/')
    b.add_argument('--record-dir', default=str(RECORD_DIR), help='where <set>.provenance.jsonl and .select.json go')
    b.set_defaults(func=cmd_build)
    pr = sub.add_parser('pair', help='prove that two window files differ only in the thoughts B leaves unlabelled')
    pr.add_argument('--a', required=True, help='windows with full targets (train.jsonl)')
    pr.add_argument('--b', required=True, help='the same windows with actions targets (train_b.jsonl)')
    pr.add_argument('--tokenizer', required=True, help='served tokenizer.json, to read the source-edit calls')
    pr.set_defaults(func=cmd_pair)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
