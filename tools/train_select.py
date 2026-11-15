"""Turn teacher runs into a training file under the filters of gate G2.

  train_select.py build --run DIR --arm NAME [--run DIR --arm NAME ...] --set NAME --template T --tokenizer TOK \\
      --budget-tokens B [--thoughts keep|drop] [--max-thought 2048] [--max-calls 40] [--max-window 32768] \\
      [--per-task 2] [--per-repo 16] [--heldout-share 0.05] [--seed 0] [--entry-request REQUEST_JSON] \\
      [--beside-text refuse|strip]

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
a session id read twice.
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

import devset_kernel as dk
import kaggle_teacher as kt
import train_exclude as te
import train_render as tr

REPO_ROOT = Path(__file__).resolve().parent.parent
POOL = REPO_ROOT / 'data' / 'train' / 'pool.jsonl'
MANIFEST = REPO_ROOT / 'data' / 'train' / 'manifest.json'
RECORD_DIR = REPO_ROOT / 'data' / 'train'
DATA_DIR = Path('/home/kreng/data/train')
SOURCE_DATASET = 'whitecircle/swe-rebench-v2-clean-python-tasks'
SET_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*')
REASONS = ('not-verified', 'network', 'source-mismatch', 'no-repo', 'repo', 'project', 'commit', 'pull',
           'gold-equal', 'patch-package', 'licence', 'patch-size', 'package-path', 'irregular', 'control-text',
           'calls', 'thought', 'budget', 'window')
# Our token count of a thought cut at the budget can fall a few tokens short of the budget itself.
THOUGHT_MARGIN = 16
EPOCHS = 2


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
                         'unrecorded': unrecorded[key], 'session': tr.from_teacher_calls(calls, tools)})
    return sessions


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


def session_facts(session: dict, windows: list[dict] | None, tokenizer, render_error: str | None = None,
                  thoughts: str = 'keep', beside: str = 'refuse') -> dict:
    """What the filters read of one session; the window fields stay None until the session is rendered."""
    records = [c['response_record'] for c in session['calls'] if c.get('kind', 'agent') == 'agent']
    tool_calls = [c for r in records for c in r.get('tool_calls') or []] + history_tool_calls(session)
    arguments = [kt.tool_arguments(c) for c in tool_calls]
    count = lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids) if text else 0  # noqa: E731
    commands = [a['command'] for c, a in zip(tool_calls, arguments)
                if c.get('name') == 'run_command' and isinstance(a.get('command'), str)]
    paths = [value for a in arguments for key in kt.PATH_ARGUMENTS if isinstance(value := a.get(key), str)]
    facts = {
        'resolved': session['resolved'],
        'repo': session['repo'], 'base_commit': session['base_commit'],
        'agent_calls': len(records),
        'longest_thought': max((count(r.get('reasoning') or '') for r in records), default=0),
        # Each call reappears in every later history, so repeats are dropped.
        'commands': list(dict.fromkeys(commands)),
        'paths': list(dict.fromkeys(paths)),
        'control_text': any(s in text for r in records for text in written_texts(r, thoughts, beside)
                            for s in tr.CONTROL_STRINGS),
        'render_error': render_error,
        'windows': None, 'tokens': None, 'generated': None, 'longest_window': None,
    }
    if windows is not None:
        facts.update(windows=len(windows), tokens=sum(w['tokens'] for w in windows),
                     generated=sum(w['labelled'] for w in windows),
                     longest_window=max((w['tokens'] for w in windows), default=0))
    return facts


def check_arguments(session: tr.Session) -> None:
    """Raise RenderError for a call a window holds, trained or in the history of a trained request, whose arguments
    are not a JSON object of its tool's declared parameters."""
    for k, (request, response) in enumerate(zip(session.requests, session.responses)):
        kind = session.kinds[k] if k < len(session.kinds) else 'agent'
        if kind != 'agent' or response.get('finish_reason') == 'length':
            continue
        declared = {t['function']['name']: set((t['function'].get('parameters') or {}).get('properties') or {})
                    for t in request.get('tools') or [] if isinstance(t, dict) and 'function' in t}
        history = [c for m in request['messages'] if m.get('role') == 'assistant' for c in m.get('tool_calls') or []]
        for where, calls in ((f'call {k}', response['message'].get('tool_calls') or []),
                             (f'history of call {k}', history)):
            for call in calls:
                name, raw = call['function']['name'], call['function'].get('arguments')
                try:
                    values = json.loads(raw) if isinstance(raw, str) and raw else (raw or {})
                except ValueError:
                    values = None
                if not isinstance(values, dict):
                    raise tr.RenderError(f'{where}: the arguments of {name} are not a JSON object')
                if name not in declared:
                    raise tr.RenderError(f'{where}: {name} is not a declared tool')
                unknown = sorted(set(values) - declared[name])
                if unknown:
                    raise tr.RenderError(f'{where}: {name} has undeclared arguments {unknown}')


def render_windows(session: dict, template: str, thoughts: str, tokenizer, beside: str = 'refuse') -> list[dict]:
    """The window records of one session; raises RenderError when the session cannot be trained as it is."""
    check_arguments(session['session'])
    try:
        found = tr.windows(session['session'], template, thoughts, beside)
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
    if limits['max_thought'] is not None and facts['longest_thought'] > limits['max_thought'] - THOUGHT_MARGIN:
        return 'thought'
    if facts['generated'] > limits['budget_tokens']:
        return 'budget'
    if facts['longest_window'] > limits['max_window']:
        return 'window'
    return None


def apply_caps(kept: list, per_task: int, per_repo: int) -> list:
    """Shortest generated part first, then fewer calls, then session id; at most per_task and per_repo of each."""
    out, tasks, repos = [], Counter(), Counter()
    for entry in sorted(kept, key=lambda e: (e['facts']['generated'], e['facts']['agent_calls'], e['id'])):
        repo = entry['repo'].lower()
        if tasks[entry['task']] < per_task and repos[repo] < per_repo:
            tasks[entry['task']] += 1
            repos[repo] += 1
            out.append(entry)
    return out


def split_heldout(kept: list, share: float, seed: int) -> tuple[list, list]:
    """Whole repositories, in the order of a seeded hash of the lowercased name, each taken while it brings the
    held-out count closer to share of the sessions."""
    sizes = Counter(e['repo'].lower() for e in kept)
    order = sorted(sizes, key=lambda repo: hashlib.sha256(f'{seed}:{repo}'.encode()).hexdigest())
    target, count, held = share * len(kept), 0, set()
    for repo in order:
        if count + sizes[repo] / 2 < target:
            held.add(repo)
            count += sizes[repo]
    return ([e for e in kept if e['repo'].lower() not in held], [e for e in kept if e['repo'].lower() in held])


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
    mine, theirs = system_text(entry_request.get('messages') or []), system_text(first['messages'])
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


def frame_refusal(sessions: list[dict], entry_path: str, thoughts: str) -> bool:
    entry_request = json.loads(Path(entry_path).read_text())
    mode = lambda on: 'thinking on' if on else 'thinking off'  # noqa: E731
    entry_thinking = tr.thinking_of(entry_request.get('params'))
    if entry_thinking != (thoughts == 'keep'):
        print(f'{entry_path} runs with {mode(entry_thinking)}, but --thoughts {thoughts} renders the windows with '
              f'{mode(thoughts == "keep")}')
        print('refusing to build: the adapter would be trained on a frame it is not served with')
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
           tokenizer, beside: str = 'refuse') -> tuple[list, Counter]:
    """The sessions that pass every filter, and the count per reason."""
    kept, counts = [], Counter({reason: 0 for reason in REASONS})
    for session in sessions:
        row = task_row(session, pool)
        facts = session_facts(session, None, tokenizer, thoughts=thoughts, beside=beside)
        reason = source_reason(facts, row, blocks)
        windows = []
        if reason is None:
            # Rendering is the slow part, so it runs only for sessions the cheap filters keep.
            try:
                if session['unrecorded']:
                    # The rebuilt history may also have lost a turn, so the session is not what was served.
                    raise tr.RenderError(f'{session["unrecorded"]} calls answered but not recorded')
                windows = render_windows(session, template, thoughts, tokenizer, beside)
                facts = session_facts(session, windows, tokenizer, thoughts=thoughts, beside=beside)
            except tr.RenderError as e:
                facts = session_facts(session, [], tokenizer, render_error=str(e), thoughts=thoughts, beside=beside)
            reason = reject_reason(facts, row, blocks, limits)
        if reason is not None:
            counts[reason] += 1
            continue
        # Under refuse a kept session has no such text, so the list is empty.
        kept.append({'id': session['id'], 'task': session['task'], 'repo': row['repo'], 'row': row,
                     'facts': facts, 'records': windows, 'session': session, 'stripped': beside_texts(session)})
    return kept, counts


def cmd_build(args: argparse.Namespace) -> int:
    if len(args.run) != len(args.arm):
        raise SystemExit('give one --arm after each --run')
    if not SET_NAME.fullmatch(args.set):
        raise SystemExit(f'--set {args.set!r}: use letters, digits, dot, underscore, hyphen')
    template = Path(args.template).read_text()
    tokenizer = tr.load_tokenizer(args.tokenizer)
    pool = {row['instance_id']: row for row in te.read_jsonl(Path(args.pool))}
    blocks = te.load_blocks(te.read_packages())
    sessions = [s for run, arm in zip(args.run, args.arm) for s in load_sessions(Path(run), arm)]
    print(f'read {len(sessions)} sessions from ' + ', '.join(f'{run}:{arm}' for run, arm in zip(args.run, args.arm)))
    twice = sorted(i for i, n in Counter(s['id'] for s in sessions).items() if n > 1)
    if twice:
        for session_id in twice:
            print(f'session {session_id} is read more than once')
        print('refusing to build: a run is given twice, or once more as its output folder')
        return 1
    if args.entry_request and frame_refusal(sessions, args.entry_request, args.thoughts):
        return 1
    limits = {'max_calls': args.max_calls, 'max_thought': args.max_thought if args.thoughts == 'keep' else None,
              'budget_tokens': args.budget_tokens, 'max_window': args.max_window}
    kept, counts = select(sessions, pool, blocks, limits, template, args.thoughts, tokenizer, args.beside_text)
    capped = apply_caps(kept, args.per_task, args.per_repo)
    train, heldout = split_heldout(capped, args.heldout_share, args.seed)
    parts = [(e, 'train') for e in train] + [(e, 'heldout') for e in heldout]
    rows = [{**{k: e['row'].get(k) for k in te.POOL_FIELDS}, 'paths': e['facts']['paths']} for e, _ in parts]
    for reason in REASONS:
        print(f'{reason} {counts[reason]}')
    print(f'caps removed {len(kept) - len(capped)} (at most {args.per_task} per task, {args.per_repo} per repository)')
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
    write_lines(out / 'train.jsonl', [w for e in train for w in e['records']])
    write_lines(out / 'heldout.jsonl', [w for e in heldout for w in e['records']])
    write_lines(out / 'rows.jsonl', rows)
    write_lines(record_dir / f'{args.set}.provenance.jsonl', [provenance(e, part, revision) for e, part in parts])
    summary = {'all': totals(capped), 'train': totals(train), 'heldout': totals(heldout)}
    passes = EPOCHS * summary['train']['tokens']
    record = {'set': args.set, 'runs': [{'run': str(run), 'arm': arm} for run, arm in zip(args.run, args.arm)],
              'template': args.template, 'template_sha256': sha256_file(args.template),
              'tokenizer_sha256': sha256_file(args.tokenizer), 'thoughts': args.thoughts,
              'beside_text': args.beside_text, 'stripped': stripped, 'limits': limits,
              'thought_margin': THOUGHT_MARGIN, 'per_task': args.per_task, 'per_repo': args.per_repo,
              'heldout_share': args.heldout_share, 'seed': args.seed, 'entry_request': args.entry_request,
              'sessions_read': len(sessions), 'counts': {reason: counts[reason] for reason in REASONS},
              'caps_removed': len(kept) - len(capped), **summary, 'token_passes': passes, 'epochs': EPOCHS}
    (record_dir / f'{args.set}.select.json').write_text(json.dumps(record, indent=1) + '\n')
    print(f'kept {len(capped)} sessions in {summary["all"]["repositories"]} repositories')
    for part in ('train', 'heldout'):
        t = summary[part]
        print(f'{part}: {t["sessions"]} sessions, {t["repositories"]} repositories, {t["windows"]} windows, '
              f'{t["tokens"]} tokens, {t["labelled"]} labelled')
    print(f'token passes for {EPOCHS} epochs of train: {passes}')
    print(f'wrote {out}/train.jsonl, heldout.jsonl, rows.jsonl, {record_dir / args.set}.provenance.jsonl '
          f'and .select.json')
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build', help='select the sessions of teacher runs and write the training files')
    b.add_argument('--run', action='append', required=True, help='pulled teacher run; repeat with --arm')
    b.add_argument('--arm', action='append', required=True, help='arm of the --run before it')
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
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
