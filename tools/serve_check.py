"""The serving check of a trained adapter: build the upload folder of the check, and judge what the machine wrote.

  python tools/serve_check.py bundle --model {e4b,31b} --out DIR
  python tools/serve_check.py judge --results DIR

bundle writes DIR/cases.json, DIR/adapter/ (the entry's two adapter files), DIR/model_files/ (the small files of the
model the scorer mounts, which differ from Hugging Face's in the chat template), DIR/serve_canary.py,
DIR/serve_setup.sh, DIR/manifest.json and DIR/SHA256SUMS. cases.json holds:
  replay: the rows of the model's PEFT gen_check.json as token ids, with the PEFT adapter and base strings;
  chat:   saved teacher requests of held-out windows, each with the proof that its render is the window's prefix;
  params: the entry's request parameters as the harness sends them.
It refuses a path that names 'hold', results/kaggle or data/fresh, the refused folders of tools/rent_gpu.py, a window
of a competition or fresh task, and any written file or decoded window that holds a key-like string or the teacher
key's variable name.

judge reads DIR/results.json, or DIR/*/results.json, which tools/rent/serve_canary.py wrote, prints a table and one
verdict per model by rules fixed before the run (.docs/sdd/2026-11-14-adapter-track/serve-S1-brief.md). Exit 0 when
every model passes, 3 when one fails, 4 when none fails and one is undecided.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))

import rent_gpu as rg  # noqa: E402

DATA = Path('/home/kreng/data/train')
TOKENIZER = DATA / 'tokenizer' / 'tokenizer.json'
CANARY = ROOT / 'tools' / 'rent' / 'serve_canary.py'
SETUP = ROOT / 'tools' / 'rent' / 'serve_setup.sh'
MODEL_FILES = ('config.json', 'chat_template.jinja', 'tokenizer.json', 'tokenizer_config.json',
               'generation_config.json', 'processor_config.json')
MOUNTED = ROOT / 'results' / 'train' / 'model-files-2' / 'model_files'
MODELS = {
    '31b': {'gen_check': ROOT / 'results/rent/g31-train1/gen_check.json',
            'heldout': DATA / 'bundles/31b-keep-v2/heldout.jsonl',
            'select': DATA / 'sets/record/31b-keep.select.json',
            'entry': ROOT / 'results/candidates/e1-g31a-cap39/adapter/submission',
            'model_files': MOUNTED / 'models__google__gemma-4__other__gemma-4-31b-it-qat-w4a16-ct__2',
            'repo': 'google/gemma-4-31B-it-qat-w4a16-ct',
            'weights_sha256': '1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20',
            'weights_bytes': 23265352448, 'chat_cases': 24},
    'e4b': {'gen_check': ROOT / 'results/rent/e4b-train1/gen_check.json',
            'heldout': DATA / 'bundles/e4b-drop-v2/heldout.jsonl',
            'select': DATA / 'sets/record/e4b-drop.select.json',
            'entry': ROOT / 'results/candidates/e1-e4b1/adapter/submission',
            'model_files': MOUNTED / 'models__google__gemma-4__other__gemma-4-e4b-it-qat-w4a16-ct__2',
            'repo': 'google/gemma-4-E4B-it-qat-w4a16-ct',
            'weights_sha256': '19d89d2a4b3e401a3eae75ec08ab112810421a036c91d8c8226b686be7fe0c5d',
            'weights_bytes': 11513861828, 'chat_cases': 24},
}
# Beside rent_gpu's refusals: the eval runs (their messages hold validation tasks) and the fresh tasks.
REFUSED_PARTS = ('results/kaggle', 'data/fresh')
ADAPTER_FILES = ('adapter_config.json', 'adapter_model.safetensors')
REPLAY_MAX_TOKENS = 200
REPLAY_EXTRA_TOKENS = 20
SAMPLING_KEYS = {'temperature', 'top_p', 'top_k', 'max_output_tokens', 'thinking_config'}

FIRST_TOOL = re.compile(r'<\|tool_call>call:(\w+)\{')
PREFIX_CHARS = 30
REPLAY_NEED = 6
PARSER_SHARE = 0.8
LENGTH_SHARE = 0.2
MIN_CHAT_CASES = 15
PASS, FAIL, UNDECIDED = 'PASS', 'FAIL', 'UNDECIDED'
EXIT = {PASS: 0, FAIL: 3, UNDECIDED: 4}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def refused_path(name: str, path: Path) -> list[str]:
    found = rg.path_refusals(name, Path(path))
    text = f'{Path(path).absolute()} {Path(path).resolve()}'
    found += [f'{name} {path}: its path names {part}' for part in REFUSED_PARTS if part in text]
    return found


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_agent(text: str) -> dict:
    """agent.yaml with its !include tags read as the names they include."""
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor('!include', lambda loader, node: loader.construct_scalar(node))
    return yaml.load(text, Loader=Loader)


def entry_params(sampling: dict) -> dict:
    """configs/sampling.yaml as the harness's resolver and LiteLLM send it: max_output_tokens becomes
    max_completion_tokens, top_k moves into extra_body, a thinking budget above 0 turns thinking on with
    thinking_token_budget, a budget of 0 turns it off."""
    unknown = sorted(set(sampling) - SAMPLING_KEYS)
    if unknown:
        raise SystemExit(f'sampling.yaml: keys {unknown} have no known mapping to request parameters')
    params = {k: sampling[k] for k in ('temperature', 'top_p') if k in sampling}
    if 'max_output_tokens' in sampling:
        params['max_completion_tokens'] = sampling['max_output_tokens']
    extra = {}
    budget = (sampling.get('thinking_config') or {}).get('thinking_budget')
    if budget is None:
        raise SystemExit('sampling.yaml: no thinking_config.thinking_budget; the thinking mode is not fixed')
    extra['chat_template_kwargs'] = {'enable_thinking': budget > 0}
    if budget > 0:
        extra['thinking_token_budget'] = budget
    if 'top_k' in sampling:
        extra['top_k'] = float(sampling['top_k'])
    params['extra_body'] = extra
    return params


def read_entry(entry: Path) -> dict:
    import yaml
    agent = load_agent((entry / 'agent.yaml').read_text())
    sampling = yaml.safe_load((entry / 'configs' / 'sampling.yaml').read_text())
    name = agent.get('adapter')
    if not name or not (entry / 'adapters' / name).is_dir():
        raise SystemExit(f'{entry}: agent.yaml names adapter {name!r}, which is not a folder of adapters/')
    return {'adapter': name, 'tools': list(agent.get('tools') or []), 'params': entry_params(sampling),
            'adapter_dir': entry / 'adapters' / name}


def safetensors_header(path: Path) -> dict:
    """The JSON header only; the tensors are never read."""
    with Path(path).open('rb') as f:
        size = int.from_bytes(f.read(8), 'little')
        if not 0 < size < 1 << 27:
            raise SystemExit(f'{path}: a header of {size} bytes; not a safetensors file')
        return json.loads(f.read(size))


def served_messages(request: dict, response: dict, thoughts: str, beside: str) -> list[dict]:
    """The messages of one call as train_render.windows renders its prompt: text beside calls stripped, thoughts
    dropped when the windows drop them."""
    import train_render as tr
    messages = request['messages'] + [tr._response_message(response)]
    if beside == 'strip':
        messages = tr.without_beside_text(messages)
    if thoughts == 'drop':
        messages = tr._without_thoughts(messages)
    return messages[:-1]


def load_needed_sessions(select: dict, rows: list[dict]) -> dict:
    import train_select as ts
    needed = {tuple(r['session'].split('/')[:2]) for r in rows}
    sessions = {}
    for run in select['runs']:
        path = ROOT / run['run']
        if (path.name, run['arm']) not in needed:
            continue
        for problem in refused_path('teacher run', path):
            raise SystemExit(problem)
        for session in ts.load_sessions(path, run['arm']):
            sessions[session['id']] = session
    missing = sorted({r['session'] for r in rows} - set(sessions))
    if missing:
        raise SystemExit(f'sessions of the held-out windows not found in the runs of the select record: {missing[:3]}')
    return sessions


def window_calls(row: dict, session: dict, template: str, thoughts: str, beside: str, tokenizer) -> list[dict]:
    """Each call of one held-out window: its served request, the token where its prompt ends, and the proof that the
    request's own render is the window's prefix."""
    import train_render as tr
    found = tr.windows(session['session'], template, thoughts, beside)
    if row['window'] >= len(found):
        raise SystemExit(f'{row["session"]} window {row["window"]}: the session renders {len(found)} windows')
    window = found[row['window']]
    again = tr.window_record(window, tokenizer)
    if again['input_ids'] != row['input_ids'] or again['spans'] != row['spans']:
        raise SystemExit(f'{row["session"]} window {row["window"]}: the render of the saved session is not the '
                         f'held-out window')
    s = session['session']
    last_agent = max(k for k, kind in enumerate(s.kinds) if kind == 'agent')
    calls = []
    for k in window['calls']:
        request, response = s.requests[k], s.responses[k]
        thinking = tr.thinking_of(request.get('params')) and thoughts == 'keep'
        messages = served_messages(request, response, thoughts, beside)
        ids = tokenizer.encode(tr.render(messages, request.get('tools'), template, thinking),
                               add_special_tokens=False).ids
        if row['input_ids'][:len(ids)] != ids:
            raise SystemExit(f'{row["session"]} call {k}: its render is not a prefix of the window')
        calls.append({'call': k, 'start': len(ids), 'messages': messages, 'tools': request.get('tools'),
                      'thinking': thinking, 'ids_sha256': sha256_bytes(json.dumps(ids).encode()),
                      'teacher_calls': len(response['message'].get('tool_calls') or []),
                      'teacher_tools': [c['function']['name'] for c in response['message'].get('tool_calls') or []],
                      'session_end': k == last_agent})
    starts = [c['start'] for c in calls]
    if starts != sorted(starts) or len(set(starts)) != len(starts):
        raise SystemExit(f'{row["session"]} window {row["window"]}: call prompts do not grow')
    for c in calls:
        c['spans'] = [i for i, (a, _) in enumerate(row['spans']) if owner(starts, a) == c['start']]
    if any(not c['spans'] for c in calls) or owner(starts, row['spans'][0][0]) is None:
        raise SystemExit(f'{row["session"]} window {row["window"]}: a call owns no span, or a span no call')
    for c in calls:
        c['end'] = max(row['spans'][i][1] for i in c['spans'])
    return calls


def owner(starts: list[int], a: int) -> int | None:
    """The prompt end of the call whose answer holds the token span starting at A."""
    held = [s for s in starts if s <= a]
    return max(held) if held else None


def pick_cases(rows: list[dict], calls: dict, replay: list[dict], target: int) -> list[tuple[int, int]]:
    """(window, call) pairs in the order the canary runs them: the calls of the replay rows, every call where the
    teacher made two or more tool calls, the session ends of at least four windows, then early and late calls of
    windows not yet used, until TARGET."""
    chosen: list[tuple[int, int]] = []

    def add(key: tuple[int, int]) -> None:
        if key not in chosen:
            chosen.append(key)

    for r in replay:
        add((r['window'], r['call']))
    for w in range(len(rows)):
        for c in calls[w]:
            if c['teacher_calls'] >= 2:
                add((w, c['call']))
    ends = [(w, calls[w][-1]['call']) for w in range(len(rows)) if calls[w][-1]['session_end']]
    have = sum(1 for key in chosen if key in ends)
    for key in ends:
        if have >= 4:
            break
        if key not in chosen:
            add(key)
            have += 1
    used = {w for w, _ in chosen}
    late = False
    for w in [w for w in range(len(rows)) if w not in used] + list(range(len(rows))):
        if len(chosen) >= target:
            break
        pool = calls[w] if not late else list(reversed(calls[w]))
        for c in pool:
            if (w, c['call']) not in chosen:
                add((w, c['call']))
                late = not late
                break
    return chosen


def cmd_bundle(args: argparse.Namespace) -> int:
    spec = dict(MODELS[args.model])
    for key in ('gen_check', 'heldout', 'select', 'entry', 'model_files', 'tokenizer'):
        if getattr(args, key):
            spec[key] = Path(getattr(args, key))
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists; give a new folder')
    select = json.loads(Path(spec['select']).read_text())
    template_path = ROOT / select['template']
    tokenizer_path = Path(spec.get('tokenizer') or TOKENIZER)
    entry = read_entry(Path(spec['entry']))
    sources = {'gen_check': Path(spec['gen_check']), 'heldout': Path(spec['heldout']),
               'select': Path(spec['select']), 'template': template_path, 'tokenizer': tokenizer_path,
               'serve_canary.py': CANARY, 'serve_setup.sh': SETUP,
               **{f'entry {n}': Path(spec['entry']) / n for n in ('agent.yaml', 'configs/sampling.yaml')},
               **{f'adapter/{n}': entry['adapter_dir'] / n for n in ADAPTER_FILES},
               **{f'model_files/{n}': Path(spec['model_files']) / n for n in MODEL_FILES}}
    missing = [f'{name} {path}' for name, path in sources.items() if not path.is_file()]
    if missing:
        raise SystemExit('missing: ' + '; '.join(missing))
    refusals = [r for name, path in sources.items() for r in refused_path(name, path)]
    text_sources = [n for n in sources if n not in ('tokenizer', 'adapter/adapter_model.safetensors', 'heldout')]
    refusals += [r for n in text_sources for r in rg.content_refusals(n, sources[n])]
    if refusals:
        print('\n'.join(refusals))
        raise SystemExit(f'{len(refusals)} refusals; nothing bundled')
    if select.get('tokenizer_sha256') and rg.sha256(tokenizer_path) != select['tokenizer_sha256']:
        raise SystemExit(f'{tokenizer_path}: not the tokenizer the windows were made with')
    if select.get('template_sha256') and rg.sha256(template_path) != select['template_sha256']:
        raise SystemExit(f'{template_path}: not the template the windows were rendered with')
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    refusals = rg.window_refusals('heldout.jsonl', Path(spec['heldout']), tokenizer)
    if refusals:
        print('\n'.join(refusals))
        raise SystemExit(f'{len(refusals)} refusals; nothing bundled')

    template = template_path.read_text()
    rows = read_jsonl(Path(spec['heldout']))
    sessions = load_needed_sessions(select, rows)
    thoughts, beside = select['thoughts'], select.get('beside_text', 'refuse')
    thinking = entry['params']['extra_body']['chat_template_kwargs']['enable_thinking']
    if thinking != (thoughts == 'keep'):
        raise SystemExit(f'the entry serves with thinking {"on" if thinking else "off"}, the windows were rendered '
                         f'with thoughts {thoughts}')
    calls = {w: window_calls(row, sessions[row['session']], template, thoughts, beside, tokenizer)
             for w, row in enumerate(rows)}

    replay = []
    for i, g in enumerate(json.loads(Path(spec['gen_check']).read_text())):
        row = rows[g['window']]
        a, b = row['spans'][g['span']]
        if a != g['prompt_tokens']:
            raise SystemExit(f'gen_check row {i}: prompt_tokens {g["prompt_tokens"]} is not span start {a}')
        start = owner([c['start'] for c in calls[g['window']]], a)
        call = next(c for c in calls[g['window']] if c['start'] == start)
        replay.append({'id': f'r{g["window"]}s{g["span"]}', 'window': g['window'], 'span': g['span'],
                       'call': call['call'], 'mid_turn_tokens': a - start, 'prompt_tokens': a,
                       'prompt_ids': row['input_ids'][:a], 'max_tokens': min(b - a + REPLAY_EXTRA_TOKENS,
                                                                             REPLAY_MAX_TOKENS),
                       'expected_adapter': g['adapter'], 'expected_base': g['base'], 'teacher': g['teacher']})

    chat = []
    for w, k in pick_cases(rows, calls, replay, spec['chat_cases']):
        c = next(c for c in calls[w] if c['call'] == k)
        if c['thinking'] != thinking:
            raise SystemExit(f'window {w} call {k}: rendered with thinking {c["thinking"]}, the entry serves '
                             f'{thinking}')
        ids = rows[w]['input_ids']
        chat.append({'id': f'w{w}c{k}', 'window': w, 'call': k, 'session': rows[w]['session'],
                     'messages': c['messages'], 'tools': c['tools'],
                     'prompt_tokens': c['start'], 'prompt_sha256': c['ids_sha256'],
                     'teacher_turn': tokenizer.decode(ids[c['start']:c['end']], skip_special_tokens=False),
                     'teacher_calls': c['teacher_calls'], 'teacher_tools': c['teacher_tools'],
                     'session_end': c['session_end'],
                     'replay_ids': [r['id'] for r in replay if (r['window'], r['call']) == (w, k)]})
    declared = sorted({t['function']['name'] for case in chat for t in case['tools'] or []})
    if sorted(entry['tools']) != declared:
        print(f'note: the saved requests declare {declared}, the entry {sorted(entry["tools"])}')

    cases = {'model': args.model, 'adapter_name': entry['adapter'], 'params': entry['params'],
             'tools': entry['tools'], 'replay': replay, 'chat': chat}
    data = (json.dumps(cases, indent=1, ensure_ascii=False) + '\n').encode()
    refusals = rg.secret_refusals('cases.json', data)
    if refusals:
        print('\n'.join(refusals))
        raise SystemExit(f'{len(refusals)} refusals; nothing bundled')

    header = safetensors_header(sources['adapter/adapter_model.safetensors'])
    adapter_config = json.loads(sources['adapter/adapter_config.json'].read_text())
    if int(adapter_config.get('r', 0)) > 16:
        raise SystemExit(f'adapter rank {adapter_config.get("r")}: the scorer serves rank 16 at most here')
    out.mkdir(parents=True)
    (out / 'adapter').mkdir()
    (out / 'model_files').mkdir()
    (out / 'cases.json').write_bytes(data)
    for name in ('serve_canary.py', 'serve_setup.sh', *[f'adapter/{n}' for n in ADAPTER_FILES],
                 *[f'model_files/{n}' for n in MODEL_FILES]):
        shutil.copyfile(sources[name], out / name)
    files = {}
    for path in sorted(p for p in out.rglob('*') if p.is_file()):
        rel = str(path.relative_to(out))
        files[rel] = {'sha256': rg.sha256(path), 'bytes': path.stat().st_size}
    manifest = {'model': args.model, 'repo': spec['repo'], 'weights_sha256': spec['weights_sha256'],
                'weights_bytes': spec['weights_bytes'], 'adapter_name': entry['adapter'], 'params': entry['params'],
                'tools': entry['tools'],
                'adapter': {'r': adapter_config.get('r'), 'lora_alpha': adapter_config.get('lora_alpha'),
                            'target_modules': adapter_config.get('target_modules'),
                            'tensors': len([k for k in header if k != '__metadata__'])},
                'template_sha256': rg.sha256(template_path), 'thoughts': thoughts, 'beside_text': beside,
                'sources': {name: str(path) for name, path in sources.items()},
                'counts': counts(replay, chat), 'files': files}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    (out / 'SHA256SUMS').write_text(''.join(f'{e["sha256"]}  {n}\n' for n, e in files.items()))
    for name, e in files.items():
        print(f'{e["bytes"]:>12,}  {name}')
    total = sum(e['bytes'] for e in files.values())
    c = manifest['counts']
    print(f'{total:>12,}  in {len(files)} files; hashes in {out / "manifest.json"} and {out / "SHA256SUMS"}')
    print(f'cases: replay {c["replay"]}, chat {c["chat"]} (teacher turns with 0/1/2+ tool calls: '
          f'{c["teacher_calls"]["0"]}/{c["teacher_calls"]["1"]}/{c["teacher_calls"]["2+"]}; session ends '
          f'{c["session_ends"]}; windows {c["windows"]}; prompt tokens {c["prompt_tokens_min"]} to '
          f'{c["prompt_tokens_max"]})')
    return 0


def counts(replay: list[dict], chat: list[dict]) -> dict:
    by = {'0': 0, '1': 0, '2+': 0}
    for case in chat:
        by['2+' if case['teacher_calls'] >= 2 else str(case['teacher_calls'])] += 1
    tokens = [case['prompt_tokens'] for case in chat] or [0]
    return {'replay': len(replay), 'chat': len(chat), 'teacher_calls': by,
            'session_ends': sum(case['session_end'] for case in chat), 'windows': len({c['window'] for c in chat}),
            'prompt_tokens_min': min(tokens), 'prompt_tokens_max': max(tokens)}


def first_tool(text: str | None) -> str | None:
    match = FIRST_TOOL.search(text or '')
    return match.group(1) if match else None


def answer_ok(answer: dict, tools: set) -> bool:
    calls = answer.get('tool_calls') or []
    return (answer.get('outcome') == 'ok' and answer.get('finish_reason') == 'tool_calls' and bool(calls)
            and all(c.get('name') in tools and c.get('arguments_json') for c in calls))


def markup_pattern(tools: set) -> re.Pattern:
    """The brief's markup: the tool-call token, or call: followed by one of the entry's tool names and a brace."""
    names = '|'.join(re.escape(t) for t in sorted(tools))
    return re.compile(r'<\|tool_call>' + (rf'|call:(?:{names})\{{' if names else ''))


def has_markup(answer: dict, tools: set) -> bool:
    return bool(markup_pattern(tools).search(answer.get('content') or ''))


# Kinds of an unclean answer, worst first.
KINDS = ('timeout', 'error', 'http_error', 'markup in content', 'unknown tool name', 'bad argument JSON',
         'text, no call', 'other')


def kind(answer: dict, tools: set) -> str | None:
    """Why an answer is not a clean tool call, or None when it is one."""
    if answer.get('outcome') in ('timeout', 'http_error'):
        return answer['outcome']
    if answer.get('outcome') != 'ok':
        return 'error'
    if has_markup(answer, tools):
        return 'markup in content'
    calls = answer.get('tool_calls') or []
    if any(c.get('name') not in tools for c in calls):
        return 'unknown tool name'
    if any(not c.get('arguments_json') for c in calls):
        return 'bad argument JSON'
    if not calls:
        return 'text, no call'
    return None if answer_ok(answer, tools) else 'other'


def badness(answer: dict, tools: set) -> int:
    """Higher is worse, for quoting the worst answers first."""
    found = kind(answer, tools)
    return 0 if found is None else len(KINDS) - KINDS.index(found)


def rate(answers: list[dict]) -> float | None:
    done = [a for a in answers if a.get('outcome') == 'ok' and (a.get('usage') or {}).get('completion_tokens')]
    seconds = sum(a['seconds'] for a in done)
    return sum(a['usage']['completion_tokens'] for a in done) / seconds if seconds else None


def judge(results: dict) -> tuple[str, list[str], list[str]]:
    """The verdict, its reasons, and the lines of the table."""
    lines, fails, undecided, warnings = [], [], [], []
    tools = set(results.get('tools') or [])
    replay = results.get('replay') or []
    chat = [c for c in results.get('chat') or [] if c.get('status') == 'done']
    crash = results.get('server_exit')
    refuses = results.get('server_refuses_after')
    dead = results.get('server_dead_after')
    liveness = results.get('liveness') or []
    if not (crash or refuses or dead) and liveness and not liveness[-1].get('ok'):
        # Results written before the canary recorded a failed liveness at the end.
        dead = liveness[-1].get('after')
    failed_liveness = '; '.join(f'liveness after {e.get("after")}: {e.get("outcome")} {e.get("error") or ""}'.strip()
                                for e in liveness if not e.get('ok'))
    tail = ''.join(f'\n      {line}' for line in (results.get('log_tail') or [])[-15:])
    if results.get('fail'):
        lines.append(f'canary FAIL: {results["fail"]}')
    if crash:
        fails.append(f'crash: the server process ended with exit {crash.get("code")}, seen after {crash.get("after")}'
                     f'; read its log before blaming the adapter (a machine fault such as memory reads the same '
                     f'here); last log lines:' + tail)
    if refuses:
        fails.append(f'crash: the server refuses requests after {refuses} while its process lives'
                     + detail(failed_liveness, *case_errors(results, refuses))
                     + '; read its log before blaming the adapter (an engine death answers this way before the '
                     'process exits); last log lines:' + tail)
    stopped_after = (crash or {}).get('after') or refuses or dead
    lines.append(f'startup {results.get("startup_seconds")} s; models {results.get("models_listed")}; skipped '
                 f'{results.get("skipped")}; budget used {results.get("budget_used")}')

    base_hits = adapter_hits = 0
    for r in replay:
        b, a = r['base'], r['adapter']
        base_ok = b.get('outcome') == 'ok' and (b.get('text') or '')[:PREFIX_CHARS] == r['expected_base'][:PREFIX_CHARS]
        adapter_ok = (a.get('outcome') == 'ok' and first_tool(a.get('text')) == first_tool(r['expected_adapter'])
                      and (a.get('text') or '')[:PREFIX_CHARS] == r['expected_adapter'][:PREFIX_CHARS])
        base_hits += base_ok
        adapter_hits += adapter_ok
        lines.append(f'  replay {r["id"]:>8}  base {"same" if base_ok else "DIFFERS":7}  adapter '
                     f'{"same" if adapter_ok else "DIFFERS":7}  first tool served {first_tool(a.get("text"))} '
                     f'PEFT {first_tool(r["expected_adapter"])}  ({a.get("outcome")}, {b.get("outcome")})')
    replay_base_ok = base_hits >= REPLAY_NEED
    replay_adapter_ok = adapter_hits >= REPLAY_NEED
    lines.append(f'replay_base_ok {replay_base_ok} ({base_hits} of {len(replay)}); replay_adapter_ok '
                 f'{replay_adapter_ok} ({adapter_hits} of {len(replay)})')
    if not replay_base_ok:
        undecided.append(f'garbled undecided: only {base_hits} of {len(replay)} base continuations match PEFT\'s, '
                         f'so the replay is not faithful (tokenizer, weights or kernels differ)')
    elif not replay_adapter_ok:
        fails.append(f'garbled: {adapter_hits} of {len(replay)} adapter continuations match PEFT\'s while '
                     f'{base_hits} base ones do')

    adapter_answers, considered, base_considered, mismatches = [], [], [], 0
    for c in chat:
        answers = [('t0', c['adapter_t0'])] + [(f's{i + 1}', a) for i, a in enumerate(c['adapter_streams'])]
        adapter_answers += [(c['id'], tag, a) for tag, a in answers]
        if c.get('teacher_calls', 0) >= 1:
            # Refused or failed requests of the case after which the server stopped belong to that stop, not the
            # parser.
            considered += [(c['id'], tag, a) for tag, a in answers
                           if not (c['id'] == stopped_after and a.get('outcome') in ('error', 'http_error'))]
            base_considered.append(c['base_t0'])
        served = (c['adapter_t0'].get('usage') or {}).get('prompt_tokens')
        end = ' end' if c.get('session_end') else ''
        mismatch = '' if served in (None, c.get('prompt_tokens')) else \
            f'  prompt tokens served {served}, rendered {c.get("prompt_tokens")}'
        mismatches += bool(mismatch)
        lines.append(f'  chat {c["id"]:>8}  teacher {c.get("teacher_calls")} calls{end}  adapter '
                     + ' '.join(short(a) for _, a in answers) + f'  base {short(c["base_t0"])}{mismatch}')
    lines.append(f'served prompt tokens differ from the training render on {mismatches} of {len(chat)} chat cases'
                 f' (a difference means the server renders these requests otherwise than the windows)')
    good = sum(answer_ok(a, tools) for _, _, a in considered)
    share = good / len(considered) if considered else 0.0
    markup = [(i, t, a) for i, t, a in adapter_answers if has_markup(a, tools)]
    parser_ok = bool(considered) and share >= PARSER_SHARE and not markup
    lines.append(f'parser_ok {parser_ok}: {good} of {len(considered)} adapter answers on tool-call turns are clean '
                 f'tool calls ({share:.0%}); answers with tool-call markup in content: {len(markup)}')
    if not parser_ok and considered:
        worst = sorted(adapter_answers, key=lambda x: -badness(x[2], tools))[:3]
        quoted = '; '.join(f'{i}/{t} {a.get("outcome")} finish {a.get("finish_reason")} calls '
                           + json.dumps([[c.get('name'), (c.get('arguments') or '')[:200]]
                                         for c in a.get('tool_calls') or []])
                           + (' markup in content' if has_markup(a, tools) else '') for i, t, a in worst)
        kinds = [kind(a, tools) for _, _, a in considered]
        by_kind = ', '.join(f'{k} {kinds.count(k)}' for k in KINDS if kinds.count(k))
        base_good = sum(answer_ok(a, tools) for a in base_considered)
        refused = next((a.get('error') for _, _, a in considered + [('', '', b) for b in base_considered]
                        if a.get('outcome') == 'http_error' and a.get('error')), None)
        fails.append(f'parser: {good} of {len(considered)} clean ({share:.0%}), {len(markup)} with markup in '
                     f'content; unclean by kind: {by_kind or "none"}; the base model\'s greedy answers on the same '
                     f'cases: {base_good} of {len(base_considered)} clean (low on both points at the server or the '
                     f'request, not the adapter)'
                     + (f'; first server error: {refused[:300]}' if refused else '') + f'; worst: {quoted}')

    hung = [(c, tag) for c in chat for tag, a in [('t0', c['adapter_t0'])]
            + [(f's{i + 1}', a) for i, a in enumerate(c['adapter_streams'])] if a.get('outcome') == 'timeout']
    hung_replay = [r['id'] for r in replay if r['adapter'].get('outcome') == 'timeout']
    if hung or hung_replay or dead:
        where = '; '.join(f'{c["id"]}/{tag}{received(c, tag)} (base gave {short(c["base_t0"])})' for c, tag in hung)
        fails.append('hang: ' + ', '.join(filter(None, [
            f'adapter timeouts {where}' if hung else '', f'replay timeouts {hung_replay}' if hung_replay else '',
            f'server_dead_after {dead}' + detail(failed_liveness, *case_errors(results, dead)) if dead else ''])))

    lengths = sum(a.get('finish_reason') == 'length' for _, _, a in adapter_answers)
    if adapter_answers and lengths / len(adapter_answers) > LENGTH_SHARE:
        warnings.append(f'no_stop: {lengths} of {len(adapter_answers)} adapter answers end at max tokens')
    two = sum(len(a.get('tool_calls') or []) >= 2 for _, _, a in adapter_answers)
    adapter_rate = rate([c['adapter_t0'] for c in chat])
    base_rate = rate([c['base_t0'] for c in chat])
    lines.append(f'output tokens per second (greedy answers): adapter {fmt(adapter_rate)}, base {fmt(base_rate)}; '
                 f'adapter answers with 2+ tool calls: {two} of {len(adapter_answers)}')
    if len(chat) < MIN_CHAT_CASES:
        undecided.append(f'only {len(chat)} chat cases completed, under {MIN_CHAT_CASES}')
    lines += [f'warning {w}' for w in warnings]
    if fails:
        return FAIL, fails + undecided, lines
    if undecided:
        return UNDECIDED, undecided, lines
    return PASS, [], lines


def detail(*parts: str) -> str:
    found = [p for p in parts if p]
    return f' ({"; ".join(found)})' if found else ''


def case_errors(results: dict, case_id: str) -> list[str]:
    """The server's error texts of the answers of one case, which tell a refusal from silence."""
    rows = [c for c in results.get('chat') or [] if c.get('id') == case_id]
    answers = [a for c in rows for a in [c.get('adapter_t0'), *(c.get('adapter_streams') or []), c.get('base_t0')]]
    answers += [r.get(k) for r in results.get('replay') or [] if r.get('id') == case_id for k in ('adapter', 'base')]
    texts = list(dict.fromkeys(f'{a.get("outcome")}: {a["error"]}'[:200] for a in answers
                               if a and a.get('outcome') != 'ok' and a.get('error')))
    return [f'{case_id} {t}' for t in texts[:3]]


def received(case: dict, tag: str) -> str:
    """For an answer cut at its limit, which limit, and for a streamed one how many chunks had come and when the
    last byte came: bytes up to the cut mean slow, no byte for the idle limit means silent."""
    if tag == 't0':
        return ' (not streamed, no clue whether slow or silent)'
    a = case['adapter_streams'][int(tag[1:]) - 1]
    which = 'silent, idle limit' if str(a.get('error', '')).startswith('no byte') else 'hard limit'
    last = a.get('last_byte_seconds')
    since = f', last byte {a["seconds"] - last:.0f} s before the cut' if last is not None and a.get('seconds') \
        else ', no byte'
    return f' ({which}) after {a.get("chunks", 0)} chunks{since}'


def short(answer: dict) -> str:
    if answer.get('outcome') != 'ok':
        return f'{answer.get("outcome")}'
    return f'{answer.get("finish_reason")}/{len(answer.get("tool_calls") or [])}'


def fmt(value: float | None) -> str:
    return 'n/a' if value is None else f'{value:.1f}'


def cmd_judge(args: argparse.Namespace) -> int:
    folder = Path(args.results)
    paths = [folder / 'results.json'] if (folder / 'results.json').is_file() \
        else sorted(folder.glob('*/results.json'))
    if not paths:
        raise SystemExit(f'no results.json in {folder} or its subfolders')
    verdicts = []
    for path in paths:
        results = json.loads(path.read_text())
        verdict, reasons, lines = judge(results)
        print(f'== {results.get("model")} adapter {results.get("adapter_name")} ({path})')
        for line in lines:
            print(line)
        print(f'verdict {results.get("model")}: {verdict}' + ''.join(f'\n  {r}' for r in reasons))
        verdicts.append(verdict)
    for verdict in (FAIL, UNDECIDED):
        if verdict in verdicts:
            return EXIT[verdict]
    return EXIT[PASS]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('bundle', allow_abbrev=False, help='build the upload folder of the check')
    b.add_argument('--model', required=True, choices=sorted(MODELS))
    b.add_argument('--out', required=True)
    for key in ('gen_check', 'heldout', 'select', 'entry', 'model_files', 'tokenizer'):
        b.add_argument(f'--{key.replace("_", "-")}', help='replaces the default of the model (tests)')
    b.set_defaults(fn=cmd_bundle)
    j = sub.add_parser('judge', allow_abbrev=False, help='the table and the verdict of each model')
    j.add_argument('--results', required=True)
    j.set_defaults(fn=cmd_judge)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
