"""Render sessions as the served model sees them, check that against the server's renders, and mark the loss spans.

The server is the organizers' vLLM 0.19.1 with the chat template the eval kernel copies (probe-base/
chat_template.jinja). A saved request (`requests/request_NNNN.json`) is rendered the way vLLM prepares it and
compared byte for byte, and by token count, with the kernel's own render (`request_NNNN.rendered.txt`).

A session (one request and one response per model call) becomes training windows: chains of calls whose
prompts extend each other, each call contributing the span the model wrote, from the end of its served prompt
to the first stop marker. A call whose served prompt ends with a prefill (thinking off, after a user message) is
the last call of its window, because no later prompt shows that prefill. Windows are written as token ids of the served tokenizer with labelled token ranges,
so the training machine needs neither template nor tokenizer.

Subcommands: check, chains, prompts (canary prompts as token ids), rawturn (the probe's raw model turn
against the renderer).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from transformers.utils.chat_template_utils import render_jinja_template

STOPS = ('<|tool_response>', '<turn|>')
CHANNEL_END = '<channel|>'
TOOL_CALL = '<|tool_call>'
TARGETS = ('full', 'actions')
# With thinking off the served prompt opens the model turn after a user message with an empty thought channel
# that the rendered history of the same step does not show.
PREFILLS = ('<|channel>thought\n<channel|>',)
CONTROL_STRINGS = ('<|channel>', '<channel|>', '<|tool_call>', '<tool_call|>', '<|tool_response>',
                   '<tool_response|>', '<|turn>', '<turn|>', '�')
TOKENIZER_SHA256 = 'cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f'
TOKENIZER_PATH = Path('/home/kreng/data/train/tokenizer/tokenizer.json')
CONTEXT_CHARS = 60
# The kernel writes request_NNNN.tokens.json beside each saved request, and the glob request_*.json matches both.
SAVED_REQUEST = re.compile(r'request_\d+\.json')
THOUGHT = re.compile(r'^<\|channel>thought\n(.*?)<channel\|>', re.S)
CALL = re.compile(r'<\|tool_call>call:(\w+)\{(.*?)\}<tool_call\|>', re.S)
ARG = re.compile(r'(\w+):(?:<\|"\|>(.*?)<\|"\|>|([^,}]*))', re.S)


class RenderError(ValueError):
    """A call whose render cannot be trained as it is; the message names the call."""


class TextAnswerError(RenderError):
    """A text-only answer whose span would not be what the model wrote: a dropped thought or call markup."""

    def __init__(self, call: int, reason: str):
        super().__init__(f'call {call}: {reason}')
        self.call = call


@dataclass
class Session:
    requests: list[dict]
    responses: list[dict]
    kinds: list[str] = field(default_factory=list)


def served_messages(messages: list[dict]) -> list[dict]:
    """The messages as vLLM 0.19.1 hands them to the template (chat_utils.py:1503-1516, :1555-1578)."""
    out = []
    for message in copy.deepcopy(messages):
        content = message.get('content')
        if content is None:
            message['content'] = []
        elif isinstance(content, str):
            message['content'] = [{'type': 'text', 'text': content}]
        if message.get('role') == 'assistant' and isinstance(message.get('tool_calls'), list):
            if not message['tool_calls']:
                message.pop('tool_calls')
            for call in message.get('tool_calls') or []:
                args = call['function'].get('arguments')
                if not args:
                    call['function']['arguments'] = {}
                elif isinstance(args, str):
                    call['function']['arguments'] = json.loads(args)
        out.append(message)
    return out


def render(messages: list[dict], tools: list | None, template: str, enable_thinking: bool,
           add_generation_prompt: bool = True) -> str:
    rendered, _ = render_jinja_template([served_messages(messages)], tools=tools, chat_template=template,
                                        add_generation_prompt=add_generation_prompt, bos_token='<bos>',
                                        enable_thinking=enable_thinking)
    return rendered[0]


def thinking_of(params: dict | None) -> bool:
    kwargs = ((params or {}).get('extra_body') or {}).get('chat_template_kwargs') or {}
    return bool(kwargs.get('enable_thinking'))


def read_rendered(path: Path) -> tuple[int, str]:
    """Token count and text of a kernel render; read as bytes, because read_text would turn CR LF into LF."""
    header, text = path.read_bytes().decode('utf-8').split('\n', 1)
    return int(header.split()[1]), text


def check_request(saved: dict, rendered: Path, template: str, count_tokens=None) -> dict:
    count, served = read_rendered(rendered)
    mine = render(saved['messages'], saved.get('tools'), template, thinking_of(saved.get('params')))
    at = next((i for i, (a, b) in enumerate(zip(mine, served)) if a != b), min(len(mine), len(served)))
    lo, hi = max(0, at - CONTEXT_CHARS), at + CONTEXT_CHARS
    row = {'equal': mine == served, 'first_difference': None if mine == served else at,
           'mine': mine[lo:hi], 'served': served[lo:hi]}
    if count_tokens is not None:
        row['tokens'], row['served_tokens'] = count_tokens(mine), count
    return row


def assistant_message(response: dict, ids: list[str]) -> dict:
    message = {'role': 'assistant', 'content': response.get('content') or ''}
    if response.get('reasoning'):
        message['reasoning_content'] = response['reasoning']
    if response.get('tool_calls'):
        message['tool_calls'] = [{'type': 'function', 'id': i,
                                  'function': {'name': c['name'], 'arguments': c['arguments']}}
                                 for i, c in zip(ids, response['tool_calls'])]
    return message


def from_saved_request(saved: dict) -> Session:
    """One saved request as a session: a request at every assistant message, that message as its response."""
    messages, requests, responses = saved['messages'], [], []
    for i, message in enumerate(messages):
        if message.get('role') == 'assistant':
            requests.append({'messages': messages[:i], 'tools': saved.get('tools'), 'params': saved.get('params')})
            responses.append({'message': message})
    return Session(requests, responses, ['agent'] * len(requests))


def _call_ids(rows: list[dict], k: int) -> list[str]:
    """Tool call ids of call K as the next request's history carries them, so the chain renders alike."""
    calls = rows[k]['response_record'].get('tool_calls') or []
    at = len(rows[k]['messages'])
    later = rows[k + 1]['messages'] if k + 1 < len(rows) else []
    if at < len(later) and later[at].get('role') == 'assistant':
        ids = [c.get('id') for c in later[at].get('tool_calls') or []]
        if len(ids) == len(calls) and all(ids):
            return ids
    return [f'call_{i}' for i in range(len(calls))]


def from_teacher_calls(rows: list[dict], tools_by_sha: dict) -> Session:
    """One teacher session from its calls.jsonl rows (kind, rebuilt messages, params, tools_sha256, response_record)."""
    requests, responses = [], []
    for k, row in enumerate(rows):
        record = row['response_record']
        requests.append({'messages': row['messages'], 'tools': tools_by_sha.get(row.get('tools_sha256')),
                         'params': row.get('params')})
        response = {'message': assistant_message(record, _call_ids(rows, k))}
        if record.get('finish_reason'):
            response['finish_reason'] = record['finish_reason']
        responses.append(response)
    return Session(requests, responses, [row.get('kind', 'agent') for row in rows])


def _response_message(response: dict) -> dict:
    if 'message' in response:
        return response['message']
    return assistant_message(response, [f'call_{i}' for i in range(len(response.get('tool_calls') or []))])


def _without_thoughts(messages: list[dict]) -> list[dict]:
    return [{k: v for k, v in m.items() if k not in ('reasoning', 'reasoning_content')} for m in messages]


def without_beside_text(messages: list[dict]) -> list[dict]:
    """The messages with no text in an assistant message that has tool calls. The template renders an absent text
    as it renders None or a blank string, so the result renders as the same messages recorded without that text."""
    return [{k: v for k, v in m.items() if k != 'content'} if m.get('role') == 'assistant' and m.get('tool_calls')
            else m for m in messages]


def _check_text_answer(k: int, answer: dict, thinking: bool) -> None:
    if thinking and (answer.get('reasoning') or answer.get('reasoning_content')):
        # The served template renders a thought only beside tool calls, so the span would teach an unthought answer.
        raise TextAnswerError(k, 'a text answer whose thought the template does not render')
    found = [s for s in CONTROL_STRINGS if s in (answer.get('content') or '')]
    if found:
        raise TextAnswerError(k, f'a text answer with control markup {found[0]!r}')


def _span_start(prompt: str, full: str) -> int | None:
    """Where the model's own text starts in FULL: after the prompt, or where a prefill tail of it begins."""
    if full.startswith(prompt):
        return len(prompt)
    for tail in PREFILLS:
        if prompt.endswith(tail) and full.startswith(prompt[:-len(tail)]):
            return len(prompt) - len(tail)
    return None


def _stop_end(text: str, start: int) -> int | None:
    ends = [at + len(stop) for stop in STOPS if (at := text.find(stop, start)) >= 0]
    return min(ends) if ends else None


def action_start(text: str, start: int) -> int | None:
    """Where the span of the answer at START begins when its thought is context: after the thought's close marker
    and any newline written after it; START for an answer without a thought; None when nothing but the stop follows
    the thought. Some templates open the thought in the generation prompt, so the close is looked for before the
    first tool call, not only after an opening marker at START."""
    close, call = text.find(CHANNEL_END, start), text.find(TOOL_CALL, start)
    if close < 0 or 0 <= call < close:
        return start
    after = close + len(CHANNEL_END)
    while text.startswith('\n', after):
        after += 1
    rest = text[after:]
    for stop in STOPS:
        rest = rest.removesuffix(stop)
    return after if rest.strip() else None


def windows(session: Session, template: str, thoughts: str = 'keep', beside: str = 'refuse',
            skip=frozenset(), targets: str = 'full') -> list[dict]:
    """Training windows: chains of requests whose prompts extend each other, with the spans the model wrote.
    BESIDE says what to do with text beside a tool call: refuse the session, or strip that text from every answer
    and history before rendering. A call index in SKIP stays in its window as context but gets no span, and the
    checks of what a span would teach do not apply to it; a window without a span is left out. TARGETS full spans
    the whole answer; actions starts each span after the answer's thought (action_start), so the thought, its
    markers included, is context in the same windows."""
    if thoughts not in ('keep', 'drop'):
        raise ValueError(f'thoughts must be keep or drop, not {thoughts}')
    if beside not in ('refuse', 'strip'):
        raise ValueError(f'beside must be refuse or strip, not {beside}')
    if targets not in TARGETS:
        raise ValueError(f'targets must be full or actions, not {targets}')
    out, current, closed = [], None, False
    for k, (request, response) in enumerate(zip(session.requests, session.responses)):
        kind = session.kinds[k] if k < len(session.kinds) else 'agent'
        if kind != 'agent' or response.get('finish_reason') == 'length':
            continue
        messages = request['messages'] + [_response_message(response)]
        if beside == 'strip':
            # A model trained so never writes such text, so the histories it is served hold none either.
            messages = without_beside_text(messages)
        answer = messages[-1]
        thinking = thinking_of(request.get('params')) and thoughts == 'keep'
        trained = k not in skip
        if trained and answer.get('tool_calls') and (answer.get('content') or '').strip():
            # The template writes such text after the tool results and closes the turn there, which no
            # prompt of the session continues.
            raise RenderError(f'call {k}: text beside a tool call')
        if trained and not answer.get('tool_calls'):
            _check_text_answer(k, answer, thinking)
        if thoughts == 'drop':
            messages = _without_thoughts(messages)
        prompt = render(messages[:-1], request.get('tools'), template, thinking)
        full = render(messages, request.get('tools'), template, thinking, add_generation_prompt=False)
        base = _span_start(prompt, full)
        if base is None:
            raise RenderError(f'call {k}: the prompt is not a prefix of the prompt with its answer')
        end = _stop_end(full, base)
        if end is None:
            raise RenderError(f'call {k}: the answer has no stop marker')
        # After a prefill the span still follows the served prompt; no later prompt shows that prefill, so
        # the call closes its window.
        text = prompt + full[base:end]
        if closed or current is None or not text.startswith(current['text']) or len(prompt) < len(current['text']):
            current = {'calls': [], 'spans': [], 'text': ''}
            out.append(current)
        start = len(prompt) if targets == 'full' or not trained else action_start(text, len(prompt))
        if trained and start is not None:
            current['calls'].append(k)
            current['spans'].append((start, len(text)))
        current['text'] = text
        closed = base < len(prompt)
    # Context after the last span adds no loss, only tokens; without SKIP every window already ends at its last span.
    return [{**w, 'text': w['text'][:w['spans'][-1][1]]} for w in out if w['spans']]


def token_labels(tokenizer, text: str, spans, template_newline: str = 'context') -> tuple[list[int], list[bool]]:
    """Token ids of TEXT and, per token, whether the model wrote it (inside a span)."""
    if template_newline not in ('context', 'train'):
        raise ValueError(f'template_newline must be context or train, not {template_newline}')
    encoding = tokenizer.encode(text, add_special_tokens=False)
    labels = [False] * len(encoding.ids)
    for start, end in spans:
        for i, (a, b) in enumerate(encoding.offsets):
            if a < start < b or a < end < b:
                raise RenderError(f'token {i} crosses a span boundary')
            if start <= a and b <= end:
                labels[i] = True
    if template_newline == 'context':
        for i, piece in enumerate(encoding.tokens[1:], start=1):
            # The template writes a newline before <channel|> that the model does not always emit; it merges
            # with the model's own trailing newlines into one token, so that whole token is context.
            if piece == CHANNEL_END and encoding.tokens[i - 1].strip('\n') == '':
                labels[i - 1] = False
    return encoding.ids, labels


def token_spans(labels: list[bool]) -> list[list[int]]:
    spans, start = [], None
    for i, keep in enumerate(labels + [False]):
        if keep and start is None:
            start = i
        elif not keep and start is not None:
            spans.append([start, i])
            start = None
    return spans


def window_record(window: dict, tokenizer, /, **meta) -> dict:
    """One line of a windows file: META plus token ids and the labelled token ranges."""
    ids, labels = token_labels(tokenizer, window['text'], window['spans'])
    spans = token_spans(labels)
    return {**meta, 'input_ids': ids, 'spans': spans, 'tokens': len(ids), 'labelled': sum(b - a for a, b in spans)}


def _prompt_row(name: str, messages: list[dict], tools: list | None, thinking: bool, template: str,
                tokenizer) -> dict:
    body = {'messages': messages}
    if tools:
        body['tools'] = tools
    body['chat_template_kwargs'] = {'enable_thinking': thinking}
    text = render(messages, tools, template, thinking)
    return {'name': name, 'body': body, 'input_ids': tokenizer.encode(text, add_special_tokens=False).ids}


def canary_prompts(template: str, tokenizer, first_request: dict | None = None) -> list[dict]:
    """The canary requests of A7: four probe prompts with thinking off, and optionally a first request."""
    from devset_kernel import PROBE_PROMPTS
    rows = [_prompt_row(f'probe{i}', [{'role': 'user', 'content': prompt}], None, False, template, tokenizer)
            for i, prompt in enumerate(PROBE_PROMPTS[:4])]
    if first_request is not None:
        rows.append(_prompt_row('first_request', first_request['messages'], first_request.get('tools'),
                                thinking_of(first_request.get('params')), template, tokenizer))
    return rows


def parse_raw_turn(text: str) -> dict:
    """A response record from the model's raw output: optional thought, then tool call blocks."""
    thought = THOUGHT.match(text)
    calls = []
    for name, args in CALL.findall(text):
        values = {}
        for key, quoted, bare in ARG.findall(args):
            values[key] = quoted if quoted or not bare else json.loads(bare)
        calls.append({'name': name, 'arguments': json.dumps(values)})
    return {'reasoning': thought.group(1) if thought else None, 'content': '', 'tool_calls': calls}


def raw_turn_check(turn: dict, messages: list[dict], tools: list, template: str, thinking: bool) -> dict:
    """Compare the model's raw turn with the renderer's span for the same parsed response."""
    params = {'extra_body': {'chat_template_kwargs': {'enable_thinking': thinking}}}
    session = Session([{'messages': messages, 'tools': tools, 'params': params}], [parse_raw_turn(turn['text'])],
                      ['agent'])
    (window,) = windows(session, template)
    start, end = window['spans'][0]
    mine, model = window['text'][start:end], turn['text']
    for stop in STOPS:
        mine, model = mine.removesuffix(stop), model.removesuffix(stop)
    return {'equal': mine == model, 'model': model, 'renderer': mine}


def load_tokenizer(path: str):
    from tokenizers import Tokenizer
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != TOKENIZER_SHA256:
        print(f'warning: {path} has sha256 {digest}, not the served tokenizer {TOKENIZER_SHA256}', file=sys.stderr)
    return Tokenizer.from_file(path)


def saved_requests(dirs: list[str]) -> list[Path]:
    return [f for d in dirs for f in sorted(Path(d).glob('request_*.json')) if SAVED_REQUEST.fullmatch(f.name)]


def cmd_check(args) -> int:
    template = Path(args.template).read_text()
    count = None
    if args.tokenizer:
        tok = load_tokenizer(args.tokenizer)
        count = lambda text: len(tok.encode(text, add_special_tokens=False).ids)
    equal = differ = 0
    for f in saved_requests(args.dirs):
        row = check_request(json.loads(f.read_text()), f.with_suffix('.rendered.txt'), template, count)
        counts = f' tokens {row["tokens"]} served {row["served_tokens"]}' if count else ''
        if row['equal'] and row.get('tokens') == row.get('served_tokens'):
            equal += 1
            print(f'{f}: equal{counts}')
            continue
        differ += 1
        where = 'bytes equal' if row['equal'] else f'DIFFERS at {row["first_difference"]}'
        print(f'{f}: {where}{counts}')
        if not row['equal']:
            print(f'  mine:   {row["mine"]!r}')
            print(f'  served: {row["served"]!r}')
    print(f'{equal} equal, {differ} differing, of {equal + differ}')
    return 1 if differ else 0


def cmd_chains(args) -> int:
    template = Path(args.template).read_text()
    tok = load_tokenizer(args.tokenizer)
    totals = {'requests': 0, 'errors': 0, 'windows': 0, 'spans': 0, 'tokens': 0, 'labelled': 0}
    records = []
    for f in saved_requests(args.dirs):
        saved = json.loads(f.read_text())
        if len(saved['messages']) < args.min_messages:
            continue
        totals['requests'] += 1
        try:
            found = windows(from_saved_request(saved), template, args.thoughts)
        except RenderError as e:
            totals['errors'] += 1
            print(f'{f}: RenderError {e}')
            continue
        for i, window in enumerate(found):
            row = window_record(window, tok, source=str(f), window=i)
            records.append(row)
            totals['windows'] += 1
            totals['spans'] += len(window['spans'])
            totals['tokens'] += row['tokens']
            totals['labelled'] += row['labelled']
            print(f'{f}: window {i} calls {window["calls"]} spans {len(window["spans"])} '
                  f'tokens {row["tokens"]} labelled {row["labelled"]}')
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(''.join(json.dumps(r) + '\n' for r in records))
    share = totals['labelled'] / totals['tokens'] if totals['tokens'] else 0.0
    print(f'{totals["requests"]} requests, {totals["errors"]} with RenderError, {totals["windows"]} windows, '
          f'{totals["spans"]} spans, {totals["labelled"]} of {totals["tokens"]} tokens labelled ({share:.1%})')
    return 0


def cmd_prompts(args) -> int:
    template = Path(args.template).read_text()
    first = json.loads(Path(args.request).read_text()) if args.request else None
    rows = canary_prompts(template, load_tokenizer(args.tokenizer), first)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    print(f'{len(rows)} prompts written to {args.out}: ' + ', '.join(f'{r["name"]} {len(r["input_ids"])}' for r in rows))
    return 0


def cmd_rawturn(args) -> int:
    from devset_kernel import RAW_TURN_MESSAGES, RAW_TURN_TOOL
    template = Path(args.template).read_text()
    turns = json.loads(Path(args.raw_turn).read_text())
    differ = 0
    for i, turn in enumerate(turns if isinstance(turns, list) else [turns]):
        if 'error' in turn:
            print(f'{args.raw_turn} turn {i}: skipped, the kernel recorded {turn["error"]}')
            continue
        row = raw_turn_check(turn, RAW_TURN_MESSAGES, [RAW_TURN_TOOL], template, bool(turn.get('thinking', False)))
        if row['equal']:
            print(f'{args.raw_turn} turn {i}: equal')
            continue
        differ += 1
        print(f'{args.raw_turn} turn {i}: DIFFERS')
        print(f'  model:    {row["model"]!r}')
        print(f'  renderer: {row["renderer"]!r}')
    return 1 if differ else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='command', required=True)
    check = sub.add_parser('check', help='compare renders of saved requests with the kernel renders')
    check.add_argument('dirs', nargs='+')
    check.add_argument('--template', required=True)
    check.add_argument('--tokenizer')
    check.set_defaults(func=cmd_check)
    chains = sub.add_parser('chains', help='training windows of the saved requests')
    chains.add_argument('dirs', nargs='+')
    chains.add_argument('--template', required=True)
    chains.add_argument('--tokenizer', required=True)
    chains.add_argument('--thoughts', choices=('keep', 'drop'), default='keep')
    chains.add_argument('--min-messages', type=int, default=12)
    chains.add_argument('--out')
    chains.set_defaults(func=cmd_chains)
    prompts = sub.add_parser('prompts', help='canary prompts as token ids')
    prompts.add_argument('--template', required=True)
    prompts.add_argument('--tokenizer', required=True)
    prompts.add_argument('--request')
    prompts.add_argument('--out', required=True)
    prompts.set_defaults(func=cmd_prompts)
    rawturn = sub.add_parser('rawturn', help='the probe raw turn against the renderer')
    rawturn.add_argument('raw_turn')
    rawturn.add_argument('--template', required=True)
    rawturn.set_defaults(func=cmd_rawturn)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
