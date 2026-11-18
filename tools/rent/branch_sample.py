#!/usr/bin/env python3
"""Sample next steps at recorded states from the server on this machine.

  branch_sample.py --states states.jsonl --out samples.jsonl [--port 8000] [--n 8] [--temperature 1.0]
                   [--max-tokens N] [--concurrency 6] [--request-seconds 180] [--model ID] [--no-append]
                   [--limit N] [--max-failures 12]

Runs on the rented machine, standard library only, against http://127.0.0.1:PORT/v1/chat/completions. The states
file is one that tools/branch_states.py states or slips wrote. Each state is sent --n times, one request per
sample, at most --concurrency at once: the recorded messages, plus one user message with the state's append text
unless it is null or --no-append is given; the recorded tool declarations; the recorded parameters with extra_body
merged into the body as the OpenAI client sends it, except temperature (--temperature). The output limit is the
one recorded in the state's own parameters, under its recorded name, so an answer has the room the recorded call
had; --max-tokens lowers it. --model replaces the recorded model id; --limit takes the first N states.

Each answer is one JSON line of --out, written and flushed when it arrives: state, sample, appended, temperature,
max_tokens (the limit that was sent), seconds, status, and either message (the assistant message as the server
gave it), finish_reason and usage, or error. A second start with the same --out sends only the samples that have
no line with a message, so a stop loses nothing and a failed request is tried again; a line cut by a stop is
closed with a newline first and skipped. A file whose lines were made with another temperature, another output
limit or the other arm (with or without the append text) is refused, so runs at three temperatures are three
files. The run stops after --max-failures failed requests in a row, or at the first answer with HTTP 401 or 403.
The request limit is the socket's: a server that sends nothing for --request-seconds ends the request.

The token comes from the environment variable VLLM_API_KEY, without the whitespace around it, and goes into the
Authorization header only. A token that holds whitespace or a control character is refused before any request,
without being shown. The token is never printed or written: an error of the server is written with the token
taken out before the text is cut, and an error of this side is written as its type and the system's message, never
as the exception's own text, which can hold the header. Progress lines start with 'sample:' and hold no message
text; the last line is 'sample: done' or 'sample: FAIL <reason>'.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import sys
import threading
import time
from pathlib import Path

TOKEN_ENV = 'VLLM_API_KEY'
LIMIT_KEYS = ('max_completion_tokens', 'max_tokens')
ERROR_CHARS = 500


def say(line: str) -> None:
    print(f'sample: {line}', flush=True)


def read_token() -> str | None:
    """The token of the environment, stripped; None when there is none. No message holds any of it."""
    token = (os.environ.get(TOKEN_ENV) or '').strip()
    if any(c.isspace() or not c.isprintable() for c in token):
        raise ValueError(f'{TOKEN_ENV} holds whitespace or a control character inside it; nothing sent')
    return token or None


def redact(text: str, token: str | None) -> str:
    if not token:
        return text
    # The JSON form too: a server may echo the header inside a quoted string.
    for form in (token, json.dumps(token)[1:-1]):
        text = text.replace(form, '[token]')
    return text


def output_limit(state: dict, cap: int | None) -> tuple[str, int | None]:
    """The name and value of the output limit to send: the state's recorded one, at most CAP."""
    params = state.get('params') or {}
    recorded = {**params, **(params.get('extra_body') or {})}
    name = next((k for k in LIMIT_KEYS if isinstance(recorded.get(k), int)), 'max_tokens')
    limit = recorded.get(name) if isinstance(recorded.get(name), int) else None
    if cap is not None:
        limit = cap if limit is None else min(limit, cap)
    return name, limit


def request_body(state: dict, temperature: float, max_tokens: int | None, model: str | None, append: bool) -> dict:
    params = state.get('params') or {}
    body = {k: v for k, v in params.items() if k != 'extra_body'}
    body.update(params.get('extra_body') or {})
    for key in LIMIT_KEYS:
        body.pop(key, None)
    name, limit = output_limit(state, max_tokens)
    if limit is not None:
        body[name] = limit
    messages = list(state['messages'])
    if append and state.get('append'):
        messages.append({'role': 'user', 'content': state['append']})
    body.update(model=model or state['model'], messages=messages, tools=state['tools'], temperature=temperature)
    return body


def ask(port: int, body: dict, token: str | None, seconds: float) -> dict:
    """One request on its own connection; the answer's message, or the error, never the token."""
    out = {'status': None}
    headers = {'Content-Type': 'application/json'}
    if token:
        headers['Authorization'] = f'Bearer {token}'
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=seconds)
    start = time.monotonic()
    raw = None
    try:
        conn.request('POST', '/v1/chat/completions', body=json.dumps(body).encode(), headers=headers)
        resp = conn.getresponse()
        out['status'] = resp.status
        raw = resp.read()
    except OSError as exc:
        out['error'] = type(exc).__name__ + (f': {exc.strerror}' if exc.strerror else '')
    except Exception as exc:  # noqa: BLE001
        # http.client names the header's value in its own text ("Invalid header value b'Bearer ...'").
        out['error'] = type(exc).__name__
    finally:
        conn.close()
    if raw is not None:
        try:
            data = json.loads(raw)
            choice = data['choices'][0] if out['status'] == 200 and data.get('choices') else None
        except (ValueError, AttributeError, TypeError, KeyError, IndexError):
            data, choice = None, None
            out['error'] = f'an answer that is not JSON of the expected form ({len(raw)} bytes)'
        if isinstance(choice, dict):
            out.update(message=choice.get('message'), finish_reason=choice.get('finish_reason'),
                       usage=data.get('usage'))
        elif data is not None:
            out['error'] = redact(json.dumps(data.get('error', data)), token)[:ERROR_CHARS]
    out['seconds'] = round(time.monotonic() - start, 3)
    return out


def read_states(path: Path, limit: int | None) -> list[dict]:
    states = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for state in states:
        missing = [k for k in ('id', 'messages', 'tools', 'model') if not state.get(k)]
        if missing:
            raise ValueError(f'state {state.get("id")!r} lacks {", ".join(missing)}')
    return states[:limit] if limit else states


def answered(path: Path, settings: dict[str, dict]) -> set[tuple]:
    """The samples --out already answers. SETTINGS gives per state what this start would send (appended,
    temperature, max_tokens); a line made with other values refuses the file, so one file is one arm at one
    temperature and one output limit."""
    done = set()
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                # A line cut by a stop in the middle of a write; its sample is sent again.
                continue
            if not isinstance(row, dict) or row.get('state') not in settings:
                continue
            for name, value in settings[row['state']].items():
                if row.get(name) != value:
                    raise ValueError(f'{path} holds samples made with {name} {row.get(name)!r}, this start has '
                                     f'{value!r}; give another --out')
            if isinstance(row.get('message'), dict):
                done.add((row.get('state'), row.get('sample')))
    return done


def close_cut_line(path: Path) -> None:
    """A stop in the middle of a write leaves a line without its end; the next row must not join it."""
    if path.is_file() and path.stat().st_size:
        with path.open('rb+') as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b'\n':
                f.write(b'\n')


def run(args: argparse.Namespace, token: str | None) -> int:
    states = read_states(Path(args.states), args.limit)
    out = Path(args.out)
    settings = {s['id']: {'appended': bool(not args.no_append and s.get('append')), 'temperature': args.temperature,
                          'max_tokens': output_limit(s, args.max_tokens)[1]} for s in states}
    done = answered(out, settings)
    jobs = [(state, i) for state in states for i in range(args.n) if (state['id'], i) not in done]
    limits = sorted({str(s['max_tokens']) for s in settings.values()})
    say(f'{len(states)} states, {args.n} samples each, temperature {args.temperature:g}, output limit '
        f'{", ".join(limits)}; {len(jobs)} requests to send, {len(done)} answered before; '
        f'token {"set" if token else "not set"}')
    if not jobs:
        say('done')
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    close_cut_line(out)
    lock, stop = threading.Lock(), threading.Event()
    count = {'ok': 0, 'failed': 0, 'in_a_row': 0, 'no_tool_call': 0, 'length': 0}
    reason = []

    def one(state: dict, i: int) -> None:
        if stop.is_set():
            return
        body = request_body(state, args.temperature, args.max_tokens, args.model, not args.no_append)
        answer = ask(args.port, body, token, args.request_seconds)
        row = {'state': state['id'], 'sample': i, **settings[state['id']], **answer}
        with lock:
            with out.open('a') as f:
                f.write(json.dumps(row) + '\n')
                f.flush()
            if isinstance(answer.get('message'), dict):
                count['ok'] += 1
                count['in_a_row'] = 0
                count['no_tool_call'] += not answer['message'].get('tool_calls')
                count['length'] += answer.get('finish_reason') == 'length'
            else:
                count['failed'] += 1
                count['in_a_row'] += 1
                if answer['status'] in (401, 403) and not stop.is_set():
                    reason.append(f'the server answered HTTP {answer["status"]}; is {TOKEN_ENV} its token?')
                    stop.set()
                elif count['in_a_row'] >= args.max_failures and not stop.is_set():
                    reason.append(f'{count["in_a_row"]} requests failed in a row, the last: {answer.get("error")}')
                    stop.set()
            total = count['ok'] + count['failed']
            if total % args.progress == 0 or total == len(jobs):
                say(f'{total}/{len(jobs)}: {count["ok"]} answered, {count["failed"]} failed, '
                    f'{count["no_tool_call"]} without a tool call, {count["length"]} at the length limit')

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(one, state, i) for state, i in jobs]
        try:
            for future in concurrent.futures.as_completed(futures):
                future.result()
        except KeyboardInterrupt:
            stop.set()
            for future in futures:
                future.cancel()
            reason.append('interrupted')
    if reason:
        say(f'FAIL {reason[0]}; {count["ok"]} answers of this start are in {out}')
        return 1
    say(f'{count["ok"]} answered, {count["failed"]} failed (start again with the same --out to send those); '
        f'samples in {out}')
    say('done')
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument('--states', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--n', type=int, default=8, help='samples per state')
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--max-tokens', type=int, help='lower the output limit recorded in each state to this')
    ap.add_argument('--concurrency', type=int, default=6)
    ap.add_argument('--request-seconds', type=float, default=180.0)
    ap.add_argument('--model', help='the id the server lists (default: the recorded one)')
    ap.add_argument('--no-append', action='store_true', help='send the recorded request without the append text')
    ap.add_argument('--limit', type=int, help='only the first N states')
    ap.add_argument('--max-failures', type=int, default=12, help='failed requests in a row that stop the run')
    ap.add_argument('--progress', type=int, default=50, help='answers between progress lines')
    args = ap.parse_args(argv)
    if min(args.n, args.concurrency, args.max_failures, args.progress, args.max_tokens or 1) < 1:
        ap.error('--n, --concurrency, --max-tokens, --max-failures and --progress must be at least 1')
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    token = None
    try:
        token = read_token()
        return run(args, token)
    except (OSError, ValueError) as exc:
        say(redact(f'FAIL {type(exc).__name__}: {exc}', token))
        return 1


if __name__ == '__main__':
    sys.exit(main())
