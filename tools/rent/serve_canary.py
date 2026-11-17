"""Serve one trained adapter with the scorer's vLLM command on a rented card and record what the server answers.

  serve_canary.py --work W --model-dir M --adapter-dir A --adapter-name N --cases cases.json --out OUT
                  [--max-minutes 35] [--port 8000]

Runs on the machine with the virtual environment's python (tools/rent/serve_setup.sh built it); the client part is
standard library only. It starts the server as a child in its own process group (log in OUT/vllm_server.log), waits
for /health and /v1/models, then runs two phases from cases.json (tools/serve_check.py bundle wrote it):
  replay: each held-out prompt as token ids on /v1/completions, greedy, for the adapter and for the base model;
  chat:   each saved request on /v1/chat/completions: for the adapter one greedy answer and three streamed answers
          with the entry's parameters (seeds 1, 2, 3, sent at once), and one greedy answer of the base model.
Every request has a time limit; after a request group with a timeout or a refused connection, and after the last
case, a ten-token completion on the base model asks whether the server still answers. When the server process has
ended, the run stops with server_exit set (its exit code, the case after which it was seen, the server log's last
lines); when the process lives but refuses the liveness request (refused connection or an error answer) for
--exit-seconds, with server_refuses_after; when it lives and the liveness request times out, with
server_dead_after. The budget of --max-minutes counts from the moment the server is ready; cases left when it is used
are skipped.
OUT/results.json is rewritten after every case. Progress lines start with 'canary:' and never hold message text; the
last line is 'canary: done' or 'canary: FAIL <reason>'.
"""

from __future__ import annotations

import argparse
import http.client
import importlib.util
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

LOG_LINE = re.compile(r'LoRA|lora|Traceback|ERROR|KV cache')
MAX_LOG_LINES = 300
MAX_LOG_CHARS = 500
TAIL_LINES = 50
LIVENESS_PROMPT = 'The capital of France is'
SEEDS = (1, 2, 3)
# The scorer's reasoning configuration, as its build_cmd serializes it with json.dumps.
REASONING_CONFIG = json.dumps({'reasoning_start_str': '<|channel>', 'reasoning_end_str': '<channel|>'})


def say(line: str) -> None:
    print(f'canary: {line}', flush=True)


def server_command(python: str, model_dir: str, port: int, adapter_name: str, adapter_dir: str) -> list[str]:
    """The scorer's VllmServer.build_cmd for one card and one adapter of rank 16 (no tensor-parallel flag)."""
    return [python, '-m', 'vllm.entrypoints.openai.api_server', '--model', model_dir, '--host', '127.0.0.1',
            '--port', str(port), '--max-model-len', '32768', '--dtype', 'bfloat16', '--gpu-memory-utilization',
            '0.9', '--enable-auto-tool-choice', '--tool-call-parser', 'gemma4', '--reasoning-parser', 'gemma4',
            '--reasoning-config', REASONING_CONFIG, '--no-scheduler-reserve-full-isl', '--enable-lora',
            '--max-loras', '1', '--max-lora-rank', '16', '--lora-modules', f'{adapter_name}={adapter_dir}']


def server_env(work: str) -> dict:
    """The scorer's build_env puts torch's lib folder first on LD_LIBRARY_PATH; caches stay inside WORK."""
    env = dict(os.environ)
    env.setdefault('HF_HOME', str(Path(work) / 'hf-home'))
    env.setdefault('VLLM_CACHE_ROOT', str(Path(work) / 'vllm-cache'))
    spec = importlib.util.find_spec('torch')
    if spec and spec.origin:
        lib = Path(spec.origin).parent / 'lib'
        if lib.is_dir():
            env['LD_LIBRARY_PATH'] = f'{lib}:{env["LD_LIBRARY_PATH"]}' if env.get('LD_LIBRARY_PATH') else str(lib)
    return env


class Client:
    """HTTP to the local server. Each request runs on its own connection with a watchdog that shuts the socket at
    the hard limit, so a server that sends nothing, or sends slowly, cannot hold the canary past it."""

    def __init__(self, port: int, limit: float, idle: float):
        self.port, self.limit, self.idle = port, limit, idle

    def get(self, path: str, timeout: float) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=timeout)
        try:
            conn.request('GET', path)
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def post(self, path: str, body: dict, stream: bool = False, limit: float | None = None) -> dict:
        limit = self.limit if limit is None else limit
        out = {'outcome': 'error', 'seconds': None, 'status': None}
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=min(limit, self.idle) if stream else limit)
        fired = threading.Event()
        # http.client drops conn.sock when an answer has no length and is not chunked; the response still reads the
        # socket, so the watchdog keeps its own reference.
        held = []

        def shut() -> None:
            fired.set()
            for sock in held or [conn.sock]:
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass

        timer = threading.Timer(limit, shut)
        start = time.monotonic()
        timer.start()
        try:
            conn.request('POST', path, body=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
            held.append(conn.sock)
            if fired.is_set():
                shut()
            resp = conn.getresponse()
            out['status'] = resp.status
            if stream and resp.status == 200:
                read_stream(resp, out, start, limit)
            else:
                read_whole(resp.read(), resp.status, out)
        except (socket.timeout, TimeoutError):
            silent = stream and time.monotonic() - start < limit
            out['outcome'], out['error'] = 'timeout', f'no byte for {self.idle:g} s' if silent else f'over {limit:g} s'
        except (OSError, http.client.HTTPException, ValueError) as exc:
            out['outcome'], out['error'] = 'error', f'{type(exc).__name__}: {exc}'[:300]
        except Exception as exc:  # noqa: BLE001
            # An answer of an unexpected shape is one failed answer, not the end of the run.
            out['outcome'], out['error'] = 'error', f'{type(exc).__name__} reading the answer: {exc}'[:300]
        finally:
            timer.cancel()
            conn.close()
        if fired.is_set():
            out['outcome'], out['error'] = 'timeout', f'over {limit:g} s'
        out['seconds'] = round(time.monotonic() - start, 3)
        return out


def tool_call_rows(calls: list[dict]) -> list[dict]:
    rows = []
    for call in calls:
        function = call.get('function') or {}
        arguments = function.get('arguments')
        arguments = arguments if isinstance(arguments, str) else json.dumps(arguments)
        try:
            parsed = isinstance(json.loads(arguments), dict)
        except (TypeError, ValueError):
            parsed = False
        rows.append({'name': function.get('name'), 'arguments': arguments, 'arguments_json': parsed})
    return rows


def read_whole(raw: bytes, status: int, out: dict) -> None:
    try:
        data = json.loads(raw)
    except ValueError:
        out['outcome'], out['error'] = 'error', f'HTTP {status}: an answer that is not JSON ({len(raw)} bytes)'
        return
    if status != 200 or 'choices' not in data:
        out['outcome'], out['error'] = 'http_error', json.dumps(data.get('error', data))[:500]
        return
    choice = data['choices'][0]
    message = choice.get('message')
    out.update(outcome='ok', finish_reason=choice.get('finish_reason'), usage=data.get('usage'))
    if message is None:
        out['text'] = choice.get('text')
        return
    out['content'] = message.get('content')
    out['reasoning_content'] = message.get('reasoning_content') or message.get('reasoning')
    out['tool_calls'] = tool_call_rows(message.get('tool_calls') or [])


def read_stream(resp, out: dict, start: float, limit: float = float('inf')) -> None:
    """Server-sent events of a streamed chat answer, joined as the OpenAI client joins them."""
    content, reasoning, calls, chunks = [], [], {}, 0
    finish, usage = None, None
    while True:
        line = resp.readline()
        if not line:
            break
        # Kept for every line, keep-alive comments too: a cut stream tells a slow answer from a silent one.
        out['last_byte_seconds'] = round(time.monotonic() - start, 3)
        if time.monotonic() - start > limit:
            raise TimeoutError
        line = line.strip()
        if not line.startswith(b'data:'):
            continue
        payload = line[5:].strip()
        if payload == b'[DONE]':
            out['done'] = True
            break
        chunks += 1
        # Kept as it grows: a stream cut at the time limit still tells a slow answer from a silent one.
        out['chunks'] = chunks
        if chunks == 1:
            out['first_byte_seconds'] = round(time.monotonic() - start, 3)
        data = json.loads(payload)
        if 'error' in data:
            out['error'] = json.dumps(data['error'])[:500]
            continue
        usage = data.get('usage') or usage
        for choice in data.get('choices') or []:
            delta = choice.get('delta') or {}
            content.append(delta.get('content') or '')
            reasoning.append(delta.get('reasoning_content') or delta.get('reasoning') or '')
            for call in delta.get('tool_calls') or []:
                slot = calls.setdefault(call.get('index', 0), {'function': {'name': None, 'arguments': ''}})
                function = call.get('function') or {}
                if function.get('name'):
                    slot['function']['name'] = function['name']
                slot['function']['arguments'] += function.get('arguments') or ''
            finish = choice.get('finish_reason') or finish
    out.update(outcome='ok' if out.get('done') and 'error' not in out else 'error', chunks=chunks,
               finish_reason=finish, usage=usage, content=''.join(content),
               reasoning_content=''.join(reasoning) or None,
               tool_calls=tool_call_rows([calls[i] for i in sorted(calls)]))
    if not out.get('done') and 'error' not in out:
        out['error'] = 'the stream ended before [DONE]'


def flat_params(params: dict, **override) -> dict:
    """The harness's parameters as the JSON body the OpenAI client sends: extra_body merged into the top level."""
    body = {k: v for k, v in params.items() if k != 'extra_body'}
    body.update(params.get('extra_body') or {})
    body.update(override)
    return body


class Canary:
    def __init__(self, args: argparse.Namespace, cases: dict):
        self.args, self.cases = args, cases
        self.out = Path(args.out)
        self.client = Client(args.port, args.request_seconds, args.idle_seconds)
        self.proc = None
        self.log = None
        self.results = {
            'model': cases.get('model'), 'adapter_name': args.adapter_name, 'base_id': args.model_dir,
            'tools': cases.get('tools'), 'params': cases.get('params'),
            'limits': {'request_seconds': args.request_seconds, 'idle_seconds': args.idle_seconds,
                       'liveness_seconds': args.liveness_seconds, 'exit_seconds': args.exit_seconds,
                       'max_minutes': args.max_minutes, 'startup_minutes': args.startup_minutes},
            'command': None, 'startup_seconds': None, 'models_listed': None, 'log_lines': [],
            'replay': [], 'chat': [], 'liveness': [], 'server_dead_after': None, 'server_exit': None,
            'server_refuses_after': None, 'log_tail': [],
            'skipped': {'replay': 0, 'chat': 0}, 'budget_used': False, 'finished': False, 'fail': None}

    def write(self) -> None:
        tmp = self.out / 'results.json.tmp'
        tmp.write_text(json.dumps(self.results, indent=1) + '\n')
        tmp.replace(self.out / 'results.json')

    def start(self) -> bool:
        if self.args.server_command:
            command = json.loads(self.args.server_command)
        else:
            command = server_command(self.args.python, self.args.model_dir, self.args.port, self.args.adapter_name,
                                     self.args.adapter_dir)
        self.results['command'] = command
        self.log = (self.out / 'vllm_server.log').open('w')
        say(f'starting the server on port {self.args.port}, log {self.out / "vllm_server.log"}')
        started = time.monotonic()
        self.proc = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     start_new_session=True, env=server_env(self.args.work), cwd=self.args.work)
        deadline = started + self.args.startup_minutes * 60
        last = 0.0
        while time.monotonic() < deadline:
            code = self.proc.poll()
            if code is not None:
                self.fail(f'the server ended with exit {code} before it was ready; see {self.out}/vllm_server.log')
                return False
            if self.ready():
                self.results['startup_seconds'] = round(time.monotonic() - started, 1)
                say(f'ready after {self.results["startup_seconds"]} s; models {self.results["models_listed"]}')
                self.read_log()
                self.write()
                return True
            if time.monotonic() - last >= 60:
                last = time.monotonic()
                say(f'waiting for the server, {last - started:.0f} s')
            time.sleep(self.args.poll_seconds)
        self.fail(f'the server was not ready within {self.args.startup_minutes:g} minutes')
        return False

    def ready(self) -> bool:
        try:
            status, _ = self.client.get('/health', 5)
            if status != 200:
                return False
            status, raw = self.client.get('/v1/models', 5)
            if status != 200:
                return False
            self.results['models_listed'] = [m.get('id') for m in json.loads(raw).get('data') or []]
            return True
        except (OSError, http.client.HTTPException, ValueError):
            return False

    def base_id(self) -> str:
        listed = self.results['models_listed'] or []
        others = [m for m in listed if m != self.args.adapter_name]
        return self.args.model_dir if self.args.model_dir in listed or not others else others[0]

    def read_log(self) -> None:
        try:
            lines = (self.out / 'vllm_server.log').read_text(errors='replace').splitlines()
        except OSError:
            return
        found = [line[:MAX_LOG_CHARS] for line in lines if LOG_LINE.search(line)]
        self.results['log_lines'] = found[:MAX_LOG_LINES // 2] + found[-MAX_LOG_LINES // 2:] \
            if len(found) > MAX_LOG_LINES else found
        self.results['log_tail'] = [line[:MAX_LOG_CHARS] for line in lines[-TAIL_LINES:]]

    def stop(self) -> None:
        if self.proc is None:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + self.args.stop_seconds
        try:
            self.proc.wait(timeout=self.args.stop_seconds)
        except subprocess.TimeoutExpired:
            pass
        # vLLM's engine core is a child in the same group and may outlive the API server.
        while time.monotonic() < deadline and group_alive(self.proc.pid):
            time.sleep(0.2)
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
            say('the server group was still alive after SIGTERM; sent SIGKILL')
        except ProcessLookupError:
            pass
        self.proc.wait()
        self.proc = None
        if self.log:
            self.log.close()
        self.read_log()

    def fail(self, reason: str) -> None:
        self.results['fail'] = reason
        self.write()

    def alive(self, after: str) -> bool:
        body = {'model': self.base_id(), 'prompt': LIVENESS_PROMPT, 'max_tokens': 10, 'temperature': 0}
        answer = self.client.post('/v1/completions', body, limit=self.args.liveness_seconds)
        ok = answer['outcome'] == 'ok'
        self.results['liveness'].append({'after': after, 'ok': ok, 'seconds': answer['seconds'],
                                         'outcome': answer['outcome'], 'error': answer.get('error')})
        say(f'liveness after {after}: {"answers" if ok else "NO ANSWER (" + answer["outcome"] + ")"} '
            f'in {answer["seconds"]} s')
        return ok

    def stopped(self) -> bool:
        return bool(self.results['server_dead_after'] or self.results['server_exit']
                    or self.results['server_refuses_after'])

    def check(self, answers: list[dict], after: str, always: bool = False) -> bool:
        """After a request group (or with ALWAYS, at the end): True when the run may go on. A timeout or a refused
        connection asks whether the server still answers; a server process that has ended is recorded as such, not
        as a slow or wrong answer."""
        if not always and self.proc is not None and self.proc.poll() is None \
                and not any(a['outcome'] in ('timeout', 'error') for a in answers):
            return True
        code = self.proc.poll() if self.proc is not None else None
        refused = False
        if code is None:
            if self.alive(after):
                return True
            refused = self.results['liveness'][-1]['outcome'] != 'timeout'
        if self.proc is not None and code is None:
            # vLLM answers an engine death with an error or a closed listener, then exits only after its graceful
            # shutdown; a refused request is waited out longer than a silent one before it is called a hang.
            try:
                code = self.proc.wait(timeout=self.args.exit_seconds if refused else 5)
            except subprocess.TimeoutExpired:
                pass
        self.read_log()
        if code is not None:
            self.results['server_exit'] = {'code': code, 'after': after}
            say(f'the server process ended with exit {code}, seen after {after}; the run stops')
        elif refused:
            self.results['server_refuses_after'] = after
            say(f'the server refuses requests after {after} and its process lives; the run stops')
        else:
            self.results['server_dead_after'] = after
            say(f'the server does not answer after {after}; the run stops')
        return False

    def replay_one(self, case: dict, model: str) -> dict:
        body = {'model': model, 'prompt': case['prompt_ids'], 'max_tokens': case['max_tokens'], 'temperature': 0,
                'skip_special_tokens': False, 'spaces_between_special_tokens': False, 'add_special_tokens': False}
        return self.client.post('/v1/completions', body)

    def chat_one(self, case: dict, model: str, stream: bool = False, seed: int | None = None) -> dict:
        params = self.cases['params']
        if stream:
            extra = {'seed': seed, 'stream': True, 'stream_options': {'include_usage': True}}
        else:
            extra = {'temperature': 0}
        body = {'model': model, 'messages': case['messages'], 'tools': case['tools'], **flat_params(params, **extra)}
        return self.client.post('/v1/chat/completions', body, stream=stream)

    def streams(self, case: dict) -> list[dict]:
        answers = [None] * len(SEEDS)

        def one(i: int, seed: int) -> None:
            answers[i] = self.chat_one(case, self.args.adapter_name, stream=True, seed=seed)

        threads = [threading.Thread(target=one, args=(i, s), daemon=True) for i, s in enumerate(SEEDS)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return answers

    def run(self) -> int:
        deadline = time.monotonic() + self.args.max_minutes * 60
        replay, chat = self.cases.get('replay') or [], self.cases.get('chat') or []
        base = self.results['base_id'] = self.base_id()
        for i, case in enumerate(replay, 1):
            if time.monotonic() >= deadline:
                self.results['budget_used'] = True
                self.results['skipped']['replay'] = len(replay) - i + 1
                break
            row = {k: case[k] for k in ('id', 'window', 'span', 'prompt_tokens', 'max_tokens', 'expected_adapter',
                                        'expected_base') if k in case}
            row['adapter'] = self.replay_one(case, self.args.adapter_name)
            row['base'] = self.replay_one(case, base)
            self.results['replay'].append(row)
            self.write()
            say(f'replay {i}/{len(replay)} {case["id"]}: adapter {row["adapter"]["outcome"]} '
                f'{row["adapter"]["seconds"]} s, base {row["base"]["outcome"]} {row["base"]["seconds"]} s')
            if not self.check([row['adapter'], row['base']], case['id']):
                self.results['skipped']['replay'] = len(replay) - i
                break
        if self.stopped():
            self.results['skipped']['chat'] = len(chat)
            self.write()
            return 0
        for i, case in enumerate(chat, 1):
            if time.monotonic() >= deadline:
                self.results['budget_used'] = True
                self.results['skipped']['chat'] = len(chat) - i + 1
                say(f'budget of {self.args.max_minutes:g} minutes used; {len(chat) - i + 1} chat cases skipped')
                break
            row = {k: case.get(k) for k in ('id', 'window', 'call', 'teacher_calls', 'teacher_tools', 'prompt_tokens',
                                            'session_end', 'replay_ids')}
            row['adapter_t0'] = self.chat_one(case, self.args.adapter_name)
            row['adapter_streams'] = self.streams(case)
            row['base_t0'] = self.chat_one(case, base)
            row['status'] = 'done'
            self.results['chat'].append(row)
            self.write()
            answers = [row['adapter_t0'], *row['adapter_streams']]
            say(f'chat {i}/{len(chat)} {case["id"]}: adapter ' + ','.join(summary(a) for a in answers)
                + f'; base {summary(row["base_t0"])}')
            if not self.check([*answers, row['base_t0']], case['id']):
                self.results['skipped']['chat'] = len(chat) - i
                break
        if not self.stopped():
            self.check([], 'end', always=True)
        self.write()
        return 0


def summary(answer: dict) -> str:
    if answer['outcome'] != 'ok':
        return f'{answer["outcome"]}({answer["seconds"]}s)'
    return f'{answer.get("finish_reason")}/{len(answer.get("tool_calls") or [])}({answer["seconds"]}s)'


def group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def interrupted(signum, frame) -> None:
    """SIGTERM, from a wipe or the controller, still stops the server and keeps what was written."""
    raise KeyboardInterrupt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument('--work', required=True)
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--adapter-dir', required=True)
    ap.add_argument('--adapter-name', required=True)
    ap.add_argument('--cases', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-minutes', type=float, default=35.0, help='budget of the two phases, from server ready')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--startup-minutes', type=float, default=20.0)
    ap.add_argument('--request-seconds', type=float, default=180.0)
    ap.add_argument('--idle-seconds', type=float, default=120.0)
    ap.add_argument('--liveness-seconds', type=float, default=60.0)
    ap.add_argument('--exit-seconds', type=float, default=60.0,
                    help='how long a server that refuses requests may take to exit before it is recorded as alive')
    ap.add_argument('--stop-seconds', type=float, default=20.0)
    ap.add_argument('--poll-seconds', type=float, default=5.0)
    ap.add_argument('--python', default=sys.executable, help='the python that runs vLLM')
    ap.add_argument('--server-command', help='a JSON list that replaces the vLLM command (tests)')
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        say(f'FAIL {out} exists and is not empty; give a new folder')
        return 1
    out.mkdir(parents=True, exist_ok=True)
    cases = json.loads(Path(args.cases).read_text())
    canary = Canary(args, cases)
    signal.signal(signal.SIGTERM, interrupted)
    code = 1
    try:
        if canary.start():
            code = canary.run()
    except KeyboardInterrupt:
        canary.results['fail'] = 'interrupted'
    except Exception as exc:  # noqa: BLE001
        canary.results['fail'] = f'{type(exc).__name__}: {exc}'[:500]
    finally:
        # A second SIGTERM must not cut stop() short of its SIGKILL.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        canary.stop()
        canary.results['finished'] = canary.results['fail'] is None
        canary.write()
    if canary.results['fail']:
        say(f'FAIL {canary.results["fail"]}')
        return 1
    say(f'results in {out / "results.json"}; skipped replay {canary.results["skipped"]["replay"]}, chat '
        f'{canary.results["skipped"]["chat"]}; server_dead_after {canary.results["server_dead_after"]}; server_exit '
        f'{canary.results["server_exit"]}; server_refuses_after {canary.results["server_refuses_after"]}')
    say('done')
    return code


if __name__ == '__main__':
    sys.exit(main())
