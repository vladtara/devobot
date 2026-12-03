import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from tokenizers import Tokenizer

import rent_gpu as rg
import serve_check as sc
import train_render as tr
import train_select as ts
from train_helpers import char_tokenizer

ROOT = Path(__file__).resolve().parent.parent
CANARY = ROOT / 'tools' / 'rent' / 'serve_canary.py'
SETUP = ROOT / 'tools' / 'rent' / 'serve_setup.sh'
TEMPLATE_PATH = Path(__file__).parent / 'fixtures' / 'train' / 'chat_template.hf-31b.jinja'
TEMPLATE = TEMPLATE_PATH.read_text()
THINKING = {'extra_body': {'chat_template_kwargs': {'enable_thinking': True}}}
SIX = ['run_command', 'read_file', 'edit_file', 'write_file', 'get_status', 'submit_patch']
TOOLS = [{'type': 'function', 'function': {
    'name': name, 'description': f'The {name} tool.',
    'parameters': {'type': 'object', 'properties': {'command': {'type': 'string'}}}}} for name in SIX]
TOOLS_SHA = 'abc123'
OPENROUTER_KEY = 'sk-or-v1-' + '0123456789abcdef' * 4
# One session: a call, two calls in one turn, a call, then the call that ends it.
STEPS = [('Look first.', [('run_command', {'command': 'ls'})], ''),
         ('Two at once.', [('run_command', {'command': 'cat a.py'}), ('run_command', {'command': 'cat b.py'})], ''),
         ('Edit.', [('edit_file', {'command': 'x'})], ''),
         ('Submit.', [('submit_patch', {'command': 'y'})], '')]


def session_rows(task, steps, user='Fix it.'):
    """Teacher call rows of one session, each holding its whole request (shared 0)."""
    history = [{'role': 'system', 'content': 'You fix bugs.'}, {'role': 'user', 'content': user}]
    rows = []
    for i, (thought, calls, text) in enumerate(steps):
        records = [{'name': n, 'arguments': json.dumps(a)} for n, a in calls]
        rows.append({'task': task, 'sample': 0, 'call': i, 'kind': 'agent', 'shared': 0, 'messages': list(history),
                     'tools_sha256': TOOLS_SHA, 'params': THINKING,
                     'response_record': {'reasoning': thought, 'content': text, 'tool_calls': records,
                                         'finish_reason': 'tool_calls' if calls else 'stop'}})
        message = {'role': 'assistant', 'reasoning_content': thought, 'content': text}
        if calls:
            message['tool_calls'] = [{'type': 'function', 'id': f'c{i}_{j}',
                                      'function': {'name': n, 'arguments': json.dumps(a)}}
                                     for j, (n, a) in enumerate(calls)]
        history = history + [message] + [{'role': 'tool', 'tool_call_id': f'c{i}_{j}', 'content': 'ok'}
                                         for j in range(len(calls))]
    return rows


def write_teacher_run(folder, tasks, user='Fix it.'):
    out = folder / 'output'
    arm = out / 'gemma'
    (arm / 'tools').mkdir(parents=True)
    (arm / 'results' / 's0').mkdir(parents=True)
    (out / 'run_meta.json').write_text(json.dumps({'label': folder.name, 'run_cfg': {
        'label': folder.name, 'arms': [{'name': 'gemma', 'model': 'router/teacher'}]}}))
    (arm / 'tools' / f'{TOOLS_SHA}.json').write_text(json.dumps(TOOLS))
    lines = lambda items: ''.join(json.dumps(i) + '\n' for i in items)  # noqa: E731
    (arm / 'calls.jsonl').write_text(lines(r for t in tasks for r in session_rows(t, STEPS, user)))
    (arm / 'sessions.jsonl').write_text(lines({'task': t, 'sample': 0, 'repo': 'o/r', 'base_commit': 'c'}
                                              for t in tasks))
    (arm / 'results' / 's0' / 'task_results.jsonl').write_text(lines({'instance_id': t, 'resolved': True}
                                                                     for t in tasks))


def safetensors_file(path):
    header = json.dumps({'__metadata__': {}, 'a.lora_A.weight': {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]},
                         'a.lora_B.weight': {'dtype': 'F32', 'shape': [1], 'data_offsets': [4, 8]}}).encode()
    path.write_bytes(len(header).to_bytes(8, 'little') + header + bytes(8))


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """A teacher run of two sessions, its held-out windows, a gen_check, an entry and the mounted model files."""
    monkeypatch.setattr(rg, 'REFUSED_DIRS', (tmp_path / 'wheel', tmp_path / 'gemma4'))
    tok_path = tmp_path / 'tok.json'
    char_tokenizer(TEMPLATE + '�').save(str(tok_path))
    run = tmp_path / 'teacher' / 'unit-run'
    write_teacher_run(run, ['o__r-1', 'o__r-2'])
    tokenizer = Tokenizer.from_file(str(tok_path))
    rows = []
    for session in ts.load_sessions(run, 'gemma'):
        rows += ts.render_windows(session, TEMPLATE, 'keep', tokenizer, 'strip')
    assert len(rows) == 2
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'heldout.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    select = {'runs': [{'run': str(run), 'arm': 'gemma'}], 'template': str(TEMPLATE_PATH),
              'template_sha256': rg.sha256(TEMPLATE_PATH), 'tokenizer_sha256': rg.sha256(tok_path),
              'thoughts': 'keep', 'beside_text': 'strip'}
    (data / 'select.json').write_text(json.dumps(select))
    gen = [{'window': w, 'span': s, 'prompt_tokens': rows[w]['spans'][s][0], 'teacher': 't',
            'adapter': '<|tool_call>call:run_command{command:<|"|>ls<|"|>}<tool_call|>', 'base': 'Let me think.'}
           for w in (0, 1) for s in (0, 1)]
    (data / 'gen_check.json').write_text(json.dumps(gen))
    entry = tmp_path / 'entry'
    (entry / 'configs').mkdir(parents=True)
    (entry / 'adapters' / 'unit1').mkdir(parents=True)
    (entry / 'agent.yaml').write_text('name: coder\nmodel: m\nadapter: unit1\ninstruction: !include prompts/s.md\n'
                                      'tools:\n' + ''.join(f'  - {n}\n' for n in SIX)
                                      + 'generate_content_config: !include configs/sampling.yaml\n')
    (entry / 'configs' / 'sampling.yaml').write_text('temperature: 0.2\ntop_p: 0.95\ntop_k: 64\nmax_output_tokens: '
                                                     '5120\nthinking_config:\n  thinking_budget: 2048\n'
                                                     '  include_thoughts: true\n')
    (entry / 'adapters' / 'unit1' / 'adapter_config.json').write_text(json.dumps(
        {'r': 16, 'lora_alpha': 16, 'target_modules': ['q_proj'], 'peft_type': 'LORA'}))
    safetensors_file(entry / 'adapters' / 'unit1' / 'adapter_model.safetensors')
    files = tmp_path / 'mounted'
    files.mkdir()
    for name in sc.MODEL_FILES:
        (files / name).write_text(f'{name} of the mounted model\n')
    return {'tmp': tmp_path, 'data': data, 'entry': entry, 'files': files, 'tok': tok_path, 'rows': rows,
            'tokenizer': tokenizer, 'run': run}


def bundle(lab, out, **change):
    paths = {'gen_check': lab['data'] / 'gen_check.json', 'heldout': lab['data'] / 'heldout.jsonl',
             'select': lab['data'] / 'select.json', 'entry': lab['entry'], 'model_files': lab['files'],
             'tokenizer': lab['tok'], **change}
    argv = ['bundle', '--model', '31b', '--out', str(out)]
    for key, value in paths.items():
        argv += [f'--{key.replace("_", "-")}', str(value)]
    return sc.main(argv)


def test_bundle_writes_replay_rows_chat_cases_with_render_proof_and_manifest(lab, capsys):
    out = lab['tmp'] / 'out'
    assert bundle(lab, out) == 0
    cases = json.loads((out / 'cases.json').read_text())
    rows = lab['rows']
    assert cases['adapter_name'] == 'unit1' and cases['tools'] == SIX
    assert cases['params'] == {'temperature': 0.2, 'top_p': 0.95, 'max_completion_tokens': 5120,
                               'extra_body': {'chat_template_kwargs': {'enable_thinking': True},
                                              'thinking_token_budget': 2048, 'top_k': 64.0}}
    assert [r['id'] for r in cases['replay']] == ['r0s0', 'r0s1', 'r1s0', 'r1s1']
    for r in cases['replay']:
        a, b = rows[r['window']]['spans'][r['span']]
        assert r['prompt_ids'] == rows[r['window']]['input_ids'][:a]
        assert r['max_tokens'] == min(b - a + 20, 200)
    chat = {c['id']: c for c in cases['chat']}
    # The thought and the call of one turn are two spans: span 1 starts inside call 0's answer.
    assert [(r['call'], r['mid_turn_tokens'] > 0) for r in cases['replay']] == [(0, False), (0, True)] * 2
    # Replay calls first, then every turn with two calls, then session ends.
    assert [c['id'] for c in cases['chat']][:4] == ['w0c0', 'w1c0', 'w0c1', 'w1c1']
    assert chat['w0c0']['replay_ids'] == ['r0s0', 'r0s1']
    assert {c['teacher_calls'] for c in cases['chat']} == {1, 2}
    assert chat['w1c1']['teacher_calls'] == 2 and chat['w1c1']['teacher_tools'] == ['run_command', 'run_command']
    assert chat['w0c3']['session_end'] and chat['w0c3']['teacher_tools'] == ['submit_patch']
    for c in cases['chat']:
        ids = lab['tokenizer'].encode(tr.render(c['messages'], c['tools'], TEMPLATE, True),
                                      add_special_tokens=False).ids
        assert len(ids) == c['prompt_tokens']
        assert ids == rows[c['window']]['input_ids'][:len(ids)]
        assert c['prompt_sha256'] == hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    # The character tokenizer decodes with a space between tokens.
    assert 'call:submit_patch' in chat['w0c3']['teacher_turn'].replace(' ', '')
    manifest = json.loads((out / 'manifest.json').read_text())
    assert manifest['adapter'] == {'r': 16, 'lora_alpha': 16, 'target_modules': ['q_proj'], 'tensors': 2}
    assert manifest['adapter_name'] == 'unit1' and manifest['repo'] == sc.MODELS['31b']['repo']
    assert sorted(manifest['files']) == sorted(
        ['cases.json', 'serve_canary.py', 'serve_setup.sh', 'adapter/adapter_config.json',
         'adapter/adapter_model.safetensors', *[f'model_files/{n}' for n in sc.MODEL_FILES]])
    for name, entry in manifest['files'].items():
        assert entry['sha256'] == rg.sha256(out / name)
    sums = (out / 'SHA256SUMS').read_text().splitlines()
    assert f'{rg.sha256(out / "cases.json")}  cases.json' in sums
    assert (out / 'serve_canary.py').read_bytes() == CANARY.read_bytes()
    assert 'cases: replay 4' in capsys.readouterr().out


def test_bundle_refuses_paths_of_the_three_refused_kinds(lab, capsys):
    for bad in ('holdout', 'results/kaggle/x', 'data/fresh'):
        folder = lab['tmp'] / bad
        folder.mkdir(parents=True)
        moved = folder / 'gen_check.json'
        moved.write_text((lab['data'] / 'gen_check.json').read_text())
        with pytest.raises(SystemExit, match='refusals; nothing bundled'):
            bundle(lab, lab['tmp'] / 'out', gen_check=moved)
        assert not (lab['tmp'] / 'out').exists()
    printed = capsys.readouterr().out
    assert 'names "hold"' in printed and 'names results/kaggle' in printed and 'names data/fresh' in printed


def test_bundle_refuses_a_key_in_the_saved_requests(lab, capsys):
    run = lab['tmp'] / 'teacher' / 'unit-run'
    shutil.rmtree(run)
    write_teacher_run(run, ['o__r-1', 'o__r-2'], user=f'Fix it. {OPENROUTER_KEY}')
    rows = []
    for session in ts.load_sessions(run, 'gemma'):
        rows += ts.render_windows(session, TEMPLATE, 'keep', lab['tokenizer'], 'strip')
    (lab['data'] / 'heldout.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    gen = json.loads((lab['data'] / 'gen_check.json').read_text())
    for g in gen:
        g['prompt_tokens'] = rows[g['window']]['spans'][g['span']][0]
    (lab['data'] / 'gen_check.json').write_text(json.dumps(gen))
    with pytest.raises(SystemExit, match='refusals; nothing bundled'):
        bundle(lab, lab['tmp'] / 'out')
    printed = capsys.readouterr().out
    assert 'cases.json line' in printed and 'looks like an API key' in printed and OPENROUTER_KEY not in printed
    assert not (lab['tmp'] / 'out').exists()


def test_bundle_refuses_a_window_whose_render_differs(lab):
    rows = [dict(r) for r in lab['rows']]
    rows[1]['input_ids'] = rows[1]['input_ids'][:-1] + [rows[1]['input_ids'][-1] + 1]
    (lab['data'] / 'heldout.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    with pytest.raises(SystemExit, match='is not the held-out window'):
        bundle(lab, lab['tmp'] / 'out')


def test_bundle_refuses_a_thinking_mode_other_than_the_windows(lab):
    (lab['entry'] / 'configs' / 'sampling.yaml').write_text(
        'temperature: 0.2\nmax_output_tokens: 4096\nthinking_config:\n  thinking_budget: 0\n')
    with pytest.raises(SystemExit, match='thinking off, the windows were rendered with thoughts keep'):
        bundle(lab, lab['tmp'] / 'out')


def test_entry_params_with_thinking_off_send_no_budget():
    params = sc.entry_params({'temperature': 0.2, 'top_p': 0.95, 'top_k': 64, 'max_output_tokens': 4096,
                              'thinking_config': {'thinking_budget': 0, 'include_thoughts': True}})
    assert params == {'temperature': 0.2, 'top_p': 0.95, 'max_completion_tokens': 4096,
                      'extra_body': {'chat_template_kwargs': {'enable_thinking': False}, 'top_k': 64.0}}
    with pytest.raises(SystemExit, match='no known mapping'):
        sc.entry_params({'seed': 3, 'thinking_config': {'thinking_budget': 0}})


FAKE_SERVER = r'''
import json, os, signal, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port, mode = int(sys.argv[1]), sys.argv[2]
# exitN: after REFUSE the process lives N seconds with its listener closed, as vLLM does after an engine death.
delay = float(mode[4:]) if mode.startswith('exit') else 0.0
dead, refusing, poisoned = threading.Event(), threading.Event(), threading.Event()
if mode == 'stubborn':
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
print('INFO Loaded new LoRA adapter: name unit1', file=sys.stderr, flush=True)
print('INFO nothing to see', file=sys.stderr, flush=True)
CALL = {'id': 'x', 'type': 'function', 'function': {'name': 'run_command', 'arguments': '{"command": "ls"}'}}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, data, code=200):
        raw = json.dumps(data).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == '/health':
            self.send({})
        elif self.path == '/v1/models':
            self.send({'data': [{'id': '/models/m'}, {'id': 'unit1'}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if refusing.is_set():
            return
        if dead.is_set():
            time.sleep(3600)
        if self.path == '/v1/completions':
            if isinstance(body['prompt'], str):
                if poisoned.is_set():
                    time.sleep(3600)
                return self.send({'choices': [{'text': ' Paris', 'finish_reason': 'length'}],
                                  'usage': {'completion_tokens': 10}})
            text = 'Let me think.' if body['model'] == '/models/m' else \
                '<|tool_call>call:run_command{command:<|"|>ls<|"|>}<tool_call|>'
            return self.send({'choices': [{'text': text, 'finish_reason': 'length'}], 'usage': {}})
        last = body['messages'][-1]['content']
        if body['model'] == 'unit1' and last == 'HANG':
            time.sleep(3600)
        if body['model'] == 'unit1' and last == 'KILL':
            dead.set()
            time.sleep(3600)
        if body['model'] == 'unit1' and last == 'REFUSE':
            refusing.set()
            self.send({'error': {'message': 'EngineCore encountered an issue', 'code': 500}}, 500)

            def exit_later():
                server.shutdown()
                server.server_close()
                time.sleep(delay)
                os._exit(0)

            # A thread started from a handler thread is a daemon unless told otherwise; this one keeps the process.
            threading.Thread(target=exit_later, daemon=False).start()
            return
        if body['model'] == 'unit1' and last == 'POISON':
            poisoned.set()
        if body['model'] == 'unit1' and last == 'DIE':
            print('ERROR engine core died: out of memory', file=sys.stderr, flush=True)
            os._exit(3)
        if body['model'] == 'unit1' and last == 'DRIP' and body.get('stream'):
            # HTTP/1.0 with no length: a close-delimited stream of keep-alive comments that never ends.
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            while True:
                self.wfile.write(b': ping\n\n')
                self.wfile.flush()
                time.sleep(0.1)
        calls = [CALL, dict(CALL, id='y')] if last == 'TWO' else [CALL]
        if body.get('stream'):
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            chunks = [{'choices': [{'delta': {'reasoning_content': 'Look.'}}]}]
            for i, c in enumerate(calls):
                chunks.append({'choices': [{'delta': {'tool_calls': [
                    {'index': i, 'id': c['id'], 'function': {'name': 'run_command', 'arguments': '{"comm'}}]}}]})
                chunks.append({'choices': [{'delta': {'tool_calls': [
                    {'index': i, 'function': {'arguments': 'and": "ls"}'}}]}}]})
            chunks.append({'choices': [{'delta': {}, 'finish_reason': 'tool_calls'}]})
            chunks.append({'choices': [], 'usage': {'prompt_tokens': 7, 'completion_tokens': 12}})
            for c in chunks:
                self.wfile.write(b'data: ' + json.dumps(c).encode() + b'\n\n')
                self.wfile.flush()
            self.wfile.write(b'data: [DONE]\n\n')
            return
        self.send({'choices': [{'message': {'content': None, 'reasoning_content': 'Look.', 'tool_calls': calls},
                                'finish_reason': 'tool_calls'}],
                   'usage': {'prompt_tokens': 7, 'completion_tokens': 12}})


ThreadingHTTPServer.daemon_threads = True
server = ThreadingHTTPServer(('127.0.0.1', port), H)
server.serve_forever()
'''


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def canary_cases(contents):
    replay = [{'id': f'r{i}', 'window': i, 'span': 0, 'prompt_tokens': 3, 'prompt_ids': [1, 2, 3], 'max_tokens': 5,
               'expected_adapter': '<|tool_call>call:run_command{command:<|"|>ls<|"|>}<tool_call|>',
               'expected_base': 'Let me think.'} for i in range(2)]
    chat = [{'id': f'w{i}c0', 'window': i, 'call': 0, 'teacher_calls': 1, 'teacher_tools': ['run_command'],
             'prompt_tokens': 7, 'session_end': False, 'replay_ids': [],
             'messages': [{'role': 'user', 'content': text}], 'tools': TOOLS} for i, text in enumerate(contents)]
    return {'model': '31b', 'adapter_name': 'unit1', 'tools': SIX, 'replay': replay, 'chat': chat,
            'params': sc.entry_params({'temperature': 0.2, 'top_p': 0.95, 'top_k': 64, 'max_output_tokens': 50,
                                       'thinking_config': {'thinking_budget': 20}})}


def run_canary(tmp_path, contents, mode='plain', *extra):
    (tmp_path / 'fake_server.py').write_text(FAKE_SERVER)
    (tmp_path / 'cases.json').write_text(json.dumps(canary_cases(contents)))
    port = free_port()
    command = json.dumps([sys.executable, str(tmp_path / 'fake_server.py'), str(port), mode])
    argv = [sys.executable, str(CANARY), '--work', str(tmp_path), '--model-dir', '/models/m', '--adapter-dir',
            str(tmp_path / 'adapter'), '--adapter-name', 'unit1', '--cases', str(tmp_path / 'cases.json'), '--out',
            str(tmp_path / 'out'), '--port', str(port), '--server-command', command, '--request-seconds', '2',
            '--idle-seconds', '1.5', '--liveness-seconds', '2', '--poll-seconds', '0.1', '--stop-seconds', '1',
            '--startup-minutes', '0.5', *extra]
    started = time.monotonic()
    done = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    results = json.loads((tmp_path / 'out' / 'results.json').read_text())
    return done, results, time.monotonic() - started, port


def port_closed(port):
    with socket.socket() as s:
        return s.connect_ex(('127.0.0.1', port)) != 0


def test_canary_runs_both_phases_and_stops_the_server(tmp_path):
    done, results, _, port = run_canary(tmp_path, ['Fix it.', 'TWO'] + ['Fix it.'] * 2)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.strip().splitlines()[-1] == 'canary: done'
    assert 'Fix it.' not in done.stdout
    assert results['finished'] and results['fail'] is None
    assert results['models_listed'] == ['/models/m', 'unit1'] and results['base_id'] == '/models/m'
    assert results['startup_seconds'] is not None
    assert any('LoRA adapter' in line for line in results['log_lines'])
    assert not any('nothing to see' in line for line in results['log_lines'])
    assert [r['adapter']['text'][:12] for r in results['replay']] == ['<|tool_call>'] * 2
    assert [r['base']['text'] for r in results['replay']] == ['Let me think.'] * 2
    assert len(results['chat']) == 4
    two = results['chat'][1]
    assert two['adapter_t0']['finish_reason'] == 'tool_calls' and len(two['adapter_t0']['tool_calls']) == 2
    for stream in two['adapter_streams']:
        assert stream['outcome'] == 'ok' and stream['finish_reason'] == 'tool_calls'
        assert [c['arguments'] for c in stream['tool_calls']] == ['{"command": "ls"}'] * 2
        assert all(c['arguments_json'] for c in stream['tool_calls'])
        assert stream['chunks'] == 7 and stream['usage']['completion_tokens'] == 12
        assert stream['reasoning_content'] == 'Look.'
    assert results['liveness'] == [{'after': 'end', 'ok': True, 'seconds': results['liveness'][0]['seconds'],
                                    'outcome': 'ok', 'error': None}]
    assert port_closed(port)
    assert results['command'][-1] == 'plain'


def test_canary_times_out_a_request_that_never_answers_and_goes_on(tmp_path):
    done, results, seconds, port = run_canary(tmp_path, ['Fix it.', 'HANG', 'Fix it.'])
    assert done.returncode == 0, done.stdout + done.stderr
    hang = results['chat'][1]
    assert hang['adapter_t0']['outcome'] == 'timeout'
    assert [s['outcome'] for s in hang['adapter_streams']] == ['timeout'] * 3
    assert hang['adapter_t0']['seconds'] < 3.5
    assert hang['base_t0']['outcome'] == 'ok'
    assert results['liveness'][0]['after'] == 'w1c0' and results['liveness'][0]['ok']
    assert results['server_dead_after'] is None and len(results['chat']) == 3
    assert seconds < 60 and port_closed(port)


def test_canary_stops_the_chat_phase_when_the_server_no_longer_answers(tmp_path):
    done, results, _, port = run_canary(tmp_path, ['Fix it.', 'KILL', 'Fix it.', 'Fix it.'])
    assert done.returncode == 0, done.stdout + done.stderr
    assert results['server_dead_after'] == 'w1c0'
    assert [c['id'] for c in results['chat']] == ['w0c0', 'w1c0']
    assert results['skipped']['chat'] == 2
    assert results['liveness'][-1]['ok'] is False
    assert 'does not answer after w1c0' in done.stdout
    assert port_closed(port)


def test_canary_records_a_server_that_exits_as_a_crash_not_as_answers(tmp_path):
    done, results, seconds, port = run_canary(tmp_path, ['Fix it.', 'DIE', 'Fix it.', 'Fix it.'])
    assert done.returncode == 0, done.stdout + done.stderr
    assert results['server_exit'] == {'code': 3, 'after': 'w1c0'} and results['server_dead_after'] is None
    assert [c['id'] for c in results['chat']] == ['w0c0', 'w1c0'] and results['skipped']['chat'] == 2
    assert results['chat'][1]['adapter_t0']['outcome'] == 'error'
    assert any('out of memory' in line for line in results['log_tail'])
    # The process had ended, so no liveness request waited out its limit.
    assert results['liveness'] == [] and seconds < 30
    assert 'process ended with exit 3, seen after w1c0' in done.stdout
    assert done.stdout.strip().splitlines()[-1] == 'canary: done' and port_closed(port)
    verdict, reasons, _ = sc.judge(dict(results, tools=SIX))
    assert verdict == 'FAIL' and reasons[0].startswith('crash: the server process ended with exit 3')
    assert 'out of memory' in reasons[0] and not any(r.startswith('parser') for r in reasons)


def test_canary_waits_for_a_slow_exit_after_refused_requests(tmp_path):
    done, results, seconds, port = run_canary(tmp_path, ['Fix it.', 'REFUSE', 'Fix it.'], 'exit3',
                                              '--exit-seconds', '20')
    assert done.returncode == 0, done.stdout + done.stderr
    assert results['server_exit'] == {'code': 0, 'after': 'w1c0'}
    assert results['server_dead_after'] is None and results['server_refuses_after'] is None
    refused = results['chat'][1]
    assert refused['adapter_t0']['outcome'] == 'http_error' and 'EngineCore' in refused['adapter_t0']['error']
    assert results['liveness'][-1]['outcome'] == 'error' and seconds < 60 and port_closed(port)
    verdict, reasons, _ = sc.judge(dict(results, tools=SIX))
    assert verdict == 'FAIL' and reasons[0].startswith('crash: the server process ended with exit 0')
    assert not any(r.startswith(('hang', 'parser')) for r in reasons)


def test_canary_records_a_live_process_that_refuses_requests_as_a_crash_not_a_hang(tmp_path):
    done, results, seconds, port = run_canary(tmp_path, ['Fix it.', 'REFUSE', 'Fix it.'], 'exit60',
                                              '--exit-seconds', '1')
    assert done.returncode == 0, done.stdout + done.stderr
    assert results['server_refuses_after'] == 'w1c0'
    assert results['server_dead_after'] is None and results['server_exit'] is None
    assert [c['id'] for c in results['chat']] == ['w0c0', 'w1c0'] and results['skipped']['chat'] == 1
    assert 'refuses requests after w1c0' in done.stdout and seconds < 60 and port_closed(port)
    verdict, reasons, _ = sc.judge(dict(results, tools=SIX))
    assert verdict == 'FAIL' and reasons[0].startswith('crash: the server refuses requests after w1c0')
    assert 'liveness after w1c0: error' in reasons[0] and 'EngineCore' in reasons[0]
    assert not any(r.startswith(('hang', 'parser')) for r in reasons)


def test_canary_fails_a_server_that_does_not_answer_its_last_liveness_request(tmp_path):
    done, results, _, port = run_canary(tmp_path, ['Fix it.', 'POISON'])
    assert done.returncode == 0, done.stdout + done.stderr
    assert len(results['chat']) == 2 and results['skipped']['chat'] == 0
    assert results['liveness'] == [{'after': 'end', 'ok': False, 'seconds': results['liveness'][0]['seconds'],
                                    'outcome': 'timeout', 'error': 'over 2 s'}]
    assert results['server_dead_after'] == 'end' and port_closed(port)
    verdict, reasons, _ = sc.judge(dict(results, tools=SIX))
    assert verdict == 'FAIL' and 'hang: server_dead_after end (liveness after end: timeout over 2 s)' in reasons


def test_canary_bounds_a_close_delimited_stream_that_never_ends(tmp_path):
    done, results, seconds, port = run_canary(tmp_path, ['DRIP', 'Fix it.'])
    assert done.returncode == 0, done.stdout + done.stderr
    drip = results['chat'][0]
    assert drip['adapter_t0']['outcome'] == 'ok'
    for stream in drip['adapter_streams']:
        assert stream['outcome'] == 'timeout' and stream['error'] == 'over 2 s'
        assert stream['seconds'] < 3.5 and stream['last_byte_seconds'] > 1.5
    assert results['liveness'][0]['after'] == 'w0c0' and results['liveness'][0]['ok']
    assert len(results['chat']) == 2 and seconds < 60 and port_closed(port)


def test_client_bounds_every_answer_shape_by_its_hard_limit():
    class Slow(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(200)
            if self.path == '/length':
                self.send_header('Content-Length', '100000')
            self.end_headers()
            try:
                while True:
                    self.wfile.write(b': ping\n\n' if self.path != '/length' else b'x')
                    self.wfile.flush()
                    time.sleep(0.1)
            except OSError:
                pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Slow)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = sc_canary().Client(server.server_address[1], limit=1.5, idle=1)
        for path, stream in (('/close', True), ('/length', False), ('/close', False)):
            answer = client.post(path, {}, stream=stream)
            assert answer['outcome'] == 'timeout' and answer['seconds'] < 3, (path, stream, answer)
            assert answer['error'] == 'over 1.5 s'
    finally:
        server.shutdown()


def test_client_records_an_answer_of_an_unexpected_shape_as_an_error():
    class Odd(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            raw = {'/empty': b'{"choices": []}', '/list': b'[1, 2]', '/stream': b'data: 5\n\ndata: [DONE]\n\n'}
            self.send_response(200)
            self.send_header('Content-Length', str(len(raw[self.path])))
            self.end_headers()
            self.wfile.write(raw[self.path])

    server = ThreadingHTTPServer(('127.0.0.1', 0), Odd)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = sc_canary().Client(server.server_address[1], limit=5, idle=5)
        for path, stream, name in (('/empty', False, 'IndexError'), ('/list', False, 'AttributeError'),
                                   ('/stream', True, 'TypeError')):
            answer = client.post(path, {}, stream=stream)
            assert answer['outcome'] == 'error' and answer['error'].startswith(name), (path, answer)
    finally:
        server.shutdown()


def test_canary_skips_cases_past_its_budget(tmp_path):
    done, results, _, _ = run_canary(tmp_path, ['Fix it.'] * 3, 'plain', '--max-minutes', '0')
    assert done.returncode == 0
    assert results['budget_used'] and results['skipped'] == {'replay': 2, 'chat': 3}
    assert results['replay'] == [] and results['chat'] == []


def test_canary_kills_a_server_that_ignores_sigterm(tmp_path):
    done, results, _, port = run_canary(tmp_path, ['Fix it.'], 'stubborn')
    assert done.returncode == 0, done.stdout + done.stderr
    assert 'sent SIGKILL' in done.stdout
    assert port_closed(port)


def test_canary_fails_when_the_server_ends_before_it_is_ready(tmp_path):
    (tmp_path / 'cases.json').write_text(json.dumps(canary_cases(['Fix it.'])))
    argv = [sys.executable, str(CANARY), '--work', str(tmp_path), '--model-dir', '/m', '--adapter-dir', '/a',
            '--adapter-name', 'unit1', '--cases', str(tmp_path / 'cases.json'), '--out', str(tmp_path / 'out'),
            '--port', str(free_port()), '--server-command', json.dumps([sys.executable, '-c', 'raise SystemExit(7)']),
            '--poll-seconds', '0.1']
    done = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    assert done.returncode == 1
    assert done.stdout.strip().splitlines()[-1].startswith('canary: FAIL the server ended with exit 7')
    results = json.loads((tmp_path / 'out' / 'results.json').read_text())
    assert results['fail'].startswith('the server ended with exit 7') and not results['finished']


def test_server_command_is_the_scorers_for_one_card():
    command = sc_canary().server_command('/venv/bin/python', '/w/models/g31', 8000, 'g31a', '/w/adapter')
    assert command == ['/venv/bin/python', '-m', 'vllm.entrypoints.openai.api_server', '--model', '/w/models/g31',
                       '--host', '127.0.0.1', '--port', '8000', '--max-model-len', '32768', '--dtype', 'bfloat16',
                       '--gpu-memory-utilization', '0.9', '--enable-auto-tool-choice', '--tool-call-parser', 'gemma4',
                       '--reasoning-parser', 'gemma4', '--reasoning-config',
                       '{"reasoning_start_str": "<|channel>", "reasoning_end_str": "<channel|>"}',
                       '--no-scheduler-reserve-full-isl', '--enable-lora', '--max-loras', '1', '--max-lora-rank',
                       '16', '--lora-modules', 'g31a=/w/adapter']


def sc_canary():
    import importlib.util
    spec = importlib.util.spec_from_file_location('serve_canary', CANARY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_flat_params_merge_extra_body_like_the_openai_client():
    params = sc.entry_params({'temperature': 0.2, 'top_p': 0.95, 'top_k': 64, 'max_output_tokens': 5120,
                              'thinking_config': {'thinking_budget': 2048}})
    assert sc_canary().flat_params(params, temperature=0) == {
        'temperature': 0, 'top_p': 0.95, 'max_completion_tokens': 5120,
        'chat_template_kwargs': {'enable_thinking': True}, 'thinking_token_budget': 2048, 'top_k': 64.0}


TOOL_TEXT = '<|tool_call>call:run_command{command:<|"|>ls<|"|>}<tool_call|>'


def ok_answer(calls=1, finish='tool_calls', name='run_command', arguments='{"command": "ls"}', content=None,
              outcome='ok', tokens=20, seconds=1.0):
    if outcome != 'ok':
        return {'outcome': outcome, 'seconds': seconds}
    return {'outcome': 'ok', 'seconds': seconds, 'finish_reason': finish, 'content': content,
            'usage': {'prompt_tokens': 100, 'completion_tokens': tokens},
            'tool_calls': [{'name': name, 'arguments': arguments, 'arguments_json': parses(arguments)}
                           for _ in range(calls)]}


def parses(text):
    try:
        return isinstance(json.loads(text), dict)
    except ValueError:
        return False


def made_results(n_chat=16, adapter_text=TOOL_TEXT, base_text='Let me think about it.', answer=None, **top):
    replay = [{'id': f'r{i}', 'expected_adapter': TOOL_TEXT, 'expected_base': 'Let me think about it.',
               'adapter': {'outcome': 'ok', 'text': adapter_text, 'seconds': 1},
               'base': {'outcome': 'ok', 'text': base_text, 'seconds': 1}} for i in range(8)]
    chat = []
    for i in range(n_chat):
        a = answer(i) if answer else ok_answer()
        chat.append({'id': f'w{i}c0', 'teacher_calls': 1, 'prompt_tokens': 100, 'session_end': False,
                     'status': 'done', 'adapter_t0': a, 'adapter_streams': [a, a, a],
                     'base_t0': ok_answer(seconds=0.5)})
    return {'model': '31b', 'adapter_name': 'g31a', 'tools': SIX, 'replay': replay, 'chat': chat,
            'startup_seconds': 100, 'models_listed': ['/m', 'g31a'], 'skipped': {'replay': 0, 'chat': 0},
            'budget_used': False, 'server_dead_after': None, 'fail': None, **top}


def test_judge_passes_a_clean_run():
    verdict, reasons, lines = sc.judge(made_results())
    assert verdict == 'PASS' and reasons == []
    assert any('adapter 20.0, base 40.0' in line for line in lines)


def test_judge_fails_garbled_only_when_the_base_replay_is_faithful():
    verdict, reasons, _ = sc.judge(made_results(adapter_text='<|tool_call>call:read_file{x'))
    assert verdict == 'FAIL' and reasons[0].startswith('garbled: 0 of 8')
    verdict, reasons, _ = sc.judge(made_results(adapter_text='junk', base_text='other words entirely here'))
    assert verdict == 'UNDECIDED' and 'not faithful' in reasons[0]


def test_judge_fails_parser_on_markup_in_content_and_on_bad_arguments():
    markup = lambda i: ok_answer(calls=0, finish='stop', content=TOOL_TEXT) if i == 0 else ok_answer()  # noqa: E731
    verdict, reasons, _ = sc.judge(made_results(answer=markup))
    assert verdict == 'FAIL' and reasons[0].startswith('parser:') and 'markup in content' in reasons[0]
    broken = lambda i: ok_answer(arguments='{"command": ') if i < 5 else ok_answer()  # noqa: E731
    verdict, reasons, _ = sc.judge(made_results(answer=broken))
    assert verdict == 'FAIL' and '44 of 64 clean' in reasons[0]
    unknown = lambda i: ok_answer(name='get_code_subgraph') if i < 3 else ok_answer()  # noqa: E731
    verdict, reasons, _ = sc.judge(made_results(answer=unknown))
    assert verdict == 'PASS'


def test_judge_fails_hang_and_says_what_the_base_gave():
    hang = lambda i: ok_answer(outcome='timeout') if i == 3 else ok_answer()  # noqa: E731
    verdict, reasons, _ = sc.judge(made_results(answer=hang))
    assert verdict == 'FAIL' and any(r.startswith('hang: adapter timeouts w3c0/t0 (not streamed')
                                     and '(base gave tool_calls/1)' in r
                                     and 'w3c0/s1 (hard limit) after 0 chunks, no byte' in r for r in reasons)
    verdict, reasons, _ = sc.judge(made_results(server_dead_after='w5c0'))
    assert verdict == 'FAIL' and reasons == ['hang: server_dead_after w5c0']


def test_judge_fails_hang_on_a_failed_last_liveness_in_older_results():
    end = [{'after': 'end', 'ok': False, 'seconds': 60.0, 'outcome': 'timeout', 'error': 'over 60 s'}]
    verdict, reasons, _ = sc.judge(made_results(liveness=end))
    assert verdict == 'FAIL' and reasons == ['hang: server_dead_after end (liveness after end: timeout over 60 s)']


def test_judge_names_refused_requests_and_quotes_the_server():
    refused = lambda i: {'outcome': 'http_error', 'seconds': 0.1,  # noqa: E731
                         'error': '{"message": "unknown field thinking_token_budget"}'}
    results = made_results(answer=refused)
    for c in results['chat']:
        c['base_t0'] = refused(0)
    verdict, reasons, _ = sc.judge(results)
    assert verdict == 'FAIL' and reasons[0].startswith('parser: 0 of 64 clean')
    assert 'unclean by kind: http_error 64' in reasons[0] and '0 of 16 clean' in reasons[0]
    assert 'first server error: {"message": "unknown field thinking_token_budget"}' in reasons[0]


def test_judge_tells_a_slow_stream_from_a_silent_one():
    slow = {'outcome': 'timeout', 'error': 'over 180 s', 'seconds': 180.0, 'chunks': 4100, 'last_byte_seconds': 179.9}
    silent = {'outcome': 'timeout', 'error': 'no byte for 120 s', 'seconds': 125.0, 'chunks': 3,
              'last_byte_seconds': 5.0}
    results = made_results()
    results['chat'][5]['adapter_streams'] = [slow, silent, ok_answer()]
    verdict, reasons, _ = sc.judge(results)
    hang = next(r for r in reasons if r.startswith('hang'))
    assert verdict == 'FAIL'
    assert 'w5c0/s1 (hard limit) after 4100 chunks, last byte 0 s before the cut' in hang
    assert 'w5c0/s2 (silent, idle limit) after 3 chunks, last byte 120 s before the cut' in hang


def test_judge_markup_names_the_entrys_tools_only():
    prose = lambda i: ok_answer(calls=0, finish='stop', content='Use call:foo{x} here.') if i == 0 \
        else ok_answer()  # noqa: E731
    verdict, _, lines = sc.judge(made_results(answer=prose))
    assert any('with tool-call markup in content: 0' in line for line in lines)
    named = lambda i: ok_answer(calls=0, finish='stop', content='call:edit_file{x}') if i == 0 \
        else ok_answer()  # noqa: E731
    verdict, reasons, _ = sc.judge(made_results(answer=named))
    assert verdict == 'FAIL' and '4 with markup in content' in reasons[0]


def test_judge_parser_reasons_count_unclean_kinds_and_the_base_share():
    text = lambda i: ok_answer(calls=0, finish='stop', content='I will look.') if i < 6 else ok_answer()  # noqa: E731
    results = made_results(answer=text)
    for c in results['chat'][:6]:
        c['base_t0'] = ok_answer(calls=0, finish='stop', content='Done.')
    verdict, reasons, _ = sc.judge(results)
    assert verdict == 'FAIL' and reasons[0].startswith('parser: 40 of 64 clean')
    assert 'unclean by kind: text, no call 24' in reasons[0]
    assert "base model's greedy answers on the same cases: 10 of 16 clean" in reasons[0]


def test_judge_is_undecided_under_fifteen_cases_and_warns_on_no_stop():
    verdict, reasons, _ = sc.judge(made_results(n_chat=14))
    assert verdict == 'UNDECIDED' and reasons == ['only 14 chat cases completed, under 15']
    long = lambda i: ok_answer(finish='length') if i < 5 else ok_answer()  # noqa: E731
    verdict, reasons, lines = sc.judge(made_results(answer=long))
    assert any(line.startswith('warning no_stop: 20 of 64') for line in lines)


def test_judge_command_exit_codes_over_two_models(tmp_path, capsys):
    for name, results in (('31b', made_results()), ('e4b', made_results(n_chat=3, model='e4b'))):
        (tmp_path / name).mkdir()
        (tmp_path / name / 'results.json').write_text(json.dumps(results))
    assert sc.main(['judge', '--results', str(tmp_path)]) == 4
    printed = capsys.readouterr().out
    assert 'verdict 31b: PASS' in printed and 'verdict e4b: UNDECIDED' in printed
    (tmp_path / 'e4b' / 'results.json').write_text(json.dumps(made_results(server_dead_after='w0c0')))
    assert sc.main(['judge', '--results', str(tmp_path)]) == 3
    assert sc.main(['judge', '--results', str(tmp_path / '31b')]) == 0


STUB_PYTHON = r'''#!/usr/bin/env bash
# A stand-in python: logs its arguments and answers the calls serve_setup.sh makes.
echo "$0 $*" >> "$STUB_LOG"
case "$1" in
  -c)
    if [[ "$2" == *version_info* && "$2" == *print* ]]; then echo 3.12; fi
    exit 0 ;;
  -m)
    if [ "$2" = venv ]; then mkdir -p "$3/bin"; cp "$STUB_SELF" "$3/bin/python"; fi
    exit 0 ;;
  -)
    script="$(cat)"
    if [[ "$script" == *Requires-Dist* ]]; then printf 'numpy>=1.25\n' > "$2"; fi
    if [[ "$script" == *snapshot_download* ]]; then
      mkdir -p "$3"; printf weights > "$3/model.safetensors"; echo '{}' > "$3/chat_template.jinja"
    fi
    if [[ "$script" == *compressed_tensors* ]]; then
      echo "vllm=0.19.1 torch=2.10.0+cu128 transformers=5.13.1 compressed_tensors=$2"
    fi
    exit 0 ;;
esac
'''


def test_setup_builds_the_environment_once_and_lays_the_mounted_files_over_the_download(tmp_path):
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    stub = bin_dir / 'python3'
    stub.write_text(STUB_PYTHON)
    (bin_dir / 'nvidia-smi').write_text('#!/bin/sh\necho "NVIDIA H100 80GB HBM3, 81559 MiB, 0 MiB, 570.86"\n')
    (bin_dir / 'df').write_text('#!/bin/sh\necho "Filesystem 1024-blocks Used Available Capacity Mounted"\n'
                                'echo "/dev/x 900000000 1 800000000 1% /"\n')
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    wheels = tmp_path / 'wheelhouse'
    wheels.mkdir()
    names = ['vllm-0.19.1-cp38-abi3-manylinux_2_31_x86_64.whl', 'compressed_tensors-0.15.0.1-py3-none-any.whl',
             'transformers-5.13.1-py3-none-any.whl', 'adk_submission-0.2.13-py3-none-any.whl',
             'google_adk-1.36.1-py3-none-any.whl', 'google_genai-2.11.0-py3-none-any.whl']
    for n in names:
        (wheels / n).write_bytes(b'')
    files = tmp_path / 'model_files'
    files.mkdir()
    (files / 'chat_template.jinja').write_text('served template\n')
    work = tmp_path / 'work'
    env = {**os.environ, 'PATH': f'{bin_dir}:{os.environ["PATH"]}', 'STUB_LOG': str(tmp_path / 'log'),
           'STUB_SELF': str(stub)}
    expected = hashlib.sha256(b'weights').hexdigest()

    def setup(name):
        return subprocess.run(['bash', str(SETUP), str(work), str(wheels), 'google/repo', expected, name,
                               str(files)], capture_output=True, text=True, env=env, timeout=60)

    first = setup('g31')
    assert first.stdout.strip().splitlines()[-1] == 'setup: ok', first.stdout + first.stderr
    log = (tmp_path / 'log').read_text()
    assert '--index-url https://download.pytorch.org/whl/cu128 torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0' \
        in log
    install = next(line for line in log.splitlines() if '--no-deps' in line and '.whl' in line)
    assert 'vllm-0.19.1' in install and 'google_genai' in install
    assert 'adk_submission' not in install and 'google_adk-' not in install
    assert ' -c ' not in install
    assert f'-c {work}/constraints.txt -r {work}/requirements.txt' in log
    assert (work / 'tmp').is_dir()
    constraints = (work / 'constraints.txt').read_text().splitlines()
    assert 'compressed_tensors==0.15.0.1' in constraints and 'adk_submission==0.2.13' in constraints
    assert 'torch==2.10.0' in constraints
    assert (work / 'models' / 'g31' / 'chat_template.jinja').read_text() == 'served template\n'
    assert 'model.safetensors sha256' in first.stdout and 'equals the expected' in first.stdout

    (tmp_path / 'log').write_text('')
    second = setup('e4b')
    assert second.stdout.strip().splitlines()[-1] == 'setup: ok'
    assert 'environment already built' in second.stdout
    assert 'pip install' not in (tmp_path / 'log').read_text()

    wrong = subprocess.run(['bash', str(SETUP), str(work), str(wheels), 'google/repo', '0' * 64, 'x', str(files)],
                           capture_output=True, text=True, env=env, timeout=60)
    assert wrong.returncode == 1 and wrong.stdout.strip().splitlines()[-1].startswith(
        'setup: FAIL model.safetensors sha256')


def requires_script():
    text = SETUP.read_text()
    return re.search(r"<<'REQUIRES'[^\n]*\n(.*?)\nREQUIRES\n", text, re.S).group(1)


def run_requires(tmp_path, wheels, pins):
    (tmp_path / 'requires.py').write_text(requires_script())
    (tmp_path / 'constraints.txt').write_text(''.join(f'{p}\n' for p in pins))
    done = subprocess.run([sys.executable, '-I', str(tmp_path / 'requires.py'), str(tmp_path / 'requirements.txt'),
                           str(tmp_path / 'constraints.txt'), *map(str, wheels)],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout, (tmp_path / 'requirements.txt').read_text().splitlines()


def made_wheel(folder, name, version, requires):
    path = folder / f'{name}-{version}-py3-none-any.whl'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr(f'{name}-{version}.dist-info/METADATA', f'Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n'
                   + ''.join(f'Requires-Dist: {r}\n' for r in requires))
    return path


def test_setup_lists_only_what_neither_the_wheelhouse_nor_torch_gives(tmp_path):
    wheels = [made_wheel(tmp_path, 'srv', '1.0', ['mixer[image]>=1', 'numpy>=1.25', 'torch==2.10.0',
                                                 'transformers<5', 'pandas; extra == "bench"',
                                                 'pywin32; sys_platform == "win32"']),
              made_wheel(tmp_path, 'mixer', '1.2', ['pillow>=10; extra == "image"', 'scipy; extra == "audio"',
                                                    'numpy<2.4']),
              made_wheel(tmp_path, 'transformers', '5.13.1', [])]
    pins = ['torch==2.10.0', 'srv==1.0', 'mixer==1.2', 'transformers==5.13.1', 'harness==0.2']
    printed, lines = run_requires(tmp_path, wheels, pins)
    assert lines == ['numpy<2.4,>=1.25', 'pillow>=10']
    assert 'kept as the kernel runs it: srv needs transformers<5, the pin is 5.13.1' in printed


WHEELHOUSE = Path('/home/kreng/data/adapter/wheelhouse')


@pytest.mark.skipif(not WHEELHOUSE.is_dir(), reason='the organizers\' wheelhouse is not on this machine')
def test_setup_requirements_of_the_real_wheelhouse_cannot_meet_a_pin(tmp_path):
    """Text only: the METADATA of each wheel is read, nothing is installed or imported."""
    every = sorted(WHEELHOUSE.glob('*.whl'))
    served = [w for w in every if not re.match(r'(adk_eval_core|adk_submission|swegemma|google_adk)-', w.name)]
    pins = ['torch==2.10.0', 'torchvision==0.25.0', 'torchaudio==2.10.0'] + [
        f'{w.name.split("-")[0]}=={w.name.split("-")[1]}' for w in every]
    printed, lines = run_requires(tmp_path, served, pins)
    pinned = {re.sub(r'[-_.]+', '-', p.split('==')[0]).lower() for p in pins}
    names = [re.match(r'[A-Za-z0-9._-]+', line).group(0).lower() for line in lines]
    assert names and not set(names) & pinned
    # vllm asks for mistral_common[image]; the extra's own dependencies must be listed.
    assert 'opencv-python-headless' in names and 'pillow' in names
    kept = [line for line in printed.splitlines() if 'kept as the kernel runs it' in line]
    assert kept == ['setup: kept as the kernel runs it: xgrammar needs transformers<5,>=4.38.0, the pin is 5.13.1']
