import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SAMPLER = Path(__file__).resolve().parent.parent / 'tools' / 'rent' / 'branch_sample.py'
TOKEN = 'unit-token-0123456789abcdef'
TOOLS = [{'type': 'function', 'function': {'name': 'edit_file', 'parameters': {'type': 'object'}}}]
PARAMS = {'temperature': 0.2, 'top_p': 0.95, 'max_completion_tokens': 5120,
          'extra_body': {'chat_template_kwargs': {'enable_thinking': True}, 'thinking_token_budget': 2048,
                         'top_k': 64.0}}
MESSAGES = [{'role': 'system', 'content': 'S'}, {'role': 'user', 'content': 'issue'},
            {'role': 'assistant', 'tool_calls': [{'type': 'function', 'id': 'c0', 'function': {
                'name': 'run_command', 'arguments': '{"command": "ls"}'}}]},
            {'role': 'tool', 'tool_call_id': 'c0', 'content': '{"status": "ok"}'}]


def state(state_id, append='Edit now.'):
    return {'id': state_id, 'task': 't1', 'model': 'g31base', 'params': PARAMS, 'tools': TOOLS, 'append': append,
            'messages': MESSAGES}


@pytest.fixture(scope='module')
def sampler():
    # Loaded by path, as on the rented machine, where it is a single file.
    spec = importlib.util.spec_from_file_location('branch_sample', SAMPLER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def server():
    """A stand-in for the chat endpoint on the loopback interface; it keeps every body and header it gets."""
    seen = {'bodies': [], 'auth': [], 'mode': 'ok', 'fail_first': 0}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            with lock:
                seen['bodies'].append(body)
                seen['auth'].append(self.headers.get('Authorization'))
                fail = seen['fail_first'] > 0
                seen['fail_first'] -= fail
            if seen['mode'] == 'unauthorized' or self.headers.get('Authorization') != f'Bearer {TOKEN}':
                code, data = 401, {'error': {'message': 'Unauthorized'}}
            elif fail or seen['mode'] == 'broken':
                code, data = 500, {'error': {'message': f'engine error for {TOKEN}'}}
            elif seen['mode'] == 'long':
                # The token starts 7 characters before the place where the error text is cut.
                code, data = 500, {'error': {'message': 'x' * 480 + TOKEN}}
            else:
                call = {'type': 'function', 'id': 'x', 'function': {
                    'name': 'edit_file', 'arguments': json.dumps({'filepath': 'pkg/a.py', 'old_string': 'a',
                                                                  'new_string': 'b'})}}
                code, data = 200, {'choices': [{'message': {'role': 'assistant', 'content': None,
                                                           'reasoning_content': 'short', 'tool_calls': [call]},
                                                'finish_reason': 'tool_calls'}],
                                   'usage': {'prompt_tokens': 9, 'completion_tokens': 5}}
            raw = json.dumps(data).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    ThreadingHTTPServer.daemon_threads = True
    httpd = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    seen['port'] = httpd.server_address[1]
    yield seen
    httpd.shutdown()
    httpd.server_close()


def write_states(tmp_path, *rows):
    path = tmp_path / 'states.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return path


def rows_of(path):
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


def test_body_is_the_recorded_request_with_the_temperature_and_the_limit_replaced(sampler):
    body = sampler.request_body(state('a'), 1.0, 1500, None, True)
    assert body['messages'] == MESSAGES + [{'role': 'user', 'content': 'Edit now.'}]
    assert body['tools'] == TOOLS and body['model'] == 'g31base'
    # extra_body goes into the top level, as the OpenAI client sends it; the limit keeps its recorded name.
    assert {k: v for k, v in body.items() if k not in ('messages', 'tools', 'model')} == {
        'temperature': 1.0, 'top_p': 0.95, 'max_completion_tokens': 1500, 'thinking_token_budget': 2048,
        'top_k': 64.0, 'chat_template_kwargs': {'enable_thinking': True}}
    # The recorded limit is the default, and --max-tokens can only lower it.
    assert sampler.request_body(state('a'), 1.0, None, None, True)['max_completion_tokens'] == 5120
    assert sampler.request_body(state('a'), 0.7, 9000, 'other', False)['max_completion_tokens'] == 5120
    plain = sampler.request_body(state('a'), 0.7, 9000, 'other', False)
    assert plain['messages'] == MESSAGES and plain['model'] == 'other' and plain['temperature'] == 0.7
    assert sampler.request_body(state('a', append=None), 1.0, 1500, None, True)['messages'] == MESSAGES
    bare = sampler.request_body({**state('a'), 'params': {}}, 1.0, 1500, None, True)
    assert bare['max_tokens'] == 1500 and 'max_completion_tokens' not in bare
    unlimited = sampler.request_body({**state('a'), 'params': {}}, 1.0, None, None, True)
    assert 'max_tokens' not in unlimited and 'max_completion_tokens' not in unlimited


def test_every_state_is_sent_n_times_and_each_answer_is_a_line(sampler, server, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('VLLM_API_KEY', TOKEN)
    states, out = write_states(tmp_path, state('a'), state('b')), tmp_path / 'out' / 'samples.jsonl'
    assert sampler.main(['--states', str(states), '--out', str(out), '--port', str(server['port']), '--n', '3',
                         '--concurrency', '2']) == 0
    rows = rows_of(out)
    assert sorted((r['state'], r['sample']) for r in rows) == [(s, i) for s in 'ab' for i in range(3)]
    assert all(r['appended'] and r['status'] == 200 and r['finish_reason'] == 'tool_calls' for r in rows)
    assert rows[0]['message']['tool_calls'][0]['function']['name'] == 'edit_file'
    assert rows[0]['usage'] == {'prompt_tokens': 9, 'completion_tokens': 5}
    assert len(server['bodies']) == 6 and set(server['auth']) == {f'Bearer {TOKEN}'}
    assert all(b['temperature'] == 1.0 and b['max_completion_tokens'] == 5120 for b in server['bodies'])
    assert all(r['temperature'] == 1.0 and r['max_tokens'] == 5120 for r in rows)
    text = capsys.readouterr().out
    assert text.splitlines()[-1] == 'sample: done' and all(line.startswith('sample: ') for line in text.splitlines())
    assert TOKEN not in text and TOKEN not in out.read_text()


def test_a_second_start_sends_only_what_has_no_answer(sampler, server, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('VLLM_API_KEY', TOKEN)
    states, out = write_states(tmp_path, state('a')), tmp_path / 'samples.jsonl'
    server['fail_first'] = 2
    argv = ['--states', str(states), '--out', str(out), '--port', str(server['port']), '--n', '4',
            '--concurrency', '1']
    assert sampler.main(argv) == 0
    first = rows_of(out)
    assert sum('message' in r for r in first) == 2 and sum('error' in r for r in first) == 2
    # The server's error text named the token; the line does not.
    assert TOKEN not in out.read_text() and '[token]' in out.read_text()
    assert '2 answered, 2 failed' in capsys.readouterr().out
    # A stop in the middle of a write leaves a line without its end: the next row starts on a line of its own.
    with out.open('a') as f:
        f.write('{"state": "a", "sample": 0, "mess')
    assert sampler.main(argv) == 0
    assert len(server['bodies']) == 6
    lines = out.read_text().splitlines()
    assert lines[4] == '{"state": "a", "sample": 0, "mess' and len(lines) == 7
    assert len(rows_of(out)) == 6 and out.read_text().endswith('\n')
    assert sorted(r['sample'] for r in rows_of(out) if 'message' in r) == [0, 1, 2, 3]
    assert sampler.main(argv) == 0 and len(server['bodies']) == 6


def test_a_refused_token_stops_the_run_at_once(sampler, server, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('VLLM_API_KEY', 'wrong-token-0123456789')
    states, out = write_states(tmp_path, state('a'), state('b')), tmp_path / 'samples.jsonl'
    assert sampler.main(['--states', str(states), '--out', str(out), '--port', str(server['port']), '--n', '8',
                         '--concurrency', '1']) == 1
    assert len(server['bodies']) == 1
    text = capsys.readouterr().out
    assert 'FAIL the server answered HTTP 401' in text.splitlines()[-1] and 'wrong-token' not in text
    assert 'wrong-token' not in out.read_text()


def test_failures_in_a_row_stop_the_run(sampler, server, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('VLLM_API_KEY', TOKEN)
    server['mode'] = 'broken'
    states, out = write_states(tmp_path, state('a')), tmp_path / 'samples.jsonl'
    assert sampler.main(['--states', str(states), '--out', str(out), '--port', str(server['port']), '--n', '8',
                         '--concurrency', '1', '--max-failures', '3']) == 1
    assert len(server['bodies']) == 3
    text = capsys.readouterr().out
    assert 'FAIL 3 requests failed in a row' in text and TOKEN not in text


def test_the_two_arms_do_not_share_a_file_and_no_append_sends_the_request_as_recorded(sampler, server, tmp_path,
                                                                                    monkeypatch, capsys):
    monkeypatch.setenv('VLLM_API_KEY', TOKEN)
    states, out = write_states(tmp_path, state('a')), tmp_path / 'samples.jsonl'
    argv = ['--states', str(states), '--port', str(server['port']), '--n', '1', '--no-append']
    assert sampler.main([*argv, '--out', str(out)]) == 0
    assert server['bodies'][0]['messages'] == MESSAGES and rows_of(out)[0]['appended'] is False
    assert sampler.main(['--states', str(states), '--port', str(server['port']), '--n', '2', '--out', str(out)]) == 1
    assert 'give another --out' in capsys.readouterr().out and len(server['bodies']) == 1


def test_a_file_is_one_temperature_and_one_output_limit(sampler, server, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('VLLM_API_KEY', TOKEN)
    states = write_states(tmp_path, state('a'))
    base = ['--states', str(states), '--port', str(server['port']), '--n', '2']
    files = {t: tmp_path / f'samples-t{t}.jsonl' for t in ('0.2', '0.6', '1.0')}
    for temperature, out in files.items():
        assert sampler.main([*base, '--temperature', temperature, '--out', str(out)]) == 0
    assert [b['temperature'] for b in server['bodies']] == [0.2, 0.2, 0.6, 0.6, 1.0, 1.0]
    assert {r['temperature'] for r in rows_of(files['0.6'])} == {0.6}
    capsys.readouterr()
    # More samples at another temperature, or with a lower limit, do not go into a file of the first settings.
    assert sampler.main([*base, '--n', '4', '--temperature', '0.6', '--out', str(files['0.2'])]) == 1
    assert "made with temperature 0.2, this start has 0.6; give another --out" in capsys.readouterr().out
    assert sampler.main([*base, '--n', '4', '--temperature', '0.2', '--max-tokens', '1500', '--out',
                         str(files['0.2'])]) == 1
    assert "made with max_tokens 5120, this start has 1500; give another --out" in capsys.readouterr().out
    assert len(server['bodies']) == 6
    assert sampler.main([*base, '--n', '4', '--temperature', '0.2', '--out', str(files['0.2'])]) == 0
    assert len(server['bodies']) == 8 and len(rows_of(files['0.2'])) == 4


def test_a_token_with_a_line_end_is_stripped_and_one_with_whitespace_inside_is_refused_unseen(
        sampler, server, tmp_path, monkeypatch, capsys):
    states, out = write_states(tmp_path, state('a')), tmp_path / 'samples.jsonl'
    argv = ['--states', str(states), '--out', str(out), '--port', str(server['port']), '--n', '1']
    monkeypatch.setenv('VLLM_API_KEY', f'  {TOKEN}\r\n')
    assert sampler.main(argv) == 0
    assert server['auth'] == [f'Bearer {TOKEN}'] and 'message' in rows_of(out)[0]
    out.unlink()
    for bad in ('unit-token 0123456789abcdef', 'unit-token\n0123456789abcdef', 'unit-token\x070123456789abcdef'):
        monkeypatch.setenv('VLLM_API_KEY', bad)
        assert sampler.main(argv) == 1
        text = capsys.readouterr().out
        assert 'FAIL ValueError: VLLM_API_KEY holds whitespace or a control character' in text
        assert 'unit-token' not in text and '0123456789abcdef' not in text
    assert len(server['bodies']) == 1 and not out.exists()


def test_an_error_of_this_side_is_written_as_its_type_and_never_as_the_exceptions_text(sampler, server):
    # http.client refuses a header value with a line end and names the value in its message.
    body = sampler.request_body(state('a'), 1.0, None, None, True)
    answer = sampler.ask(server['port'], body, TOKEN + '\n', 5)
    assert answer['error'] == 'ValueError' and answer['status'] is None and server['bodies'] == []
    assert TOKEN not in json.dumps(answer) and 'Bearer' not in json.dumps(answer)
    refused = sampler.ask(1, body, TOKEN, 5)
    assert refused['error'] == 'ConnectionRefusedError: Connection refused'


def test_the_token_is_taken_out_of_a_server_error_before_the_text_is_cut(sampler, server, tmp_path, monkeypatch,
                                                                         capsys):
    monkeypatch.setenv('VLLM_API_KEY', TOKEN)
    server['mode'] = 'long'
    states, out = write_states(tmp_path, state('a')), tmp_path / 'samples.jsonl'
    assert sampler.main(['--states', str(states), '--out', str(out), '--port', str(server['port']), '--n', '2',
                         '--concurrency', '1', '--max-failures', '2']) == 1
    written, printed = out.read_text(), capsys.readouterr().out
    assert len(rows_of(out)[0]['error']) == 500 and rows_of(out)[0]['error'].endswith('[token]'[:7])
    # Cut first, the text would end with the first seven characters of the token.
    assert TOKEN[:5] not in written and TOKEN[:5] not in printed


def test_a_state_without_its_request_is_refused_before_any_call(sampler, server, tmp_path, capsys):
    states = write_states(tmp_path, {'id': 'a', 'task': 't1', 'model': 'g31base', 'messages': MESSAGES})
    assert sampler.main(['--states', str(states), '--out', str(tmp_path / 's.jsonl'), '--port',
                         str(server['port'])]) == 1
    assert "FAIL ValueError: state 'a' lacks tools" in capsys.readouterr().out and server['bodies'] == []
