import ast
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import devset_kernel as dk
import kaggle_teacher as kt

ROOT = Path(__file__).resolve().parent.parent
KEY = 'sk-test-123'
SUBMISSION = ROOT / 'candidates' / 'v3-k40-cap45'


@pytest.mark.parametrize('command', ['pip install freezegun', 'python3 -m pip download x', 'curl -s example.org',
                                     'git clone https://github.com/a/b', 'cat x | wget -', 'uv add attrs'])
def test_network_commands_are_recognised(command):
    assert dk.uses_network(command)


@pytest.mark.parametrize('command', ['git grep -n install', 'python3 -m pytest -q tests/test_pip.py',
                                     'grep -rn "curly" src', 'git diff HEAD', 'ls pipeline/'])
def test_local_commands_are_not(command):
    assert not dk.uses_network(command)


@pytest.mark.parametrize('command', ['cd /workspace && pip install -e .', 'bash -c "curl -s x"',
                                     'git -C repo fetch origin', 'uv pip install attrs', 'X=1 sudo apt-get install y',
                                     'git submodule update --init'])
def test_network_commands_hide_behind_chains_options_and_shells(command):
    assert dk.uses_network(command)


@pytest.mark.parametrize('command', ['grep -n "pip install|curl" README.md', 'uv pip list', 'echo "it\'s',
                                     'git submodule status', 'pip show attrs',
                                     'cd /workspace && python -m pytest tests/test_x.py -q 2>&1 | tail -20'])
def test_quoted_words_and_local_subcommands_are_not_network(command):
    assert not dk.uses_network(command)


def test_requests_survive_the_delta_form_with_and_without_a_compaction():
    first = [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'u'}]
    second = first + [{'role': 'assistant', 'content': None}, {'role': 'tool', 'content': 'r'}]
    compacted = [first[0], {'role': 'user', 'content': 'summary'}]
    requests = [first, second, compacted]
    deltas, previous = [], None
    for request in requests:
        deltas.append(dk.request_delta(previous, request))
        previous = request
    assert [d['shared'] for d in deltas] == [0, 2, 1] and len(deltas[1]['messages']) == 2
    assert dk.rebuild_requests(deltas) == requests


def test_the_summarizer_request_is_a_compaction_and_every_other_request_an_agent_call():
    opening = dk.SUMMARY_OPENING + ' Summarize it.'
    assert dk.call_kind([{'role': 'user', 'content': opening}]) == 'compaction'
    assert dk.call_kind([{'role': 'user', 'content': [{'type': 'text', 'text': opening}]}]) == 'compaction'
    assert dk.call_kind([{'role': 'system', 'content': 's'}, {'role': 'user', 'content': opening}]) == 'agent'
    assert dk.call_kind([{'role': 'user', 'content': 'fix the bug'}]) == 'agent'


def test_call_cost_uses_prices_per_million_tokens():
    assert dk.call_cost({'prompt_tokens': 400_000, 'completion_tokens': 15_000}, 0.15, 1.875) == pytest.approx(0.088125)
    assert dk.call_cost({}, 0.15, 1.875) == 0.0


def test_dollars_come_from_the_router_field_before_the_prices():
    usage = {'prompt_tokens': 400_000, 'completion_tokens': 15_000}
    assert dk.call_dollars({**usage, 'cost': 0.07}, {}, 0.15, 1.875) == (0.07, 'router')
    hidden = {'additional_headers': {'llm_provider-x-litellm-response-cost': 0.05}}
    assert dk.call_dollars(usage, hidden, 0.15, 1.875) == (0.05, 'router')
    assert dk.call_dollars(usage, {}, 0.15, 1.875) == (pytest.approx(0.088125), 'prices')
    assert dk.call_dollars({**usage, 'cost': None}, None, 0.15, 1.875)[1] == 'prices'


def test_a_call_without_cost_or_token_counts_is_marked_unpriced():
    assert dk.call_dollars({}, {}, 0.15, 1.875) == (0.0, 'none')
    assert dk.call_dollars({'cost': None, 'prompt_tokens': None}, None, 0.15, 1.875) == (0.0, 'none')
    assert dk.call_dollars({'prompt_tokens': 0, 'completion_tokens': 0}, None, 0.15, 1.875) == (0.0, 'prices')


def test_response_record_keeps_thought_text_and_tool_calls():
    # finish_reason sits inside the record because train_render.from_teacher_calls reads it there.
    message = {'content': None, 'reasoning_content': 'look at the parser',
               'tool_calls': [{'id': 'x', 'type': 'function',
                               'function': {'name': 'run_command', 'arguments': '{"command": "ls"}'}}]}
    assert dk.response_record(message, 'tool_calls') == {
        'reasoning': 'look at the parser', 'content': '', 'finish_reason': 'tool_calls',
        'tool_calls': [{'name': 'run_command', 'arguments': '{"command": "ls"}'}]}
    assert dk.response_record({'content': 'done', 'reasoning': 'r'})['reasoning'] == 'r'
    assert dk.response_record({'content': 'done', 'provider_specific_fields': {'reasoning': 'p'}})['reasoning'] == 'p'
    assert dk.response_record({'content': 'done'}) == {'reasoning': None, 'content': 'done', 'tool_calls': [],
                                                       'finish_reason': None}


def test_budget_guard_stops_before_the_cap():
    assert dk.budget_allows(0.0, 0.0, 9.0)
    assert dk.budget_allows(8.0, 0.4, 9.0)
    assert not dk.budget_allows(8.3, 0.4, 9.0)
    assert not dk.budget_allows(9.0, 0.0, 9.0)
    # Sessions still running are expected to cost the mean each.
    assert dk.budget_allows(7.0, 0.4, 9.0, running=3)
    assert not dk.budget_allows(7.2, 0.4, 9.0, running=3)


def test_the_run_budget_is_split_evenly_over_the_arms():
    assert dk.arm_cap(9.0, 3) == 3.0
    # The first arm spent its share: it stops, and the next arm still has its own.
    assert not dk.session_allowed(arm_spent=3.0, run_spent=3.0, mean=0.1, arm_cap=3.0, run_cap=9.0)
    assert dk.session_allowed(arm_spent=0.0, run_spent=3.0, mean=0.4, arm_cap=3.0, run_cap=9.0)
    assert not dk.session_allowed(arm_spent=2.3, run_spent=5.0, mean=0.4, arm_cap=3.0, run_cap=9.0)
    # Earlier arms that ran past their share still hold the run to the sum.
    assert not dk.session_allowed(arm_spent=0.0, run_spent=8.9, mean=0.1, arm_cap=3.0, run_cap=9.0)


def test_a_later_arm_starts_from_the_previous_arms_mean():
    assert dk.guard_mean([], []) is None
    assert dk.guard_mean([], [[0.2, 0.4]]) == pytest.approx(0.3)
    # A session that cost nothing (a sandbox error before any call) says nothing about the price of a session.
    assert dk.guard_mean([0.0], [[0.2, 0.4]]) == pytest.approx(0.3)
    assert dk.guard_mean([0.0], []) is None
    assert dk.guard_mean([0.1, 0.0, 0.3], [[5.0]]) == pytest.approx(0.2)
    # The most recent earlier arm with a priced session decides.
    assert dk.guard_mean([], [[0.9], [0.2], [0.0]]) == pytest.approx(0.2)


def test_model_error_tells_how_the_session_ended():
    session = {}
    # The harness retried two rate limits and the next call was answered: the session goes on.
    dk.note_model_call(session, 'RateLimitError')
    dk.note_model_call(session, 'RateLimitError')
    assert session['model_error'] == 'RateLimitError'
    dk.note_model_call(session, None)
    assert session['model_error'] is None and session['transient_model_errors'] == 2
    dk.note_model_call(session, None)
    assert session['transient_model_errors'] == 2
    # The last call failed: the session ended on the model's side.
    dk.note_model_call(session, 'Timeout')
    assert session['model_error'] == 'Timeout' and session['transient_model_errors'] == 2


class Dumped:
    """A stand-in for a pydantic message object of LiteLLM."""

    def __init__(self, data):
        self.data = data

    def model_dump(self):
        return self.data


def test_withhold_replaces_the_key_in_every_string_and_keeps_a_clean_request():
    messages = [{'role': 'tool', 'content': f'key: {KEY}\n'},
                {'role': 'assistant', 'content': None, 'tool_calls': [
                    Dumped({'id': 'c', 'function': {'name': 'run_command', 'arguments': json.dumps({'k': KEY})}})]},
                {'role': 'user', 'content': [{'type': 'text', 'text': f'Bearer {KEY}'}]}]
    out = dk.withhold(messages, KEY)
    text = json.dumps(out)
    assert KEY not in text and text.count(dk.WITHHELD) == 3
    assert out[0] == {'role': 'tool', 'content': f'key: {dk.WITHHELD}\n'}
    clean = [{'role': 'user', 'content': 'fix it'}, Dumped({'id': 'c'})]
    assert dk.withhold(clean, KEY) is clean


def arm_entry(name='qwen27', **extra):
    return {'name': name, 'model': f'openrouter/test/{name}', 'price_in': 0.15, 'price_out': 1.875,
            'provider': 'host', 'quantization': 'bf16', 'reasoning': {'effort': 'high'}, **extra}


def test_every_call_carries_the_pinned_provider_and_reasoning():
    body = dk.arm_extra_body(arm_entry())
    assert body == {'provider': {'order': ['host'], 'allow_fallbacks': False, 'quantizations': ['bf16'],
                                 'data_collection': 'deny'},
                    'reasoning': {'effort': 'high'}, 'usage': {'include': True}}


def test_an_arm_without_its_pins_is_refused():
    assert dk.arm_problems(arm_entry()) == []
    problems = dk.arm_problems({k: v for k, v in arm_entry().items() if k != 'quantization'})
    assert problems and 'quantization' in problems[0]
    assert dk.arm_problems(arm_entry(name='a b'))
    assert dk.arm_problems(arm_entry(price_in=-1))
    # A price of 0 would make every fallback-priced call look free.
    assert dk.arm_problems(arm_entry(price_out=0)) and dk.arm_problems(arm_entry(price_in=0.0))


def test_request_params_keep_sampling_fields_and_never_the_key():
    kwargs = {'api_key': KEY, 'api_base': 'http://x', 'num_retries': 5, 'temperature': 0.2, 'top_k': 64,
              'extra_body': {'chat_template_kwargs': {'enable_thinking': True}}, 'headers': {'Authorization': KEY}}
    params = dk.request_params(kwargs)
    assert params == {'temperature': 0.2, 'top_k': 64, 'extra_body': {'chat_template_kwargs': {'enable_thinking': True}}}


# Launcher


@pytest.fixture
def train_lists(tmp_path, monkeypatch):
    """A versioned train folder with a pool of three tasks, two of them sound, and its manifest."""
    folder = tmp_path / 'train'
    folder.mkdir()
    pool = [{'instance_id': f'o__r{i}-{i}', 'repo': f'o/r{i}', 'base_commit': 'c' * 40, 'license': 'MIT'}
            for i in range(3)]
    (folder / 'pool.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in pool))
    (folder / 'sound_plain.txt').write_text('o__r0-0\no__r1-1\nx__elsewhere-1\n')
    (folder / 'sound_deps.txt').write_text('o__r2-2\no__r1-1\n')
    (folder / 'manifest.json').write_text(json.dumps({'bundle': {'sha256': 'b' * 64},
                                                     'files': {'tasks_pr.jsonl': {'sha256': 't' * 64},
                                                               'install.jsonl': {'sha256': 'i' * 64}}}))
    monkeypatch.setattr(kt, 'TRAIN_DIR', folder)
    monkeypatch.setattr(kt, 'RUNS_DIR', tmp_path / 'runs')
    calls = []

    def fake_kaggle(*args, check=True, capture=False):
        calls.append(args)
        raise AssertionError(f'no kaggle command expected: {args}')

    monkeypatch.setattr(kt.ke, 'kaggle', fake_kaggle)
    arms = tmp_path / 'arms.json'
    arms.write_text(json.dumps({'arms': [arm_entry('gemma'), arm_entry('qwen27')]}))
    return {'folder': folder, 'arms': arms, 'calls': calls, 'tmp': tmp_path}


def run_args(lists, tasks, budget=9.0, submission=None, **extra):
    task_file = lists['tmp'] / 'tasks.txt'
    task_file.write_text(''.join(t + '\n' for t in tasks))
    return ['run', '--label', 'teacher-x', '--arms', str(lists['arms']), '--tasks', str(task_file),
            '--submission', str(submission or lists['tmp'] / 'missing.zip'), '--budget-usd', str(budget),
            '--kernel', 'devobot-teacher', *extra]


def test_run_refuses_a_task_outside_the_sound_list(train_lists):
    with pytest.raises(SystemExit, match='o__r2-2'):
        kt.main(run_args(train_lists, ['o__r0-0', 'o__r2-2']))
    assert train_lists['calls'] == []


def test_run_refuses_a_task_outside_the_pool(train_lists):
    with pytest.raises(SystemExit, match='x__elsewhere-1'):
        kt.main(run_args(train_lists, ['x__elsewhere-1']))
    assert train_lists['calls'] == []


def test_run_refuses_a_budget_above_the_phase_cap(train_lists):
    with pytest.raises(SystemExit, match='56'):
        kt.main(run_args(train_lists, ['o__r0-0'], budget=56.5))
    assert train_lists['calls'] == []


def zip_dir(src: Path, out: Path) -> Path:
    with zipfile.ZipFile(out, 'w') as zf:
        for p in sorted(src.rglob('*')):
            if p.is_file():
                zf.write(p, p.relative_to(src))
    return out


def test_run_refuses_a_submission_that_pack_does_not_pass(train_lists, tmp_path):
    broken = tmp_path / 'broken'
    broken.mkdir()
    (broken / 'agent.yaml').write_text('name: coder\nmodel: some-other-model\ninstruction: hi\n')
    with pytest.raises(SystemExit, match='pack'):
        kt.main(run_args(train_lists, ['o__r0-0'], submission=zip_dir(broken, tmp_path / 'broken.zip')))
    assert train_lists['calls'] == []


def test_the_runtime_projection_covers_the_sessions_of_this_run(tmp_path):
    long_cap = zip_dir(Path(__file__).resolve().parent.parent / 'candidates' / 'bench-pubbf-cap60c33',
                       tmp_path / 'long.zip')
    kt.check_submission(long_cap, 73)
    with pytest.raises(SystemExit, match='12 h'):
        kt.check_submission(long_cap, 120)


def test_run_refuses_an_arm_file_without_pins(train_lists):
    train_lists['arms'].write_text(json.dumps({'arms': [{'name': 'gemma', 'model': 'openrouter/x',
                                                         'price_in': 0.1, 'price_out': 0.2}]}))
    with pytest.raises(SystemExit, match='provider'):
        kt.main(run_args(train_lists, ['o__r0-0']))
    assert train_lists['calls'] == []


def test_run_uploads_and_waits_until_the_teacher_dataset_serves_the_run(train_lists, monkeypatch, tmp_path):
    seen = []

    def fake_kaggle(*args, check=True, capture=False):
        seen.append(args)
        out = ''
        if args[:2] == ('kernels', 'status'):
            out = 'cannot access kernel'
        elif args[:2] == ('datasets', 'status'):
            out = 'ready'
        elif args[:2] == ('datasets', 'download'):
            target = Path(args[args.index('-p') + 1])
            upload = kt.RUNS_DIR / 'teacher-x' / 'upload' / 'run.json'
            (target / 'run.json').write_text(upload.read_text())
        return subprocess.CompletedProcess(args, 0, out, '')

    monkeypatch.setattr(kt.ke, 'kaggle', fake_kaggle)
    zipped = zip_dir(SUBMISSION, tmp_path / 'submission.zip')
    kt.main(run_args(train_lists, ['o__r0-0', 'o__r1-1'], submission=zipped, budget=0.5))
    run = json.loads((kt.RUNS_DIR / 'teacher-x' / 'run.json').read_text())
    assert run['task_ids'] == ['o__r0-0', 'o__r1-1'] and run['budget_usd'] == 0.5 and run['samples'] == 1
    assert run['bundle_sha256'] == 'b' * 64 and run['tasks_sha256'] == 't' * 64
    assert run['sweep_arm'] == 'plain' and 'install_sha256' not in run
    assert [a['name'] for a in run['arms']] == ['gemma', 'qwen27'] and run['concurrency'] == 4
    downloads = [a for a in seen if a[:2] == ('datasets', 'download')]
    assert downloads and all(a[2] == kt.DATASET for a in downloads)
    push = [a for a in seen if a[:2] == ('kernels', 'push')]
    assert len(push) == 1 and seen.index(push[0]) > seen.index(downloads[-1])
    meta = json.loads((Path(push[0][3]) / 'kernel-metadata.json').read_text())
    assert meta['enable_internet'] == 'true' and meta['enable_gpu'] == 'false'
    assert meta['id'].endswith('/devobot-teacher') and kt.DATASET in meta['dataset_sources']
    assert (kt.RUNS_DIR / 'teacher-x' / 'kernel.txt').read_text() == 'devobot-teacher'


GUARD_LINE = "EXPECTED_RUN_SHA256 = ''"
TEACHER = ROOT / 'notebooks' / 'teacher' / 'teacher.py'


def serving_kaggle(seen: list):
    """Stands in for the kaggle CLI of a run whose dataset serves the uploaded run.json at once."""
    def fake_kaggle(*args, check=True, capture=False):
        seen.append(args)
        out = ''
        if args[:2] == ('kernels', 'status'):
            out = 'cannot access kernel'
        elif args[:2] == ('datasets', 'status'):
            out = 'ready'
        elif args[:2] == ('datasets', 'download'):
            target = Path(args[args.index('-p') + 1])
            (target / 'run.json').write_text((kt.RUNS_DIR / 'teacher-x' / 'upload' / 'run.json').read_text())
        return subprocess.CompletedProcess(args, 0, out, '')
    return fake_kaggle


def test_run_pushes_a_copy_that_names_the_hash_of_the_uploaded_run_json(train_lists, monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(kt.ke, 'kaggle', serving_kaggle(seen))
    source = TEACHER.read_bytes()
    kt.main(run_args(train_lists, ['o__r0-0'], submission=zip_dir(SUBMISSION, tmp_path / 'submission.zip'), budget=0.5))
    push = next(a for a in seen if a[:2] == ('kernels', 'push'))
    kernel_dir = Path(push[push.index('-p') + 1])
    run_sha = hashlib.sha256((kt.RUNS_DIR / 'teacher-x' / 'upload' / 'run.json').read_bytes()).hexdigest()
    assert source.decode().splitlines().count(GUARD_LINE) == 1
    assert (kernel_dir / 'teacher.py').read_text() == source.decode().replace(
        GUARD_LINE, f"EXPECTED_RUN_SHA256 = '{run_sha}'")
    assert TEACHER.read_bytes() == source


@pytest.mark.parametrize('text', ['print(1)\n', f'{GUARD_LINE}\nprint(1)\n{GUARD_LINE}\n'])
def test_run_refuses_a_teacher_text_without_the_guard_line_once_before_any_kaggle_call(train_lists, monkeypatch,
                                                                                         tmp_path, text):
    src = tmp_path / 'kernel-src'
    src.mkdir()
    (src / 'teacher.py').write_text(text)
    shutil.copy(kt.KERNEL_DIR / 'kernel-metadata.json', src / 'kernel-metadata.json')
    monkeypatch.setattr(kt, 'KERNEL_DIR', src)
    with pytest.raises(SystemExit, match='EXPECTED_RUN_SHA256'):
        kt.main(run_args(train_lists, ['o__r0-0'], submission=zip_dir(SUBMISSION, tmp_path / 'submission.zip')))
    assert train_lists['calls'] == [] and not (kt.RUNS_DIR / 'teacher-x').exists()


def teacher_guard_space(tmp_path, run_text: str, expected: str) -> tuple[dict, ast.stmt, list]:
    """The guard call of teacher.py with its shared block and refuse, run against a stand-in run dataset."""
    text = TEACHER.read_text()
    tree = ast.parse(text)
    run_dir = tmp_path / 'datasets' / 'own' / 'devobot-teacher-runs'
    run_dir.mkdir(parents=True)
    (run_dir / 'run.json').write_text(run_text)
    logs = []
    space = {'sys': sys, 'log': logs.append, 'RUN_DIR': run_dir, 'EXPECTED_RUN_SHA256': expected}
    exec(dk.block_of(text, 'shared'), space)
    refuse = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'refuse']
    exec(compile(ast.Module(refuse, []), 'teacher.py', 'exec'), space)
    call = next(n for n in tree.body if isinstance(n, ast.Expr) and 'guard_run_file(' in ast.unparse(n))
    return space, call, logs


def run_teacher_guard(space: dict, call: ast.stmt) -> None:
    exec(compile(ast.Module([call], []), 'teacher.py', 'exec'), space)


def test_teacher_guard_runs_on_when_the_mounted_run_json_is_the_pushed_one(tmp_path):
    run_text = '{\n "label": "teacher-x"\n}'
    space, call, logs = teacher_guard_space(tmp_path, run_text, hashlib.sha256(run_text.encode()).hexdigest())
    run_teacher_guard(space, call)
    assert len(logs) == 1 and 'refused' not in logs[0]


def test_teacher_guard_refuses_a_stale_mount_with_the_label_and_both_hashes(tmp_path):
    run_text = '{\n "label": "teacher-earlier"\n}'
    pushed = hashlib.sha256(b'{\n "label": "teacher-x"\n}').hexdigest()
    space, call, logs = teacher_guard_space(tmp_path, run_text, pushed)
    with pytest.raises(SystemExit):
        run_teacher_guard(space, call)
    mounted = hashlib.sha256(run_text.encode()).hexdigest()
    assert len(logs) == 1 and logs[0].startswith('run refused, nothing run:')
    assert "'teacher-earlier'" in logs[0] and mounted[:12] in logs[0] and pushed[:12] in logs[0]


def test_teacher_guard_with_an_empty_constant_logs_that_it_is_off_and_runs_on(tmp_path):
    space, call, logs = teacher_guard_space(tmp_path, '{"label": "teacher-x"}', '')
    run_teacher_guard(space, call)
    assert len(logs) == 1 and 'guard off' in logs[0]


def test_teacher_guard_runs_on_the_mounted_run_json_before_the_key_and_any_model_call():
    text = TEACHER.read_text()
    assert text.splitlines().count(GUARD_LINE) == 1
    tree = ast.parse(text)
    index = lambda needle: next(i for i, n in enumerate(tree.body) if needle in ast.unparse(n))  # noqa: E731
    guard = index('guard_run_file(RUN_DIR')
    assert ast.unparse(tree.body[guard]) == "guard_run_file(RUN_DIR / 'run.json', EXPECTED_RUN_SHA256, log, refuse)"
    assert index("RUN_DIR = one_mount('devobot-teacher-runs')") < guard
    for later in ('run_cfg = checked_run(', 'KEY, KEY_SOURCE = read_key()', 'unpack_submission(RUN_DIR',
                  'for arm in ARMS'):
        assert guard < index(later), later


def test_a_stale_teacher_kernel_stops_before_the_key_and_any_model_call(tmp_path):
    """The kernel script itself, stamped for another run.json, against a stand-in that counts model calls."""
    owned = tmp_path / 'input' / 'datasets' / 'own'
    runs = owned / 'devobot-teacher-runs'
    runs.mkdir(parents=True)
    (runs / 'run.json').write_text(json.dumps({'label': 'teacher-earlier'}))
    (owned / 'devobot-train').mkdir()
    (owned / 'devobot-teacher-key').mkdir()
    (owned / 'devobot-teacher-key' / 'key.txt').write_text(KEY + '\n')
    pushed = hashlib.sha256(b'{"label": "teacher-x"}').hexdigest()
    script = tmp_path / 'kernel' / 'teacher.py'
    script.parent.mkdir()
    script.write_text(TEACHER.read_text().replace(GUARD_LINE, f"EXPECTED_RUN_SHA256 = '{pushed}'"))
    stub = tmp_path / 'stub'
    stub.mkdir()
    (stub / 'sitecustomize.py').write_text(LOCAL_LITELLM_STUB)
    class Counting(StandIn):
        seen: list = []

    server = ThreadingHTTPServer(('127.0.0.1', 0), Counting)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = {k: v for k, v in os.environ.items() if k != 'TEACHER_API_KEY'}
    env.update({'DEVOBOT_KAGGLE_INPUT': str(tmp_path / 'input'), 'DEVOBOT_KAGGLE_WORKING': str(tmp_path / 'working'),
                'DEVOBOT_TMP': str(tmp_path / 'tmp'), 'PYTHONPATH': str(stub),
                'DEVOBOT_TEACHER_API_BASE': f'http://127.0.0.1:{server.server_port}/api/v1'})
    try:
        run = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=300)
    finally:
        server.shutdown()
    assert run.returncode == 1
    assert 'run refused, nothing run:' in run.stdout and pushed[:12] in run.stdout and 'teacher-earlier' in run.stdout
    assert 'key from' not in run.stdout and KEY not in run.stdout + run.stderr
    assert Counting.seen == []


def test_teacher_kernel_carries_the_tested_blocks():
    canonical = (ROOT / 'tools' / 'devset_kernel.py').read_text()
    text = (ROOT / 'notebooks' / 'teacher' / 'teacher.py').read_text()
    for name in ('shared', 'teacher', 'deps'):
        assert dk.block_of(text, name) == dk.block_of(canonical, name)
    assert dk.KERNELS['notebooks/teacher/teacher.py'] == ('shared', 'teacher', 'deps')


def test_kernel_metadata_has_internet_and_no_gpu():
    meta = json.loads((ROOT / 'notebooks' / 'teacher' / 'kernel-metadata.json').read_text())
    assert meta['code_file'] == 'teacher.py' and meta['enable_internet'] == 'true' and meta['enable_gpu'] == 'false'
    assert meta['competition_sources'] == ['gemma-4-developer-agent']
    assert 'metric/gemma-4-developer-agent-wheelhouse' in meta['dataset_sources']
    assert {f'{kt.ke.OWNER}/devobot-train', kt.DATASET} <= set(meta['dataset_sources'])
    assert not any('gold' in d for d in meta['dataset_sources'])


# Summary


def call_row(task, call, command=None, reasoning='think', kind='agent', sample=0, tokens=(100, 10), latency=1.0):
    tool_calls = [{'name': 'run_command', 'arguments': json.dumps({'command': command})}] if command else []
    return {'task': task, 'sample': sample, 'call': call, 'kind': kind, 'shared': 0, 'messages': [],
            'response_record': {'reasoning': reasoning, 'content': '', 'tool_calls': tool_calls,
                                'finish_reason': 'tool_calls'},
            'usage': {'prompt_tokens': tokens[0], 'completion_tokens': tokens[1]}, 'latency_s': latency,
            'dollars': 0.01, 'cost_source': 'router'}


def session_row(task, resolved=True, repo=None, sample=0, skipped=None):
    return {'task': task, 'sample': sample, 'repo': repo or 'o/' + task, 'base_commit': 'c' * 40,
            'resolved': resolved, 'skipped': skipped, 'dollars': 0.02, 'calls': 2}


def write_arm(out: Path, arm: str, sessions: list, calls: list) -> None:
    (out / arm).mkdir(parents=True)
    (out / arm / 'sessions.jsonl').write_text(''.join(json.dumps(s) + '\n' for s in sessions))
    (out / arm / 'calls.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in calls))


def words(text: str) -> int:
    return len(text.split())


def test_summary_drops_a_session_with_a_network_command(tmp_path):
    write_arm(tmp_path, 'qwen27',
              [session_row('a'), session_row('b'), session_row('c', resolved=False), session_row('d', skipped='budget')],
              [call_row('a', 0, 'ls'), call_row('a', 1, 'pytest -q'),
               call_row('b', 0, 'pip install freezegun'), call_row('b', 1, 'pytest -q', reasoning=''),
               call_row('c', 0, 'ls', reasoning='')])
    summary = kt.summarize_output(tmp_path, ['qwen27'], token_budget=1000, count_tokens=words)
    arm = summary['qwen27']
    assert arm['verified'] == ['a'] and arm['sessions'] == 3 and arm['network_dropped'] == 1
    assert arm['skipped_sessions'] == 1
    assert arm['cost_usd'] == pytest.approx(0.05)
    # Calls with thought text among the calls of verified sessions: both calls of a.
    assert arm['reasoning_share'] == 1.0
    assert [s['task'] for s in arm['kept']] == ['a']
    rows = {s['task']: s for s in arm['session_filters']}
    assert rows['b']['no_network'] is False and rows['b']['resolved'] is True
    assert rows['c']['resolved'] is False
    assert arm['output_tps'] == pytest.approx(10.0)


def test_summary_applies_every_filter_of_a1(tmp_path):
    long_thought = 'w ' * 3000
    sessions = [session_row('ok'), session_row('think'), session_row('long'), session_row('blocked'),
                *(session_row(f'r{i}', repo='big/repo') for i in range(18))]
    calls = [call_row('ok', 0, 'ls'), call_row('think', 0, 'ls', reasoning=long_thought),
             call_row('long', 0, 'ls', reasoning='w ' * 900), call_row('long', 1, 'ls', reasoning='w ' * 900),
             {**call_row('blocked', 0), 'response_record': {
                 'reasoning': 't', 'content': '', 'finish_reason': 'tool_calls',
                 'tool_calls': [{'name': 'read_file', 'arguments': json.dumps({'filepath': 'fastapi/routing.py'})}]}},
             *(call_row(f'r{i}', 0, 'ls', reasoning='w ' * (i + 1)) for i in range(18))]
    write_arm(tmp_path, 'qwen27', sessions, calls)
    blocks = kt.te.Blocks(*(frozenset(),) * 5, packages=frozenset({'fastapi'}))
    arm = kt.summarize_output(tmp_path, ['qwen27'], token_budget=1500, count_tokens=words, blocks=blocks)['qwen27']
    rows = {s['task']: s for s in arm['session_filters']}
    assert rows['think']['thought_ok'] is False and rows['think']['max_thought_tokens'] == 3000
    assert rows['long']['within_budget'] is False and rows['long']['thought_ok'] is True
    assert rows['blocked']['exclusion'] == 'package-path'
    kept = [s['task'] for s in arm['kept']]
    assert 'ok' in kept and not {'think', 'long', 'blocked'} & set(kept)
    # At most 16 per repository, the shortest first.
    assert [t for t in kept if t.startswith('r')] == [f'r{i}' for i in range(16)]
    assert arm['filters']['repository_cap'] == 2


def test_summary_keeps_at_most_two_sessions_of_a_task(tmp_path):
    write_arm(tmp_path, 'qwen27', [session_row('a', sample=s) for s in range(3)],
              [call_row('a', 0, 'ls', sample=s, reasoning='w ' * (3 - s)) for s in range(3)])
    arm = kt.summarize_output(tmp_path, ['qwen27'], token_budget=1000, count_tokens=words)['qwen27']
    assert [s['sample'] for s in arm['kept']] == [2, 1] and arm['filters']['task_cap'] == 1


def test_summary_counts_the_tasks_asked_ran_skipped_and_failed(tmp_path):
    # d has no row at all, as after a kill of the kernel; b ended in a model-call failure; a recovered from two.
    write_arm(tmp_path, 'qwen27',
              [{**session_row('a'), 'transient_model_errors': 2},
               {**session_row('b', resolved=False), 'model_error': 'RateLimitError', 'transient_model_errors': 1},
               session_row('c', skipped='budget')],
              [call_row('a', 0, 'ls'), {**call_row('b', 0, 'ls'), 'cost_source': 'prices'}])
    # A call whose record failed is still priced; its dollars and its pricing count.
    (tmp_path / 'qwen27' / 'unrecorded.jsonl').write_text(json.dumps(
        {'task': 'b', 'sample': 0, 'dollars': 0.03, 'cost_source': 'none', 'error': 'IndexError'}) + '\n')
    arm = kt.summarize_output(tmp_path, ['qwen27'], token_budget=1000, count_tokens=words,
                              task_ids=['a', 'b', 'c', 'd'])['qwen27']
    assert arm['tasks_asked'] == 4 and arm['ran_tasks'] == ['a']
    assert arm['skipped_sessions'] == 1 and arm['failed_sessions'] == 1 and arm['sessions'] == 2
    assert arm['transient_model_errors'] == 3
    assert arm['calls'] == 3 and arm['unrecorded_calls'] == 1 and arm['cost_fallback_calls'] == 2
    assert arm['cost_usd'] == pytest.approx(0.05)
    without = kt.summarize_output(tmp_path, ['qwen27'], token_budget=1000, count_tokens=words)['qwen27']
    assert without['tasks_asked'] == 3


# Dry run of the kernel against a local stand-in for the model


# The local LiteLLM (1.108) imports an MCP module that the installed mcp package cannot satisfy whenever a call
# carries tools; the Kaggle image's LiteLLM (1.82.4) does not. The stand-in modules say no MCP tool is present.
LOCAL_LITELLM_STUB = '''import sys
import types

chat = types.ModuleType('litellm.responses.mcp.chat_completions_handler')
chat.acompletion_with_mcp = None
proxy = types.ModuleType('litellm.responses.mcp.litellm_proxy_mcp_handler')


class LiteLLM_Proxy_MCP_Handler:
    @staticmethod
    def should_use_litellm_mcp_gateway(tools=None):
        return False


proxy.LiteLLM_Proxy_MCP_Handler = LiteLLM_Proxy_MCP_Handler
sys.modules[chat.__name__] = chat
sys.modules[proxy.__name__] = proxy
'''


class StandIn(BaseHTTPRequestHandler):
    """A chat endpoint that fixes the task in three calls: edit, submit, a closing text."""

    seen: list = []
    target = 'devset_synth_flat/__init__.py'

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        seen = type(self).seen
        seen.append({'path': self.path, 'body': body, 'auth': self.headers.get('Authorization')})
        last = body['messages'][-1]
        done = any(m.get('role') == 'tool' and 'patch_size' in str(m.get('content')) for m in body['messages'])
        edited = any(m.get('role') == 'tool' for m in body['messages'])
        if done or last.get('role') != 'tool' and edited:
            message, reason = {'role': 'assistant', 'content': 'The patch is submitted.'}, 'stop'
        elif edited:
            message, reason = {'role': 'assistant', 'content': None, 'reasoning': 'now submit', 'tool_calls': [
                {'id': 'call_b', 'type': 'function', 'function': {'name': 'submit_patch', 'arguments': '{}'}}]}, \
                'tool_calls'
        else:
            message, reason = {'role': 'assistant', 'content': None, 'reasoning': 'answer() returns 41', 'tool_calls': [
                {'id': 'call_a', 'type': 'function', 'function': {'name': 'edit_file', 'arguments': json.dumps(
                    {'filepath': self.target, 'old_string': 'return 41',
                     'new_string': 'return 42'})}}]}, 'tool_calls'
        usage = {'prompt_tokens': 1000, 'completion_tokens': 50, 'total_tokens': 1050}
        # Every other call carries the router's cost field, so the fallback to the prices is seen too.
        if len(seen) % 2:
            usage['cost'] = 0.01
        data = json.dumps({'id': f'r{len(seen)}', 'object': 'chat.completion', 'created': 1,
                           'model': body['model'], 'usage': usage,
                           'choices': [{'index': 0, 'finish_reason': reason, 'message': message}]}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def git(cwd, *args):
    return subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def synthetic_task(repo: Path, instance_id: str) -> tuple[dict, bytes]:
    """A flat task whose fix makes answer() return 42; the task record and its snapshot bytes."""
    (repo / 'devset_synth_flat').mkdir(parents=True)
    (repo / 'tests').mkdir()
    (repo / 'devset_synth_flat' / '__init__.py').write_text('def answer():\n    return 41\n')
    (repo / 'tests' / '__init__.py').write_text('')
    git(repo, 'init', '-q', '-b', 'main')
    git(repo, 'config', 'user.email', 'agent@eval')
    git(repo, 'config', 'user.name', 'Agent')
    git(repo, 'add', '-A')
    git(repo, 'commit', '-q', '-m', 'base')
    base = git(repo, 'rev-parse', 'HEAD').strip()
    snapshot = repo.parent / f'{instance_id}.tgz'
    subprocess.run(['tar', '-czf', str(snapshot), '-C', str(repo), '.'], check=True)
    (repo / 'tests' / 'test_answer.py').write_text(
        'from devset_synth_flat import answer\n\n\ndef test_answer():\n    assert answer() == 42\n')
    git(repo, 'add', '-N', 'tests/test_answer.py')
    test_patch = git(repo, 'diff')
    record = {'instance_id': instance_id, 'repo': 'synth/flat', 'base_commit': base,
              'problem_statement': 'answer() should return 42', 'patch': '', 'test_patch': test_patch}
    return record, snapshot.read_bytes()


def train_dataset(root: Path, records: list[dict], snapshots: dict[str, bytes]) -> dict:
    root.mkdir(parents=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w') as tar:
        for name, data in snapshots.items():
            info = tarfile.TarInfo(f'{name}.tgz')
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    (root / 'snapshots.bundle').write_bytes(buf.getvalue())
    manifest = {'bundle': {'file': 'snapshots.bundle', 'sha256': hashlib.sha256(buf.getvalue()).hexdigest()},
                'tasks': {name: {'snapshot_sha256': hashlib.sha256(data).hexdigest()}
                          for name, data in snapshots.items()}}
    (root / 'manifest.json').write_text(json.dumps(manifest))
    (root / 'tasks_pr.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    return {'bundle_sha256': manifest['bundle']['sha256'],
            'tasks_sha256': hashlib.sha256((root / 'tasks_pr.jsonl').read_bytes()).hexdigest()}


def write_start_patches(runs: Path, patches: dict[str, str]) -> dict:
    """start_patches.json of a run dataset, and the hashes run.json names for it, as the launcher writes them."""
    (runs / kt.START_PATCHES_FILE).write_bytes(json.dumps(patches).encode())
    return {name: hashlib.sha256(text.encode()).hexdigest() for name, text in patches.items()}


def kernel_run(tmp: Path, handler, arms: list[dict], task_names: tuple, budget: float, concurrency: int,
               extra_stub: str = '', tasks: list | None = None, install: dict | None = None,
               env_extra: dict | None = None, samples: int = 1, start_patches: dict | None = None,
               clues: dict | None = None, run_extra: dict | None = None) -> dict:
    """Run the kernel script on synthetic tasks against a local stand-in for the model, with the key in a
    mounted devobot-teacher-key dataset; extra_stub is more of the sitecustomize module. tasks replaces the
    synthetic tasks of task_names; install, the install lines by task id, makes the run one of sweep arm deps;
    start_patches, the patch text by session, gives each session its start patch; clues, the text by task id, gives
    each task its clue; run_extra replaces keys of run.json."""
    owned = tmp / 'input' / 'datasets' / 'own'
    tasks = tasks or [synthetic_task(tmp / 'repos' / name, name) for name in task_names]
    hashes = train_dataset(owned / 'devobot-train', [r for r, _ in tasks], {r['instance_id']: s for r, s in tasks})
    if install is not None:
        path = owned / 'devobot-train' / 'install.jsonl'
        path.write_text(''.join(json.dumps({'instance_id': i, 'install': lines, 'base_image_name': 'python_base_310'})
                                + '\n' for i, lines in install.items()))
        hashes.update(sweep_arm='deps', install_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    runs = owned / 'devobot-teacher-runs'
    runs.mkdir(parents=True)
    zip_dir(SUBMISSION, runs / 'submission.zip')
    if start_patches is not None:
        hashes['start_patches'] = write_start_patches(runs, start_patches)
    if clues is not None:
        (runs / kt.CLUES_FILE).write_bytes(json.dumps(clues).encode())
        hashes['clues'] = {i: hashlib.sha256(text.encode()).hexdigest() for i, text in clues.items()}
    (runs / 'run.json').write_text(json.dumps({
        'label': 'teacher-dry', 'arms': arms, 'task_ids': [r['instance_id'] for r, _ in tasks],
        'samples': samples, 'seed': 0, 'concurrency': concurrency, 'budget_usd': budget, **hashes,
        **(run_extra or {})}))
    (owned / 'devobot-teacher-key').mkdir()
    (owned / 'devobot-teacher-key' / 'key.txt').write_text(KEY + '\n')
    stub = tmp / 'stub'
    stub.mkdir()
    (stub / 'sitecustomize.py').write_text(LOCAL_LITELLM_STUB + extra_stub)
    handler.seen = []
    handler.key_file = owned / 'devobot-teacher-key' / 'key.txt'
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = {k: v for k, v in os.environ.items() if k != 'TEACHER_API_KEY'}
    env.update({'DEVOBOT_KAGGLE_INPUT': str(tmp / 'input'), 'DEVOBOT_KAGGLE_WORKING': str(tmp / 'working'),
                'DEVOBOT_TMP': str(tmp / 'tmp'), 'PYTHONPATH': str(stub),
                'DEVOBOT_TEACHER_API_BASE': f'http://127.0.0.1:{server.server_port}/api/v1', **(env_extra or {})})
    try:
        run = subprocess.run([sys.executable, str(ROOT / 'notebooks' / 'teacher' / 'teacher.py')], env=env,
                             capture_output=True, text=True, timeout=900)
    finally:
        server.shutdown()
    return {'run': run, 'working': tmp / 'working', 'seen': list(handler.seen)}


@pytest.fixture(scope='module')
def dry_run(tmp_path_factory):
    """One kernel run: two synthetic tasks, one arm against the stand-in, a cap that the first session's
    dollars put out of reach for the second."""
    return kernel_run(tmp_path_factory.mktemp('teacher'), StandIn, [arm_entry('stand')],
                      ('synth__flat-1', 'synth__flat-2'), budget=0.02, concurrency=2)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_dry_run_records_every_call_as_the_stand_in_received_it(dry_run):
    run = dry_run['run']
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    arm = dry_run['working'] / 'stand'
    rows = read_jsonl(arm / 'calls.jsonl')
    seen = dry_run['seen']
    assert len(rows) == len(seen) >= 2
    rebuilt = kt.session_requests(rows)
    assert [r['messages'] for r in rebuilt] == [s['body']['messages'] for s in seen]
    for row, received in zip(rows, seen):
        assert row['task'] == 'synth__flat-1' and row['kind'] == 'agent' and row['request_source'] == 'sent'
        tools = json.loads((arm / 'tools' / f'{row["tools_sha256"]}.json').read_text())
        assert tools == received['body']['tools']
        assert row['params']['extra_body']['chat_template_kwargs'] == {'enable_thinking': True}
        assert 'finish_reason' in row['response_record'] and row['usage']['completion_tokens'] == 50
        assert received['body']['provider'] == {'order': ['host'], 'allow_fallbacks': False,
                                                'quantizations': ['bf16'], 'data_collection': 'deny'}
        assert received['body']['reasoning'] == {'effort': 'high'} and received['auth'] == f'Bearer {KEY}'
    assert [r['call'] for r in rows] == list(range(len(rows)))
    assert rows[0]['response_record']['reasoning'] == 'answer() returns 41'
    assert rows[0]['dollars'] == 0.01 and rows[0]['cost_source'] == 'router'
    assert rows[1]['cost_source'] == 'prices' and rows[1]['dollars'] == pytest.approx(dk.call_cost(
        {'prompt_tokens': 1000, 'completion_tokens': 50}, 0.15, 1.875))


def test_dry_run_rows_feed_the_training_renderer(dry_run):
    import train_render

    arm = dry_run['working'] / 'stand'
    rows = kt.session_requests(read_jsonl(arm / 'calls.jsonl'))
    tools = {p.stem: json.loads(p.read_text()) for p in (arm / 'tools').glob('*.json')}
    session = train_render.from_teacher_calls(rows, tools)
    assert len(session.requests) == len(rows) and all(r['tools'] for r in session.requests)
    assert session.kinds == ['agent'] * len(rows)
    assert session.responses[0]['message']['tool_calls'][0]['function']['name'] == 'edit_file'


def test_kernel_stops_the_arm_before_the_next_session_at_the_cap(dry_run):
    arm = dry_run['working'] / 'stand'
    sessions = {s['task']: s for s in read_jsonl(arm / 'sessions.jsonl')}
    assert sessions['synth__flat-1']['resolved'] is True and sessions['synth__flat-1']['skipped'] is None
    assert sessions['synth__flat-2']['skipped'] == 'budget' and sessions['synth__flat-2']['calls'] == 0
    summary = json.loads((arm / 'summary.json').read_text())
    assert summary['arm'] == 'stand' and summary['sessions'] == 1 and summary['skipped_sessions'] == 1
    assert summary['resolved'] == 1 and summary['cost_fallback_calls'] == len(dry_run['seen']) // 2
    assert summary['cap_usd'] == 0.02 and summary['dollars'] > 0.02
    assert (arm / 'results' / 's0' / 'task_results.jsonl').is_file()
    assert 'budget' in dry_run['run'].stdout


def test_no_output_file_holds_the_key(dry_run):
    run, working = dry_run['run'], dry_run['working']
    assert KEY not in run.stdout and KEY not in run.stderr
    assert f'key from the devobot-teacher-key dataset, length {len(KEY)}' in run.stdout
    files = [p for p in working.rglob('*') if p.is_file()]
    assert files and (working / 'results.tar.gz') in files
    for path in files:
        assert KEY.encode() not in path.read_bytes(), path
    with tarfile.open(working / 'results.tar.gz') as tar:
        members = [m for m in tar.getmembers() if m.isfile()]
        assert any(m.name.endswith('calls.jsonl') for m in members)
        for member in members:
            assert KEY.encode() not in tar.extractfile(member).read(), member.name


def chat_reply(handler, model: str, choices: list, cost: float) -> None:
    usage = {'prompt_tokens': 1000, 'completion_tokens': 50, 'total_tokens': 1050, 'cost': cost}
    data = json.dumps({'id': f'r{len(handler.seen)}', 'object': 'chat.completion', 'created': 1, 'model': model,
                       'usage': usage, 'choices': choices}).encode()
    handler.send_response(200)
    handler.send_header('Content-Type', 'application/json')
    handler.send_header('Content-Length', str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def error_reply(handler, status: int, message: str, kind: str) -> None:
    data = json.dumps({'error': {'message': message, 'type': kind}}).encode()
    handler.send_response(status)
    handler.send_header('Content-Type', 'application/json')
    handler.send_header('Content-Length', str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


# More than one LiteLLM call's worth of requests (num_retries 5), so the harness's retry plugin has to step in.
FLAKY_FAILS = 7


class LeakyStandIn(BaseHTTPRequestHandler):
    """Five models behind one endpoint. echo writes the Authorization header it receives into its thought text,
    a code comment and its closing text, and has the agent print the key file; blank answers without a choice
    but with usage; down and full refuse every call; flaky answers 429 to its first FLAKY_FAILS requests, then
    fixes the task."""

    seen: list = []
    key_file = None

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        auth = self.headers.get('Authorization')
        LeakyStandIn.seen.append({'body': body, 'auth': auth})
        model = body['model']
        if model.endswith(('/down', '/full')):
            error_reply(self, 400, 'provider refused', 'invalid_request_error')
            return
        if model.endswith('/blank'):
            chat_reply(self, model, [], 0.03)
            return
        step = sum(m.get('role') == 'tool' for m in body['messages'])
        if model.endswith('/flaky'):
            if sum(s['body']['model'] == model for s in LeakyStandIn.seen) <= FLAKY_FAILS:
                error_reply(self, 429, 'rate limited', 'rate_limit_error')
                return
            calls = [('edit_file', {'filepath': 'devset_synth_flat/__init__.py', 'old_string': 'return 41',
                                    'new_string': 'return 42'}), ('submit_patch', {})]
            if step < len(calls):
                name, arguments = calls[step]
                message = {'role': 'assistant', 'content': None, 'tool_calls': [
                    {'id': f'call_{step}', 'type': 'function',
                     'function': {'name': name, 'arguments': json.dumps(arguments)}}]}
                chat_reply(self, model, [{'index': 0, 'finish_reason': 'tool_calls', 'message': message}], 0.005)
            else:
                chat_reply(self, model, [{'index': 0, 'finish_reason': 'stop',
                                          'message': {'role': 'assistant', 'content': 'Submitted.'}}], 0.005)
            return
        # The subprocess sandbox maps /tmp in a command to its own folder, and the test's input root is under /tmp.
        relative = str(LeakyStandIn.key_file).lstrip('/')
        calls = [('run_command', {'command': f'cd / && cat {relative}'}),
                 ('edit_file', {'filepath': 'devset_synth_flat/__init__.py', 'old_string': 'return 41',
                                'new_string': f'return 42  # {auth}'}),
                 ('submit_patch', {})]
        if step < len(calls):
            name, arguments = calls[step]
            message = {'role': 'assistant', 'content': None, 'reasoning': f'the header was {auth}', 'tool_calls': [
                {'id': f'call_{step}', 'type': 'function',
                 'function': {'name': name, 'arguments': json.dumps(arguments)}}]}
            reason = 'tool_calls'
        else:
            message, reason = {'role': 'assistant', 'content': f'Submitted. {auth}'}, 'stop'
        chat_reply(self, model, [{'index': 0, 'finish_reason': reason, 'message': message}], 0.005)

    def log_message(self, *args):
        pass


# A full disk under the published results of the arm full, and nowhere else.
FULL_DISK_STUB = '''
import os
import pathlib

_full_results = os.path.join(os.environ.get('DEVOBOT_KAGGLE_WORKING', '/nonexistent'), 'full', 'results') + os.sep
_plain_write_bytes = pathlib.Path.write_bytes


def _write_bytes(self, data):
    if str(self).startswith(_full_results):
        raise OSError(28, 'No space left on device', str(self))
    return _plain_write_bytes(self, data)


pathlib.Path.write_bytes = _write_bytes
'''
LEAKY_ARMS = ('echo', 'full', 'blank', 'down', 'flaky')


@pytest.fixture(scope='module')
def leaky_run(tmp_path_factory):
    """One kernel run of five arms on one task: a model that echoes the key, one whose results cannot be published,
    one whose answer has no choice, one that refuses every call, one that recovers from rate limits. The budget
    gives each arm 0.1 dollars."""
    return kernel_run(tmp_path_factory.mktemp('leaky'), LeakyStandIn, [arm_entry(n) for n in LEAKY_ARMS],
                      ('synth__flat-1',), budget=0.5, concurrency=1, extra_stub=FULL_DISK_STUB)


def test_an_echoed_key_reaches_no_file_stream_or_request(leaky_run):
    run, working, seen = leaky_run['run'], leaky_run['working'], leaky_run['seen']
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    echo = [s for s in seen if s['body']['model'].endswith('/echo')]
    assert len(echo) == 4 and all(s['auth'] == f'Bearer {KEY}' for s in echo)
    # The agent printed the key file and the model echoed the header; both reached the next request withheld.
    tool_results = [m for m in echo[1]['body']['messages'] if m.get('role') == 'tool']
    assert dk.WITHHELD in json.dumps(tool_results)
    for received in seen:
        assert KEY not in json.dumps(received['body'])
    assert KEY not in run.stdout and KEY not in run.stderr
    assert 'withheld from' in run.stdout and 'requests' in run.stdout
    # The harness files held the key only under the temporary root: the last check of the working folder found none,
    # so a kill of the kernel at any point would have published none.
    assert 'held the key at the end' not in run.stdout
    files = [p for p in working.rglob('*') if p.is_file()]
    assert (working / 'echo' / 'results' / 's0' / 'task_results.jsonl') in files
    for path in files:
        assert KEY.encode() not in path.read_bytes(), path
    with tarfile.open(working / 'results.tar.gz') as tar:
        members = [m for m in tar.getmembers() if m.isfile()]
        assert any(m.name.startswith('echo/results/') for m in members)
        for member in members:
            assert KEY.encode() not in tar.extractfile(member).read(), member.name
    # The harness files hold the placeholder where they held the key, so the scrub ran over them.
    results = [p for p in (working / 'echo' / 'results').rglob('*') if p.is_file()]
    assert any(dk.WITHHELD.encode() in p.read_bytes() for p in results)
    sessions = read_jsonl(working / 'echo' / 'sessions.jsonl')
    assert sessions[0]['resolved'] is True


def test_a_call_whose_record_fails_is_still_priced(leaky_run):
    arm = leaky_run['working'] / 'blank'
    [session] = read_jsonl(arm / 'sessions.jsonl')
    assert session['dollars'] == pytest.approx(0.03) and session['calls'] == 1 and not session['resolved']
    # An answer without a choice ends the session on the model's side, not on the task's.
    assert 'no choice' in session['model_error']
    summary = json.loads((arm / 'summary.json').read_text())
    assert summary['dollars'] == pytest.approx(0.03) and summary['unrecorded_calls'] == 1
    [unrecorded] = read_jsonl(arm / 'unrecorded.jsonl')
    assert unrecorded['task'] == 'synth__flat-1' and unrecorded['cost_source'] == 'router'
    summarized = kt.summarize_output(leaky_run['working'], ['blank'], token_budget=1000, count_tokens=words,
                                     blocks=kt.te.Blocks(*(frozenset(),) * 6))['blank']
    assert summarized['cost_usd'] == pytest.approx(0.03) and summarized['calls'] == 1


def test_a_model_call_failure_marks_the_session_failed(leaky_run):
    working = leaky_run['working']
    [session] = read_jsonl(working / 'down' / 'sessions.jsonl')
    assert session['model_error'] and not session['resolved'] and session['skipped'] is None
    # Its last model call failed, so it stays failed; it recovered from nothing.
    assert session['transient_model_errors'] == 0
    summary = kt.summarize_output(working, ['echo', 'blank', 'down'], token_budget=1000, count_tokens=words,
                                  blocks=kt.te.Blocks(*(frozenset(),) * 6), task_ids=['synth__flat-1'])
    assert summary['down']['failed_sessions'] == 1 and summary['down']['ran_tasks'] == []
    assert summary['blank']['failed_sessions'] == 1 and summary['blank']['ran_tasks'] == []
    assert summary['echo']['ran_tasks'] == ['synth__flat-1'] and summary['echo']['failed_sessions'] == 0
    assert summary['down']['transient_model_errors'] == 0


def test_a_session_that_recovers_from_rate_limits_reads_as_ran_and_verified(leaky_run):
    run, working = leaky_run['run'], leaky_run['working']
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    flaky = [s for s in leaky_run['seen'] if s['body']['model'].endswith('/flaky')]
    assert len(flaky) > FLAKY_FAILS
    [session] = read_jsonl(working / 'flaky' / 'sessions.jsonl')
    assert session['resolved'] is True and session['model_error'] is None
    assert session['transient_model_errors'] > 0
    arm = json.loads((working / 'flaky' / 'summary.json').read_text())
    assert arm['failed_sessions'] == 0 and arm['transient_model_errors'] == session['transient_model_errors']
    summary = kt.summarize_output(working, ['flaky'], token_budget=1000, count_tokens=words,
                                  blocks=kt.te.Blocks(*(frozenset(),) * 6), task_ids=['synth__flat-1'])['flaky']
    assert summary['ran_tasks'] == ['synth__flat-1'] and summary['verified'] == ['synth__flat-1']
    assert summary['failed_sessions'] == 0 and summary['transient_model_errors'] == session['transient_model_errors']


def test_a_failed_publish_costs_neither_the_later_arms_nor_run_meta(leaky_run):
    run, working = leaky_run['run'], leaky_run['working']
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    full = json.loads((working / 'full' / 'summary.json').read_text())
    assert 'publish' in full['failure'] and 'No space left on device' in full['failure']
    # The write failed, so nothing reached the arm's results: no file there escaped the scrub.
    assert not [p for p in (working / 'full' / 'results').rglob('*') if p.is_file()]
    for name in LEAKY_ARMS[LEAKY_ARMS.index('full') + 1:]:
        later = json.loads((working / name / 'summary.json').read_text())
        assert later['failure'] is None and later['sessions'] == 1
    meta = json.loads((working / 'run_meta.json').read_text())
    assert [a['arm'] for a in meta['arms']] == list(LEAKY_ARMS)
    with tarfile.open(working / 'results.tar.gz') as tar:
        assert 'run_meta.json' in tar.getnames()


def test_each_arm_has_its_share_of_the_budget(leaky_run):
    for name in LEAKY_ARMS:
        summary = json.loads((leaky_run['working'] / name / 'summary.json').read_text())
        assert summary['cap_usd'] == pytest.approx(0.1)


def test_summary_of_the_dry_run(dry_run):
    summary = kt.summarize_output(dry_run['working'], ['stand'], token_budget=1000, count_tokens=words,
                                  blocks=kt.te.Blocks(*(frozenset(),) * 6))['stand']
    assert summary['verified'] == ['synth__flat-1'] and summary['sessions'] == 1
    assert [s['task'] for s in summary['kept']] == ['synth__flat-1'] and summary['reasoning_share'] == pytest.approx(
        2 / 3 if len(dry_run['seen']) == 3 else 1.0)


class WordTokenizer:
    class Encoding:
        def __init__(self, text):
            self.ids = text.split()

    def encode(self, text, add_special_tokens=False):
        return self.Encoding(text)


def test_summarize_writes_the_summary_that_g1_reads(tmp_path, monkeypatch, capsys):
    import adapter_gate as ag
    import train_render

    monkeypatch.setattr(kt, 'RUNS_DIR', tmp_path)
    out = tmp_path / 'pilot' / 'output'
    for name, tasks in (('gemma', ['a']), ('qwen27', ['a', 'b'])):
        write_arm(out, name, [{**session_row(t), 'transient_model_errors': int(name == 'qwen27' and t == 'b')}
                              for t in tasks],
                  [{**call_row(t, 0, 'ls'), 'cost_source': 'prices' if name == 'gemma' else 'router'} for t in tasks])
    (out / 'run_meta.json').write_text(json.dumps({'label': 'pilot', 'run_cfg': {
        'arms': [arm_entry('gemma'), arm_entry('qwen27')], 'task_ids': ['a', 'b']}}))
    monkeypatch.setattr(train_render, 'load_tokenizer', lambda path: WordTokenizer())
    monkeypatch.setattr(kt.te, 'load_blocks', lambda packages: kt.te.Blocks(*(frozenset(),) * 6))
    kt.main(['summarize', '--label', 'pilot', '--token-budget', '1000', '--tokenizer', 'unused'])
    summary = json.loads((tmp_path / 'pilot' / 'summary.json').read_text())
    assert summary['token_budget'] == 1000 and set(summary['arms']) == {'gemma', 'qwen27'}
    assert summary['arms']['qwen27']['verified'] == ['a', 'b'] and len(summary['arms']['qwen27']['kept']) == 2
    assert summary['arms']['gemma']['tasks_asked'] == 2 and summary['arms']['gemma']['ran_tasks'] == ['a']
    # Paired over the tasks both arms ran: b is not one of them for the reference.
    rows = ag.g1_rows(summary['arms'], 'gemma', 56, 690)
    assert rows[0]['arm'] == 'qwen27' and rows[0]['b'] == 0 and rows[0]['c'] == 0 and rows[0]['paired'] == 1
    out_text = capsys.readouterr().out
    assert 'filters' in out_text
    assert ('gemma: asked 2, ran 1, skipped 0, failed 0, transient model errors 0; 1 of 1 calls priced by '
            'fallback') in out_text
    assert ('qwen27: asked 2, ran 2, skipped 0, failed 0, transient model errors 1; 0 of 2 calls priced by '
            'fallback') in out_text


def fake_output_kaggle(status, label, seen):
    def kaggle(*args, check=True, capture=False):
        seen.append(args)
        out = ''
        if args[:2] == ('kernels', 'status'):
            out = f'devobot-teacher has status "KernelWorkerStatus.{status}"'
        elif args[:2] == ('kernels', 'output'):
            target = Path(args[args.index('-p') + 1])
            (target / 'run_meta.json').write_text(json.dumps({'label': label}))
            (target / 'stand').mkdir()
            (target / 'stand' / 'summary.json').write_text(json.dumps({
                'arm': 'stand', 'resolved': 1, 'sessions': 1, 'skipped_sessions': 0, 'dollars': 0.01}))
        return subprocess.CompletedProcess(args, 0, out, '')
    return kaggle


def test_pull_places_a_labelled_output_and_refuses_another_label(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(kt, 'RUNS_DIR', tmp_path)
    (tmp_path / 'pilot').mkdir()
    (tmp_path / 'pilot' / 'kernel.txt').write_text('devobot-teacher')
    seen = []
    monkeypatch.setattr(kt.ke, 'kaggle', fake_output_kaggle('RUNNING', 'pilot', seen))
    with pytest.raises(SystemExit, match='not COMPLETE'):
        kt.main(['pull', '--label', 'pilot'])
    monkeypatch.setattr(kt.ke, 'kaggle', fake_output_kaggle('COMPLETE', 'other', seen))
    with pytest.raises(SystemExit, match='other'):
        kt.main(['pull', '--label', 'pilot'])
    assert not (tmp_path / 'pilot' / 'output').exists()
    monkeypatch.setattr(kt.ke, 'kaggle', fake_output_kaggle('COMPLETE', 'pilot', seen))
    kt.main(['pull', '--label', 'pilot'])
    assert (tmp_path / 'pilot' / 'output' / 'stand' / 'summary.json').is_file()
    assert 'stand: 1/1 resolved' in capsys.readouterr().out
    assert sorted(p.name for p in (tmp_path / 'pilot').iterdir()) == ['kernel.txt', 'output']


# Sweep arm deps


def test_run_of_sweep_arm_deps_refuses_a_task_outside_sound_deps(train_lists):
    with pytest.raises(SystemExit, match='o__r0-0') as exc:
        kt.main([*run_args(train_lists, ['o__r2-2', 'o__r0-0']), '--arm', 'deps'])
    assert 'sound_deps.txt' in str(exc.value)
    assert train_lists['calls'] == []


def test_run_of_sweep_arm_deps_puts_the_arm_and_the_install_hash_into_run_json(train_lists, monkeypatch, tmp_path):
    seen = []

    def fake_kaggle(*args, check=True, capture=False):
        seen.append(args)
        out = 'cannot access kernel' if args[:2] == ('kernels', 'status') else 'ready'
        if args[:2] == ('datasets', 'download'):
            target = Path(args[args.index('-p') + 1])
            (target / 'run.json').write_text((kt.RUNS_DIR / 'teacher-x' / 'upload' / 'run.json').read_text())
        return subprocess.CompletedProcess(args, 0, out, '')

    monkeypatch.setattr(kt.ke, 'kaggle', fake_kaggle)
    zipped = zip_dir(SUBMISSION, tmp_path / 'submission.zip')
    kt.main([*run_args(train_lists, ['o__r2-2'], submission=zipped, budget=0.5), '--arm', 'deps'])
    run = json.loads((kt.RUNS_DIR / 'teacher-x' / 'run.json').read_text())
    assert run['sweep_arm'] == 'deps' and run['install_sha256'] == 'i' * 64 and run['task_ids'] == ['o__r2-2']


def test_only_sweep_arm_deps_pins_the_install_lines(train_lists):
    assert kt.train_hashes() == {'bundle_sha256': 'b' * 64, 'tasks_sha256': 't' * 64}
    assert kt.train_hashes('deps')['install_sha256'] == 'i' * 64


def test_summary_counts_install_skips_apart_from_budget_skips(tmp_path):
    install_skip = {**session_row('b', resolved=None, skipped='install'), 'install_error': 'command 1 exited 1'}
    write_arm(tmp_path, 'qwen27', [session_row('a'), install_skip, {**install_skip, 'sample': 1},
                                   session_row('c', resolved=None, skipped='budget')], [call_row('a', 0, 'ls')])
    arm = kt.summarize_output(tmp_path, ['qwen27'], token_budget=1000, count_tokens=words)['qwen27']
    assert arm['install_skipped'] == 2 and arm['install_failed_tasks'] == ['b']
    assert arm['skipped_sessions'] == 1 and arm['ran_tasks'] == ['a'] and arm['sessions'] == 1


def deps_task(repo: Path, instance_id: str, env_file: Path) -> tuple[dict, bytes]:
    """A src-layout task whose tests need its requirements file and whose project installs with -e; the
    project's build backend writes the environment it sees into env_file."""
    from deps_helpers import local_project

    local_project(repo, 'devset_synth_flat', record_env=env_file)
    (repo / 'src' / 'devset_synth_flat' / '__init__.py').write_text('def answer():\n    return 41\n')
    (repo / 'requirements.txt').write_text('devobot_helper_a\n')
    (repo / 'tests').mkdir()
    (repo / 'tests' / '__init__.py').write_text('')
    git(repo, 'init', '-q', '-b', 'main')
    git(repo, 'config', 'user.email', 'agent@eval')
    git(repo, 'config', 'user.name', 'Agent')
    git(repo, 'add', '-A')
    git(repo, 'commit', '-q', '-m', 'base')
    base = git(repo, 'rev-parse', 'HEAD').strip()
    snapshot = repo.parent / f'{instance_id}.tgz'
    subprocess.run(['tar', '-czf', str(snapshot), '-C', str(repo), '.'], check=True)
    (repo / 'tests' / 'test_answer.py').write_text(
        'import devobot_helper_a\nfrom devset_synth_flat import answer\n\n\ndef test_answer():\n'
        '    assert answer() == 42\n')
    git(repo, 'add', '-N', 'tests/test_answer.py')
    record = {'instance_id': instance_id, 'repo': 'synth/deps', 'base_commit': base,
              'problem_statement': 'answer() should return 42', 'patch': '', 'test_patch': git(repo, 'diff')}
    return record, snapshot.read_bytes()


class SrcStandIn(StandIn):
    seen: list = []
    target = 'src/devset_synth_flat/__init__.py'


@pytest.fixture(scope='module')
def deps_run(tmp_path_factory):
    """One kernel run in sweep arm deps with two arms and two samples: a task that installs its project and
    requirements, a task whose lines are not installable and one whose install fails. A made-up TEACHER_API_KEY is
    in the kernel's environment."""
    from deps_helpers import pip_options, pip_python, wheel

    tmp = tmp_path_factory.mktemp('teacher-deps')
    wheels = tmp / 'wheels'
    wheel(wheels, 'devobot_helper_a', '1.0')
    env_file = tmp / 'install-env.json'
    tasks = [deps_task(tmp / 'repos' / 'dep', 'synth__dep-1', env_file),
             synthetic_task(tmp / 'repos' / 'make', 'synth__make-1'),
             synthetic_task(tmp / 'repos' / 'fail', 'synth__fail-1')]
    install = {'synth__dep-1': ['pip install -q -e .', 'pip install -q -r requirements.txt'],
               'synth__make-1': ['make init'], 'synth__fail-1': ['pip install -q devobot_not_there']}
    result = kernel_run(tmp, SrcStandIn, [arm_entry('stand'), arm_entry('peer')], (), budget=1.0, concurrency=1,
                        tasks=tasks, install=install, samples=2,
                        env_extra={'DEVOBOT_PIP_PYTHON': str(pip_python()),
                                   'DEVOBOT_PIP_OPTIONS': json.dumps(pip_options(wheels)),
                                   'TEACHER_API_KEY': 'made-up-teacher-key-9999'})
    return {**result, 'env_file': env_file, 'tmp': tmp}


def test_dry_run_of_sweep_arm_deps_resolves_with_the_installed_requirements(deps_run):
    run = deps_run['run']
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    for arm in ('stand', 'peer'):
        sessions = [s for s in read_jsonl(deps_run['working'] / arm / 'sessions.jsonl') if s['task'] == 'synth__dep-1']
        assert sorted(s['sample'] for s in sessions) == [0, 1]
        assert all(s['resolved'] is True and s['skipped'] is None and s['install_seconds'] > 0 for s in sessions)
    meta = json.loads((deps_run['working'] / 'run_meta.json').read_text())
    assert meta['sweep_arm'] == 'deps' and meta['installs']['synth__dep-1']['error'] is None


def test_two_samples_and_two_arms_of_a_task_share_one_install(deps_run):
    log = deps_run['run'].stdout
    assert log.count('install synth__dep-1: done') == 1
    meta = json.loads((deps_run['working'] / 'run_meta.json').read_text())
    assert meta['installs']['synth__dep-1']['tries'] == 1
    seconds = {s['install_seconds'] for arm in ('stand', 'peer')
               for s in read_jsonl(deps_run['working'] / arm / 'sessions.jsonl') if s['task'] == 'synth__dep-1'}
    assert len(seconds) == 1


def test_a_failed_install_is_tried_twice_and_skips_its_sessions_apart_from_the_budget(deps_run):
    log = deps_run['run'].stdout
    assert log.count('install synth__fail-1: failed') == 1
    meta = json.loads((deps_run['working'] / 'run_meta.json').read_text())
    assert meta['installs']['synth__fail-1']['tries'] == 2
    assert meta['installs']['synth__fail-1']['error'].startswith('command 1 exited 1')
    for arm in ('stand', 'peer'):
        sessions = [s for s in read_jsonl(deps_run['working'] / arm / 'sessions.jsonl') if s['task'] == 'synth__fail-1']
        assert len(sessions) == 2 and all(s['skipped'] == 'install' and s['calls'] == 0 for s in sessions)
        summary = json.loads((deps_run['working'] / arm / 'summary.json').read_text())
        assert summary['install_skipped'] == 4 and summary['skipped_sessions'] == 0 and summary['sessions'] == 2


def test_a_task_without_an_install_plan_is_skipped_without_a_model_call(deps_run):
    sessions = {s['task']: s for s in read_jsonl(deps_run['working'] / 'stand' / 'sessions.jsonl')}
    skipped = sessions['synth__make-1']
    assert skipped['skipped'] == 'install' and skipped['calls'] == 0 and skipped['resolved'] is None
    assert skipped['install_error'] == 'no install plan: program make'
    assert {s['body']['messages'][-1]['content'] != '' for s in deps_run['seen']} and all(
        'synth__make-1' not in json.dumps(s['body']) and 'synth__fail-1' not in json.dumps(s['body'])
        for s in deps_run['seen'])


def test_the_install_step_of_the_teacher_sees_neither_key_and_leaves_no_folder(deps_run):
    env = json.loads(deps_run['env_file'].read_text())
    assert 'TEACHER_API_KEY' not in env and not [k for k in env if 'KAGGLE' in k.upper()]
    text = deps_run['env_file'].read_text()
    assert 'made-up-teacher-key-9999' not in text and KEY not in text
    assert not list((deps_run['tmp'] / 'tmp' / 'installs').iterdir())
    for path in (p for p in deps_run['working'].rglob('*') if p.is_file()):
        assert KEY.encode() not in path.read_bytes(), path


# Served runs: the harness against a vLLM server on a rented card


TOKEN = 'served-token-0123456789abcdef'
MADE_UP_TEACHER_KEY = 'made-up-teacher-key-7777'
G31_ENTRY = ROOT / 'candidates' / 'v3-cap39'
E4B_ENTRY = ROOT / 'candidates' / 'e4b-t0v3'
# The params of results/kaggle/probe16-on/output/results/requests/request_0000.json, a call the eval kernel recorded
# on Kaggle with the organizers' build for the sampling file of the 31B entry (names and values only).
SCORER_31B_PARAMS = {'temperature': 0.2, 'top_p': 0.95, 'max_completion_tokens': 5120,
                     'extra_body': {'chat_template_kwargs': {'enable_thinking': True}, 'thinking_token_budget': 2048,
                                    'top_k': 64.0}}
# The same for the E4B entry's sampling file (thinking_budget 0), from apply_thinking_config_to_model of
# adk_submission/resolvers/generation.py: thinking off and no thinking_token_budget. No scorer record exists.
E4B_PARAMS = {'temperature': 0.2, 'top_p': 0.95, 'max_completion_tokens': 4096,
              'extra_body': {'chat_template_kwargs': {'enable_thinking': False}, 'top_k': 64.0}}
ROUTER_PINS = ('provider', 'reasoning', 'usage')
# Imported only by read_key; a served run must never get there.
KAGGLE_SECRETS_STUB = '''import os
from pathlib import Path

Path(os.environ['DEVOBOT_SECRETS_MARKER']).write_text('read_key was reached')


class UserSecretsClient:
    def get_secret(self, name):
        return os.environ.get('TEACHER_API_KEY')
'''


class ServedStandIn(BaseHTTPRequestHandler):
    """A vLLM server behind a token: GET /v1/models lists `listed`, after `models_fail` answers of 503; chat
    completions fix the task in three calls (edit, submit, a closing text) with vLLM's usage and no cost."""

    seen: list = []
    listed = ('g31a', 'gemma-base')
    models_fail = 0
    models_garbled = 0

    def reply(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def authorised(self) -> bool:
        if self.headers.get('Authorization') == f'Bearer {TOKEN}':
            return True
        self.reply(401, {'error': 'Unauthorized'})
        return False

    def do_GET(self):
        cls = type(self)
        cls.seen.append({'method': 'GET', 'path': self.path, 'auth': self.headers.get('Authorization')})
        if not self.authorised():
            return
        if cls.models_garbled > 0:
            # A proxy that answers without a status line: http.client raises BadStatusLine, not an OSError.
            cls.models_garbled -= 1
            self.wfile.write(b'garbled\r\n')
            self.close_connection = True
            return
        if cls.models_fail > 0:
            cls.models_fail -= 1
            self.reply(503, {'error': 'starting'})
            return
        self.reply(200, {'object': 'list', 'data': [{'id': i, 'object': 'model'} for i in cls.listed]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        type(self).seen.append({'method': 'POST', 'path': self.path, 'body': body,
                                'auth': self.headers.get('Authorization')})
        if not self.authorised():
            return
        messages = body['messages']
        done = any(m.get('role') == 'tool' and 'patch_size' in str(m.get('content')) for m in messages)
        edited = any(m.get('role') == 'tool' for m in messages)
        if done or messages[-1].get('role') != 'tool' and edited:
            message, reason = {'role': 'assistant', 'content': 'The patch is submitted.'}, 'stop'
        elif edited:
            message, reason = {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'call_b', 'type': 'function', 'function': {'name': 'submit_patch', 'arguments': '{}'}}]}, \
                'tool_calls'
        else:
            message, reason = {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'call_a', 'type': 'function', 'function': {'name': 'edit_file', 'arguments': json.dumps(
                    {'filepath': 'devset_synth_flat/__init__.py', 'old_string': 'return 41',
                     'new_string': 'return 42'})}}]}, 'tool_calls'
        self.reply(200, {'id': f'r{len(type(self).seen)}', 'object': 'chat.completion', 'created': 1,
                         'model': body['model'], 'usage': {'prompt_tokens': 900, 'completion_tokens': 40,
                                                           'total_tokens': 940},
                         'choices': [{'index': 0, 'finish_reason': reason, 'message': message}]})

    def log_message(self, *args):
        pass


def served_kernel_run(tmp: Path, entry: Path, model_id: str = 'g31a', listed=('g31a', 'gemma-base'),
                      models_fail: int = 0, token_sha: str | None = None, key_dataset: bool = False,
                      models_garbled: int = 0, task_names: tuple = ('synth__flat-1',), samples: int = 1,
                      concurrency: int = 1, start_patches: dict | None = None, stand_in=None) -> dict:
    """The kernel script on synthetic tasks as a served run against ServedStandIn (or stand_in, a subclass), with the
    run.json the launcher writes; token_sha None stamps the sha256 of the mounted token file, '' leaves the guard
    line as it is; start_patches, the patch text by session, gives each session its start patch."""
    owned = tmp / 'input' / 'datasets' / 'own'
    tasks = [synthetic_task(tmp / 'repos' / name, name) for name in task_names]
    hashes = train_dataset(owned / 'devobot-train', [r for r, _ in tasks], {r['instance_id']: s for r, s in tasks})
    runs = owned / 'devobot-teacher-runs'
    runs.mkdir(parents=True)
    zip_dir(entry, runs / 'submission.zip')
    if start_patches is not None:
        hashes['start_patches'] = write_start_patches(runs, start_patches)
    handler = type('Served', (stand_in or ServedStandIn,), {'seen': [], 'listed': tuple(listed),
                                                            'models_fail': models_fail,
                                                            'models_garbled': models_garbled})
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{server.server_port}/v1'
    run_cfg = {'label': 'served-dry', 'arms': [kt.served_arm(model_id)], 'task_ids': list(task_names),
               'samples': samples, 'seed': 0, 'concurrency': concurrency, 'sweep_arm': 'plain', **hashes,
               'served': {'base': base, 'model': model_id}}
    (runs / 'run.json').write_text(json.dumps(run_cfg, indent=1))
    (runs / 'served_token.txt').write_text(TOKEN + '\n')
    if key_dataset:
        (owned / 'devobot-teacher-key').mkdir()
        (owned / 'devobot-teacher-key' / 'key.txt').write_text(MADE_UP_TEACHER_KEY + '\n')
    stub = tmp / 'stub'
    stub.mkdir()
    (stub / 'sitecustomize.py').write_text(LOCAL_LITELLM_STUB)
    (stub / 'kaggle_secrets.py').write_text(KAGGLE_SECRETS_STUB)
    script = tmp / 'kernel' / 'teacher.py'
    script.parent.mkdir()
    text = TEACHER.read_text()
    if token_sha != '':
        sha = token_sha or hashlib.sha256((runs / 'served_token.txt').read_bytes()).hexdigest()
        text = kt.stamp_token_sha(text, sha, TEACHER)
    script.write_text(text)
    marker = tmp / 'secrets-marker'
    env = {k: v for k, v in os.environ.items() if k != 'DEVOBOT_TEACHER_API_BASE'}
    env.update({'DEVOBOT_KAGGLE_INPUT': str(tmp / 'input'), 'DEVOBOT_KAGGLE_WORKING': str(tmp / 'working'),
                'DEVOBOT_TMP': str(tmp / 'tmp'), 'PYTHONPATH': str(stub), 'TEACHER_API_KEY': MADE_UP_TEACHER_KEY,
                'DEVOBOT_SECRETS_MARKER': str(marker)})
    try:
        run = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=900)
    finally:
        server.shutdown()
    return {'run': run, 'working': tmp / 'working', 'seen': list(handler.seen), 'marker': marker, 'base': base,
            'arm': tmp / 'working' / f'served-{model_id}'}


@pytest.fixture(scope='module')
def served_31b(tmp_path_factory):
    return served_kernel_run(tmp_path_factory.mktemp('served-31b'), G31_ENTRY, models_fail=1)


@pytest.fixture(scope='module')
def served_e4b(tmp_path_factory):
    return served_kernel_run(tmp_path_factory.mktemp('served-e4b'), E4B_ENTRY, model_id='e4b1',
                             listed=('e4b1', 'gemma-e4b'), models_garbled=1)


def all_output_bytes(result: dict) -> list[tuple[str, bytes]]:
    """Every file of the working folder, every member of results.tar.gz, and the kernel's log."""
    working, run = result['working'], result['run']
    found = [(str(p), p.read_bytes()) for p in working.rglob('*') if p.is_file()]
    if (working / 'results.tar.gz').is_file():
        with tarfile.open(working / 'results.tar.gz') as tar:
            found += [(m.name, tar.extractfile(m).read()) for m in tar.getmembers() if m.isfile()]
    return found + [('stdout', run.stdout.encode()), ('stderr', run.stderr.encode())]


def flat_body(params: dict) -> dict:
    """The JSON body fields of a call's params: the OpenAI client merges extra_body into the body."""
    return {**{k: v for k, v in params.items() if k != 'extra_body'}, **params.get('extra_body', {})}


@pytest.mark.parametrize('fixture, expected', [('served_31b', SCORER_31B_PARAMS), ('served_e4b', E4B_PARAMS)])
def test_a_served_call_carries_the_scorer_parameters_and_no_router_pin(request, fixture, expected):
    result = request.getfixturevalue(fixture)
    run = result['run']
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    posts = [s for s in result['seen'] if s['method'] == 'POST']
    assert len(posts) == 3
    model_id = result['arm'].name.removeprefix('served-')
    for post in posts:
        body = post['body']
        assert post['path'] == '/v1/chat/completions' and post['auth'] == f'Bearer {TOKEN}'
        assert body['model'] == model_id and not set(ROUTER_PINS) & set(body)
        assert {k: v for k, v in body.items() if k not in ('model', 'messages', 'tools')} == flat_body(expected)
    rows = read_jsonl(result['arm'] / 'calls.jsonl')
    assert len(rows) == 3 and all(row['sent_params'] == expected for row in rows)
    assert 'extra_body' not in expected or all(set(row['params']['extra_body']).isdisjoint(ROUTER_PINS) for row in rows)


def test_the_31b_parameters_equal_the_recorded_scorer_call_where_it_is_on_disk():
    recorded = ROOT / 'results' / 'kaggle' / 'probe16-on' / 'output' / 'results' / 'requests' / 'request_0000.json'
    if not recorded.is_file():
        pytest.skip('the recorded scorer call is not in this checkout')
    assert json.loads(recorded.read_text())['params'] == SCORER_31B_PARAMS


def test_a_served_run_checks_the_listing_first_and_retries_a_503(served_31b):
    seen, run = served_31b['seen'], served_31b['run']
    assert [s['method'] for s in seen[:3]] == ['GET', 'GET', 'POST']
    assert all(s['path'] == '/v1/models' and s['auth'] == f'Bearer {TOKEN}' for s in seen[:2])
    assert 'answered 503; try 2 in 3 s' in run.stdout and "lists 'g31a'" in run.stdout


def test_a_served_check_retries_an_answer_without_a_status_line(served_e4b):
    run = served_e4b['run']
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    assert 'failed: BadStatusLine; try 2 in 3 s' in run.stdout and "lists 'e4b1'" in run.stdout
    assert [s['method'] for s in served_e4b['seen'][:3]] == ['GET', 'GET', 'POST']


def test_a_served_run_never_reaches_the_teacher_key(served_31b, served_e4b):
    for result in (served_31b, served_e4b):
        assert not result['marker'].exists(), 'read_key was reached in a served run'
        assert 'key from served_token.txt of the run dataset' in result['run'].stdout
        for where, data in all_output_bytes(result):
            assert MADE_UP_TEACHER_KEY.encode() not in data, where
        for received in result['seen']:
            assert MADE_UP_TEACHER_KEY not in json.dumps(received)


def test_the_teacher_key_is_read_only_on_the_hosted_branch():
    tree = ast.parse(TEACHER.read_text())
    reads = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, 'id', None) == 'read_key']
    assert len(reads) == 1
    branch = next(n for n in tree.body if isinstance(n, ast.If) and 'read_key()' in ast.unparse(n))
    assert ast.unparse(branch.test) == 'SERVED' and 'read_key()' not in ast.unparse(branch.body)
    assert 'read_key()' in ast.unparse(branch.orelse)


def test_the_token_reaches_no_output_file_record_or_log_line(served_31b):
    run, working = served_31b['run'], served_31b['working']
    assert run.returncode == 0
    found = all_output_bytes(served_31b)
    assert any(name.endswith('calls.jsonl') for name, _ in found)
    for where, data in found:
        assert TOKEN.encode() not in data, where
    meta = json.loads((working / 'run_meta.json').read_text())
    assert meta['run_cfg']['served']['model'] == 'g31a' and meta['key_source'] == 'served_token.txt of the run dataset'


def test_a_served_session_row_has_the_harness_counts_and_no_dollar_guard(served_31b):
    [session] = read_jsonl(served_31b['arm'] / 'sessions.jsonl')
    assert session['resolved'] is True and session['skipped'] is None and session['calls'] == 3
    assert session['llm_calls'] == 3 and session['tool_calls'] >= 1 and session['patch_chars'] > 0
    assert session['agent'] == {'error': None, 'patch_submitted': True}
    summary = json.loads((served_31b['arm'] / 'summary.json').read_text())
    assert summary['cap_usd'] is None and summary['stopped'] is None and summary['dollars'] == 0
    assert 'dollars, no cap' in served_31b['run'].stdout


def test_a_served_report_of_a_kernel_run_reads_the_model_s_own_ending(served_31b):
    report = kt.served_report(served_31b['working'], 'served-g31a', SCORER_31B_PARAMS)
    [row] = report['sessions']
    assert row['ending'] == 'submitted' and row['model_calls'] == 3 and row['patch_empty'] is False
    assert report['sent_params'] == [{'params': SCORER_31B_PARAMS, 'calls': 3, 'differs_from_scorer': []}]


def test_a_served_run_refuses_when_the_server_does_not_list_the_model(tmp_path):
    result = served_kernel_run(tmp_path, G31_ENTRY, listed=('gemma-base', 'other'))
    run = result['run']
    assert run.returncode == 1
    lines = [line for line in run.stdout.splitlines() if 'run refused, nothing run:' in line]
    assert len(lines) == 1 and "'g31a'" in lines[0] and "['gemma-base', 'other']" in lines[0]
    assert [s['method'] for s in result['seen']] == ['GET']
    assert TOKEN not in run.stdout + run.stderr and not result['marker'].exists()


def test_a_served_run_refuses_a_stale_token_file_before_the_check_call(tmp_path):
    result = served_kernel_run(tmp_path, G31_ENTRY, token_sha=hashlib.sha256(b'earlier-token\n').hexdigest())
    run = result['run']
    assert run.returncode == 1 and 'run refused, nothing run: the mounted served_token.txt is not the pushed one' \
        in run.stdout
    assert result['seen'] == [] and TOKEN not in run.stdout + run.stderr


def test_a_served_run_refuses_a_mounted_teacher_key_dataset(tmp_path):
    result = served_kernel_run(tmp_path, G31_ENTRY, key_dataset=True)
    run = result['run']
    assert run.returncode == 1 and 'devobot-teacher-key is mounted in a served run' in run.stdout
    assert result['seen'] == [] and not result['marker'].exists()
    assert MADE_UP_TEACHER_KEY not in run.stdout + run.stderr


def served_args(lists, token_text=TOKEN + '\n', base='http://203.0.113.7:41234/v1', model='g31a', submission=None,
                kernel='devobot-served', **flags) -> list[str]:
    (lists['tmp'] / 'tasks.txt').write_text('o__r0-0\n')
    token_file = lists['tmp'] / 'token.txt'
    token_file.write_text(token_text)
    argv = ['run', '--label', 'teacher-x', '--tasks', str(lists['tmp'] / 'tasks.txt'),
            '--submission', str(submission or lists['tmp'] / 'missing.zip'), '--kernel', kernel,
            '--served-base', base, '--served-model', model, '--served-token-file', str(token_file)]
    for flag, value in flags.items():
        argv += [f'--{flag.replace("_", "-")}', *([] if value is True else [value])]
    return argv


def test_a_served_run_uploads_the_token_only_into_the_run_dataset_and_pins_its_hash(train_lists, monkeypatch,
                                                                                       tmp_path, capsys):
    seen, uploaded = [], {}
    serving = serving_kaggle(seen)

    def fake_kaggle(*args, check=True, capture=False):
        if args[:2] in (('datasets', 'create'), ('datasets', 'version')):
            folder = Path(args[args.index('-p') + 1])
            uploaded.update({p.name: p.read_bytes() for p in folder.iterdir()})
        return serving(*args, check=check, capture=capture)

    monkeypatch.setattr(kt.ke, 'kaggle', fake_kaggle)
    zipped = zip_dir(G31_ENTRY, tmp_path / 'submission.zip')
    kt.main(served_args(train_lists, submission=zipped, concurrency='3'))
    run_dir = kt.RUNS_DIR / 'teacher-x'
    run = json.loads((run_dir / 'run.json').read_text())
    assert run['arms'] == [{'name': 'served-g31a', 'model': 'openai/g31a', 'price_in': 0, 'price_out': 0}]
    assert run['served'] == {'base': 'http://203.0.113.7:41234/v1', 'model': 'g31a'} and 'budget_usd' not in run
    assert run['concurrency'] == 3 and run['task_ids'] == ['o__r0-0']
    assert uploaded['served_token.txt'] == (TOKEN + '\n').encode() and TOKEN.encode() not in uploaded['run.json']
    assert not (run_dir / 'upload' / 'served_token.txt').exists()
    push = next(a for a in seen if a[:2] == ('kernels', 'push'))
    kernel_dir = Path(push[push.index('-p') + 1])
    text = (kernel_dir / 'teacher.py').read_text()
    token_sha = hashlib.sha256((TOKEN + '\n').encode()).hexdigest()
    run_sha = hashlib.sha256(uploaded['run.json']).hexdigest()
    assert text == TEACHER.read_text().replace(GUARD_LINE, f"EXPECTED_RUN_SHA256 = '{run_sha}'").replace(
        kt.TOKEN_SHA_LINE, f"EXPECTED_TOKEN_SHA256 = '{token_sha}'")
    meta = json.loads((kernel_dir / 'kernel-metadata.json').read_text())
    assert kt.KEY_DATASET not in meta['dataset_sources']
    out = capsys.readouterr()
    assert TOKEN not in out.out + out.err
    for path in (p for p in run_dir.rglob('*') if p.is_file()):
        assert TOKEN.encode() not in path.read_bytes(), path


@pytest.mark.parametrize('change, needle', [
    ({'arms': 'ARMS'}, '--arms'),
    ({'budget_usd': '1'}, '--budget-usd'),
    ({'key_dataset': True}, '--key-dataset'),
    ({'base': 'http://203.0.113.7/v1'}, '--served-base'),
    ({'base': 'http://203.0.113.7:8000/v2'}, '--served-base'),
    ({'model': 'g31a/../x'}, '--served-model'),
    ({'token_text': 'short\n'}, 'one line'),
    ({'token_text': f'{TOKEN}\n{TOKEN}\n'}, 'one line'),
    ({'token_text': f'{TOKEN} more\n'}, 'one line'),
    ({'max_time_minutes': '10'}, '--max-time-minutes'),
    ({'kernel': 'devobot-teacher'}, 'devobot-served'),
    ({'kernel': 'devobot-teacher-b'}, 'devobot-served'),
], ids=['arms', 'budget', 'key-dataset', 'no-port', 'not-v1', 'model', 'short-token', 'two-lines', 'space',
        'max-time', 'teacher-kernel', 'teacher-kernel-b'])
def test_a_served_run_refuses_a_wrong_option_before_any_kaggle_call(train_lists, capsys, change, needle):
    change = {**change}
    if change.get('arms') == 'ARMS':
        change['arms'] = str(train_lists['arms'])
    with pytest.raises(SystemExit) as exc:
        kt.main(served_args(train_lists, **change))
    assert needle in str(exc.value) and TOKEN not in str(exc.value)
    assert train_lists['calls'] == [] and not (kt.RUNS_DIR / 'teacher-x').exists()
    out = capsys.readouterr()
    assert TOKEN not in out.out + out.err


@pytest.mark.parametrize('argv', [
    ['--kernel', 'devobot-served'],
    ['--kernel', 'devobot-served-g31a'],
], ids=['served', 'served-suffix'])
def test_no_hosted_run_or_access_check_goes_to_a_served_kernel(train_lists, argv):
    with pytest.raises(SystemExit, match='kept for served runs'):
        kt.main(run_args(train_lists, ['o__r0-0'])[:-2] + argv)
    with pytest.raises(SystemExit, match='kept for served runs'):
        kt.main(['access', *argv])
    assert train_lists['calls'] == []


def test_a_served_run_needs_all_three_options_and_a_hosted_run_its_arms_and_budget(train_lists):
    argv = served_args(train_lists)
    without_model = argv[:argv.index('--served-model')] + argv[argv.index('--served-model') + 2:]
    with pytest.raises(SystemExit, match='together'):
        kt.main(without_model)
    hosted = run_args(train_lists, ['o__r0-0'])
    for flag in ('--arms', '--budget-usd'):
        i = hosted.index(flag)
        with pytest.raises(SystemExit, match='a hosted run needs --arms and --budget-usd'):
            kt.main(hosted[:i] + hosted[i + 2:])
    assert train_lists['calls'] == []


def served_call(task, call, tools=(), reason='tool_calls', completion=40, kind='agent', params=None):
    return {'task': task, 'sample': 0, 'call': call, 'kind': kind, 'shared': 0, 'messages': [],
            'response_record': {'reasoning': None, 'content': '' if tools else 'text', 'finish_reason': reason,
                                'tool_calls': [{'name': n, 'arguments': '{}'} for n in tools]},
            'usage': {'prompt_tokens': 900, 'completion_tokens': completion}, 'latency_s': 1.0, 'dollars': 0.0,
            'cost_source': 'prices', 'sent_params': params or SCORER_31B_PARAMS}


def served_session(task, calls, resolved=False, error=None, model_error=None, tool_calls=None, patch_chars=0,
                   seconds=60.0, agent='same', submitted=False):
    """A session row as the kernel writes it. agent is the agent loop's error: 'same' as the result's, as the
    harness leaves it when the session has no patch; '' none; None a row without the agent part."""
    row = {'task': task, 'sample': 0, 'repo': 'o/' + task, 'dollars': 0.0, 'calls': calls,
           'transient_model_errors': 0, 'resolved': resolved, 'skipped': None, 'error': error,
           'model_error': model_error, 'seconds': seconds, 'tool_calls': tool_calls, 'llm_calls': calls,
           'patch_chars': patch_chars}
    if agent is not None:
        row['agent'] = {'error': error if agent == 'same' else agent or None, 'patch_submitted': submitted}
    return row


def made_up_served_output(out: Path) -> None:
    """One session for each way the harness ends a session, with the calls that go with it."""
    nudged = [served_call('nudge', 0, ['edit_file']), *(served_call('nudge', i, reason='stop') for i in range(1, 5))]
    capped = [served_call('cap', 0, reason='length', completion=5120), served_call('cap', 1, ['run_command']),
              served_call('cap', 2, kind='compaction', reason='stop', completion=700),
              served_call('cap', 3, reason='length', completion=5120)]
    calls = [served_call('own', 0, ['edit_file']), served_call('own', 1, ['submit_patch']),
             served_call('own', 2, reason='stop', completion=12),
             *capped,
             served_call('limit', 0, ['run_command', 'read_file']),
             served_call('limit', 1, ['run_command', 'edit_file']),
             *nudged,
             served_call('fail', 0, ['run_command'], params={**SCORER_31B_PARAMS, 'temperature': 1.0}),
             served_call('turns', 0, ['run_command'])]
    sessions = [served_session('own', 3, resolved=True, tool_calls=2, patch_chars=120, seconds=40.0, agent='',
                               submitted=True),
                served_session('cap', 4, error='Agent exceeded session timeout (3.9 min)', tool_calls=1),
                served_session('limit', 2, error='Agent exceeded tool call budget (40 calls)', tool_calls=4,
                               patch_chars=50),
                served_session('nudge', 5, error='Agent completed execution without calling submit_patch.',
                               tool_calls=1),
                served_session('fail', 1, error='Sandbox execution error: litellm.BadRequestError: 400',
                               model_error='BadRequestError', tool_calls=1),
                served_session('turns', 1, error='Agent exceeded turns budget (60 turns)', tool_calls=1),
                served_session('setup', 0, error='Snapshot file not found: x.tgz', tool_calls=0, agent=None)]
    write_arm(out, 'served-g31a', sessions, calls)


def test_the_served_report_names_each_way_a_session_ended(tmp_path):
    made_up_served_output(tmp_path)
    report = kt.served_report(tmp_path, 'served-g31a', SCORER_31B_PARAMS)
    rows = {r['task']: r for r in report['sessions']}
    assert {t: r['ending'] for t, r in rows.items()} == {
        'own': 'submitted', 'cap': 'time cap', 'limit': 'call limit', 'nudge': 'nudge limit', 'fail': 'model error',
        'turns': 'turn limit', 'setup': 'harness error'}
    cap = rows['cap']
    assert cap['length_calls'] == 2 and cap['compaction_completion_tokens'] == [700]
    assert cap['max_completion_tokens'] == 5120 and cap['patch_empty'] is True and cap['no_tool_calls'] == 2
    assert rows['limit']['multi_tool_calls'] == 2 and rows['limit']['tool_calls'] == 4
    assert rows['nudge']['no_tool_calls'] == 4 and rows['own']['patch_empty'] is False
    totals = report['totals']
    assert totals['sessions'] == 7 and totals['resolved'] == 1 and totals['compaction_calls'] == 1
    assert totals['length_calls'] == 2 and totals['multi_tool_calls'] == 2 and totals['max_completion_tokens'] == 5120
    assert totals['endings'] == {'submitted': 1, 'time cap': 1, 'call limit': 1, 'nudge limit': 1,
                                 'model error': 1, 'turn limit': 1, 'harness error': 1}
    assert totals['empty_patches'] == 5 and totals['model_calls'] == 16
    [same, other] = report['sent_params']
    assert same['differs_from_scorer'] == [] and same['calls'] == 15
    assert other['differs_from_scorer'] == ['temperature: sent 1.0, scorer 0.2']


CAP = 'Agent exceeded session timeout (3.9 min)'
LIMIT = 'Agent exceeded tool call budget (40 calls)'


@pytest.mark.parametrize('session, ending', [
    (served_session('a', 6, resolved=True, patch_chars=80, agent=CAP), 'time cap'),
    (served_session('b', 3, error='Pytest stdout summary indicates zero or no passing tests', patch_chars=80,
                    agent='', submitted=True), 'submitted'),
    (served_session('c', 6, error=CAP, model_error='APIConnectionError', patch_chars=80), 'time cap'),
    (served_session('d', 40, error='Failed to apply agent patch: corrupt patch', patch_chars=80, agent=LIMIT),
     'call limit'),
    (served_session('e', 5, resolved=True, patch_chars=80, agent=''), 'nudge limit'),
    (served_session('f', 2, error='Sandbox execution error: KeyError', agent='same'), 'harness error'),
    (served_session('g', 2, error='Sandbox execution error: litellm.APIConnectionError', model_error='APIError'),
     'model error'),
], ids=['cap-resolved', 'submitted-junit', 'cap-while-retrying', 'limit-patch-fails', 'nudge-resolved',
        'loop-raised', 'model-raised'])
def test_the_served_report_reads_the_agent_loop_s_ending_when_verification_overwrote_the_error(tmp_path, session,
                                                                                                ending):
    write_arm(tmp_path, 'served-g31a', [session], [served_call(session['task'], 0, ['run_command'])])
    [row] = kt.served_report(tmp_path, 'served-g31a')['sessions']
    assert row['ending'] == ending


def test_served_report_prints_the_rows_and_writes_its_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(kt, 'RUNS_DIR', tmp_path)
    out = tmp_path / 'served-x' / 'output'
    made_up_served_output(out)
    (out / 'run_meta.json').write_text(json.dumps({'label': 'served-x', 'run_cfg': {
        'arms': [kt.served_arm('g31a')], 'served': {'base': 'http://203.0.113.7:41234/v1', 'model': 'g31a'}}}))
    scorer = tmp_path / 'request_0000.json'
    scorer.write_text(json.dumps({'call': 0, 'model': 'probe', 'messages': [], 'tools': None,
                                  'params': SCORER_31B_PARAMS}))
    kt.main(['served-report', '--label', 'served-x', '--scorer-request', str(scorer)])
    text = capsys.readouterr().out
    for ending in ('submitted', 'time cap', 'call limit', 'nudge limit', 'model error', 'turn limit'):
        assert ending in text
    assert 'totals: 1 of 7 resolved' in text and '2 at the length limit' in text
    assert "same as the scorer's call" in text and 'temperature: sent 1.0, scorer 0.2' in text
    assert ('    agent: Sandbox execution error: litellm.BadRequestError: 400; result: Sandbox execution error: '
            'litellm.BadRequestError: 400; model error: BadRequestError') in text
    assert '    result: Snapshot file not found: x.tgz' in text
    written = json.loads((tmp_path / 'served-x' / 'served_report.json').read_text())
    assert written['label'] == 'served-x' and len(written['sessions']) == 7


def test_served_report_refuses_a_hosted_run(tmp_path, monkeypatch):
    monkeypatch.setattr(kt, 'RUNS_DIR', tmp_path)
    (tmp_path / 'pilot' / 'output').mkdir(parents=True)
    (tmp_path / 'pilot' / 'output' / 'run_meta.json').write_text(json.dumps({'run_cfg': {'arms': [arm_entry()]}}))
    with pytest.raises(SystemExit, match='not a served run'):
        kt.main(['served-report', '--label', 'pilot'])


# Start patches and verify-only runs


def answer_patch(new: int, old: int = 41) -> str:
    """A patch of the synthetic task that makes answer() return new, written against a body that returns old; the
    task's body returns 41, so any other old does not apply."""
    name = 'devset_synth_flat/__init__.py'
    return (f'diff --git a/{name} b/{name}\n--- a/{name}\n+++ b/{name}\n@@ -1,2 +1,2 @@\n def answer():\n'
            f'-    return {old}\n+    return {new}\n')


def file_patch(name: str) -> str:
    """A patch of one line of one file."""
    return f'diff --git a/{name} b/{name}\n--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n-a\n+b\n'


def patch_folder(folder: Path, files: dict) -> Path:
    folder.mkdir(parents=True)
    for name, content in files.items():
        (folder / name).write_bytes(content if isinstance(content, bytes) else content.encode())
    return folder


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_each_session_takes_its_own_start_patch_file_else_the_file_of_its_task(tmp_path):
    crlf = 'diff --git a/x b/x\r\n--- a/x\r\n+++ b/x\r\n@@ -1 +1 @@\r\n-a\r\n+b\r\n'
    folder = patch_folder(tmp_path / 'patches', {
        'a.s0.patch': answer_patch(42), 'a.s1.patch': answer_patch(40), 'b.patch': crlf, 'b.s1.patch': answer_patch(7),
        'c.s0.patch': 'of a task the run does not hold'})
    assert kt.read_start_patches(folder, ['a', 'b'], 2) == {
        'a.s0': answer_patch(42), 'a.s1': answer_patch(40), 'b.s0': crlf, 'b.s1': answer_patch(7)}
    assert kt.read_start_patches(folder, ['b'], 1) == {'b.s0': crlf}
    with pytest.raises(SystemExit, match=r'no a\.s2\.patch or a\.patch'):
        kt.read_start_patches(folder, ['a'], 3)


@pytest.mark.parametrize('files, extra, needle', [
    ({'o__r0-0.s0.patch': answer_patch(42)}, ('--samples', '2'), 'no o__r0-0.s1.patch or o__r0-0.patch'),
    ({'o__r1-1.patch': answer_patch(42)}, (), 'no o__r0-0.s0.patch or o__r0-0.patch'),
    ({'o__r0-0.patch': ' \n'}, (), 'o__r0-0.patch is empty'),
    ({'o__r0-0.patch': b'\xff\xfe'}, (), 'o__r0-0.patch: UnicodeDecodeError'),
    ({'o__r0-0.patch': file_patch('tests/test_x.py') + file_patch('setup.cfg')}, (),
     'o__r0-0.patch changes only tests or runner configuration'),
    (None, (), 'is not a folder'),
], ids=['no-file-of-a-sample', 'no-file-of-a-task', 'empty', 'not-utf8', 'protected-only', 'no-folder'])
def test_a_run_refuses_a_session_without_a_usable_start_patch_before_any_upload(train_lists, tmp_path, files, extra,
                                                                                needle):
    folder = tmp_path / 'patches'
    if files is not None:
        patch_folder(folder, files)
    with pytest.raises(SystemExit) as exc:
        kt.main([*run_args(train_lists, ['o__r0-0']), '--start-patches', str(folder), *extra])
    assert needle in str(exc.value)
    assert train_lists['calls'] == [] and not (kt.RUNS_DIR / 'teacher-x').exists()


def verify_only_args(lists, folder, tasks=('o__r0-0',), submission=None, kernel='devobot-teacher',
                     extra=()) -> list[str]:
    task_file = lists['tmp'] / 'tasks.txt'
    task_file.write_text(''.join(t + '\n' for t in tasks))
    return ['run', '--label', 'teacher-x', '--tasks', str(task_file), '--submission',
            str(submission or lists['tmp'] / 'missing.zip'), '--kernel', kernel, '--start-patches', str(folder),
            '--verify-only', *extra]


@pytest.mark.parametrize('extra', [
    ('--arms', 'arms.json'), ('--budget-usd', '1'), ('--served-base', 'http://203.0.113.7:41234/v1'),
    ('--served-model', 'g31a'), ('--served-token-file', 'token.txt'), ('--key-dataset',),
    ('--max-time-minutes', '10'), ('--clues', 'clues.json'),
], ids=lambda extra: extra[0])
def test_a_verify_only_run_refuses_every_option_of_a_model_before_any_kaggle_call(train_lists, tmp_path, extra):
    folder = patch_folder(tmp_path / 'patches', {'o__r0-0.patch': answer_patch(42)})
    with pytest.raises(SystemExit, match='a verify-only run takes no') as exc:
        kt.main(verify_only_args(train_lists, folder, extra=extra))
    assert extra[0] in str(exc.value)
    assert train_lists['calls'] == [] and not (kt.RUNS_DIR / 'teacher-x').exists()


def test_verify_only_is_refused_without_start_patches(train_lists):
    argv = verify_only_args(train_lists, 'unused')
    i = argv.index('--start-patches')
    with pytest.raises(SystemExit, match='--verify-only needs --start-patches'):
        kt.main(argv[:i] + argv[i + 2:])
    assert train_lists['calls'] == []


def uploading_kaggle(seen: list, uploaded: dict):
    """serving_kaggle that also keeps the bytes of every file of the uploaded folder."""
    serving = serving_kaggle(seen)

    def fake_kaggle(*args, check=True, capture=False):
        if args[:2] in (('datasets', 'create'), ('datasets', 'version')):
            folder = Path(args[args.index('-p') + 1])
            uploaded.update({p.name: p.read_bytes() for p in folder.iterdir()})
        return serving(*args, check=check, capture=capture)
    return fake_kaggle


@pytest.mark.parametrize('kernel', ['devobot-teacher', 'devobot-served'])
def test_a_verify_only_run_uploads_the_patches_and_names_their_hashes_and_no_model(train_lists, monkeypatch, tmp_path,
                                                                                   kernel):
    seen, uploaded = [], {}
    monkeypatch.setattr(kt.ke, 'kaggle', uploading_kaggle(seen, uploaded))
    crlf = 'diff --git a/x b/x\r\n--- a/x\r\n+++ b/x\r\n@@ -1 +1 @@\r\n-a\r\n+b\r\n'
    folder = patch_folder(tmp_path / 'patches', {
        'o__r0-0.s0.patch': answer_patch(42), 'o__r0-0.s1.patch': answer_patch(40), 'o__r1-1.patch': crlf,
        'o__r2-2.patch': 'of a task the run does not hold'})
    zipped = zip_dir(SUBMISSION, tmp_path / 'submission.zip')
    kt.main(verify_only_args(train_lists, folder, tasks=('o__r0-0', 'o__r1-1'), submission=zipped, kernel=kernel,
                             extra=('--samples', '2')))
    assert set(uploaded) == {'run.json', 'submission.zip', 'dataset-metadata.json', 'start_patches.json'}
    assert json.loads(uploaded['start_patches.json']) == {
        'o__r0-0.s0': answer_patch(42), 'o__r0-0.s1': answer_patch(40), 'o__r1-1.s0': crlf, 'o__r1-1.s1': crlf}
    run = json.loads(uploaded['run.json'])
    file_sha = lambda name: hashlib.sha256((folder / name).read_bytes()).hexdigest()  # noqa: E731
    assert run['start_patches'] == {
        'o__r0-0.s0': file_sha('o__r0-0.s0.patch'), 'o__r0-0.s1': file_sha('o__r0-0.s1.patch'),
        'o__r1-1.s0': file_sha('o__r1-1.patch'), 'o__r1-1.s1': file_sha('o__r1-1.patch')}
    assert run['verify_only'] is True and run['arms'] == [kt.verify_only_arm()] and run['samples'] == 2
    assert run['task_ids'] == ['o__r0-0', 'o__r1-1']
    assert not {'budget_usd', 'served', 'max_time_minutes'} & set(run)
    push = next(a for a in seen if a[:2] == ('kernels', 'push'))
    kernel_dir = Path(push[push.index('-p') + 1])
    assert (kernel_dir / 'teacher.py').read_text() == TEACHER.read_text().replace(
        GUARD_LINE, f"EXPECTED_RUN_SHA256 = '{hashlib.sha256(uploaded['run.json']).hexdigest()}'")
    meta = json.loads((kernel_dir / 'kernel-metadata.json').read_text())
    assert meta['id'].endswith(f'/{kernel}') and kt.KEY_DATASET not in meta['dataset_sources']


def test_a_hosted_run_with_start_patches_keeps_its_arms_and_budget(train_lists, monkeypatch, tmp_path, capsys):
    seen, uploaded = [], {}
    monkeypatch.setattr(kt.ke, 'kaggle', uploading_kaggle(seen, uploaded))
    folder = patch_folder(tmp_path / 'patches', {'o__r0-0.patch': answer_patch(42)})
    zipped = zip_dir(SUBMISSION, tmp_path / 'submission.zip')
    kt.main([*run_args(train_lists, ['o__r0-0'], submission=zipped, budget=0.5), '--start-patches', str(folder)])
    run = json.loads(uploaded['run.json'])
    assert run['start_patches'] == {'o__r0-0.s0': sha256_text(answer_patch(42))} and 'verify_only' not in run
    assert run['budget_usd'] == 0.5 and [a['name'] for a in run['arms']] == ['gemma', 'qwen27']
    assert json.loads(uploaded['start_patches.json']) == {'o__r0-0.s0': answer_patch(42)}
    assert run['start_patch_stripped_files'] == {'o__r0-0.s0': 0}
    assert 'start patches change tests' not in capsys.readouterr().out


def test_a_run_without_the_option_uploads_no_start_patches(train_lists, monkeypatch, tmp_path):
    seen, uploaded = [], {}
    monkeypatch.setattr(kt.ke, 'kaggle', uploading_kaggle(seen, uploaded))
    kt.main(run_args(train_lists, ['o__r0-0'], submission=zip_dir(SUBMISSION, tmp_path / 'submission.zip'), budget=0.5))
    assert 'start_patches.json' not in uploaded and 'clues.json' not in uploaded
    assert not {'start_patches', 'verify_only', 'clues'} & set(json.loads(uploaded['run.json']))


def test_summary_counts_start_patch_skips_apart_from_budget_and_install_skips(tmp_path):
    unapplied = {**session_row('b', resolved=None, skipped='start_patch'), 'start_patch_error': 'patch failed'}
    write_arm(tmp_path, 'qwen27', [session_row('a'), unapplied, {**unapplied, 'sample': 1},
                                   session_row('c', resolved=None, skipped='budget')], [call_row('a', 0, 'ls')])
    arm = kt.summarize_output(tmp_path, ['qwen27'], token_budget=1000, count_tokens=words)['qwen27']
    assert arm['start_patch_skipped'] == 2 and arm['skipped_sessions'] == 1 and arm['install_skipped'] == 0
    assert arm['ran_tasks'] == ['a'] and arm['sessions'] == 1


# Appended to the sitecustomize module: every address a socket of the kernel connects to, one per line.
CONNECT_LOG_STUB = """
import os
import socket

_plain_connect = socket.socket.connect


def _connect(self, address):
    with open(os.environ['DEVOBOT_CONNECT_LOG'], 'a') as f:
        f.write(repr(address) + '\\n')
    return _plain_connect(self, address)


socket.socket.connect = _connect
"""


class IdleStandIn(BaseHTTPRequestHandler):
    """A model that prints the task's file in its first call and then only writes text: it edits nothing and
    submits nothing."""

    seen: list = []
    key_file = None

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        type(self).seen.append({'body': body})
        if any(m.get('role') == 'tool' for m in body['messages']):
            message, reason = {'role': 'assistant', 'content': 'Nothing to change.'}, 'stop'
        else:
            message, reason = {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'call_a', 'type': 'function', 'function': {'name': 'run_command', 'arguments': json.dumps(
                    {'command': 'cat devset_synth_flat/__init__.py'})}}]}, 'tool_calls'
        chat_reply(self, body['model'], [{'index': 0, 'finish_reason': reason, 'message': message}], 0.005)

    def log_message(self, *args):
        pass


def broken_task(repo: Path, instance_id: str) -> tuple[dict, bytes]:
    """The synthetic task with a snapshot that is no archive, so no sandbox of it can be set up."""
    return synthetic_task(repo, instance_id)[0], b'not an archive\n'


@pytest.fixture(scope='module')
def start_run(tmp_path_factory):
    """One kernel run of an idle model on three tasks, each with a start patch: one that fixes its task, one written
    against a body the task does not have, and the fix for a task whose snapshot is no archive."""
    patches = {'synth__start-1.s0': answer_patch(42), 'synth__stale-1.s0': answer_patch(42, old=7),
               'synth__broken-1.s0': answer_patch(42)}
    tmp = tmp_path_factory.mktemp('start')
    tasks = [synthetic_task(tmp / 'repos' / 'start', 'synth__start-1'),
             synthetic_task(tmp / 'repos' / 'stale', 'synth__stale-1'),
             broken_task(tmp / 'repos' / 'broken', 'synth__broken-1')]
    return {**kernel_run(tmp, IdleStandIn, [arm_entry('stand')], (), budget=1.0, tasks=tasks,
                         concurrency=1, start_patches=patches, extra_stub=CONNECT_LOG_STUB,
                         env_extra={'DEVOBOT_CONNECT_LOG': str(tmp / 'connects.txt')}),
            'patches': patches, 'connects': tmp / 'connects.txt'}


def test_a_start_patch_is_in_the_workspace_before_the_agent_and_in_the_final_patch_of_an_idle_agent(start_run):
    run = start_run['run']
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    arm = start_run['working'] / 'stand'
    row = next(s for s in read_jsonl(arm / 'sessions.jsonl') if s['task'] == 'synth__start-1')
    given = start_run['patches']['synth__start-1.s0']
    assert row['start_patch_sha256'] == sha256_text(given) and row['start_patch_chars'] == len(given)
    assert row['resolved'] is True and row['skipped'] is None and 'verify_only' not in row
    assert row['agent'] == {'error': None, 'patch_submitted': False} and row['patch_chars'] > 0
    # What the model's first command printed: the patched body, in a request that follows the first.
    printed = [str(m.get('content')) for m in start_run['seen'][1]['body']['messages'] if m.get('role') == 'tool']
    assert len(printed) == 1 and 'return 42' in printed[0] and 'return 41' not in printed[0]
    final = (arm / 'results' / 's0' / 'patches' / 'synth__start-1.patch').read_text()
    assert '-    return 41\n+    return 42\n' in final and len(final) == row['patch_chars']
    # The log that must stay empty in a verify-only run does see the calls of a model.
    assert f"('127.0.0.1', " in start_run['connects'].read_text()


def test_a_start_patch_that_does_not_apply_skips_its_session_with_the_reason_and_no_model_call(start_run):
    arm = start_run['working'] / 'stand'
    rows = {s['task']: s for s in read_jsonl(arm / 'sessions.jsonl')}
    skipped = rows['synth__stale-1']
    assert skipped['skipped'] == 'start_patch' and skipped['resolved'] is None and skipped['calls'] == 0
    assert 'git apply' in skipped['start_patch_error'] and 'patch failed' in skipped['start_patch_error']
    assert skipped['start_patch_sha256'] == sha256_text(start_run['patches']['synth__stale-1.s0'])
    # Every request the stand-in received belongs to the other session.
    assert len(start_run['seen']) == rows['synth__start-1']['calls'] > 0
    assert not (arm / 'results' / 's0' / 'patches' / 'synth__stale-1.patch').exists()
    summary = json.loads((arm / 'summary.json').read_text())
    assert summary['start_patch_skipped'] == 1 and summary['skipped_sessions'] == 0 and summary['sessions'] == 1
    assert '1 for a start patch that did not apply' in start_run['run'].stdout
    local = kt.summarize_output(start_run['working'], ['stand'], token_budget=1000, count_tokens=words)['stand']
    assert local['start_patch_skipped'] == 1 and local['ran_tasks'] == ['synth__start-1']
    assert kt.session_ending(skipped, []) == 'not run (start_patch)'


def test_a_session_that_ended_before_its_start_patch_was_tried_is_skipped_as_setup_not_as_a_patch(start_run):
    arm = start_run['working'] / 'stand'
    row = next(s for s in read_jsonl(arm / 'sessions.jsonl') if s['task'] == 'synth__broken-1')
    assert row['skipped'] == 'setup' and row['resolved'] is None and row['calls'] == 0
    assert 'start_patch_error' not in row and 'ContainerSetupError' in row['setup_error']
    assert row['start_patch_sha256'] == sha256_text(start_run['patches']['synth__broken-1.s0'])
    summary = json.loads((arm / 'summary.json').read_text())
    assert summary['setup_skipped'] == 1 and summary['start_patch_skipped'] == 1 and summary['skipped_sessions'] == 0
    assert '1 ended before their start patch was tried' in start_run['run'].stdout
    assert 'synth__broken-1: not run, it ended before its start patch was tried' in start_run['run'].stdout
    local = kt.summarize_output(start_run['working'], ['stand'], token_budget=1000, count_tokens=words)['stand']
    assert local['setup_skipped'] == 1 and local['start_patch_skipped'] == 1 and local['skipped_sessions'] == 0


# A harness build whose agent runner does not go through the name the kernel wraps: the function the Evaluator
# calls keeps the globals its module had when it was loaded.
UNHOOKED_HARNESS_STUB = """
import types

import swegemma.evaluate as _evaluate

_plain = _evaluate.run_agent_sandbox
_frozen = types.FunctionType(_plain.__code__, dict(_plain.__globals__), _plain.__name__, _plain.__defaults__,
                             _plain.__closure__)
_frozen.__kwdefaults__ = _plain.__kwdefaults__
_evaluate.run_agent_sandbox = _frozen
"""


def test_a_session_whose_start_patch_was_never_applied_makes_no_model_call(tmp_path):
    patches = {'synth__start-1.s0': answer_patch(42)}
    # The stub loads the harness before the kernel sets its own environment, so LiteLLM's switches are given here.
    result = kernel_run(tmp_path, IdleStandIn, [arm_entry('stand')], ('synth__start-1',), budget=1.0, concurrency=1,
                        start_patches=patches, extra_stub=CONNECT_LOG_STUB + UNHOOKED_HARNESS_STUB,
                        env_extra={'DEVOBOT_CONNECT_LOG': str(tmp_path / 'connects.txt'),
                                   'LITELLM_LOCAL_MODEL_COST_MAP': 'True', 'LITELLM_TELEMETRY': 'False',
                                   'OTEL_SDK_DISABLED': 'true'})
    run = result['run']
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    [row] = read_jsonl(result['working'] / 'stand' / 'sessions.jsonl')
    assert row['skipped'] == 'start_patch' and row['calls'] == 0 and row['resolved'] is None
    assert row['start_patch_error'] == 'the harness reached a model call without the start patch applied'
    assert result['seen'] == [] and not (tmp_path / 'connects.txt').exists()


def verify_only_kernel_run(tmp: Path, task_names: tuple, patches: dict[str, str], samples: int = 1,
                           named: dict | None = None, make_task: dict | None = None, extra_stub: str = '') -> dict:
    """The kernel script as a verify-only run on synthetic tasks, with the run.json the launcher writes: no key
    dataset, a made-up TEACHER_API_KEY and a model endpoint in the environment, a stand-in there that keeps what it
    receives, and a log of every socket connection. named replaces the hashes that run.json names; make_task names
    another maker than synthetic_task by task; extra_stub is more of the sitecustomize module."""
    owned = tmp / 'input' / 'datasets' / 'own'
    tasks = [(make_task or {}).get(name, synthetic_task)(tmp / 'repos' / name, name) for name in task_names]
    hashes = train_dataset(owned / 'devobot-train', [r for r, _ in tasks], {r['instance_id']: s for r, s in tasks})
    runs = owned / 'devobot-teacher-runs'
    runs.mkdir(parents=True)
    zip_dir(SUBMISSION, runs / 'submission.zip')
    written = write_start_patches(runs, patches)
    (runs / 'run.json').write_text(json.dumps({
        'label': 'verify-dry', 'arms': [kt.verify_only_arm()], 'task_ids': list(task_names), 'samples': samples,
        'seed': 0, 'concurrency': 2, 'sweep_arm': 'plain', **hashes, 'start_patches': named or written,
        'verify_only': True}, indent=1))
    stub = tmp / 'stub'
    stub.mkdir()
    (stub / 'sitecustomize.py').write_text(LOCAL_LITELLM_STUB + CONNECT_LOG_STUB + extra_stub)
    (stub / 'kaggle_secrets.py').write_text(KAGGLE_SECRETS_STUB)
    handler = type('Unused', (StandIn,), {'seen': []})
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    marker, connects = tmp / 'secrets-marker', tmp / 'connects.txt'
    env = {**os.environ, 'DEVOBOT_KAGGLE_INPUT': str(tmp / 'input'), 'DEVOBOT_KAGGLE_WORKING': str(tmp / 'working'),
           'DEVOBOT_TMP': str(tmp / 'tmp'), 'PYTHONPATH': str(stub), 'TEACHER_API_KEY': MADE_UP_TEACHER_KEY,
           'DEVOBOT_SECRETS_MARKER': str(marker), 'DEVOBOT_CONNECT_LOG': str(connects),
           'DEVOBOT_TEACHER_API_BASE': f'http://127.0.0.1:{server.server_port}/api/v1'}
    try:
        run = subprocess.run([sys.executable, str(TEACHER)], env=env, capture_output=True, text=True, timeout=900)
    finally:
        server.shutdown()
    return {'run': run, 'working': tmp / 'working', 'seen': list(handler.seen), 'marker': marker,
            'connects': connects, 'arm': tmp / 'working' / 'verify-only', 'patches': patches}


def untested_task(repo: Path, instance_id: str) -> tuple[dict, bytes]:
    """The synthetic task without its test patch: verification has nothing to run."""
    record, snapshot = synthetic_task(repo, instance_id)
    return {**record, 'test_patch': ''}, snapshot


@pytest.fixture(scope='module')
def verify_only_run(tmp_path_factory):
    """One verify-only kernel run of two samples: a task whose sample 0 has the fix and whose sample 1 has a patch
    that applies and fixes nothing, a task whose patch does not apply, and, each with the fix, a task whose snapshot
    is no archive and a task without a test patch."""
    stale, fix = answer_patch(42, old=7), answer_patch(42)
    names = ('synth__good-1', 'synth__stale-1', 'synth__broken-1', 'synth__untested-1')
    return verify_only_kernel_run(tmp_path_factory.mktemp('verify-only'), names, {
        'synth__good-1.s0': fix, 'synth__good-1.s1': answer_patch(40), 'synth__stale-1.s0': stale,
        'synth__stale-1.s1': stale, 'synth__broken-1.s0': fix, 'synth__broken-1.s1': fix,
        'synth__untested-1.s0': fix, 'synth__untested-1.s1': fix}, samples=2,
        make_task={'synth__broken-1': broken_task, 'synth__untested-1': untested_task})


def test_a_verify_only_run_records_the_verdict_of_each_start_patch(verify_only_run):
    run = verify_only_run['run']
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    rows = {(s['task'], s['sample']): s for s in read_jsonl(verify_only_run['arm'] / 'sessions.jsonl')}
    assert len(rows) == 8
    for (task, sample), row in rows.items():
        given = verify_only_run['patches'][f'{task}.s{sample}']
        assert row['verify_only'] is True and row['calls'] == 0 and row['dollars'] == 0
        assert row['start_patch_sha256'] == sha256_text(given) and row['start_patch_chars'] == len(given)
    fixed, unfixed = rows[('synth__good-1', 0)], rows[('synth__good-1', 1)]
    assert fixed['resolved'] is True and unfixed['resolved'] is False
    for row in (fixed, unfixed):
        assert row['skipped'] is None and row['model_error'] is None and row['seconds'] > 0
        assert 'no_verdict' not in row and 'no_verdict_reason' not in row
        assert row['patch_chars'] == row['start_patch_chars'] and row['llm_calls'] == 0 and row['tool_calls'] == 0
    saved = verify_only_run['arm'] / 'results' / 's0' / 'patches' / 'synth__good-1.patch'
    assert saved.read_text() == verify_only_run['patches']['synth__good-1.s0']
    summary = json.loads((verify_only_run['arm'] / 'summary.json').read_text())
    assert summary['sessions'] == 6 and summary['resolved'] == 1 and summary['calls'] == 0
    assert summary['cap_usd'] is None and summary['failure'] is None


def test_a_verify_only_session_whose_verification_ran_no_test_has_no_verdict_and_the_reason(verify_only_run):
    rows = {(s['task'], s['sample']): s for s in read_jsonl(verify_only_run['arm'] / 'sessions.jsonl')}
    for task, needle in (('synth__broken-1', 'raised ContainerSetupError'),
                         ('synth__untested-1', 'Missing test specification')):
        for sample in (0, 1):
            row = rows[(task, sample)]
            assert row['no_verdict'] is True and row['resolved'] is None and row['skipped'] is None
            assert needle in row['no_verdict_reason'] and row['verify_only'] is True
    summary = json.loads((verify_only_run['arm'] / 'summary.json').read_text())
    assert summary['no_verdict_sessions'] == 4 and summary['resolved'] == 1 and summary['setup_skipped'] == 0
    assert '4 verified without a verdict' in verify_only_run['run'].stdout
    assert 'synth__broken-1: no verdict' in verify_only_run['run'].stdout
    local = kt.summarize_output(verify_only_run['working'], ['verify-only'], token_budget=1000,
                                count_tokens=words)['verify-only']
    assert local['no_verdict_sessions'] == 4 and local['start_patch_skipped'] == 2 and local['sessions'] == 6
    assert local['verified'] == ['synth__good-1']


def test_a_verify_only_patch_that_does_not_apply_is_a_skipped_session_with_the_reason(verify_only_run):
    rows = [s for s in read_jsonl(verify_only_run['arm'] / 'sessions.jsonl') if s['task'] == 'synth__stale-1']
    assert sorted(s['sample'] for s in rows) == [0, 1]
    for row in rows:
        assert row['skipped'] == 'start_patch' and row['resolved'] is None
        assert row['start_patch_error'].startswith('Failed to apply agent patch') and 'git apply' in \
            row['start_patch_error']
    summary = json.loads((verify_only_run['arm'] / 'summary.json').read_text())
    assert summary['start_patch_skipped'] == 2 and summary['skipped_sessions'] == 0


def test_a_verify_only_run_reads_no_key_and_contacts_no_server(verify_only_run):
    run = verify_only_run['run']
    assert verify_only_run['seen'] == [] and not verify_only_run['connects'].exists()
    assert not verify_only_run['marker'].exists(), 'read_key was reached in a verify-only run'
    assert 'no key: a verify-only run calls no model' in run.stdout and 'key from' not in run.stdout
    assert not (verify_only_run['arm'] / 'calls.jsonl').exists()
    for where, data in all_output_bytes(verify_only_run):
        assert MADE_UP_TEACHER_KEY.encode() not in data and b'[key withheld]' not in data, where
    meta = json.loads((verify_only_run['working'] / 'run_meta.json').read_text())
    assert meta['run_cfg']['verify_only'] is True and meta['key_source'].startswith('no key')
    assert [a['arm'] for a in meta['arms']] == ['verify-only'] and meta['dollars'] == 0


def test_the_kernel_refuses_a_start_patch_file_that_run_json_does_not_name(tmp_path):
    patches = {'synth__good-1.s0': answer_patch(42)}
    result = verify_only_kernel_run(tmp_path, ('synth__good-1',), patches,
                                    named={'synth__good-1.s0': sha256_text(answer_patch(40))})
    run = result['run']
    assert run.returncode == 1 and not (result['working'] / 'verify-only').exists()
    lines = [line for line in run.stdout.splitlines() if 'run refused, nothing run:' in line]
    assert len(lines) == 1 and 'start_patches.json does not hold the start patch' in lines[0]
    assert 'synth__good-1.s0' in lines[0]


@pytest.mark.parametrize('change, needle', [
    ({'start_patches': {'synth__good-1.s0': 'a' * 64, 'synth__good-1.s1': 'b' * 64}}, 'exactly the sessions'),
    ({'budget_usd': 1.0}, 'a verify-only run has no budget_usd'),
    ({'arms': [arm_entry('stand')]}, 'a verify-only run has exactly the arm'),
    ({'verify_only': False}, 'must be true'),
    ({'start_patches': None}, 'start_patches must be an object of sha256 by session, not NoneType'),
    ({'start_patches': {'synth__good-1.s0': 7}}, 'start_patches must be an object of sha256 by session'),
    ({'clues': {'synth__good-1': 'a' * 64}}, 'a verify-only run has no clues'),
], ids=['other-sessions', 'budget', 'model-arm', 'false', 'null-patches', 'number-for-a-hash', 'clues'])
def test_the_kernel_refuses_a_verify_only_run_json_that_names_a_model_or_other_sessions(tmp_path, change, needle):
    owned = tmp_path / 'input' / 'datasets' / 'own'
    (owned / 'devobot-teacher-runs').mkdir(parents=True)
    (owned / 'devobot-train').mkdir()
    cfg = {'label': 'verify-dry', 'arms': [kt.verify_only_arm()], 'task_ids': ['synth__good-1'], 'samples': 1,
           'seed': 0, 'concurrency': 1, 'sweep_arm': 'plain', 'start_patches': {'synth__good-1.s0': 'a' * 64},
           'verify_only': True, **change}
    (owned / 'devobot-teacher-runs' / 'run.json').write_text(json.dumps(cfg))
    stub = tmp_path / 'stub'
    stub.mkdir()
    (stub / 'sitecustomize.py').write_text(LOCAL_LITELLM_STUB)
    env = {**os.environ, 'DEVOBOT_KAGGLE_INPUT': str(tmp_path / 'input'), 'PYTHONPATH': str(stub),
           'DEVOBOT_KAGGLE_WORKING': str(tmp_path / 'working'), 'DEVOBOT_TMP': str(tmp_path / 'tmp')}
    run = subprocess.run([sys.executable, str(TEACHER)], env=env, capture_output=True, text=True, timeout=300)
    assert run.returncode == 1 and not (tmp_path / 'working').exists()
    lines = [line for line in run.stdout.splitlines() if 'run refused, nothing run:' in line]
    assert len(lines) == 1 and needle in lines[0]


# Start patches: the harness build, a served run at concurrency 3, protected files


# The harness reports another version than the one a run with start patches was written against.
OTHER_HARNESS_STUB = """
import importlib.metadata as _metadata

_plain_version = _metadata.version


def _version(name):
    return '0.2.12' if name == 'swegemma' else _plain_version(name)


_metadata.version = _version
"""
# A harness build without one name: {module} of swegemma.harness loses {name} once the harness is loaded.
MISSING_NAME_STUB = """
import swegemma.evaluate
import swegemma.harness.{module} as _module

del _module.{name}
"""
# A stub that loads the harness does so before the kernel sets its own environment, so LiteLLM's switches go here.
HARNESS_ENV = {'LITELLM_LOCAL_MODEL_COST_MAP': 'True', 'LITELLM_TELEMETRY': 'False', 'OTEL_SDK_DISABLED': 'true'}


def refusals(run) -> list[str]:
    return [line for line in run.stdout.splitlines() if 'run refused, nothing run:' in line]


def test_the_kernel_refuses_start_patches_on_another_harness_build_before_any_session(tmp_path):
    result = verify_only_kernel_run(tmp_path, ('synth__good-1',), {'synth__good-1.s0': answer_patch(42)},
                                    extra_stub=OTHER_HARNESS_STUB)
    run = result['run']
    assert run.returncode == 1 and not (result['working'] / 'verify-only').exists()
    [line] = refusals(run)
    assert 'a run with start patches needs swegemma 0.2.11' in line and 'installed: 0.2.12' in line


def test_a_run_without_start_patches_is_untouched_by_another_harness_build(tmp_path):
    result = kernel_run(tmp_path, StandIn, [arm_entry('stand')], ('synth__flat-1',), budget=1.0, concurrency=1,
                        extra_stub=OTHER_HARNESS_STUB)
    run = result['run']
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    assert 'swegemma 0.2.12' in run.stdout and refusals(run) == []
    [row] = read_jsonl(result['working'] / 'stand' / 'sessions.jsonl')
    assert row['resolved'] is True and row['skipped'] is None and 'start_patch_sha256' not in row


@pytest.mark.parametrize('module, name', [('agent_runner', 'setup_baseline_commit'),
                                          ('container_setup', 'apply_patch_in_container')])
def test_the_kernel_refuses_start_patches_on_a_harness_without_a_name_it_needs(tmp_path, module, name):
    result = kernel_run(tmp_path, IdleStandIn, [arm_entry('stand')], ('synth__start-1',), budget=1.0, concurrency=1,
                        start_patches={'synth__start-1.s0': answer_patch(42)}, env_extra=HARNESS_ENV,
                        extra_stub=MISSING_NAME_STUB.format(module=module, name=name))
    run = result['run']
    assert run.returncode == 1 and result['seen'] == [] and not (result['working'] / 'stand').exists()
    [line] = refusals(run)
    assert 'this harness build lacks a name that a run with start patches needs' in line and name in line
    assert 'Traceback' not in run.stderr


class IdleServedStandIn(ServedStandIn):
    """The vLLM stand-in with a model that prints the task's file in its first call and then only writes text. The
    first call of a session is held until the first call of another session is there too, so two sessions are in
    flight together, each with its workspace set up; met counts the calls that were answered that way."""

    pair = threading.Barrier(2, timeout=120)
    met: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        type(self).seen.append({'method': 'POST', 'path': self.path, 'body': body,
                                'auth': self.headers.get('Authorization')})
        if not self.authorised():
            return
        if any(m.get('role') == 'tool' for m in body['messages']):
            message, reason = {'role': 'assistant', 'content': 'Nothing to change.'}, 'stop'
        else:
            try:
                self.pair.wait()
                self.met.append(self.path)
            except threading.BrokenBarrierError:
                pass
            message, reason = {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'call_a', 'type': 'function', 'function': {'name': 'run_command', 'arguments': json.dumps(
                    {'command': 'cat devset_synth_flat/__init__.py'})}}]}, 'tool_calls'
        self.reply(200, {'id': f'r{len(type(self).seen)}', 'object': 'chat.completion', 'created': 1,
                         'model': body['model'], 'usage': {'prompt_tokens': 900, 'completion_tokens': 40,
                                                           'total_tokens': 940},
                         'choices': [{'index': 0, 'finish_reason': reason, 'message': message}]})


SERVED_START_VALUES = {('synth__one-1', 0): 42, ('synth__one-1', 1): 43, ('synth__two-1', 0): 44,
                       ('synth__two-1', 1): 45}


@pytest.fixture(scope='module')
def served_start_run(tmp_path_factory):
    """One served kernel run of an idle model at concurrency 3: two tasks, two samples, and for each of the four
    sessions a start patch of its own, which makes answer() return 42, 43, 44 or 45."""
    patches = {f'{task}.s{sample}': answer_patch(value) for (task, sample), value in SERVED_START_VALUES.items()}
    return {**served_kernel_run(tmp_path_factory.mktemp('served-start'), G31_ENTRY, samples=2, concurrency=3,
                                task_names=('synth__one-1', 'synth__two-1'), start_patches=patches,
                                stand_in=IdleServedStandIn), 'patches': patches, 'met': list(IdleServedStandIn.met)}


def test_each_session_of_a_served_run_at_concurrency_3_starts_on_and_ends_with_its_own_patch(served_start_run):
    run, arm = served_start_run['run'], served_start_run['arm']
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    rows = {(s['task'], s['sample']): s for s in read_jsonl(arm / 'sessions.jsonl')}
    calls = kt.session_requests(read_jsonl(arm / 'calls.jsonl'))
    assert set(rows) == set(SERVED_START_VALUES)
    for (task, sample), value in SERVED_START_VALUES.items():
        row, given = rows[(task, sample)], served_start_run['patches'][f'{task}.s{sample}']
        others = [f'return {v}' for v in (41, *SERVED_START_VALUES.values()) if v != value]
        assert row['start_patch_sha256'] == sha256_text(given) and row['start_patch_chars'] == len(given)
        assert row['skipped'] is None and row['resolved'] is (value == 42)
        assert row['agent'] == {'error': None, 'patch_submitted': False}
        # What the session's one command printed, as every later request of the session carries it.
        printed = [str(m.get('content')) for c in calls if (c['task'], c['sample']) == (task, sample)
                   for m in c['messages'] if m.get('role') == 'tool']
        assert printed and all(f'return {value}' in p and not any(o in p for o in others) for p in printed)
        final = (arm / 'results' / f's{sample}' / 'patches' / f'{task}.patch').read_text()
        assert f'-    return 41\n+    return {value}\n' in final and len(final) == row['patch_chars']
        assert not any(f'+    {o}' in final for o in others)
    summary = json.loads((arm / 'summary.json').read_text())
    assert summary['sessions'] == 4 and summary['resolved'] == 1 and summary['start_patch_skipped'] == 0


def test_the_two_tasks_of_a_sample_of_that_served_run_were_in_flight_together(served_start_run):
    # Each of the four sessions had its first call answered only once another session's first call had arrived.
    assert len(served_start_run['met']) == 4
    assert len([s for s in served_start_run['seen'] if s['method'] == 'POST']) == 20


def test_a_served_run_with_start_patches_uploads_them_beside_the_token(train_lists, monkeypatch, tmp_path):
    seen, uploaded = [], {}
    monkeypatch.setattr(kt.ke, 'kaggle', uploading_kaggle(seen, uploaded))
    folder = patch_folder(tmp_path / 'patches', {'o__r0-0.s0.patch': answer_patch(42),
                                                 'o__r0-0.s1.patch': answer_patch(43)})
    zipped = zip_dir(G31_ENTRY, tmp_path / 'submission.zip')
    kt.main([*served_args(train_lists, submission=zipped, concurrency='3', samples='2'), '--start-patches',
             str(folder)])
    assert set(uploaded) == {'run.json', 'submission.zip', 'dataset-metadata.json', 'start_patches.json',
                             'served_token.txt'}
    run = json.loads(uploaded['run.json'])
    assert run['served'] == {'base': 'http://203.0.113.7:41234/v1', 'model': 'g31a'}
    assert run['arms'] == [kt.served_arm('g31a')] and run['samples'] == 2 and run['concurrency'] == 3
    assert run['start_patches'] == {'o__r0-0.s0': sha256_text(answer_patch(42)),
                                    'o__r0-0.s1': sha256_text(answer_patch(43))}
    assert run['start_patch_stripped_files'] == {'o__r0-0.s0': 0, 'o__r0-0.s1': 0}
    assert not {'verify_only', 'budget_usd'} & set(run)
    assert json.loads(uploaded['start_patches.json']) == {'o__r0-0.s0': answer_patch(42),
                                                          'o__r0-0.s1': answer_patch(43)}
    assert TOKEN.encode() not in uploaded['start_patches.json'] + uploaded['run.json']
    push = next(a for a in seen if a[:2] == ('kernels', 'push'))
    text = (Path(push[push.index('-p') + 1]) / 'teacher.py').read_text()
    assert f"EXPECTED_TOKEN_SHA256 = '{hashlib.sha256((TOKEN + chr(10)).encode()).hexdigest()}'" in text
    assert f"EXPECTED_RUN_SHA256 = '{hashlib.sha256(uploaded['run.json']).hexdigest()}'" in text


PROTECTED = ('conftest.py', 'pkg/conftest.py', 'pytest.ini', 'pyproject.toml', 'tox.ini', 'setup.cfg', '.pytest.ini',
             'sitecustomize.py', 'usercustomize.py', '_swegemma_stubs.py', 'x.pth', 'pkg/test_x.py', 'pkg/x_test.py',
             'tests/helpers.py', 'pkg/Test/util.py', 'a/testing/b/c.py')
UNPROTECTED = ('pkg/x.py', 'setup.py', 'tests/data.json', 'pkg/tests.py', 'docs/test_x.md', 'pkg/contest.py',
               'pkg/latest/x.py', 'README.md')


@pytest.mark.parametrize('path', PROTECTED + UNPROTECTED)
def test_a_path_is_protected_exactly_when_the_harness_strips_it(path):
    from swegemma.harness.verification import _is_protected_test_or_config_path

    assert kt.protected_path(path) is (path in PROTECTED)
    assert kt.protected_path(path) is _is_protected_test_or_config_path(path)


PLAIN_DIFF = '--- a/pkg/x.py\n+++ b/pkg/x.py\n@@ -1 +1 @@\n-a\n+b\n--- a/tests/test_x.py\n+++ b/tests/test_x.py\n' \
             '@@ -1 +1 @@\n-a\n+b\n'
# A removed line that reads like a file header, inside a hunk of a source file.
HEADER_IN_HUNK = ('diff --git a/pkg/x.py b/pkg/x.py\n--- a/pkg/x.py\n+++ b/pkg/x.py\n@@ -1,2 +1,1 @@\n'
                  '--- a/tests/test_y.py\n keep\n')
RENAME = 'diff --git a/pkg/x.py b/tests/test_x.py\nsimilarity index 100%\nrename from pkg/x.py\n' \
         'rename to tests/test_x.py\n'
QUOTED = 'diff --git "a/pkg/sp ace.py" "b/pkg/sp ace.py"\n--- "a/pkg/sp ace.py"\n+++ "b/pkg/sp ace.py"\n' \
         '@@ -1 +1 @@\n-a\n+b\n'
NEW_TEST = 'diff --git a/tests/test_new.py b/tests/test_new.py\nnew file mode 100644\n--- /dev/null\n' \
           '+++ b/tests/test_new.py\n@@ -0,0 +1 @@\n+x = 1\n'


@pytest.mark.parametrize('text, stripped, files', [
    (answer_patch(42), 0, 1),
    (file_patch('pkg/x.py') + file_patch('tests/test_x.py') + file_patch('setup.cfg'), 2, 3),
    (file_patch('tests/test_x.py') + file_patch('conftest.py'), 2, 2),
    (PLAIN_DIFF, 1, 2),
    (HEADER_IN_HUNK, 0, 1),
    (RENAME, 1, 1),
    (QUOTED + NEW_TEST, 1, 2),
    ('a note before the patch\n' + file_patch('pkg/x.py'), 0, 1),
], ids=['source', 'source-test-config', 'tests-only', 'no-git-header', 'header-in-hunk', 'rename-into-tests',
        'quoted-and-new-test', 'preamble'])
def test_the_count_of_stripped_files_is_what_the_harness_strips_from_the_patch(text, stripped, files):
    from swegemma.harness.verification import strip_protected_files_from_patch

    assert kt.stripped_files(text) == (stripped, files)
    kept = strip_protected_files_from_patch(text)
    assert (kept == '') is (stripped == files) and (kept == text) is (stripped == 0)
    # What the harness keeps is the patch without the stripped files.
    assert kt.stripped_files(kept) == ((0, files - stripped) if kept else (0, 0))


def test_a_run_warns_of_start_patches_with_stripped_files_and_counts_them_in_run_json(train_lists, monkeypatch,
                                                                                      tmp_path, capsys):
    seen, uploaded = [], {}
    monkeypatch.setattr(kt.ke, 'kaggle', uploading_kaggle(seen, uploaded))
    mixed = answer_patch(42) + file_patch('tests/test_x.py') + file_patch('setup.cfg')
    folder = patch_folder(tmp_path / 'patches', {'o__r0-0.patch': mixed, 'o__r1-1.patch': answer_patch(42)})
    zipped = zip_dir(SUBMISSION, tmp_path / 'submission.zip')
    kt.main(verify_only_args(train_lists, folder, tasks=('o__r0-0', 'o__r1-1'), submission=zipped))
    run = json.loads(uploaded['run.json'])
    assert run['start_patch_stripped_files'] == {'o__r0-0.s0': 2, 'o__r1-1.s0': 0}
    assert json.loads(uploaded['start_patches.json'])['o__r0-0.s0'] == mixed
    warnings = [line for line in capsys.readouterr().out.splitlines()
                if line.startswith('warning:') and 'start patches' in line]
    assert len(warnings) == 1 and '1 of 2 start patches' in warnings[0] and 'o__r0-0.s0 (2 files)' in warnings[0]
    assert 'o__r1-1' not in warnings[0]


def test_summary_counts_setup_skips_and_sessions_without_a_verdict_apart(tmp_path):
    setup = {**session_row('b', resolved=None, skipped='setup'), 'setup_error': 'Snapshot file not found: b.tgz'}
    no_verdict = {**session_row('c', resolved=None), 'no_verdict': True, 'no_verdict_reason': 'Evaluation error: x'}
    write_arm(tmp_path, 'verify-only', [session_row('a'), session_row('d', resolved=False), setup, no_verdict,
                                        session_row('e', resolved=None, skipped='budget')], [])
    arm = kt.summarize_output(tmp_path, ['verify-only'], token_budget=1000, count_tokens=words)['verify-only']
    assert arm['setup_skipped'] == 1 and arm['no_verdict_sessions'] == 1 and arm['skipped_sessions'] == 1
    assert arm['start_patch_skipped'] == 0 and arm['sessions'] == 3 and arm['verified'] == ['a']


# Clues: one more sentence at the end of a task's statement


CLUES = {'synth__flat-1': 'The fix is in devset_synth_flat/__init__.py.',
         'synth__clue-2': 'Change one number in answer().'}
STATEMENT = 'answer() should return 42'


def clue_args(lists, tmp: Path, clues, tasks=('o__r0-0', 'o__r1-1'), **kwargs) -> list[str]:
    """run_args with --clues: clues is the file's text, else the object it holds, else None for no file."""
    path = tmp / 'clues.json'
    if clues is not None:
        path.write_text(clues if isinstance(clues, str) else json.dumps(clues))
    return [*run_args(lists, list(tasks), **kwargs), '--clues', str(path)]


def test_a_run_with_clues_uploads_them_and_names_their_hashes(train_lists, monkeypatch, tmp_path):
    seen, uploaded = [], {}
    monkeypatch.setattr(kt.ke, 'kaggle', uploading_kaggle(seen, uploaded))
    clues = {'o__r1-1': 'The fix is in pkg/x.py.', 'o__r0-0': 'x' * 600}
    zipped = zip_dir(SUBMISSION, tmp_path / 'submission.zip')
    kt.main(clue_args(train_lists, tmp_path, clues, submission=zipped, budget=0.5))
    assert set(uploaded) == {'run.json', 'submission.zip', 'dataset-metadata.json', 'clues.json'}
    assert json.loads(uploaded['clues.json']) == clues
    run = json.loads(uploaded['run.json'])
    assert run['clues'] == {'o__r0-0': sha256_text('x' * 600), 'o__r1-1': sha256_text('The fix is in pkg/x.py.')}
    assert run['task_ids'] == ['o__r0-0', 'o__r1-1'] and run['budget_usd'] == 0.5 and 'start_patches' not in run
    assert json.loads((kt.RUNS_DIR / 'teacher-x' / 'run.json').read_text()) == run


@pytest.mark.parametrize('clues, needle', [
    (None, 'expected a JSON object {task_id: text}'),
    ('{"o__r0-0": ', 'expected a JSON object {task_id: text}'),
    ('["o__r0-0", "o__r1-1"]', 'expected a JSON object {task_id: text}'),
    ({'o__r0-0': 'Look at answer().', 'o__r1-1': 7}, 'expected a JSON object {task_id: text}'),
    ({'o__r0-0': 'Look at answer().'}, 'no clue for o__r1-1'),
    ({'o__r0-0': 'a', 'o__r1-1': 'b', 'o__r2-2': 'c'}, 'o__r2-2 is not a task of the run'),
    ({'o__r0-0': 'a', 'o__r1-1': ' \t'}, 'the clue of o__r1-1 is empty'),
    ({'o__r0-0': 'a', 'o__r1-1': 'x' * 601}, 'the clue of o__r1-1 has 601 characters, more than 600'),
    ({'o__r0-0': 'a', 'o__r1-1': 'one\ntwo'}, 'the clue of o__r1-1 has a newline'),
], ids=['no-file', 'not-json', 'a-list', 'a-number-for-a-text', 'a-task-without-a-clue', 'a-task-outside-the-run',
        'empty', 'too-long', 'newline'])
def test_a_run_refuses_unusable_clues_before_any_upload(train_lists, tmp_path, clues, needle):
    with pytest.raises(SystemExit) as exc:
        kt.main(clue_args(train_lists, tmp_path, clues))
    assert needle in str(exc.value) and '--clues' in str(exc.value)
    assert train_lists['calls'] == [] and not (kt.RUNS_DIR / 'teacher-x').exists()


@pytest.fixture(scope='module')
def clue_run(tmp_path_factory):
    """One kernel run of two samples of two synthetic tasks, each task with a clue of its own."""
    return kernel_run(tmp_path_factory.mktemp('clues'), StandIn, [arm_entry('stand')], tuple(CLUES), budget=1.0,
                      concurrency=1, samples=2, clues=CLUES)


def statement_texts(received: dict) -> list[str]:
    """The message texts of a request the stand-in received that hold the synthetic task's statement."""
    return [text for m in received['body']['messages'] if STATEMENT in (text := json.dumps(m.get('content')))]


def test_every_request_of_a_session_holds_the_statement_ending_with_the_clue_of_its_task(clue_run, dry_run):
    run = clue_run['run']
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    rows, seen = read_jsonl(clue_run['working'] / 'stand' / 'calls.jsonl'), clue_run['seen']
    # At concurrency 1 the rows are in the order the stand-in received the requests.
    assert [r['messages'] for r in kt.session_requests(rows)] == [s['body']['messages'] for s in seen]
    assert {(r['task'], r['sample']) for r in rows} == {(task, sample) for task in CLUES for sample in (0, 1)}
    for row, received in zip(rows, seen):
        texts = statement_texts(received)
        ending = json.dumps(f'{STATEMENT}\n\n{CLUES[row["task"]]}\n')[1:-1]
        assert texts and all(text.count(STATEMENT) == text.count(ending) for text in texts), (row['task'], texts)
    # The first request of a session is that of the same task without a clue, with the clue after the statement.
    plain = json.dumps(dry_run['seen'][0]['body']['messages'])
    first = next(s for r, s in zip(rows, seen) if r['task'] == 'synth__flat-1')
    assert STATEMENT in plain and json.dumps(first['body']['messages']) == plain.replace(
        STATEMENT, json.dumps(f'{STATEMENT}\n\n{CLUES["synth__flat-1"]}')[1:-1])


def test_each_session_row_of_a_run_with_clues_holds_the_hash_and_length_of_its_clue(clue_run):
    rows = read_jsonl(clue_run['working'] / 'stand' / 'sessions.jsonl')
    assert sorted((r['task'], r['sample']) for r in rows) == sorted((task, sample) for task in CLUES
                                                                    for sample in (0, 1))
    for row in rows:
        clue = CLUES[row['task']]
        assert row['clue_sha256'] == sha256_text(clue) and row['clue_chars'] == len(clue)
        assert row['resolved'] is True and row['skipped'] is None and row['calls'] > 0


def test_a_run_without_clues_leaves_the_statement_as_the_task_has_it(dry_run):
    # In the harness's prompt its own next part follows the statement.
    prompts = [m['content'] for m in dry_run['seen'][0]['body']['messages'] if m.get('role') == 'user']
    assert len(prompts) == 1 and f'Problem Statement:\n{STATEMENT}\n\n## Task Budget' in prompts[0], prompts
    assert all('clue_sha256' not in row and 'clue_chars' not in row
               for row in read_jsonl(dry_run['working'] / 'stand' / 'sessions.jsonl'))
    assert 'clues' not in json.loads((dry_run['working'] / 'run_meta.json').read_text())['run_cfg']


def test_the_kernel_refuses_a_clue_file_that_run_json_does_not_name(tmp_path):
    result = kernel_run(tmp_path, StandIn, [arm_entry('stand')], ('synth__flat-1',), budget=1.0, concurrency=1,
                        clues={'synth__flat-1': 'The clue of an earlier run.'},
                        run_extra={'clues': {'synth__flat-1': sha256_text('The clue of this run.')}})
    run = result['run']
    assert run.returncode == 1 and result['seen'] == [] and not (result['working'] / 'stand').exists()
    [line] = refusals(run)
    assert 'clues.json does not hold the clue that run.json names for synth__flat-1' in line


@pytest.mark.parametrize('clues, needle', [
    ({'synth__other-1': 'a' * 64}, 'clues must name exactly the tasks of the run'),
    ({'synth__flat-1': 'a' * 64, 'synth__other-1': 'b' * 64}, 'clues must name exactly the tasks of the run'),
    (None, 'clues must be an object of sha256 by task id, not NoneType'),
    ({'synth__flat-1': 7}, 'clues must be an object of sha256 by task id'),
], ids=['another-task', 'one-task-more', 'null', 'number-for-a-hash'])
def test_the_kernel_refuses_a_run_json_whose_clues_are_not_those_of_its_tasks(tmp_path, clues, needle):
    result = kernel_run(tmp_path, StandIn, [arm_entry('stand')], ('synth__flat-1',), budget=1.0, concurrency=1,
                        clues={'synth__flat-1': 'The clue of this run.'}, run_extra={'clues': clues})
    run = result['run']
    assert run.returncode == 1 and result['seen'] == [] and not (result['working'] / 'stand').exists()
    [line] = refusals(run)
    assert needle in line
