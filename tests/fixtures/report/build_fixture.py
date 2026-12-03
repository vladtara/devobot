"""Build the tools/report.py fixture run through the harness's own writers.

Traces go through adk_eval_core SessionTrace.record_event with real ADK events and
swegemma save_trace_artifact; task results through swegemma TaskResult and
save_results. run_meta.json and llm_calls.json follow notebooks/eval/eval.py, which
cannot be imported off Kaggle, so their layout is copied from that file.

  .venv/bin/python tests/fixtures/report/build_fixture.py
"""

from __future__ import annotations

import json
import sys
import types as pytypes
from pathlib import Path

import adk_eval_core.tracing.trace as trace_module
from adk_eval_core.tracing import SessionTrace
from google.adk.events import Event
from google.genai import types
from swegemma.harness.verification import save_trace_artifact
from swegemma.models import EvaluationResult, TaskResult
from swegemma.results import save_results

HERE = Path(__file__).resolve().parent
RUN_NAME = 'fx-run'
REPO = 'demo/pkg'
SCRIPT_START = 1_800_000_000.0
FIRST_TASK = SCRIPT_START + 1000.0
SETUP_S = 10.0
BUDGETS = {'timeout_seconds': 120, 'max_tool_calls': 30, 'max_time_minutes': 7.0, 'max_turns': 60}
MAX_OUTPUT = 4096
# The summarizer's prompt size; no agent call in the fixture has it.
SUMMARY_PROMPT = 999

TEST_PATCH = ('--- a/tests/test_core.py\n+++ b/tests/test_core.py\n@@ -1,2 +1,5 @@\n import pkg\n \n'
              '+\n+def test_fix():\n+    assert pkg\n')
GOLD_LOAD = ('--- a/pkg/core.py\n+++ b/pkg/core.py\n@@ -10,6 +10,7 @@ def load(path):\n'
             '     data = read(path)\n     if not data:\n         return None\n+    data = data.strip()\n'
             '     return parse(data)\n \n \n')
NO_MATCH = ("Failed to replace: old_string not found. Ensure you're not escaping content incorrectly "
            'and check whitespace, indentation, and context.')
MISSING_ARG = ('Invoking `edit_file()` failed as the following mandatory input parameters are not present:\n'
               'old_string\nYou could retry calling this tool, but it is IMPORTANT for you to provide all the '
               'mandatory parameters.')
UNKNOWN_TOOL = ("Tool 'search_code' not found.\nAvailable tools: run_command, read_file, edit_file, write_file, "
                'get_status, submit_patch\n\nPossible causes:\n  1. LLM hallucinated the function name')
NUDGE = ('Please continue your work using the available tools, or call submit_patch when you have completed '
         'and verified your changes.')
NUDGE_LENGTH = ('Your previous response reached the token limit while thinking before a tool call was completed. '
                'Do NOT repeat your analysis in thought')
OVERFLOW = ("Sandbox execution error: litellm.ContextWindowExceededError: litellm.BadRequestError: "
            "ContextWindowExceededError: OpenAIException - This model's maximum context length is 32768 tokens. "
            'However, your request has 33012 input tokens.')
CONNECTION = ('Sandbox execution error: litellm.APIConnectionError: APIConnectionError: OpenAIException - '
              'Connection error.')


def git_patch(path: str, body: str) -> str:
    return f'diff --git a/{path} b/{path}\nindex 3f1c2aa..8b0d9e1 100644\n--- a/{path}\n+++ b/{path}\n{body}'


def ok(**fields) -> dict:
    return {'status': 'ok', **fields}


def edit_ok(path: str) -> dict:
    return ok(filepath=path, occurrences=1, strategy='exact', diff='@@ edited @@', is_truncated=False)


def call(t, name, args, thought=None, completion=120):
    return (t, 'call', name, args, thought, completion)


def resp(t, name, payload):
    return (t, 'resp', name, payload)


def turn_cap_events() -> list:
    events = []
    for k in range(60):
        t = 3.0 * (k + 1)
        name = 'read_file' if k % 3 == 0 else 'get_status'
        args = {'filepath': f'pkg/mod{k}.py'} if name == 'read_file' else {}
        events += [call(t, name, args), resp(t + 0.5, name, ok())]
    return events


def tool_cap_events() -> list:
    events = [
        call(5, 'search_code', {'query': 'split_options'}),
        resp(6, 'search_code', {'status': 'error', 'error_type': 'ValueError', 'error': UNKNOWN_TOOL}),
        call(10, 'edit_file', {'filepath': 'pkg/other.py', 'new_string': 'raw = raw.strip()'}),
        resp(11, 'edit_file', {'error': MISSING_ARG}),
        call(20, 'write_file', {'filepath': 'tests/test_util.py', 'content': 'def test_split():\n    pass\n'}),
        resp(21, 'write_file', ok(filepath='tests/test_util.py', size=30)),
        call(40, 'edit_file', {'filepath': '/workspace/pkg/other.py', 'old_string': 'return raw',
                               'new_string': 'raw = raw.replace(" ", "")\n    return raw'}),
        resp(41, 'edit_file', edit_ok('/workspace/pkg/other.py')),
    ]
    for k in range(28):
        t = 50.0 + 3 * k
        events += [call(t, 'run_command', {'command': f'python -c "import pkg; print({k})"'}),
                   resp(t + 1, 'run_command', ok(stdout=str(k), stderr='', exit_code=0))]
    events += [
        call(140, 'edit_file', {'filepath': 'pkg/other.py', 'old_string': 'a', 'new_string': 'b'}),
        resp(140.2, 'edit_file', {'status': 'error', 'error_type': 'BudgetExceeded',
                                  'error_message': 'Tool call budget exhausted (30 calls)'}),
        (149, 'final', 'I am out of tool calls.'),
    ]
    return events


TASKS = [
    {
        'id': 'fx_submit', 'resolved': True, 'exit': 0, 'agent_s': 66.0, 'verify_s': 30.0, 'tool_calls': 5,
        'agent_error': None, 'submitted': True, 'stripped': [], 'compactions': [30],
        'gold': GOLD_LOAD,
        'patch': git_patch('pkg/core.py', '@@ -11,4 +11,5 @@ def load(path):\n     if not data:\n'
                                          '         return None\n+    data = data.strip()\n'
                                          '     return parse(data)\n \n'),
        'events': [
            call(5, 'read_file', {'filepath': 'pkg/core.py', 'start_line"': 10}, thought='Read the loader first.',
                 completion=1100),
            resp(6, 'read_file', ok(filepath='pkg/core.py', content='...', start_line=1, end_line=40,
                                    total_lines=40, is_truncated=False)),
            call(10, 'write_file', {'filepath': '/tmp/repro.py', 'content': 'import pkg\n'}),
            resp(10.5, 'write_file', {'status': 'error', 'error_type': 'FileWriteError',
                                      'error_message': "Path traversal detected: '/tmp/repro.py' escapes workspace root."}),
            call(20, 'edit_file', {'filepath': 'pkg/core.py', 'old_string': '        return None\n',
                                   'new_string': '        return None\n    data = data.strip()\n'}),
            resp(21, 'edit_file', edit_ok('pkg/core.py')),
            call(40, 'run_command', {'command': 'python -c "import pkg"'}),
            resp(45, 'run_command', ok(stdout='', stderr='', exit_code=0)),
            call(50, 'run_command', {'command': 'timeout 30 python -m pytest tests/test_core.py -q --tb=line | tail -n 30'}),
            resp(52, 'run_command', ok(stdout='1 passed in 0.12s', stderr='', exit_code=0)),
            call(59, 'submit_patch', {}),
            resp(60, 'submit_patch', ok(patch_size=210, files_changed=1)),
            (65, 'final', 'The loader now strips input before parsing.'),
        ],
    },
    {
        'id': 'fx_timecap', 'resolved': False, 'exit': 1, 'agent_s': 420.6, 'verify_s': 25.0, 'tool_calls': 8,
        'agent_error': 'Agent exceeded session timeout (7.0 min)', 'submitted': True, 'stripped': [],
        'compactions': [100, 250],
        'gold': ('--- a/pkg/core.py\n+++ b/pkg/core.py\n@@ -100,6 +100,8 @@ def merge(a, b):\n'
                 '     out = dict(a)\n     for key, value in b.items():\n+        if value is None:\n'
                 '+            continue\n         out[key] = value\n     return out\n \n \n'),
        'patch': git_patch('pkg/core.py', '@@ -118,3 +118,4 @@ def merge_all(items):\n     result = {}\n'
                                          '     for item in items:\n+        item = item or {}\n'
                                          '         result = merge(result, item)\n'),
        'events': [
            call(10, 'edit_file', {'filepath': 'pkg/core.py', 'old_string': 'x = 1', 'new_string': 'x = 2'}),
            resp(11, 'edit_file', {'status': 'error', 'error_type': 'FileEditError', 'error_message': NO_MATCH}),
            call(30, 'edit_file', {'filepath': 'pkg/core.py', 'old_string': 'result', 'new_string': 'out'}),
            resp(31, 'edit_file', {'status': 'error', 'error_type': 'FileEditError',
                                   'error_message': 'Target string occurs 2 times in pkg/core.py. '
                                                    'Please provide more surrounding context.'}),
            call(35, 'edit_file', {'filepath': 'pkg/core.py', 'old_string': 'result', 'new_string': 'out'}),
            resp(36, 'edit_file', {'status': 'error', 'error_type': 'FileEditError',
                                   'error_message': 'Target string occurs 2 times in pkg/core.py. '
                                                    'Please provide more surrounding context.'}),
            call(50, 'edit_file', {'filepath': 'pkg/core.py', 'old_string': '    for item in items:\n',
                                   'new_string': '    for item in items:\n        item = item or {}\n'}),
            resp(51, 'edit_file', edit_ok('pkg/core.py')),
            (90, 'think', 'The merge has to skip empty items before'),
            (90.5, 'nudge', NUDGE_LENGTH),
            call(120, 'run_command', {'command': 'python -m pytest tests/test_core.py -q'}),
            resp(150, 'run_command', {'status': 'error', 'error_type': 'CommandError', 'error_message': '1 failed in 0.31s',
                                      'details': {'stdout': '1 failed in 0.31s', 'stderr': '', 'exit_code': 1}}),
            call(200, 'submit_patch', {}),
            resp(201, 'submit_patch', ok(patch_size=190, files_changed=1)),
            call(230, 'edit_file', {'filepath': 'pkg/core.py', 'old_string': 'item or {}',
                                    'new_string': 'item or dict()'}),
            resp(231, 'edit_file', edit_ok('pkg/core.py')),
            call(300, 'run_command', {'command': 'python -m pytest tests/test_core.py -q'}),
            resp(330, 'run_command', ok(stdout='1 passed', stderr='', exit_code=0)),
            call(380, 'run_command', {'command': 'python -m pytest tests -q'}),
        ],
    },
    {
        'id': 'fx_toolcap', 'resolved': False, 'exit': 1, 'agent_s': 150.0, 'verify_s': 28.0, 'tool_calls': 30,
        'agent_error': 'Agent exceeded tool call budget (30 calls)', 'submitted': False,
        'stripped': ['tests/test_util.py'], 'compactions': [],
        'gold': ('--- a/pkg/util.py\n+++ b/pkg/util.py\n@@ -40,3 +40,3 @@ def split_options(text):\n'
                 '     parts = text.split(",")\n-    return parts\n+    return [p.strip() for p in parts]\n \n'),
        'patch': git_patch('pkg/other.py', '@@ -5,3 +5,4 @@ def options(text):\n     raw = text or ""\n'
                                           '+    raw = raw.replace(" ", "")\n     return raw.split(",")\n \n'),
        'events': tool_cap_events(),
    },
    {
        'id': 'fx_turncap', 'resolved': False, 'exit': -1, 'agent_s': 200.0, 'verify_s': None, 'tool_calls': 20,
        'agent_error': 'Agent exceeded turns budget (60 turns)', 'submitted': False, 'stripped': [],
        'compactions': [],
        'gold': ('--- a/pkg/core.py\n+++ b/pkg/core.py\n@@ -50,3 +50,4 @@ def read(path):\n'
                 '     with open(path) as fh:\n-        return fh.read()\n+        text = fh.read()\n'
                 '+        return text\n \n'),
        'patch': '',
        'events': turn_cap_events(),
    },
    {
        'id': 'fx_nudge', 'resolved': True, 'exit': 0, 'agent_s': 298.0, 'verify_s': 27.0, 'tool_calls': 3,
        'agent_error': None, 'submitted': False, 'stripped': [], 'compactions': [],
        'gold': ('--- a/pkg/io.py\n+++ b/pkg/io.py\n@@ -5,4 +5,5 @@ def write(path, text):\n'
                 '     with open(path, "w") as fh:\n         fh.write(text)\n+        fh.flush()\n'
                 '     return len(text)\n \n'),
        'patch': git_patch('pkg/io.py', '@@ -5,4 +5,5 @@ def write(path, text):\n'
                                        '     with open(path, "w") as fh:\n         fh.write(text)\n'
                                        '+        fh.flush()\n     return len(text)\n \n'),
        'events': [
            call(10, 'write_file', {'filepath': 'repro_flush.py', 'content': 'import pkg.io\n'}),
            resp(11, 'write_file', ok(filepath='repro_flush.py', size=14)),
            call(30, 'edit_file', {'filepath': 'pkg/io.py', 'old_string': 'fh.write(text)\n',
                                   'new_string': 'fh.write(text)\n        fh.flush\n'}),
            resp(31, 'edit_file', edit_ok('pkg/io.py')),
            (60, 'final', 'The fix is in place.'),
            (61, 'nudge', NUDGE),
            call(289, 'edit_file', {'filepath': 'pkg/io.py', 'old_string': 'fh.flush\n',
                                    'new_string': 'fh.flush()\n'}),
            resp(290, 'edit_file', edit_ok('pkg/io.py')),
            (292, 'final', 'Updated the writer.'),
            (293, 'nudge', NUDGE),
            (294, 'final', 'Done.'),
            (295, 'nudge', NUDGE),
            (296, 'final', 'Done.'),
            (297, 'nudge', NUDGE),
            (298, 'final', 'Done.'),
        ],
    },
    {
        'id': 'fx_overflow', 'resolved': False, 'exit': 1, 'agent_s': 90.0, 'verify_s': 26.0, 'tool_calls': 3,
        'agent_error': OVERFLOW, 'submitted': False, 'stripped': [], 'compactions': [],
        'gold': GOLD_LOAD,
        'patch': git_patch('pkg/core.py', '@@ -300,3 +300,4 @@ def dump(data):\n     lines = []\n'
                                          '     for key in data:\n+        key = str(key)\n'
                                          '         lines.append(key)\n'),
        'events': [
            call(5, 'edit_file', {'filepath': 'pkg/core.py', 'old_string': '    for key in data:\n',
                                  'new_string': '    for key in data:\n        key = str(key)\n'}),
            resp(6, 'edit_file', edit_ok('pkg/core.py')),
            call(20, 'run_command', {'command': 'pytest tests/test_core.py::test_dump -q'}),
            resp(40, 'run_command', ok(stdout='1 passed', stderr='', exit_code=0)),
            call(60, 'read_file', {'filepath': 'pkg/core.py'}),
            resp(61, 'read_file', ok(filepath='pkg/core.py', content='...', start_line=1, end_line=150,
                                     total_lines=900, is_truncated=True)),
        ],
    },
    {
        'id': 'fx_zero', 'resolved': False, 'exit': -1, 'agent_s': 0.5, 'verify_s': None, 'tool_calls': 0,
        'agent_error': CONNECTION, 'submitted': False, 'stripped': [], 'compactions': [],
        'gold': ('--- a/pkg/core.py\n+++ b/pkg/core.py\n@@ -70,3 +70,4 @@ def parse(text):\n'
                 '     items = text.split()\n+    items = [i for i in items if i]\n     return items\n \n'),
        'patch': '',
        'events': [],
    },
    {
        'id': 'fx_late', 'resolved': True, 'exit': 0, 'agent_s': 361.0, 'verify_s': 31.0, 'tool_calls': 2,
        'agent_error': None, 'submitted': True, 'stripped': [], 'compactions': [],
        'gold': ('--- a/pkg/fmt.py\n+++ b/pkg/fmt.py\n@@ -200,7 +200,7 @@ def width(text):\n     total = 0\n'
                 '     for ch in text:\n         if ch == "\\t":\n-            total += 4\n+            total += 8\n'
                 '         else:\n             total += 1\n     return total\n'),
        'patch': git_patch('pkg/fmt.py', '@@ -201,4 +201,4 @@ def width(text):\n     for ch in text:\n'
                                         '         if ch == "\\t":\n-            total += 4\n'
                                         '+            total += 8\n         else:\n'),
        'events': [
            call(100, 'edit_file', {'filepath': 'pkg/fmt.py', 'old_string': 'total += 4',
                                    'new_string': 'total += 8'}, completion=1030),
            resp(101, 'edit_file', edit_ok('pkg/fmt.py')),
            call(200, 'run_command', {'command': 'python -m pytest tests/test_fmt.py -q -k tab'}),
            resp(240, 'run_command', ok(stdout='3 passed in 0.40s', stderr='', exit_code=0)),
            call(349, 'submit_patch', {}),
            resp(350, 'submit_patch', ok(patch_size=230, files_changed=1)),
            (360, 'final', 'Fixed the tab width.'),
        ],
    },
    {
        'id': 'fx_setup', 'resolved': False, 'exit': -1, 'agent_s': None, 'verify_s': None, 'tool_calls': 0,
        'agent_error': None, 'submitted': False, 'stripped': [], 'compactions': [], 'raised': 'ContainerSetupError',
        'error': 'Unexpected evaluation worker error: Failed to install the package in the sandbox',
        'duration': 12.0,
        'gold': ('--- a/pkg/core.py\n+++ b/pkg/core.py\n@@ -20,3 +20,3 @@ def close(fh):\n-    fh.close\n'
                 '+    fh.close()\n     return True\n \n'),
        'patch': '',
        'events': None,
    },
]


def latency(kind: str, completion: int) -> float:
    """Decode time grows with the completion; a summarizer call takes a flat 5 s."""
    return 5.0 if kind == 'compaction' else round(1.0 + completion / 150, 2)


def model_event(parts: list, prompt: int, completion: int) -> Event:
    usage = types.GenerateContentResponseUsageMetadata(prompt_token_count=prompt, candidates_token_count=completion,
                                                       total_token_count=prompt + completion)
    return Event(author='coder', content=types.Content(role='model', parts=parts), usage_metadata=usage)


def response_event(name: str, payload: dict) -> Event:
    part = types.Part(function_response=types.FunctionResponse(name=name, response=payload))
    return Event(author='coder', content=types.Content(role='user', parts=[part]))


def record_trace(spec: dict, index: int, start: float, clock: list) -> tuple[SessionTrace, list]:
    """Replay the task's events into a SessionTrace; return it and the model calls it implies.

    Prompts grow by 400 tokens per model call and shrink by 2500 after each compaction.
    """
    trace = SessionTrace()
    clock[0] = start
    trace.start()
    clock[0] = start + SETUP_S
    trace.record_custom('system_instruction', 'You are a careful software engineer.', author='harness')
    trace.record_custom('task_prompt', 'You are evaluating a software engineering task.', author='harness')
    agent_start = clock[0]
    model_calls = []
    for item in spec['events']:
        clock[0] = agent_start + item[0]
        kind = item[1]
        prompt = 3000 + 7 * index + 400 * len(model_calls) - 2500 * sum(1 for t in spec['compactions'] if t < item[0])
        if kind == 'call':
            _, _, name, args, thought, completion = item
            parts = [types.Part(text=thought, thought=True)] if thought else []
            parts.append(types.Part(function_call=types.FunctionCall(name=name, args=args)))
            trace.record_event(model_event(parts, prompt, completion))
            model_calls.append((clock[0], 'tool_calls', 'agent', prompt, completion))
        elif kind == 'resp':
            trace.record_event(response_event(item[2], item[3]))
        elif kind == 'final':
            trace.record_event(model_event([types.Part(text=item[2])], prompt, 120))
            model_calls.append((clock[0], 'stop', 'agent', prompt, 120))
        elif kind == 'think':
            trace.record_event(model_event([types.Part(text=item[2], thought=True)], prompt, MAX_OUTPUT))
            model_calls.append((clock[0], 'length', 'agent', prompt, MAX_OUTPUT))
        elif kind == 'nudge':
            trace.record_custom('continuation_nudge', item[2], author='harness')
    return trace, model_calls


def per_task_meta(r: TaskResult) -> dict:
    """The per_task entry notebooks/eval/eval.py writes today, from the same fields."""
    return {'id': r.task_id, 'repo': r.repo, 'resolved': bool(r.resolved), 'status': str(r.status),
            'duration_s': round(float(r.duration_seconds), 1), 'tool_calls': r.tool_calls,
            'llm_calls': r.total_llm_calls, 'total_tokens': r.total_tokens, 'patch_chars': len(r.agent_patch or ''),
            'error': str(r.error_message or '')[:300]}


def recorded_fields(spec: dict) -> dict:
    """The per-task fields the eval.py agent hook adds."""
    fields = {'agent_s': spec['agent_s']}
    if spec['agent_s'] is not None:
        fields['setup_s'] = SETUP_S
    if spec['verify_s'] is not None:
        fields['verify_s'] = spec['verify_s']
    if spec.get('raised'):
        fields['raised'] = spec['raised']
    else:
        fields['agent_error'] = spec['agent_error']
    fields['patch_submitted'] = spec['submitted']
    fields['stripped_paths'] = spec['stripped']
    fields['window_ts'] = spec['window_ts']
    return fields


def build(root: Path) -> Path:
    """Write tasks.jsonl and the pulled-run layout fx-run/ under root; return the run directory."""
    root.mkdir(parents=True, exist_ok=True)
    with open(root / 'tasks.jsonl', 'w', encoding='utf-8') as f:
        for spec in TASKS:
            f.write(json.dumps({'instance_id': spec['id'], 'repo': REPO, 'base_commit': '0' * 40,
                                'patch': spec['gold'], 'test_patch': TEST_PATCH,
                                'problem_statement': f'Synthetic fixture task {spec["id"]}.',
                                'hints_text': '', 'created_at': '2026-11-01T00:00:00Z'}) + '\n')

    run_dir = root / RUN_NAME
    results = run_dir / 'output' / 'results'
    results.mkdir(parents=True, exist_ok=True)
    run_cfg = {'label': RUN_NAME, 'concurrency': 1, 'task_ids': [s['id'] for s in TASKS],
               'max_time_minutes': BUDGETS['max_time_minutes']}
    (run_dir / 'run.json').write_text(json.dumps(run_cfg, indent=1))
    (run_dir / 'pushed_at.txt').write_text('2026-11-10T14:31:00')

    clock = [FIRST_TASK]
    saved_time = trace_module.time
    trace_module.time = pytypes.SimpleNamespace(time=lambda: clock[0])
    task_results, llm_calls = [], []
    start = FIRST_TASK
    try:
        for index, spec in enumerate(TASKS, start=1):
            model_calls = []
            if spec['events'] is not None:
                trace, model_calls = record_trace(spec, index, start, clock)
                save_trace_artifact(trace, results, spec['id'])
            agent_start = start + SETUP_S
            for t in spec['compactions']:
                model_calls.append((agent_start + t, 'stop', 'compaction', SUMMARY_PROMPT, 300))
            for ts, finish, kind, prompt, completion in sorted(model_calls):
                llm_calls.append({'n': len(llm_calls), 't': round(ts - SCRIPT_START, 1), 'latency_s': latency(kind, completion),
                                  'prompt_tokens': prompt, 'completion_tokens': completion,
                                  'messages': 1 if kind == 'compaction' else 12,
                                  'task': spec['id'], 'finish_reason': finish, 'kind': kind,
                                  'end_ts': round(ts, 3)})
            agent_calls = sum(1 for c in model_calls if c[2] == 'agent')
            duration = spec.get('duration') or SETUP_S + spec['agent_s'] + (spec['verify_s'] or 0.0)
            error = spec.get('error', None if spec['resolved'] else spec['agent_error'])
            task_results.append(TaskResult(
                instance_id=spec['id'], repo=REPO, resolved=spec['resolved'], agent_patch=spec['patch'],
                test_output='STDOUT:\n1 passed\nSTDERR:\n' if spec['exit'] == 0 else
                ('STDOUT:\n1 failed\nSTDERR:\n' if spec['exit'] == 1 else ''),
                test_exit_code=spec['exit'], duration_seconds=duration, error=error,
                total_llm_calls=agent_calls, tool_calls=spec['tool_calls'], task_index=index))
            spec['window_ts'] = [round(start, 3), round(start + SETUP_S + (spec['agent_s'] or 1.5) + 0.5, 3)]
            start += duration + 5.0
    finally:
        trace_module.time = saved_time

    save_results(EvaluationResult(task_results=task_results), results)
    per_task = []
    for r, spec in zip(task_results, TASKS):
        per_task.append({**per_task_meta(r), **recorded_fields(spec)})
    meta = {
        'label': RUN_NAME, 'run_cfg': run_cfg, 'model': 'gemma-4-31b-it-qat-w4a16-ct', 'adapters': [], 'gpus': 4,
        'python': '3.12.12', 'versions': {'swegemma': '0.1.0'}, 'vllm_startup_s': 610.0,
        'eval_wall_s': round(start - FIRST_TASK, 1), 'tasks': len(task_results),
        'resolved': sum(1 for r in task_results if r.resolved), 'llm_calls': len(llm_calls),
        'prompt_tokens_max': max(c['prompt_tokens'] for c in llm_calls), 'per_task': per_task,
        'budgets': BUDGETS, 'pre_vllm_s': 95.0,
        'recording': {'agent_hook': True, 'llm_tap': True, 'strip_hook': True},
    }
    (results / 'run_meta.json').write_text(json.dumps(meta, indent=1, default=str))
    (results / 'llm_calls.json').write_text(json.dumps(llm_calls, default=str))
    return run_dir


if __name__ == '__main__':
    print(build(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE))
