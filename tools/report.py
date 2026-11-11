"""Report how a finished dev run behaved, from its traces and results.

RUN_DIR is a pulled run (tools/kaggle_eval.py pull): the label directory, its
output/ directory, or the results directory itself. Writes RUN_DIR/report.json and
RUN_DIR/report.md: per task, how the session ended, where the time went and how
edits fared; for the run, the count and share of each class, agent-loop seconds and
a cap curve. Also writes RUN_DIR/timing_meta.json, the run's run_meta.json with
agent_s, budgets and pre_vllm_s filled in and the hashes of the submission that ran, for tools/pack.py --timing.
Also reports how the agent spent its time (first edit, thoughts at the thinking cap, model and tool seconds, test
runs, repeated calls). A python heredoc run through run_command that writes a file is a scripted edit and counts as an
edit wherever edit_file does; one that did not write counts as a failed edit attempt. Known gaps: edits by sed -i or
python3 -c are not seen, a script that timed out counts as failed even if it wrote, and a failed free-form script
whose path cannot be resolved is not counted.
Prints one row for .docs/log/experiments.md.

With --compare OTHER_RUN_DIR it also prints and writes RUN_DIR/compare.md and compare.json: the tasks both runs
share, side by side, OTHER_RUN_DIR being the reference.

Health is separate from score: the report states whether the run's infrastructure worked. Not health: the resolve
count, empty patches, malformed model tool calls, a command that timed out in a session, and sessions ended by the
time, tool-call or turn cap. These are behaviour of the config and stay in a comparison. Known gap: a server stall
that only ends sessions at the time cap has no check.

A class the run did not record is null with the reason, never 0. Harness facts cite
the installed source under .venv/lib/python3.12/site-packages/.

  python tools/report.py results/kaggle/31b-v0-smoke6/output
  python tools/report.py results/kaggle/31b-v1-smoke6/output --compare results/kaggle/31b-v0-smoke6/output
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from kaggle_eval import DEFAULT_KERNEL

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TASKS = ROOT / 'data' / 'gemma4' / 'tasks.jsonl'
DEFAULT_CAPS = '4.5,5,5.5,6,6.5,7'
NEAR_LINES = 30
END_CLASSES = ('submit', 'time_cap', 'tool_cap', 'turn_cap', 'nudge_exit', 'error')
# Agent errors as swegemma words them: harness/agent_runner.py:792, 870, 938, 950, 1029, 1034, 1043, 1082,
# 1096, 1109 and evaluate.py:539.
END_PREFIXES = (
    ('Agent exceeded session timeout', 'time_cap'),
    ('Agent exceeded tool call budget', 'tool_cap'),
    ('Agent exceeded turns budget', 'turn_cap'),
    ('Agent exceeded maximum allowed LLM turns', 'turn_cap'),
    ('Agent completed execution without calling submit_patch', 'nudge_exit'),
    ('Sandbox execution error', 'error'),
    ('Unexpected evaluation worker error', 'error'),
)
MODEL_EVENTS = {'thinking', 'text', 'final', 'tool_call'}
EDIT_TOOLS = ('edit_file', 'write_file')
# Refusals by the budget gate (swegemma/context.py:476-547), not malformed calls.
BUDGET_ERRORS = {'BudgetExceeded', 'TimeoutExceeded'}
# swegemma/harness/verification.py:62-85.
PROTECTED_NAMES = {'conftest.py', 'pytest.ini', 'pyproject.toml', 'tox.ini', 'setup.cfg', '.pytest.ini',
                   'sitecustomize.py', 'usercustomize.py', '_swegemma_stubs.py'}
BUDGET_KEYS = ('timeout_seconds', 'max_tool_calls', 'max_time_minutes', 'max_turns')
USAGE_KEYS = ('prompt_tokens', 'completion_tokens')
# Parameters of the harness tools (swegemma/tools/execution.py:149, 165, 178, tools/workspace.py:298-303, 324,
# 338-344, tools/graph.py:425-429, 449-452, 469). ADK drops any other key before the call
# (google/adk/tools/function_tool.py:172).
DECLARED_ARGS = {
    'run_command': {'command'},
    'read_file': {'filepath', 'start_line', 'end_line'},
    'write_file': {'filepath', 'content'},
    'edit_file': {'filepath', 'old_string', 'new_string', 'allow_multiple'},
    'submit_patch': set(),
    'get_status': set(),
    'get_code_neighbors': {'node', 'edge_type', 'max_neighbors'},
    'search_similar_code': {'query', 'k'},
    'get_code_subgraph': {'nodes'},
}
# Both nudges the harness sends after a response cut by the output limit (agent_runner.py:974-995).
LENGTH_NUDGE = 'reached the token limit'
RECORDED_KEYS = ('agent_s', 'setup_s', 'verify_s', 'agent_error', 'raised', 'patch_submitted', 'stripped_paths',
                 'window_ts')
# Calls the budget gate does not count: submit_patch and get_status (swegemma/tools/execution.py:76, 119).
UNCOUNTED_TOOLS = {'submit_patch', 'get_status'}
NO_EDIT = 'no successful edit_file, write_file or scripted edit on a source path'
NEVER_STARTED = 'agent loop never started'
LONG_STEP_TOLERANCE = 0.02
EDIT_ATTEMPT_FIELDS = ('script_writes', 'scripted_edits', 'failed_scripted_edits', 'failed_scripted_edit_repeats',
                       'failed_edit_attempts', 'failed_edit_attempts_s')
# Where a command starts a new simple command, and what may stand before pytest in one.
COMMAND_SEPARATORS = '|&;()\n'
HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n.*?^[ \t]*\2[ \t]*$", re.S | re.M)
HEREDOC_OPEN = re.compile(r"<<-?\s*['\"]?\w+['\"]?.*", re.S)
SHELLS = {'bash', 'sh', 'zsh', 'dash'}
FAILED_KINDS = ('no_output', 'python_error', 'python_syntax', 'shell_error', 'timeout', 'refused', 'other')
SHELL_ERROR = re.compile(r"syntax error|SyntaxError|command not found|No such file or directory|Permission denied"
                         r"|can't open file")
# Python names the code of `python -c` <string> and of a heredoc or other piped script <stdin>.
SNIPPET_SYNTAX = re.compile(r'File "<(?:string|stdin)>", line \d+.*^(?:SyntaxError|IndentationError|TabError):',
                            re.S | re.M)
COMMAND_WRAPPERS = {'time', 'sudo', 'env', 'nice', 'exec'}
# Where the harness reports a command that ran too long (execution.py:48-52) and a spent session (context.py:520-548).
COMMAND_TIMEOUT = 'Command timed out'
SESSION_SPENT = 'Session time budget exhausted'
# The last line pytest prints, with its counts and duration ("1 failed, 2 passed in 0.12s").
SUMMARY_LINE = re.compile(r'(?:\d+ (?:passed|failed|errors?|skipped|deselected|xfailed|xpassed|warnings?)\b'
                          r'|no tests ran).* in \d+(?:\.\d+)?s')
# A python script fed to the interpreter on stdin by a heredoc. run_command hands the whole string to the shell
# (swegemma/tools/execution.py:25-52), so the script text is in the call's command argument.
SCRIPT_HEREDOC = re.compile(r"(?:^|[\s;&|(/])python[\d.]*(?:[ \t]+-)?[ \t]*<<-?[ \t]*(['\"]?)(\w+)\1[^\n]*\n"
                            r"(.*?)^[ \t]*\2[ \t]*$", re.S | re.M)
SCRIPT_PATH = r"""('[^'\n]*'|"[^"\n]*"|[A-Za-z_]\w*)"""
SCRIPT_OPEN_WRITE = re.compile(rf"""\bopen\(\s*{SCRIPT_PATH}\s*,\s*(?:mode\s*=\s*)?['"][wax][bt+]*['"]""")
SCRIPT_WRITE_TEXT = re.compile(rf"""(?:\bPath\(\s*{SCRIPT_PATH}\s*\)|\b([A-Za-z_]\w*))\.write_text\(""")
# The line the v4 template prints, "1 found, written" or "0 found, unchanged, reread"; an older template said "matches".
SCRIPT_COUNT_LINE = re.compile(r'^[ \t]*\d+ (?:found|matches), (written|unchanged)', re.M)
# The count line as a print statement in the template, for a script whose output is not known yet.
SCRIPT_COUNT_PRINT = re.compile(r"""print\([^\n]*['"](?:found|matches),""")
# Lines where a free-form script announces that it replaced nothing; the first four are the miss branches of the v3
# dev run scripts (traces fastapi_14479, fastapi_14616, fastapi_5077 twice, rich_3278, rich_3934).
SCRIPT_MISS_LINE = re.compile(r"^\s*(?:could(?: not|n't) (?:find|locate)|cannot find|can't find"
                              r"|(?:(?:old|target|original) )?(?:string|block|text|pattern|content|code) not found"
                              r"|no match(?:es)?\b|nothing to replace)", re.I | re.M)
LEADING_COUNT = re.compile(r'\s*(\d+)\b')
HUNK = re.compile(r'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@')
GIT_HEADER = re.compile(r'^diff --git "?a/(.*?)"? "?b/(.*?)"?$')
VLLM_UP = re.compile(r'^\[\s*(\d+)s\] vLLM up at .* after (\d+)s')

# Errors the harness retries (adk_eval_core/plugins/retry_plugin.py:80-90) plus litellm's timeout; a session that ends
# on one of them lost a model call to the server or the transport. ContextWindowExceededError is the config's prompt
# size and not among them.
LLM_ERROR_CLASSES = {'InternalServerError', 'APIError', 'ServiceUnavailableError', 'BadGatewayError',
                     'GatewayTimeoutError', 'RateLimitError', 'APIConnectionError', 'OverloadedError', 'OpenAIError',
                     'Timeout'}
# Errors a rejected request caused, so the config and not the infrastructure: litellm exceptions with HTTP 400, 401, 403,
# 404 or 422 (litellm/exceptions.py:132-143, 182-193, 225-237, 320-331, 408-419, 551-560, 678-690, 1026-1038).
# context_overflow is how error_class words ContextWindowExceededError.
REQUEST_ERROR_CLASSES = {'BadRequestError', 'UnprocessableEntityError', 'NotFoundError', 'AuthenticationError',
                         'PermissionDeniedError', 'ContentPolicyViolationError', 'UnsupportedParamsError',
                         'context_overflow'}
# Result errors where the tests never ran: swegemma/harness/verification.py:379, 595, 715 and evaluate.py:281. A failed
# agent patch (verification.py:474) and a pytest run that failed or hung are results of the patch, not of the harness.
VERIFICATION_ERRORS = ('Missing test specification', 'Failed to apply test_patch', 'Evaluation error:',
                       'Snapshot file not found')
HEALTH_CHECKS = {
    'missing_tasks': 'a task id in run_cfg.task_ids has no result row',
    'run_complete': 'run_meta.json exists; eval.py writes it only when the run ends (eval.py:588)',
    'harness_error': 'the session ended in an error that the request did not cause (request-side errors are listed '
                     'in the note and do not fail the check)',
    'no_model_call': 'the task made no model call or its agent loop never started',
    'record_error': 'eval.py failed to record the task (run_meta.json record_error)',
    'llm_error': 'the session ended on a model call that failed at the server or transport level; the eval.py tap '
                 'logs successful calls only (eval.py:307-312) and the harness retries up to 5 times '
                 '(retry_plugin.py:35), so a failure that a retry recovered leaves no trace',
    'verification_error': 'verification could not run: the result error is one of the harness setup errors; a '
                          'test_patch that failed to apply counts only when the task has no agent patch',
    'server_start': 'run_meta.json records vllm_startup_s (eval.py:517)',
}
RUN_LEVEL_REASONS = {'run_complete': 'run did not finish: no run_meta.json',
                     'server_start': 'server_start: vllm_startup_s not recorded in run_meta.json'}

SOURCES = {
    'resolved': 'harness: task_results.jsonl',
    'tool_calls, model_calls': 'harness: task_results.jsonl tool_calls and total_llm_calls',
    'agent_s': 'eval.py run_meta per_task.agent_s (the harness agent timer); for older runs derived from the '
               'trace: max(time cap, last event) when the result says the session timed out, else task prompt to '
               'last event, a lower bound when the session end is unknown or an error; agent_s_max is duration_s '
               'minus the setup before the task prompt, an upper bound that also holds verification',
    'end': 'eval.py run_meta per_task.agent_error and patch_submitted; for older runs the result error and the '
           'trace, unknown when the harness dropped the agent error',
    'first_edit_s, patch_final_s, patch_differs, malformed_calls': 'harness: the trace',
    'no_edit, zero_model_calls': 'harness: task_results.jsonl',
    'wrong_file, near_miss': 'harness: patches/<id>.patch against the gold patch in --tasks',
    'context_overflow': 'the session-end error, so as complete as end',
    'truncated_calls': 'eval.py llm_calls.json finish_reason (tap); for older runs the trace: responses whose '
                       'completion_tokens reach the submission max_output_tokens, plus the harness length nudges '
                       '(trace_nudges, a lower bound, when the limit is unknown)',
    'compaction': 'eval.py llm_calls.json kind (tap); for older runs the one-message calls of llm_calls.json matched '
                  'to tasks by prompt size (concurrency 1), else prompt drops in the trace (a lower bound)',
    'tool_errors, undeclared_args': 'harness: the trace',
    'stripped_test_edits': 'eval.py run_meta per_task.stripped_paths',
    'first_edit_call': 'harness: the trace, the 1-based index among counted tool calls (all but submit_patch and '
                       'get_status, and those the harness refuses before the budget gate: unknown tools, missing '
                       'arguments, budget errors) of the first successful edit_file or write_file, or scripted '
                       'edit, on a source path',
    'long_steps, long_steps_then_edit': 'harness: the trace, model steps whose completion tokens reach the '
                                        'submission configs/sampling.yaml thinking_budget minus 2%',
    'long_step_s, model_s, compaction_s': 'eval.py llm_calls.json latency_s, per task by the tap or, for older runs, '
                                          'by prompt-size matching; model_s holds the summarizer calls, long_step_s '
                                          'matches each step to its call by prompt size',
    'tool_s': 'harness: the trace, call to response timestamps with overlapping calls merged',
    'completion_tokens_by_third': 'harness: the trace, mean completion tokens per model step in each third of the steps',
    'test_runs, test_runs_after_last_edit, test_runs_whole_file, test_runs_cut': 'harness: the trace, run_command '
                                                                              'calls whose command runs pytest',
    'repeated_calls, failed_edit_repeats, scratch_write_failures, submit_calls': 'harness: the trace',
    'scripted_edits, failed_scripted_edits, failed_scripted_edit_repeats, script_writes':
        'harness: the trace, run_command calls whose command feeds a python heredoc that writes a file (script_writes '
        'counts all of them); written or failed by the response (see script_state); scripted_edits are the written '
        'ones on a source path, failed_scripted_edits the failed ones that are not repro scripts',
    'failed_edit_attempts, failed_edit_attempts_s': 'harness: the trace, edit_file and write_file calls the tool '
                                                    'refused (not budget refusals) plus failed scripted edits, and the '
                                                    'seconds from the previous response to each one\'s response',
    'failed_commands and its kinds': 'harness: the trace, run_command calls answered with an error, by the response '
                                     'text; python_syntax is a syntax error in a python -c or heredoc snippet',
}


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def read_jsonl(path: Path) -> list[dict] | None:
    try:
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    except (OSError, ValueError):
        return None


def locate(run_dir: Path) -> Path | None:
    """The results directory of a pulled run."""
    for results in (run_dir / 'output' / 'results', run_dir / 'results', run_dir):
        if (results / 'task_results.jsonl').is_file() or (results / 'run_meta.json').is_file():
            return results
    return None


def is_protected(rel_path: str) -> bool:
    """The harness strips these paths from every patch (swegemma/harness/verification.py:62-85)."""
    p = Path(rel_path)
    name = p.name
    if name in PROTECTED_NAMES or name.endswith('.pth'):
        return True
    if (name.startswith('test_') and name.endswith('.py')) or name.endswith('_test.py'):
        return True
    return bool({'tests', 'test', 'testing'} & {part.lower() for part in p.parts[:-1]} and name.endswith('.py'))


def workspace_path(raw) -> str:
    path = str(raw or '').strip()
    if path.startswith('/workspace/'):
        path = path[len('/workspace/'):]
    while path.startswith('./'):
        path = path[2:]
    return path


def diff_path(raw: str) -> str:
    path = raw.split('\t', 1)[0].strip().strip('"')
    return path[2:] if path.startswith(('a/', 'b/')) else path


def patch_spans(text: str) -> dict[str, list[tuple[tuple[int, int], tuple[int, int]]]]:
    """Per file, each hunk's old-file span and the old-file span of its changed lines.

    Reads git diffs (agent patches) and bare ---/+++ diffs (gold patches in tasks.jsonl).
    """
    spans: dict[str, list] = {}
    old_path = path = None
    hunk = None
    for line in (text or '').splitlines():
        if hunk is not None:
            tag = line[:1]
            if tag == ' ':
                hunk['line'] += 1
                hunk['old'] -= 1
                hunk['new'] -= 1
            elif tag == '-':
                hunk['changed'].append(hunk['line'])
                hunk['line'] += 1
                hunk['old'] -= 1
            elif tag == '+':
                hunk['changed'].append(max(hunk['line'] - 1, hunk['start']))
                hunk['new'] -= 1
            elif tag != '\\':
                hunk['old'] = hunk['new'] = 0
            if hunk['old'] <= 0 and hunk['new'] <= 0:
                changed = hunk['changed'] or [hunk['start']]
                if path is not None:
                    spans.setdefault(path, []).append((hunk['span'], (min(changed), max(changed))))
                hunk = None
            if tag in (' ', '-', '+', '\\'):
                continue
        match = GIT_HEADER.match(line)
        if match:
            old_path, path = match.group(1), match.group(2)
            spans.setdefault(path, [])
        elif line.startswith('--- '):
            old_path = diff_path(line[4:])
        elif line.startswith('+++ '):
            new_path = diff_path(line[4:])
            path = old_path if new_path == '/dev/null' else new_path
            spans.setdefault(path, [])
        elif (m := HUNK.match(line)) is not None:
            start, length = int(m.group(1)), int(m.group(2) or 1)
            hunk = {'start': start, 'line': start, 'old': length, 'new': int(m.group(4) or 1), 'changed': [],
                    'span': (start, start + length - 1 if length else start)}
    return spans


def near_gold(agent: dict, gold: dict, lines: int = NEAR_LINES) -> bool:
    """True when a changed line range of the agent lies within `lines` of a gold hunk in the same file."""
    for path, hunks in agent.items():
        for _, (lo, hi) in hunks:
            for (g_lo, g_hi), _ in gold.get(path, []):
                if max(0, lo - g_hi, g_lo - hi) <= lines:
                    return True
    return False


def trace_events(trace: dict) -> list[dict]:
    """Flatten an ATIF trace back into ordered events (adk_eval_core/tracing/atif_converter.py:42-186).

    A model event's token usage sits on its first entry (adk_eval_core/tracing/trace.py:288-294). A call
    appended to a message step adds its usage to the step metrics (atif_converter.py:62-70), so it is taken out.
    """
    events = []
    for step in trace.get('steps') or []:
        extra = step.get('extra') or {}
        calls = step.get('tool_calls') or []
        call_usage = [(c.get('extra') or {}).get('usage') for c in calls]
        if 'message' in step:
            metrics = step.get('metrics') or {}
            usage = {k: metrics[k] - sum((u or {}).get(k, 0) for u in call_usage) for k in USAGE_KEYS if k in metrics}
            events.append({'type': extra.get('event_type') or 'text', 'ts': extra.get('timestamp'),
                           'elapsed': extra.get('elapsed_s'), 'content': step['message'],
                           'usage': usage if usage.get('prompt_tokens', 0) > 0 else None})
        for call, usage in zip(calls, call_usage):
            events.append({'type': 'tool_call', 'name': call.get('function_name', ''),
                           'args': call.get('arguments') or {}, 'ts': (call.get('extra') or {}).get('timestamp'),
                           'usage': usage})
        obs = step.get('observation')
        if obs:
            obs_extra = obs.get('extra') or {}
            events.append({'type': 'tool_response', 'name': obs_extra.get('tool_name', ''),
                           'result': obs.get('content', ''), 'ts': obs_extra.get('timestamp')})
    return events


def parse_result(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return {'raw': raw}
    return parsed if isinstance(parsed, dict) else {'result': parsed}


def tool_outcomes(events: list[dict]) -> list[dict]:
    """Each tool call with the response that answered it.

    The ATIF trace carries no call ids, so a response goes to the oldest open call of the same tool;
    ADK answers parallel calls in call order.
    """
    calls, pending = [], []
    for i, ev in enumerate(events):
        if ev['type'] == 'tool_call':
            call = {'name': ev.get('name', ''), 'args': ev.get('args') or {}, 'at': i, 'done': None, 'ts': None,
                    'call_ts': ev.get('ts'), 'result': None, 'ok': False}
            calls.append(call)
            pending.append(call)
        elif ev['type'] == 'tool_response' and pending:
            match = next((c for c in pending if c['name'] == ev.get('name')), pending[0])
            pending.remove(match)
            result = parse_result(ev.get('result'))
            match.update(done=i, ts=ev.get('ts'), result=result, ok=result.get('status') == 'ok')
    return calls


def error_text(result: dict) -> str:
    return str(result.get('error_message') or result.get('error') or '')


def is_error(result: dict | None) -> bool:
    return result is not None and (result.get('status') == 'error' or
                                   (result.get('status') != 'ok' and 'error' in result))


def error_label(result: dict) -> str:
    """A short class for a tool error: the error type, plus the head of the message for file and tool errors."""
    kind = result.get('error_type') or ''
    text = error_text(result)
    if kind in ('CommandError', 'TimeoutExceeded', 'BudgetExceeded'):
        return kind
    if not kind and 'mandatory input parameters are not present' in text:
        return 'missing argument'
    head = re.sub(r'\d+', 'N', re.split(r':|\. |\n', text, maxsplit=1)[0].strip().rstrip('.'))[:60]
    return f'{kind}: {head}' if kind else head or 'error'


def edit_error_kind(result: dict) -> str:
    text = error_text(result)
    # google/adk/tools/function_tool.py:186, adk_eval_core/editing/edit.py:450, swegemma/edit.py:55-64.
    if 'mandatory input parameters are not present' in text:
        return 'missing_argument'
    if 'old_string not found' in text:
        return 'no_match'
    if 'Target string occurs' in text or 'flexibly matches' in text:
        return 'multiple_matches'
    return 'other'


def end_from_error(text: str) -> str | None:
    return next((end for prefix, end in END_PREFIXES if text.startswith(prefix)), None)


def error_class(text: str) -> str:
    low = text.lower()
    # litellm/exceptions.py:573 and litellm_core_utils/exception_mapping_utils.py:97.
    if 'contextwindowexceedederror' in low or 'maximum context length' in low:
        return 'context_overflow'
    match = re.search(r'litellm\.(\w+)', text)
    if match:
        return match.group(1)
    if text.startswith('Unexpected evaluation worker error'):
        return 'worker_error'
    return 'sandbox_error' if text.startswith('Sandbox execution error') else 'other'


def submit_then_text(events: list[dict], outcomes: list[dict]) -> bool:
    """A final text after a successful submit_patch ends the loop at once (agent_runner.py:854-864, 920-922)."""
    submits = [c['done'] for c in outcomes if c['ok'] and c['name'] == 'submit_patch']
    model = [i for i, ev in enumerate(events) if ev['type'] in MODEL_EVENTS]
    return bool(submits and model) and events[model[-1]]['type'] == 'final' and model[-1] > submits[-1]


def session_end(row: dict, recorded: dict, events: list[dict] | None) -> tuple[str | None, str | None, str | None]:
    """How the agent session ended: (class, error class, reason when it cannot be told)."""
    if 'agent_s' in recorded and recorded['agent_s'] is None:
        return 'error', 'before_agent_loop', None
    if recorded.get('raised'):
        return 'error', recorded['raised'], None
    if 'agent_error' in recorded:
        error = recorded['agent_error'] or ''
        if not error:
            return ('submit' if recorded.get('patch_submitted') else 'nudge_exit'), None, None
        end = end_from_error(error) or 'error'
        return end, error_class(error) if end == 'error' else None, None
    error = row.get('error') or ''
    end = end_from_error(error)
    if end:
        return end, error_class(error) if end == 'error' else None, None
    if events is None:
        return None, None, 'no trace, and the result error does not name the session end'
    outcomes = tool_outcomes(events)
    if not row.get('resolved') and not error:
        # verification.py:697 keeps the agent error on a failed test run, so an empty error means there was none,
        # and the loop then ends only after a submit (agent_runner.py:920) or the nudges (agent_runner.py:965-971).
        submitted = any(c['ok'] and c['name'] == 'submit_patch' for c in outcomes)
        return ('submit' if submitted else 'nudge_exit'), None, None
    if submit_then_text(events, outcomes):
        return 'submit', None, None
    return None, None, ('the harness drops the agent error when the patch resolves or verification reports its own '
                        'error (verification.py:697), and eval.py recorded no agent_error for this task')


def prompt_ts(events: list[dict]) -> float | None:
    """The task prompt is recorded just before the agent timer starts (agent_runner.py:748-780)."""
    return next((ev['ts'] for ev in events if ev['type'] == 'task_prompt' and ev.get('ts') is not None), None)


def trace_agent_seconds(row: dict, events: list[dict] | None, end: str | None,
                        cap_s: float | None) -> tuple[float | None, str | None, bool | None]:
    """Agent-loop seconds from the trace: (value, reason when null, whether the value is only a lower bound).

    The trace stops at its last event. A time cap ends the loop at the cap or later. An error ending loses the
    failed call and its retries (adk_eval_core/plugins/retry_plugin.py:33-52), and an unknown end may be a time
    cap whose error the harness dropped, so both are lower bounds.
    """
    if events is None:
        return None, 'no trace', None
    if row.get('model_calls') == 0 or not any(ev['type'] in MODEL_EVENTS for ev in events):
        return None, 'no model call in the trace', None
    start = prompt_ts(events)
    stamps = [ev['ts'] for ev in events if ev.get('ts') is not None]
    if start is None or not stamps:
        return None, 'trace has no task_prompt step', None
    last = round(max(stamps) - start, 1)
    if end == 'time_cap' and cap_s:
        return max(round(cap_s, 1), last), None, False
    return last, None, end in (None, 'error', 'time_cap')


def prompt_elapsed(events: list[dict]) -> float | None:
    """Seconds from the trace start (after the sandbox starts, agent_runner.py:493-500) to the task prompt."""
    return next((ev['elapsed'] for ev in events if ev['type'] == 'task_prompt' and ev.get('elapsed') is not None),
                None)


def prompt_sizes(events: list[dict]) -> list[int]:
    return [ev['usage']['prompt_tokens'] for ev in events
            if ev['type'] in MODEL_EVENTS and (ev.get('usage') or {}).get('prompt_tokens')]


def match_old_calls(calls: list, rows: list[dict], traces: dict) -> tuple[dict, dict]:
    """Assign the calls of an older tap (no task, kind or finish_reason) to tasks, at concurrency 1.

    The trace keeps each model call's prompt_tokens and tasks run one after another (evaluate.py:589-595), so an
    agent call goes to the first task, from the current one on, that still has an unmatched model call of that
    prompt size. A call that matches nothing and carries one message has the summarizer's shape (see the eval.py
    tap) and belongs to the task of the agent call before it.
    """
    left = [Counter(prompt_sizes(traces.get(row['id']) or [])) for row in rows]
    per_task: dict[str, list] = {row['id']: [] for row in rows}
    info = {'agent_calls_matched': 0, 'agent_calls_unmatched': 0}
    current, pending = None, []
    for call in calls:
        size = call.get('prompt_tokens')
        start = 0 if current is None else current
        hit = next((k for k in range(start, len(rows)) if size and left[k][size] > 0), None)
        if hit is not None:
            left[hit][size] -= 1
            current = hit
            per_task[rows[hit]['id']] += [*pending, {**call, 'kind': 'agent'}]
            pending = []
            info['agent_calls_matched'] += 1
        elif call.get('messages') == 1:
            summary = {**call, 'kind': 'compaction'}
            if current is None:
                pending.append(summary)
            else:
                per_task[rows[current]['id']].append(summary)
        else:
            info['agent_calls_unmatched'] += 1
    return per_task, info


def trace_truncations(events: list[dict], max_output: int | None) -> int:
    """Responses whose completion reached max_output_tokens, plus length nudges after a response not counted.

    Entries of one model event share its timestamp (adk_eval_core/tracing/trace.py:283).
    """
    cut = {ev['ts'] for ev in events if max_output and ev['type'] in MODEL_EVENTS
           and (ev.get('usage') or {}).get('completion_tokens', 0) >= max_output}
    count, last_model = len(cut), None
    for ev in events:
        if ev['type'] in MODEL_EVENTS:
            last_model = ev['ts']
        elif ev['type'] == 'continuation_nudge' and LENGTH_NUDGE in str(ev.get('content')) and last_model not in cut:
            count += 1
    return count


def prompt_drops(events: list[dict]) -> int:
    """Times the prompt shrank between consecutive model calls, a lower bound on compactions."""
    sizes = prompt_sizes(events)
    return sum(1 for a, b in zip(sizes, sizes[1:]) if b < a)


def config_value(output: Path, key: str) -> tuple[int | None, str | None]:
    """An integer setting in the pulled submission's YAML files when exactly one value is set, else the reason."""
    submission = output / 'submission'
    if not submission.is_dir():
        return None, f'{key} unknown: no submission directory in the run output'
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    # agent.yaml pulls files in with !include; only plain values are needed here.
    Loader.add_multi_constructor('!', lambda loader, suffix, node: None)
    values: set[int] = set()

    def walk(node) -> None:
        if isinstance(node, dict):
            for name, value in node.items():
                if name == key and isinstance(value, int):
                    values.add(value)
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for path in sorted(submission.rglob('*.y*ml')):
        try:
            walk(yaml.load(path.read_text(encoding='utf-8'), Loader=Loader))
        except (OSError, yaml.YAMLError):
            continue
    if len(values) == 1:
        return values.pop(), None
    return None, f'{key} is not set in the submission YAML' if not values else \
        f'{key} has several values in the submission YAML'


def max_output_tokens(output: Path) -> int | None:
    return config_value(output, 'max_output_tokens')[0]


def call_classes(events: list[dict] | None, calls: dict) -> tuple[dict, dict]:
    """truncated_calls and compactions for one task, with their source, and the reason when null."""
    if calls['tap'] is not None:
        tap = calls['tap']
        return {'truncated_calls': sum(1 for c in tap if c.get('kind') == 'agent' and c.get('finish_reason') == 'length'),
                'truncated_source': 'tap', 'compactions': sum(1 for c in tap if c.get('kind') == 'compaction'),
                'compactions_source': 'tap'}, {}
    if events is None:
        why = f'{calls["tap_reason"]}, and the trace is missing'
        return dict.fromkeys(('truncated_calls', 'truncated_source', 'compactions', 'compactions_source')), \
            {'truncated_calls': why, 'compactions': why}
    out = {'truncated_calls': trace_truncations(events, calls['max_output']),
           'truncated_source': 'trace' if calls['max_output'] else 'trace_nudges'}
    if calls['old'] is not None:
        out['compactions'] = sum(1 for c in calls['old'] if c['kind'] == 'compaction')
        out['compactions_source'] = 'llm_calls_match'
    else:
        out['compactions'] = prompt_drops(events)
        out['compactions_source'] = 'trace_drops'
    return out, {}


def is_counted(call: dict) -> bool:
    """Whether the call used one of the tool call allowance.

    submit_patch and get_status are free (execution.py:76, 119). The budget gate increments the counter before the
    tool runs (context.py:549-550) and refuses first when the call or token budget is spent (context.py:468-480,
    520-526) or the session time is (context.py:527-548, message "Session time budget exhausted"). A command that
    ran too long is not a refusal: run_command returns "Command timed out" after the gate counted it
    (execution.py:48-52). ADK answers an unknown tool or a call with missing arguments before any tool runs
    (google/adk/flows/llm_flows/functions.py:995, google/adk/tools/function_tool.py:186). A call with no response may
    have been cut by the session end and counts.
    """
    if call['name'] in UNCOUNTED_TOOLS:
        return False
    result = call['result']
    if result is None or not is_error(result):
        return True
    unknown = error_text(result).startswith(f"Tool '{call['name']}' not found.")
    return not (is_refused(result) or unknown or edit_error_kind(result) == 'missing_argument')


def is_refused(result: dict) -> bool:
    """The budget gate turned the call away before the tool ran."""
    return result.get('error_type') == 'BudgetExceeded' or (
        result.get('error_type') == 'TimeoutExceeded' and SESSION_SPENT in error_text(result))


def failed_command_kind(result: dict) -> str:
    """Why a run_command call failed, from the harness response (execution.py:48-73)."""
    if is_refused(result):
        return 'refused'
    if result.get('error_type') == 'TimeoutExceeded' and COMMAND_TIMEOUT in error_text(result):
        return 'timeout'
    details = result.get('details') or {}
    text = '\n'.join(str(details.get(k) or '') for k in ('stdout', 'stderr')).strip()
    if result.get('error_type') == 'CommandError' and not text:
        return 'no_output'
    text = text or error_text(result)
    if 'Traceback (most recent call last)' in text:
        return 'python_error'
    if SNIPPET_SYNTAX.search(text):
        return 'python_syntax'
    return 'shell_error' if SHELL_ERROR.search(text) else 'other'


def tool_seconds(outcomes: list[dict]) -> float:
    """Seconds with a tool call in flight, from the model event to the response; overlapping calls count once."""
    spans = sorted((c['call_ts'], c['ts']) for c in outcomes if c['ts'] is not None and c.get('call_ts') is not None)
    total, end = 0.0, None
    for lo, hi in spans:
        if end is None or lo > end:
            total += hi - lo
            end = hi
        elif hi > end:
            total += hi - end
            end = hi
    return round(total, 1)


def model_steps(events: list[dict]) -> list[dict]:
    """The model steps of a trace: one per model event that carries usage, with the tool call events it made."""
    steps: list[dict] = []
    for ev in events:
        if ev['type'] in MODEL_EVENTS and (ev.get('usage') or {}).get('prompt_tokens'):
            steps.append({'prompt': ev['usage']['prompt_tokens'], 'completion': ev['usage'].get('completion_tokens', 0),
                          'calls': [ev] if ev['type'] == 'tool_call' else []})
        elif ev['type'] == 'tool_call' and steps:
            steps[-1]['calls'].append(ev)
    return steps


def is_long(completion: int, budget: int | None) -> bool | None:
    """Whether a step's completion reached the thinking budget, with a tolerance for tokenizer rounding."""
    return None if budget is None else completion >= budget * (1 - LONG_STEP_TOLERANCE)


def step_latencies(steps: list[dict], calls: list[dict]) -> list[float | None]:
    """Latency of each step's model call, matched in order by prompt size; None where no call matches."""
    agent = [c for c in calls if c.get('kind') == 'agent']
    out = []
    for step in steps:
        hit = next((k for k, c in enumerate(agent) if c.get('prompt_tokens') == step['prompt']), None)
        out.append(None if hit is None else agent.pop(hit).get('latency_s'))
    return out


def shell_segments(command: str) -> list[list[str]]:
    """Words of each simple command, split on separators outside quotes, with quotes removed.

    A heredoc body is dropped, since its lines are data for another program.
    """
    command = HEREDOC_OPEN.sub('', HEREDOC.sub('', command or ''))
    segments: list[list[str]] = [[]]
    word, quote, started, i = '', None, False, 0
    while i < len(command):
        ch = command[i]
        if quote:
            if ch == quote:
                quote = None
            elif ch == '\\' and quote == '"' and i + 1 < len(command):
                i += 1
                word += command[i]
            else:
                word += ch
        elif ch in '\'"':
            quote, started = ch, True
        elif ch == '\\' and i + 1 < len(command):
            i += 1
            word, started = word + command[i], True
        elif ch.isspace() or ch in COMMAND_SEPARATORS:
            if started:
                segments[-1].append(word)
            word, started = '', False
            if ch in COMMAND_SEPARATORS and segments[-1]:
                segments.append([])
        else:
            word, started = word + ch, True
        i += 1
    if started:
        segments[-1].append(word)
    return [seg for seg in segments if seg]


def pytest_args(command: str) -> list[str] | None:
    """The arguments of the pytest run a shell command starts, or None when it runs no pytest.

    Looks at the head of each simple command, after timeout, env and variable prefixes, and inside bash -c, so a
    grep for the word pytest or an import of it does not count.
    """
    for words in shell_segments(command):
        while words:
            if words[0] in COMMAND_WRAPPERS or re.match(r'\w+=', words[0]):
                words = words[1:]
            elif words[0] == 'timeout':
                words = words[1:]
                while words and words[0].startswith('-'):
                    flag, words = words[0], words[1:]
                    if flag in ('-s', '-k') and words:
                        words = words[1:]
                if words and words[0][:1].isdigit():
                    words = words[1:]
            else:
                break
        if not words:
            continue
        name = words[0].rsplit('/', 1)[-1]
        if name in ('pytest', 'py.test'):
            return words[1:]
        if name in SHELLS and '-c' in words[1:]:
            inner = pytest_args(words[words.index('-c') + 1] if words.index('-c') + 1 < len(words) else '')
            if inner is not None:
                return inner
        if re.fullmatch(r'python[\d.]*', name):
            rest = words[1:]
            while rest and rest[0].startswith('-') and rest[0] != '-m':
                rest = rest[2:] if rest[0] in ('-W', '-X') else rest[1:]
            if rest[:2] == ['-m', 'pytest']:
                return rest[2:]
    return None


def is_whole_file(args: list[str]) -> bool:
    """A pytest run without a -k filter and without a node id runs each named file whole."""
    return not any((a.startswith('-k') and not a.startswith('--')) or '::' in a for a in args)


def output_text(value) -> str:
    if isinstance(value, dict):
        return '\n'.join(output_text(v) for v in value.values())
    return str(value)


def has_summary_line(text: str) -> bool:
    return SUMMARY_LINE.search(text) is not None


def script_target(token: str, script: str) -> str:
    """The path a script writes to: a string literal, or the string the name was first assigned ('' when unknown)."""
    if token[:1] in '\'"':
        return token[1:-1]
    assigned = re.search(rf"\b{token}\s*=\s*(?:Path\(\s*)?(['\"])(.*?)\1", script)
    return assigned.group(2) if assigned else ''


def script_write_paths(command: str) -> list[str] | None:
    """The files a python heredoc script in a shell command writes, or None when the command is no such script.

    A script writes when it opens a path for writing and calls write(), or calls write_text() on a path.
    """
    match = SCRIPT_HEREDOC.search(command or '')
    if match is None:
        return None
    script = match.group(3)
    paths = [script_target(m.group(1), script) for m in SCRIPT_OPEN_WRITE.finditer(script)] \
        if re.search(r'\.write(?:lines)?\(', script) else []
    paths += [script_target(m.group(1) or m.group(2), script) for m in SCRIPT_WRITE_TEXT.finditer(script)]
    return paths or None


def command_output(result: dict) -> str:
    """Stdout and stderr of a run_command response: top level when it succeeded, under details when it failed."""
    details = result.get('details') or {}
    streams = [result.get(k) or details.get(k) for k in ('stdout', 'stderr')]
    return '\n'.join(str(text) for text in streams if text)


def script_state(result: dict) -> str:
    """'written' or 'failed' for the response to a script that writes a file.

    The v4 template prints the match count and the word written or unchanged, which decides. Other scripts (the
    v3 fallback prints "Successfully replaced") count as written unless the command failed, a traceback is in the
    output, a line announces a miss, or the output starts with a count of zero.
    """
    text = command_output(result)
    if result.get('status') != 'ok' or result.get('exit_code') not in (None, 0) or \
            'Traceback (most recent call last)' in text:
        return 'failed'
    line = SCRIPT_COUNT_LINE.search(text)
    if line:
        return 'written' if line.group(1) == 'written' else 'failed'
    lead = LEADING_COUNT.match(text)
    return 'failed' if SCRIPT_MISS_LINE.search(text) or (lead and int(lead.group(1)) == 0) else 'written'


def template_form(command: str, result: dict | None) -> bool:
    """Whether a script is the v4 template: its output has the count line, or (no output yet) it prints one."""
    if result is not None and SCRIPT_COUNT_LINE.search(command_output(result)):
        return True
    return SCRIPT_COUNT_PRINT.search(command or '') is not None


def script_source(paths: list[str], template: bool, patch_paths: set[str] | None) -> bool:
    """Whether a script's paths include a source file.

    The template reports its own match, so like edit_file any path that is not protected counts. Another script may
    write scratch files, so like write_file its path must be in the graded patch (any when there is no patch).
    """
    return any(p and not is_protected(p) and (template or patch_paths is None or p in patch_paths)
               for p in map(workspace_path, paths))


def scripted_edit(call: dict) -> dict | None:
    """A run_command call that is a scripted file edit: its paths, outcome and whether it is the template.

    The state is None when the call is unanswered or the budget gate refused it, which is not an attempt.
    """
    if call['name'] != 'run_command':
        return None
    command = str(call['args'].get('command') or '')
    paths = script_write_paths(command)
    if paths is None:
        return None
    result = call['result']
    state = None if result is None or is_refused(result) else script_state(result)
    return {'paths': paths, 'state': state, 'template': template_form(command, result)}


def edit_written(call: dict) -> bool:
    """A successful edit_file or write_file, or a scripted edit whose output says it wrote."""
    if call['name'] in EDIT_TOOLS:
        return call['ok']
    info = scripted_edit(call)
    return info is not None and info['state'] == 'written'


def script_failed(info: dict | None, targets: set[str]) -> bool:
    """A scripted edit that did not write, unless it is a repro script: the template, or a script naming a path that
    the task edits (the graded patch, or an edit_file, write_file or written script). A failed edit never reaches the
    patch, so the other edits of the task are what tell a source file from a scratch file."""
    return info is not None and info['state'] == 'failed' and (info['template'] or any(
        p and not is_protected(p) and p in targets for p in map(workspace_path, info['paths'])))


def edit_targets(outcomes: list[dict], patch_paths: set[str] | None) -> set[str]:
    """Paths the task changes or tries to change by edit_file, write_file or a script that wrote, and the patch's."""
    paths = set(patch_paths or ())
    for c in outcomes:
        info = scripted_edit(c)
        if c['name'] in EDIT_TOOLS:
            paths.add(workspace_path(c['args'].get('filepath')))
        elif info is not None and info['state'] == 'written':
            paths.update(map(workspace_path, info['paths']))
    return paths


def failed_edit_attempt(call: dict, targets: set[str]) -> bool:
    """An edit_file or write_file the tool refused (not the budget gate), or a scripted edit that did not write."""
    if call['name'] in EDIT_TOOLS:
        return call['result'] is not None and is_error(call['result']) and \
            call['result'].get('error_type') not in BUDGET_ERRORS
    return script_failed(scripted_edit(call), targets)


def step_seconds(outcomes: list[dict], call: dict, start: float | None) -> float:
    """Seconds from the previous response (or the task prompt) to this call's response: the model step that made
    the call and the call itself. Without either start the model's own seconds are missing, a lower bound."""
    before = [c['ts'] for c in outcomes if c['at'] < call['at'] and c['ts'] is not None]
    origin = max(before) if before else start if start is not None else call['call_ts']
    return call['ts'] - origin


def edit_attempts(outcomes: list[dict], start: float | None, patch_paths: set[str] | None) -> dict:
    """Scripted edits (source files only), their failures and repeats, every file-writing script, and every failed
    edit attempt with its step seconds."""
    scripts = [(c, scripted_edit(c)) for c in outcomes]
    scripts = [(c, info) for c, info in scripts if info is not None]
    targets = edit_targets(outcomes, patch_paths)
    failed: set[str] = set()
    repeats = failed_scripts = 0
    for c, info in scripts:
        if script_failed(info, targets):
            command = str(c['args'].get('command'))
            failed_scripts += 1
            repeats += command in failed
            failed.add(command)
    attempts = [c for c in outcomes if failed_edit_attempt(c, targets) and c['ts'] is not None]
    return {'script_writes': len(scripts),
            'scripted_edits': sum(1 for _, info in scripts if info['state'] == 'written'
                                  and script_source(info['paths'], info['template'], patch_paths)),
            'failed_scripted_edits': failed_scripts, 'failed_scripted_edit_repeats': repeats,
            'failed_edit_attempts': len(attempts),
            'failed_edit_attempts_s': round(sum(step_seconds(outcomes, c, start) for c in attempts), 1)}


def trace_behaviour(outcomes: list[dict], edits: list[dict], started: bool | None, start: float | None = None,
                    patch_paths: set[str] | None = None) -> tuple[dict, dict]:
    """first_edit_call, test runs, repeats and submits of one session, with the reason where a value is null."""
    reasons: dict[str, str] = {}
    counted = [c for c in outcomes if is_counted(c)]
    out: dict = {'first_edit_call': counted.index(edits[0]) + 1 if edits else None}
    if not edits:
        why = NEVER_STARTED if started is False else NO_EDIT
        reasons['first_edit_call'] = reasons['test_runs_after_last_edit'] = why
    runs = [(c, pytest_args(str(c['args'].get('command') or ''))) for c in outcomes if c['name'] == 'run_command']
    runs = [(c, args) for c, args in runs if args is not None]
    out['test_runs'] = len(runs)
    out['test_runs_after_last_edit'] = sum(1 for c, _ in runs if c['at'] > edits[-1]['at']) if edits else None
    out['test_runs_whole_file'] = sum(1 for _, args in runs if is_whole_file(args))
    # A call with no response has no output to judge, so only answered runs can be cut.
    out['test_runs_cut'] = sum(1 for c, _ in runs if c['result'] is not None
                               and not has_summary_line(output_text(c['result'])))
    # An identical call after a successful edit or write is a re-check of changed files, not a repeat.
    writes = [c['at'] for c in outcomes if edit_written(c)]
    last_seen: dict[str, int] = {}
    repeated = 0
    for c in counted:
        key = f"{c['name']} {json.dumps(c['args'], sort_keys=True, default=str)}"
        before = last_seen.get(key)
        repeated += before is not None and not any(before < w < c['at'] for w in writes)
        last_seen[key] = c['at']
    out['repeated_calls'] = repeated
    kinds = Counter(failed_command_kind(c['result']) for c in outcomes
                    if c['name'] == 'run_command' and c['result'] is not None and is_error(c['result']))
    out['failed_commands'] = sum(kinds.values())
    out.update({f'failed_commands_{k}': kinds.get(k, 0) for k in FAILED_KINDS})
    failed: set[str] = set()
    repeats = 0
    for c in outcomes:
        if c['name'] != 'edit_file':
            continue
        key = json.dumps(c['args'], sort_keys=True, default=str)
        repeats += key in failed
        if c['result'] is not None and is_error(c['result']) and c['result'].get('error_type') not in BUDGET_ERRORS:
            failed.add(key)
    out['failed_edit_repeats'] = repeats
    out.update(edit_attempts(outcomes, start, patch_paths))
    out['scratch_write_failures'] = sum(1 for c in outcomes if c['name'] == 'write_file' and c['result'] is not None
                                        and is_error(c['result']) and 'Path traversal detected' in error_text(c['result']))
    out['submit_calls'] = sum(1 for c in outcomes if c['name'] == 'submit_patch')
    return out, reasons


def source_edit_call(name: str, args: dict, patch_paths: set[str] | None, result: dict | None = None) -> bool:
    """An edit_file on a non-protected path, or a write_file or script whose path is in the graded patch.

    A write_file of a scratch script inside the workspace is not a source edit; it stays out of the patch when the
    agent deletes it. A script that writes a file is judged by script_source. With no patch to look at (None) every
    such path that is not protected counts.
    """
    if name == 'run_command':
        command = str(args.get('command') or '')
        return script_source(script_write_paths(command) or [], template_form(command, result), patch_paths)
    if name not in EDIT_TOOLS:
        return False
    path = workspace_path(args.get('filepath'))
    return not is_protected(path) and (name == 'edit_file' or patch_paths is None or path in patch_paths)


def step_behaviour(steps: list[dict], budget: tuple[int | None, str | None], calls: list[dict] | None,
                   calls_why: str | None, patch_paths: set[str] | None) -> tuple[dict, dict]:
    """Thoughts at the thinking cap, their seconds and the completion size by third, from the model steps."""
    out: dict = {}
    reasons: dict[str, str] = {}
    n = len(steps)
    if n < 3:
        out['completion_tokens_by_third'] = None
        reasons['completion_tokens_by_third'] = 'fewer than three model steps'
    else:
        cuts = (0, n // 3, 2 * n // 3, n)
        out['completion_tokens_by_third'] = [statistics.fmean(s['completion'] for s in steps[a:b])
                                             for a, b in zip(cuts, cuts[1:])]
    value, why = budget
    long_flags = [is_long(s['completion'], value) for s in steps]
    if value is None:
        out.update(dict.fromkeys(('long_steps', 'long_step_s', 'long_steps_then_edit')))
        reasons.update(dict.fromkeys(('long_steps', 'long_step_s', 'long_steps_then_edit'), why))
        return out, reasons
    long = [s for s, flag in zip(steps, long_flags) if flag]
    out['long_steps'] = len(long)
    out['long_steps_then_edit'] = sum(1 for s in long if any(
        source_edit_call(c['name'], c['args'], patch_paths) for c in s['calls']))
    if calls is None:
        out['long_step_s'], reasons['long_step_s'] = None, calls_why
        return out, reasons
    latencies = [lat for lat, flag in zip(step_latencies(steps, calls), long_flags) if flag]
    if any(lat is None for lat in latencies):
        out['long_step_s'] = None
        reasons['long_step_s'] = 'a long step matches no model call with a latency by prompt size'
    else:
        out['long_step_s'] = round(sum(latencies), 1)
    return out, reasons


def call_behaviour(calls: list[dict] | None, why: str | None) -> tuple[dict, dict]:
    """model_s and compaction_s: the seconds of the task's model calls, the summarizer's among them."""
    names = ('model_s', 'compaction_s')
    if calls is None:
        return dict.fromkeys(names), dict.fromkeys(names, why)
    if any(c.get('latency_s') is None for c in calls):
        return dict.fromkeys(names), dict.fromkeys(names, 'a model call has no latency_s')
    return {'model_s': round(sum(c['latency_s'] for c in calls), 1),
            'compaction_s': round(sum(c['latency_s'] for c in calls if c.get('kind') == 'compaction'), 1)}, {}


def attribute_calls(calls: list | None, rows: list[dict]) -> tuple[dict | None, str | None, dict]:
    """Model calls per task.

    By the agent-sandbox window of each task when the windows do not overlap (exact at concurrency 1);
    otherwise by the task id the tap read from the task's context.
    """
    info: dict = {}
    if not isinstance(calls, list) or not calls:
        return None, None, info
    windows = sorted((tuple(r['recorded']['window_ts']), r['id']) for r in rows if r['recorded'].get('window_ts'))
    disjoint = all(a[0][1] <= b[0][0] for a, b in zip(windows, windows[1:]))
    if windows and disjoint and all(isinstance(c.get('end_ts'), (int, float)) for c in calls):
        per_task: dict[str, list] = {r['id']: [] for r in rows}
        for call in calls:
            owner = next((tid for (lo, hi), tid in windows if lo <= call['end_ts'] <= hi), None)
            if owner is None:
                info['unattributed'] = info.get('unattributed', 0) + 1
                continue
            per_task[owner].append(call)
            if 'task' in call:
                info['context_checked'] = info.get('context_checked', 0) + 1
                info['context_agrees'] = info.get('context_agrees', 0) + (call['task'] == owner)
        return per_task, 'window', info
    if all('task' in c for c in calls):
        per_task = {r['id']: [] for r in rows}
        for call in calls:
            if call['task'] in per_task:
                per_task[call['task']].append(call)
            else:
                info['unattributed'] = info.get('unattributed', 0) + 1
        return per_task, 'context', info
    return None, None, info


def task_rows(results: Path, meta: dict | None) -> list[dict]:
    """One row per task from task_results.jsonl, else from run_meta.json, with the eval.py fields."""
    meta_rows = {r.get('id'): r for r in (meta or {}).get('per_task') or []}
    lines = read_jsonl(results / 'task_results.jsonl')
    rows = []
    if lines is not None:
        latest = {line['instance_id']: line for line in lines}
        for line in sorted(latest.values(), key=lambda x: (x.get('task_index') is None, x.get('task_index') or 0)):
            rows.append({'id': line['instance_id'], 'resolved': bool(line.get('resolved')), 'error': line.get('error'),
                         'tool_calls': line.get('tool_calls'), 'model_calls': line.get('total_llm_calls'),
                         'patch_chars': line.get('agent_patch_size'), 'duration_s': line.get('duration_seconds')})
    else:
        for r in meta_rows.values():
            rows.append({'id': r['id'], 'resolved': bool(r.get('resolved')), 'error': r.get('error') or None,
                         'tool_calls': r.get('tool_calls'), 'model_calls': r.get('llm_calls'),
                         'patch_chars': r.get('patch_chars'), 'duration_s': r.get('duration_s')})
    # eval.py writes agent_s: null for every task when its agent hook recorded none, so then none of it is used.
    hook_off = ((meta or {}).get('recording') or {}).get('agent_hook') is False
    for row in rows:
        source = meta_rows.get(row['id']) or {}
        # A failed eval.py record leaves the task's recorded fields incomplete, so none of them is used.
        unrecorded = hook_off or 'record_error' in source
        row['recorded'] = {} if unrecorded else {k: source[k] for k in RECORDED_KEYS if k in source}
    return rows


def load_gold(tasks_path: Path | None) -> dict[str, str] | None:
    if tasks_path is None:
        return None
    lines = read_jsonl(tasks_path)
    if lines is None:
        return None
    # The gold patch is the 'patch' field (swegemma/models/task.py:124).
    return {t['instance_id']: t.get('patch') or '' for t in lines if 'instance_id' in t}


def run_budgets(meta: dict | None, output: Path) -> tuple[dict | None, str | None]:
    """The effective budgets: run_meta.json, else what section 4 of notebooks/eval/eval.py derives."""
    if meta and isinstance(meta.get('budgets'), dict):
        return meta['budgets'], 'run_meta.json'
    run_cfg = (meta or {}).get('run_cfg') or {}
    submission = output / 'submission'
    values: dict = {}
    source = 'run_cfg'
    if (submission / 'agent.yaml').is_file():
        import yaml

        eval_file = next((p for p in (submission / 'eval_config.yaml', submission / 'eval_config.yml')
                          if p.is_file()), None)
        raw = (yaml.safe_load(eval_file.read_text()) if eval_file else None) or {}
        values = dict(raw.get('evaluation', raw))
        values = {'timeout_seconds': values.get('timeout_seconds', 300),
                  'max_tool_calls': values.get('max_tool_calls', 100),
                  'max_time_minutes': values.get('max_time_minutes', 60.0), 'max_turns': values.get('max_turns')}
        source = 'submission eval_config.yaml and run_cfg'
    values.update({k: run_cfg[k] for k in BUDGET_KEYS if k in run_cfg})
    if not values:
        return None, None
    casts = {'timeout_seconds': int, 'max_tool_calls': int, 'max_time_minutes': float, 'max_turns': int}
    return {k: casts[k](values[k]) if values.get(k) is not None else None for k in BUDGET_KEYS}, source


def log_lines(path: Path) -> list[str]:
    try:
        text = path.read_text(encoding='utf-8')
    except OSError:
        return []
    try:
        entries = json.loads(text)
    except ValueError:
        return text.splitlines()
    if not isinstance(entries, list):
        return text.splitlines()
    # Kaggle stores the kernel log as a JSON list of stream chunks.
    return [line for e in entries if isinstance(e, dict) for line in str(e.get('data', '')).splitlines()]


def kernel_log(output: Path) -> Path | None:
    """The kernel log as tools/kaggle_eval.py pull saves it, <kernel>.log, else the only *.log in the output."""
    stamp = output.parent / 'kernel.txt'
    kernel = stamp.read_text().strip() if stamp.is_file() else DEFAULT_KERNEL
    if (output / f'{kernel}.log').is_file():
        return output / f'{kernel}.log'
    logs = sorted(output.glob('*.log'))
    return logs[0] if len(logs) == 1 else None


def pre_vllm_seconds(meta: dict | None, output: Path) -> tuple[float | None, str | None]:
    """Seconds from script start to the vLLM launch: run_meta.json, else eval.py's 'vLLM up at' log line."""
    if meta and meta.get('pre_vllm_s') is not None:
        return meta['pre_vllm_s'], 'run_meta.json'
    log = kernel_log(output)
    for line in log_lines(log) if log else []:
        match = VLLM_UP.match(line.strip())
        if match:
            startup = (meta or {}).get('vllm_startup_s') or float(match.group(2))
            return round(int(match.group(1)) - startup, 1), log.name
    return None, None


def analyse_task(row: dict, events: list[dict] | None, patch: str | None, gold: dict | None, calls: dict,
                 strip_ok: bool, cap_s: float | None, thinking_budget: tuple = (None, 'thinking_budget not read')) -> dict:
    recorded = row['recorded']
    reasons: dict[str, str] = {}
    started = None if 'agent_s' not in recorded else recorded['agent_s'] is not None
    if started is False and events is None:
        events = []
    end, err_class, why = session_end(row, recorded, events)
    if why:
        reasons['end'] = why

    agent_max, lower = None, False
    if 'agent_s' in recorded:
        agent_s, agent_source = recorded['agent_s'], 'harness'
        if agent_s is None:
            reasons['agent_s'] = 'agent loop never started'
    else:
        agent_s, why, lower = trace_agent_seconds(row, events, end, cap_s)
        agent_source = 'trace'
        if why:
            reasons['agent_s'] = why
        setup = prompt_elapsed(events) if events else None
        if setup is not None and row.get('duration_s') is not None:
            agent_max = round(row['duration_s'] - setup, 1)

    out = {'id': row['id'], 'resolved': row['resolved'], 'agent_s': agent_s, 'agent_s_source': agent_source,
           'agent_s_max': agent_max, 'agent_s_lower_bound': lower, 'agent_started': started,
           'duration_s': row.get('duration_s'), 'tool_calls': row.get('tool_calls'),
           'model_calls': row.get('model_calls'), 'end': end, 'error_class': err_class,
           'no_edit': None if row.get('patch_chars') is None else row['patch_chars'] == 0,
           'zero_model_calls': row.get('model_calls') == 0 or started is False}
    if out['no_edit'] is None:
        reasons['no_edit'] = 'patch size unknown: the result records no agent_patch_size'

    trace_fields = ('first_edit_s', 'patch_final_s', 'patch_differs', 'edit_file_calls', 'malformed_edit_calls',
                    'malformed_by_kind', 'unknown_tool_calls', 'tool_errors', 'undeclared_arg_calls', 'undeclared_args')
    behaviour_fields = ('first_edit_call', 'long_steps', 'long_step_s', 'long_steps_then_edit', 'tool_s',
                        'completion_tokens_by_third', 'test_runs', 'test_runs_after_last_edit', 'test_runs_whole_file',
                        'test_runs_cut', 'repeated_calls', 'failed_edit_repeats', 'scratch_write_failures',
                        'submit_calls', 'failed_commands', *(f'failed_commands_{k}' for k in FAILED_KINDS),
                        *EDIT_ATTEMPT_FIELDS)
    task_calls = calls['tap'] if calls['tap'] is not None else calls['old']
    calls_why = calls['tap_reason'] or 'model calls cannot be matched to tasks'
    if events is None:
        out.update(dict.fromkeys(trace_fields + behaviour_fields))
        reasons.update(dict.fromkeys(trace_fields + behaviour_fields, 'trace missing'))
    else:
        outcomes = tool_outcomes(events)
        start = prompt_ts(events)
        patch_paths = None if patch is None and row.get('patch_chars') else set(patch_spans(patch or ''))
        edits = [c for c in outcomes
                 if edit_written(c) and source_edit_call(c['name'], c['args'], patch_paths, c['result'])]
        submits = [c for c in outcomes if c['ok'] and c['name'] == 'submit_patch']
        out['first_edit_s'] = round(edits[0]['ts'] - start, 1) if edits and start is not None else None
        if out['first_edit_s'] is None:
            reasons['first_edit_s'] = NEVER_STARTED if started is False else NO_EDIT
        final = submits[-1] if submits else (edits[-1] if edits and row.get('patch_chars') else None)
        out['patch_final_s'] = round(final['ts'] - start, 1) if final and start is not None else None
        if out['patch_final_s'] is None:
            reasons['patch_final_s'] = ('no graded patch' if not row.get('patch_chars') else
                                        'the graded patch came from run_command edits, which the trace does not mark')
        out['patch_differs'] = bool(submits) and any(edit_written(c) and c['done'] > submits[-1]['done']
                                                     for c in outcomes)
        answered = [c for c in outcomes if c['result'] is not None]
        edit_calls = [c for c in answered if c['name'] == 'edit_file']
        bad = [c for c in edit_calls if is_error(c['result']) and c['result'].get('error_type') not in BUDGET_ERRORS]
        kinds = Counter(edit_error_kind(c['result']) for c in bad)
        out['edit_file_calls'] = len(edit_calls)
        out['malformed_edit_calls'] = len(bad)
        out['malformed_by_kind'] = {k: kinds.get(k, 0) for k in ('no_match', 'multiple_matches', 'missing_argument',
                                                                 'other')}
        # google/adk/flows/llm_flows/functions.py:995, returned to the model by agent_runner.py:277-281.
        out['unknown_tool_calls'] = sum(1 for c in answered if is_error(c['result']) and
                                        error_text(c['result']).startswith(f"Tool '{c['name']}' not found."))
        errors: dict[str, Counter] = {}
        for c in answered:
            if is_error(c['result']):
                errors.setdefault(c['name'], Counter())[error_label(c['result'])] += 1
        out['tool_errors'] = {tool: dict(sorted(n.items())) for tool, n in sorted(errors.items())}
        declared = [c for c in outcomes if c['name'] in DECLARED_ARGS]
        out['undeclared_arg_calls'] = sum(1 for c in declared if set(c['args']) - DECLARED_ARGS[c['name']])
        out['undeclared_args'] = dict(Counter(f'{c["name"]}: {key}' for c in declared for key in c['args']
                                              if key not in DECLARED_ARGS[c['name']]))
        fields, why = trace_behaviour(outcomes, edits, started, start, patch_paths)
        out.update(fields)
        reasons.update(why)
        out['tool_s'] = tool_seconds(outcomes)
        fields, why = step_behaviour(model_steps(events), thinking_budget, task_calls, calls_why, patch_paths)
        out.update(fields)
        reasons.update(why)
    fields, why = call_behaviour(task_calls, calls_why)
    out.update(fields)
    reasons.update(why)

    if not row.get('patch_chars'):
        out['wrong_file'] = out['near_miss'] = False
    elif gold is None or row['id'] not in gold:
        out['wrong_file'] = out['near_miss'] = None
        reasons['wrong_file'] = reasons['near_miss'] = 'gold patch not found in the tasks file'
    elif patch is None:
        out['wrong_file'] = out['near_miss'] = None
        reasons['wrong_file'] = reasons['near_miss'] = f'patches/{row["id"]}.patch missing'
    else:
        agent_spans, gold_spans = patch_spans(patch), patch_spans(gold[row['id']])
        touched = set(agent_spans) & set(gold_spans)
        out['wrong_file'] = not touched
        out['near_miss'] = not row['resolved'] and bool(touched) and near_gold(agent_spans, gold_spans)

    out['context_overflow'] = None if end is None else err_class == 'context_overflow'
    if end is None:
        reasons['context_overflow'] = 'session end unknown'

    fields, why = call_classes(events, calls)
    out.update(fields)
    reasons.update(why)

    if strip_ok and 'stripped_paths' in recorded:
        out['stripped_paths'] = list(recorded['stripped_paths'])
    else:
        out['stripped_paths'] = None
        reasons['stripped_paths'] = 'not recorded: no eval.py strip record for this task'
    out['null_reasons'] = reasons
    return out


def class_entry(values: list, reasons: list) -> dict:
    known = [v for v in values if v is not None]
    unknown = Counter(r for v, r in zip(values, reasons) if v is None)
    count = sum(1 for v in known if v) if known else None
    return {'count': count, 'share': count / len(known) if known else None, 'known': len(known),
            'unknown': len(values) - len(known), 'reasons': dict(unknown)}


def classes(tasks: list[dict]) -> dict:
    def entry(field, test=bool, reason_key=None):
        values = [None if t[field] is None else test(t[field]) for t in tasks]
        return class_entry(values, [t['null_reasons'].get(reason_key or field) for t in tasks])

    out = {'resolved': entry('resolved')}
    for end in END_CLASSES:
        out[f'end_{end}'] = entry('end', lambda v, e=end: v == e)
    out['end_error']['by_class'] = dict(sorted(Counter(t['error_class'] for t in tasks if t['end'] == 'error').items()))
    for name in ('no_edit', 'wrong_file', 'near_miss'):
        out[name] = entry(name)
    out['malformed_calls'] = class_entry(
        [None if t['malformed_edit_calls'] is None else t['malformed_edit_calls'] + t['unknown_tool_calls'] > 0
         for t in tasks], [t['null_reasons'].get('malformed_edit_calls') for t in tasks])
    out['truncated_calls'] = entry('truncated_calls')
    out['context_overflow'] = entry('context_overflow')
    out['compaction'] = entry('compactions')
    out['stripped_test_edits'] = entry('stripped_paths')
    out['patch_differs'] = entry('patch_differs')
    out['zero_model_calls'] = entry('zero_model_calls')
    return out


def totals(tasks: list[dict]) -> dict:
    def total(field):
        values = [t[field] for t in tasks if t[field] is not None]
        return sum(values) if values else None

    kinds = [t['malformed_by_kind'] for t in tasks if t['malformed_by_kind'] is not None]
    errors: dict[str, Counter] = {}
    for t in tasks:
        for tool, labels in (t['tool_errors'] or {}).items():
            errors.setdefault(tool, Counter()).update(labels)
    known_errors = any(t['tool_errors'] is not None for t in tasks)
    return {'edit_file_calls': total('edit_file_calls'), 'malformed_edit_calls': total('malformed_edit_calls'),
            'malformed_by_kind': {k: sum(d[k] for d in kinds) for k in kinds[0]} if kinds else None,
            'unknown_tool_calls': total('unknown_tool_calls'), 'truncated_calls': total('truncated_calls'),
            'truncated_sources': dict(Counter(t['truncated_source'] for t in tasks if t['truncated_source'])),
            'compaction_events': total('compactions'),
            'compaction_sources': dict(Counter(t['compactions_source'] for t in tasks if t['compactions_source'])),
            'tool_errors': {tool: dict(sorted(n.items())) for tool, n in sorted(errors.items())} if known_errors else None,
            'undeclared_arg_calls': total('undeclared_arg_calls')}


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])


MEAN_ONLY = ('first_edit_call',)
BEHAVIOUR_TOTALS = (*EDIT_ATTEMPT_FIELDS, 'failed_commands', *(f'failed_commands_{k}' for k in FAILED_KINDS),
                    'long_steps', 'long_step_s',
                    'long_steps_then_edit', 'model_s', 'tool_s', 'compaction_s', 'test_runs',
                    'test_runs_after_last_edit', 'test_runs_whole_file', 'test_runs_cut', 'repeated_calls',
                    'failed_edit_repeats', 'scratch_write_failures', 'submit_calls')


def behaviour(tasks: list[dict]) -> dict:
    """Per new value: total and mean over the tasks that know it, and why the others do not."""
    out = {}
    for field in (*MEAN_ONLY, *BEHAVIOUR_TOTALS, 'completion_tokens_by_third'):
        known = [t[field] for t in tasks if t[field] is not None]
        entry = {'known': len(known), 'unknown': len(tasks) - len(known),
                 'reasons': dict(Counter(t['null_reasons'].get(field) for t in tasks if t[field] is None))}
        if field == 'completion_tokens_by_third':
            entry['mean'] = [statistics.fmean(v[i] for v in known) for i in range(3)] if known else None
        else:
            entry['mean'] = statistics.fmean(known) if known else None
            if field not in MEAN_ONLY:
                entry['total'] = round(sum(known), 1) if known else None
        out[field] = entry
    return out


def agent_seconds(tasks: list[dict]) -> dict:
    values = [t['agent_s'] for t in tasks if t['agent_s'] is not None]
    unknown = [t for t in tasks if t['agent_s'] is None and t['agent_started'] is not False]
    out = {'known': len(values), 'not_started': sum(1 for t in tasks if t['agent_started'] is False),
           'unknown': len(unknown), 'sources': dict(Counter(t['agent_s_source'] for t in tasks
                                                            if t['agent_s'] is not None))}
    if not values:
        return {**out, 'mean': None, 'median': None, 'p90': None,
                'reason': 'no task has agent-loop seconds: ' + '; '.join(sorted({t['null_reasons']['agent_s']
                                                                                 for t in unknown}))}
    return {**out, 'mean': statistics.fmean(values), 'median': statistics.median(values),
            'p90': percentile(values, 0.9)}


def cap_curve(tasks: list[dict], caps: list[float], run_cap: float | None) -> list[dict]:
    """Per cap: resolved tasks whose graded patch was final before it, and the share of tasks still running.

    Both are censored above the run's own cap, where sessions were cut, and are null there.
    """
    resolved = [t for t in tasks if t['resolved']]
    known = [t for t in resolved if t['patch_final_s'] is not None]
    unknown = [t for t in tasks if t['agent_s'] is None and t['agent_started'] is not False]
    rows = []
    for cap in caps:
        limit = cap * 60
        row = {'cap_min': cap, 'resolved_final_before': sum(1 for t in known if t['patch_final_s'] < limit),
               'resolved_final_unknown': len(resolved) - len(known)}
        censored = None
        if run_cap is None:
            censored = 'the run time cap is unknown, so values above it would be censored'
        elif cap > run_cap:
            censored = f'above the run time cap of {run_cap} min, where sessions were cut'
        if censored:
            row['resolved_final_before'] = row['running_share'] = None
            row['resolved_final_reason'] = row['running_reason'] = censored
        elif unknown or not tasks:
            row['running_share'] = None
            row['running_reason'] = f'agent_s unknown for {len(unknown)} of {len(tasks)} tasks'
        else:
            row['running_share'] = sum(1 for t in tasks if t['agent_s'] is not None and t['agent_s'] >= limit) / len(tasks)
        rows.append(row)
    return rows


def id_list(ids: list[str], limit: int = 3) -> str:
    return ', '.join(ids[:limit]) + (f' and {len(ids) - limit} more' if len(ids) > limit else '')


def health_check(name: str, ids: list[str], unknown: str | None = None, run_level: bool = False,
                 listed: str = '') -> dict:
    """One check: failed when it fired, else unknown when the data cannot decide, else ok.

    A run-level check has no task to name, so `run_level` with ids stands for one firing. `listed` is text for the
    note about tasks that were looked at and do not fail the check.
    """
    fired = len(ids) if not run_level else int(bool(ids))
    note = HEALTH_CHECKS[name] + (f'; {listed}' if listed else '')
    if fired:
        return {'count': fired, 'tasks': [] if run_level else ids, 'status': 'failed', 'note': note}
    if unknown:
        return {'count': None, 'tasks': [], 'status': 'unknown', 'note': unknown + (f'; {listed}' if listed else '')}
    return {'count': 0, 'tasks': [], 'status': 'ok', 'note': note}


def named(items: list[str], what: str) -> str:
    return f'{what}: {", ".join(items)}' if items else ''


def run_health(meta: dict | None, rows: list[dict], tasks: list[dict], recording: dict) -> dict:
    """Whether the run's infrastructure worked, apart from its score. A failed check makes the run unhealthy."""
    def ids(test) -> list[str]:
        return [t['id'] for t in tasks if test(t)]

    # An unresolved task keeps its error in the result row (verification.py:697), so only it can have an unknown end.
    undecided = 'a task that did not resolve has no known session end' if any(
        t['end'] is None and not t['resolved'] for t in tasks) else None
    no_meta = 'no run_meta.json'
    requested = ((meta or {}).get('run_cfg') or {}).get('task_ids')
    have = {r['id'] for r in rows}
    per_task = (meta or {}).get('per_task')
    no_calls = 'a result row has no total_llm_calls' if any(r['model_calls'] is None for r in rows) else None
    # Without the agent hook the end comes from the result error text alone, and the tap is the only call record.
    no_hook = None if recording.get('agent_hook') else 'the run has no eval.py agent hook, so model-call failures are ' \
        'known only from result error text'
    request_side = [f'{t["id"]} ({t["error_class"]})' for t in tasks
                    if t['end'] == 'error' and t['error_class'] in REQUEST_ERROR_CLASSES]
    patch_size = {r['id']: r.get('patch_chars') for r in rows}
    test_patch = [r['id'] for r in rows if str(r['error'] or '').startswith('Failed to apply test_patch')]
    # The agent can cause a test_patch conflict by editing a file the test patch touches, unless it made no patch.
    own = [i for i in test_patch if patch_size[i] == 0]
    verification = [r['id'] for r in rows if str(r['error'] or '').startswith(VERIFICATION_ERRORS)
                    and r['id'] not in test_patch] + own
    checks = {
        'run_complete': health_check('run_complete', ['run_meta.json'] if meta is None else [], run_level=True),
        'missing_tasks': health_check(
            'missing_tasks', [i for i in requested if i not in have] if isinstance(requested, list) else [],
            None if isinstance(requested, list) else 'run_cfg.task_ids is not in run_meta.json'),
        'harness_error': health_check(
            'harness_error', ids(lambda t: t['end'] == 'error' and t['error_class'] not in REQUEST_ERROR_CLASSES),
            undecided, listed=named(request_side, 'request-side')),
        'no_model_call': health_check('no_model_call', ids(lambda t: t['zero_model_calls']), no_calls),
        'record_error': health_check('record_error', [r['id'] for r in per_task or [] if 'record_error' in r],
                                     None if isinstance(per_task, list) else no_meta),
        'llm_error': health_check('llm_error', ids(lambda t: t['end'] == 'error' and t['error_class'] in LLM_ERROR_CLASSES),
                                  undecided or no_hook, listed=named(request_side, 'request-side')),
        'verification_error': health_check(
            'verification_error', sorted(verification, key=[r['id'] for r in rows].index),
            listed=named([i for i in test_patch if i not in own], 'test_patch conflicts with an agent patch')),
        'server_start': health_check('server_start', ['vllm_startup_s'] if meta and meta.get('vllm_startup_s') is None
                                     else [], no_meta if meta is None else None, run_level=True),
    }
    failed = {name: c for name, c in checks.items() if c['status'] == 'failed'}
    reasons = [f'{name}: {id_list(c["tasks"])}' if c['tasks'] else RUN_LEVEL_REASONS[name] for name, c in failed.items()]
    return {'verdict': 'unhealthy' if failed else 'healthy', 'reasons': reasons, 'checks': checks}


def health_line(health: dict) -> str:
    if health['verdict'] == 'unhealthy':
        return f'Health: unhealthy ({"; ".join(health["reasons"])})'
    unknown = sum(1 for c in health['checks'].values() if c['status'] == 'unknown')
    return 'Health: healthy' + (f' ({unknown} check{"" if unknown == 1 else "s"} unknown)' if unknown else '')


def run_speed(calls, concurrency: int) -> dict:
    """Generation speed over the agent calls of llm_calls.json: completion_tokens (eval.py:282) over latency_s.

    A call with no latency or token count, or with zero of either, has no rate and is counted in skipped.
    Whether completion_tokens includes thinking tokens is not verified from the installed source (the serving
    stack's usage is passed through unchanged); the largest call in a run with a 2,048 thinking budget has 2,262
    completion tokens, which suggests it does.
    """
    out = dict.fromkeys(('output_tokens_per_s_median', 'output_tokens_per_s_mean', 'output_tokens_per_s_total',
                         'latency_s_median', 'prompt_tokens_median'))
    agent = [c for c in calls if isinstance(c, dict) and c.get('kind') != 'compaction'] if isinstance(calls, list) else []
    used = [c for c in agent if c.get('latency_s') and c.get('completion_tokens')]
    # Older runs have no kind field, so compaction calls cannot be told apart there.
    no_kind = bool(agent) and not any('kind' in c for c in agent)
    compaction = None if no_kind else len(calls) - len(agent) if isinstance(calls, list) else 0
    out.update(concurrency=concurrency, calls=len(used), skipped=len(agent) - len(used),
               compaction_calls=compaction, note='kind missing, compaction calls not excluded' if no_kind else None)
    if not used:
        out['note'] = 'llm_calls.json missing' if not isinstance(calls, list) else 'no call with a latency and tokens'
        return out
    rates = [c['completion_tokens'] / c['latency_s'] for c in used]
    prompts = [c['prompt_tokens'] for c in used if c.get('prompt_tokens') is not None]
    out.update(output_tokens_per_s_median=round(statistics.median(rates), 2),
               output_tokens_per_s_mean=round(statistics.fmean(rates), 2),
               output_tokens_per_s_total=round(sum(c['completion_tokens'] for c in used)
                                               / sum(c['latency_s'] for c in used), 2),
               latency_s_median=round(statistics.median(c['latency_s'] for c in used), 2),
               prompt_tokens_median=statistics.median(prompts) if prompts else None)
    return out


def build_report(run_dir: Path, tasks_path: Path | None, caps: list[float]) -> dict:
    results = locate(run_dir)
    if results is None:
        raise FileNotFoundError(f'no task_results.jsonl or run_meta.json under {run_dir}')
    output = results.parent
    meta = read_json(results / 'run_meta.json')
    meta = meta if isinstance(meta, dict) else None
    rows = task_rows(results, meta)
    budgets, budgets_source = run_budgets(meta, output)
    cap_s = budgets['max_time_minutes'] * 60 if budgets and budgets.get('max_time_minutes') else None
    recording = (meta or {}).get('recording') or {}
    gold = load_gold(tasks_path)
    traces = {}
    for row in rows:
        trace = read_json(results / 'traces' / f'trace_{row["id"].replace("/", "__")}.json')
        traces[row['id']] = trace_events(trace) if isinstance(trace, dict) else None

    calls = read_json(results / 'llm_calls.json')
    tap_reason, tap_calls, old_calls, method, attribution = None, None, None, None, {}
    if not isinstance(calls, list):
        tap_reason = 'llm_calls.json missing'
    elif not recording.get('llm_tap'):
        tap_reason = 'llm_calls.json has no finish_reason or kind: run predates the eval.py tap fields'
    else:
        tap_calls, method, attribution = attribute_calls(calls, rows)
        if tap_calls is None:
            tap_calls = {r['id']: [] for r in rows} if not calls else None
            tap_reason = 'model calls cannot be attributed to tasks'
    concurrency = int(((meta or {}).get('run_cfg') or {}).get('concurrency') or 1)
    if tap_calls is None and isinstance(calls, list) and calls and concurrency == 1:
        matched, info = match_old_calls(calls, rows, traces)
        if info['agent_calls_matched']:
            old_calls, method, attribution = matched, 'prompt_tokens', info
    max_output = max_output_tokens(output) if tap_calls is None else None
    thinking = config_value(output, 'thinking_budget')

    tasks = []
    for row in rows:
        patch_file = results / 'patches' / f'{row["id"].replace("/", "__")}.patch'
        patch = patch_file.read_text(encoding='utf-8') if patch_file.is_file() else None
        calls_for_task = {'tap': tap_calls.get(row['id']) if tap_calls is not None else None, 'tap_reason': tap_reason,
                          'old': old_calls.get(row['id']) if old_calls is not None else None,
                          'max_output': max_output}
        tasks.append(analyse_task(row, traces[row['id']], patch, gold, calls_for_task,
                                  bool(recording.get('strip_hook')), cap_s, thinking))

    pre_vllm, pre_vllm_source = pre_vllm_seconds(meta, output)
    return {
        'run': {'label': (meta or {}).get('label') or run_dir.resolve().name, 'model': (meta or {}).get('model'),
                'run_dir': str(run_dir), 'results_dir': str(results), 'tasks': len(tasks),
                'resolved': sum(1 for t in tasks if t['resolved']), 'budgets': budgets,
                'budgets_source': budgets_source, 'pre_vllm_s': pre_vllm, 'pre_vllm_source': pre_vllm_source,
                'run_meta': meta is not None, 'traces': sum(1 for e in traces.values() if e is not None),
                'recording': recording, 'max_output_tokens': max_output, 'thinking_budget': thinking[0],
                'call_attribution': method, **attribution,
                'tasks_file': str(tasks_path) if gold is not None else None},
        'health': run_health(meta, rows, tasks, recording),
        'speed': run_speed(calls, concurrency),
        'tasks': tasks,
        'classes': classes(tasks),
        'totals': totals(tasks),
        'behaviour': behaviour(tasks),
        'agent_seconds': agent_seconds(tasks),
        'cap_curve': cap_curve(tasks, caps, budgets.get('max_time_minutes') if budgets else None),
        'sources': SOURCES,
    }


def submission_hashes(submission: Path) -> tuple[str, str]:
    """sha256 over a submission's files (sorted relative paths and contents), and config_sha256, the same hash
    without eval_config.yaml, which matches across submissions that differ only in their budgets."""
    full, config = hashlib.sha256(), hashlib.sha256()
    for path in sorted((p for p in submission.rglob('*') if p.is_file()),
                       key=lambda p: p.relative_to(submission).as_posix()):
        rel = path.relative_to(submission).as_posix()
        data = path.read_bytes()
        entry = rel.encode() + b'\0' + str(len(data)).encode() + b'\0' + data
        full.update(entry)
        if rel != 'eval_config.yaml':
            config.update(entry)
    return full.hexdigest(), config.hexdigest()


def timing_agent_s(task: dict | None, row: dict, cap_s: float) -> tuple[float | None, str]:
    """agent_s for the timing tool when the harness did not time the loop, never below the best estimate.

    An exact trace value stays. Otherwise the loop may have run longer than the trace shows, or at all: a session
    ended by the time cap counts the cap, and any other counts an upper bound, agent_s_max or else the whole
    duration. Null is left only when not even the duration is known, and the timing tool refuses it.
    """
    if task is None:
        duration = row.get('duration_s')
        return (duration, 'trace_upper_bound') if duration is not None else (None, 'unknown')
    if task['agent_s'] is not None and task['agent_s_lower_bound'] is False:
        return task['agent_s'], 'trace'
    if task['end'] == 'time_cap':
        return cap_s, 'time_cap'
    upper = task['agent_s_max'] if task['agent_s_max'] is not None else task['duration_s']
    if upper is None:
        return None, 'unknown'
    return max(upper, task['agent_s'] or 0.0), 'trace_upper_bound'


def timing_meta(meta: dict, report: dict, submission: Path) -> dict:
    """run_meta.json with per-task agent_s, budgets, pre_vllm_s and the submission hashes for tools/pack.py --timing."""
    out = json.loads(json.dumps(meta))
    tasks = {t['id']: t for t in report['tasks']}
    cap_s = report['run']['budgets']['max_time_minutes'] * 60
    for row in out.get('per_task') or []:
        t = tasks.get(row.get('id'))
        if t is not None and t['agent_s_source'] == 'harness':
            row['agent_s_source'] = 'harness'
        else:
            row['agent_s'], row['agent_s_source'] = timing_agent_s(t, row, cap_s)
    out['budgets'] = report['run']['budgets']
    out['health'] = report['health']
    if report['run']['pre_vllm_s'] is not None:
        out['pre_vllm_s'] = report['run']['pre_vllm_s']
    if submission.is_dir():
        out['submission_sha256'], out['config_sha256'] = submission_hashes(submission)
    else:
        out['submission_sha256'] = out['config_sha256'] = None
        out['submission_sha256_reason'] = 'no submission directory in the run output'
    return out


def fmt(value, digits: int = 1) -> str:
    if value is None:
        return 'null'
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, float):
        return f'{value:.{digits}f}'
    return str(value)


def speed_line(speed: dict) -> str:
    where = f'concurrency {speed["concurrency"]}'
    if speed['output_tokens_per_s_median'] is None:
        return f'Speed: not available ({speed["note"]}), {where}'
    return (f'Speed: {fmt(speed["output_tokens_per_s_median"])} output tokens per second '
            f'(median over {speed["calls"]} calls; {fmt(speed["output_tokens_per_s_total"])} by totals), {where}')


def render_md(rep: dict) -> str:
    run, cls = rep['run'], rep['classes']
    lines = [f'# Run report: {run["label"]}', '',
             health_line(rep['health']), speed_line(rep['speed']), '',
             f'Model {run["model"] or "unknown"}; {run["tasks"]} tasks, {run["resolved"]} resolved. '
             f'Results: `{run["results_dir"]}`.',
             f'Budgets: {run["budgets"]} ({run["budgets_source"] or "not found"}). '
             f'Seconds before vLLM launch: {fmt(run["pre_vllm_s"])} ({run["pre_vllm_source"] or "not found"}).',
             f'Traces found: {run["traces"]}. eval.py records: {run["recording"] or "none (older run)"}. '
             f'Model-call attribution: {run["call_attribution"] or "none"}.', '']
    if run['recording'].get('agent_hook') is False:
        lines += ['The eval.py agent hook recorded no task, so this run is reported from its traces and results, '
                  'like a run that predates the hook.', '']
    lines += ['## Classes', '', '| class | count | share | known | unknown |', '|---|---|---|---|---|']
    for name, entry in cls.items():
        share = fmt(entry['share'] * 100, 0) + '%' if entry['share'] is not None else 'null'
        lines.append(f'| {name} | {fmt(entry["count"])} | {share} | {entry["known"]} | {entry["unknown"]} |')
    lines += ['', f'Error classes: {cls["end_error"]["by_class"] or "none"}.', '',
              f'Totals: {rep["totals"]}.', '', '## Agent-loop seconds', '']
    stats = rep['agent_seconds']
    lines.append(f'mean {fmt(stats["mean"])}, median {fmt(stats["median"])}, p90 {fmt(stats["p90"])} over '
                 f'{stats["known"]} tasks (sources {stats["sources"]}); {stats["not_started"]} never started, '
                 f'{stats["unknown"]} unknown.' + (f' {stats["reason"]}' if stats.get('reason') else ''))
    lines += ['', '## Behaviour', '',
              '| id | first edit call | long steps (then edit) | long step s | model s | compaction s | tool s '
              '| tokens by third | test runs (after last edit, whole file, cut) | repeated calls '
              '| failed edit repeats | scratch write failures '
              '| scripted edits (failed, failed repeats; all file-writing scripts) | submits |',
              '|' + '---|' * 14]
    for t in rep['tasks']:
        thirds = 'null' if t['completion_tokens_by_third'] is None else \
            ' / '.join(f'{v:.0f}' for v in t['completion_tokens_by_third'])
        long_steps = 'null' if t['long_steps'] is None else f'{t["long_steps"]} ({fmt(t["long_steps_then_edit"])})'
        tests = 'null' if t['test_runs'] is None else (
            f'{t["test_runs"]} ({fmt(t["test_runs_after_last_edit"])}, {fmt(t["test_runs_whole_file"])}, '
            f'{fmt(t["test_runs_cut"])})')
        scripts = 'null' if t['scripted_edits'] is None else (
            f'{t["scripted_edits"]} ({t["failed_scripted_edits"]}, {t["failed_scripted_edit_repeats"]}; '
            f'{t["script_writes"]})')
        lines.append(f'| {t["id"]} | {fmt(t["first_edit_call"])} | {long_steps} | {fmt(t["long_step_s"])} '
                     f'| {fmt(t["model_s"])} | {fmt(t["compaction_s"])} | {fmt(t["tool_s"])} | {thirds} | {tests} '
                     f'| {fmt(t["repeated_calls"])} | {fmt(t["failed_edit_repeats"])} '
                     f'| {fmt(t["scratch_write_failures"])} | {scripts} | {fmt(t["submit_calls"])} |')
    lines += ['', f'Thinking budget {fmt(run["thinking_budget"])}. Over the tasks that know each value:']
    for name, entry in rep['behaviour'].items():
        mean = entry['mean']
        mean = 'null' if mean is None else ' / '.join(fmt(v) for v in mean) if isinstance(mean, list) else fmt(mean, 2)
        total = f'total {fmt(entry["total"])}, ' if 'total' in entry else ''
        lines.append(f'- {name}: {total}mean {mean}, known {entry["known"]}, unknown {entry["unknown"]}')
    lines += ['', '## Cap curve', '',
              '| cap min | resolved, patch final before cap | resolved, final time unknown | share still running |',
              '|---|---|---|---|']
    for row in rep['cap_curve']:
        running = fmt(row['running_share'] * 100, 0) + '%' if row['running_share'] is not None else 'null'
        lines.append(f'| {row["cap_min"]} | {fmt(row["resolved_final_before"])} | {row["resolved_final_unknown"]} '
                     f'| {running} |')
    lines += ['', '## Tasks', '',
              '| id | resolved | end | agent s | source | task s | tools | model calls | first edit s '
              '| patch final s | flags |', '|---|---|---|---|---|---|---|---|---|---|---|']
    flags = (('no_edit', 'no edit'), ('wrong_file', 'wrong file'), ('near_miss', 'near miss'),
             ('context_overflow', 'overflow'), ('patch_differs', 'patch differs'),
             ('zero_model_calls', 'zero calls'))
    for t in rep['tasks']:
        marks = [label for key, label in flags if t[key]]
        if t['malformed_edit_calls'] or t['unknown_tool_calls']:
            marks.append(f'malformed {t["malformed_edit_calls"]}+{t["unknown_tool_calls"]}')
        if t['truncated_calls']:
            marks.append(f'truncated {t["truncated_calls"]}')
        if t['compactions']:
            marks.append(f'compactions {t["compactions"]}')
        if t['stripped_paths']:
            marks.append('stripped ' + ' '.join(t['stripped_paths']))
        if t['tool_errors']:
            marks.append('tool errors ' + ', '.join(f'{tool} {sum(n.values())}' for tool, n in t['tool_errors'].items()))
        if t['undeclared_arg_calls']:
            marks.append(f'undeclared args {t["undeclared_arg_calls"]}')
        end = t['end'] or 'unknown'
        if t['error_class']:
            end += f' ({t["error_class"]})'
        agent = fmt(t['agent_s']) + (f' to {fmt(t["agent_s_max"])}' if t['agent_s_lower_bound'] else '')
        lines.append(f'| {t["id"]} | {fmt(t["resolved"])} | {end} | {agent} | {t["agent_s_source"]} '
                     f'| {fmt(t["duration_s"])} | {fmt(t["tool_calls"])} | {fmt(t["model_calls"])} '
                     f'| {fmt(t["first_edit_s"])} | {fmt(t["patch_final_s"])} | {", ".join(marks)} |')
    nulls = Counter((field, reason) for t in rep['tasks'] for field, reason in t['null_reasons'].items())
    lines += ['', '## Not computed', '']
    lines += [f'- {field}, {n} tasks: {reason}' for (field, reason), n in sorted(nulls.items())] or ['- nothing']
    lines += ['', '## Where each value comes from', '']
    lines += [f'- {name}: {source}' for name, source in rep['sources'].items()]
    return '\n'.join(lines) + '\n'


def value_of(field: str):
    return lambda t: t[field]


def end_is(kind: str):
    return lambda t: None if t['end'] is None else t['end'] == kind


# (label, value of one task or None when unknown, how a set of tasks reduces)
COMPARE_METRICS = (
    [('resolved', value_of('resolved'), 'sum')]
    + [(f'end: {kind}', end_is(kind), 'sum') for kind in END_CLASSES]
    + [('empty patches', value_of('no_edit'), 'sum'),
       ('agent seconds, mean', value_of('agent_s'), 'mean'),
       ('first edit call, mean', value_of('first_edit_call'), 'mean'),
       ('first edit seconds, mean', value_of('first_edit_s'), 'mean'),
       ('long steps', value_of('long_steps'), 'sum'),
       ('long step seconds, mean', value_of('long_step_s'), 'mean'),
       ('model seconds, mean', value_of('model_s'), 'mean'),
       ('compaction seconds, mean', value_of('compaction_s'), 'mean'),
       ('compactions', value_of('compactions'), 'sum'),
       ('malformed edit_file calls', value_of('malformed_edit_calls'), 'sum'),
       ('failed edit repeats', value_of('failed_edit_repeats'), 'sum'),
       ('script writes (any file)', value_of('script_writes'), 'sum'),
       ('scripted edits', value_of('scripted_edits'), 'sum'),
       ('failed scripted edits', value_of('failed_scripted_edits'), 'sum'),
       ('failed scripted edit repeats', value_of('failed_scripted_edit_repeats'), 'sum'),
       ('failed edit attempts (all kinds)', value_of('failed_edit_attempts'), 'sum'),
       ('failed edit attempts (all kinds), step seconds, mean', value_of('failed_edit_attempts_s'), 'mean'),
       ('scratch write failures', value_of('scratch_write_failures'), 'sum'),
       ('undeclared-argument calls', value_of('undeclared_arg_calls'), 'sum'),
       ('test runs', value_of('test_runs'), 'sum'),
       ('test runs after the last edit', value_of('test_runs_after_last_edit'), 'sum'),
       ('repeated calls', value_of('repeated_calls'), 'sum'),
       ('failed commands', value_of('failed_commands'), 'sum')]
    + [(f'failed commands: {kind}', value_of(f'failed_commands_{kind}'), 'sum') for kind in FAILED_KINDS])


def reduce_values(values: list, how: str):
    if not values:
        return None
    return sum(int(v) for v in values) if how == 'sum' else statistics.fmean(values)


def edit_state(task: dict) -> str:
    if task['first_edit_call'] is not None:
        return 'yes'
    return 'no' if task['null_reasons'].get('first_edit_call') in (NO_EDIT, NEVER_STARTED) else 'unknown'


def compare_reports(rep: dict, ref: dict) -> dict:
    """This run against the reference on the tasks both have; a metric uses only the tasks both runs know."""
    mine, theirs = {t['id']: t for t in rep['tasks']}, {t['id']: t for t in ref['tasks']}
    shared = [t['id'] for t in rep['tasks'] if t['id'] in theirs]
    metrics = []
    for label, get, how in COMPARE_METRICS:
        pairs = [(get(theirs[i]), get(mine[i])) for i in shared]
        pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
        before, after = (reduce_values([p[k] for p in pairs], how) for k in (0, 1))
        metrics.append({'metric': label, 'n': len(pairs), 'reference': before, 'this': after,
                        'diff': None if before is None else after - before})
    states = [(edit_state(theirs[i]), edit_state(mine[i])) for i in shared]
    first_edit = {'both': states.count(('yes', 'yes')), 'only_this': states.count(('no', 'yes')),
                  'only_reference': states.count(('yes', 'no')), 'neither': states.count(('no', 'no'))}
    first_edit['unknown'] = len(shared) - sum(first_edit.values())
    keys = ('resolved', 'end', 'agent_s', 'first_edit_call', 'long_steps')
    runs = {'reference': ref['run'], 'this': rep['run']}
    caps = [(run['budgets'] or {}).get('max_time_minutes') for run in runs.values()]
    warnings = []
    if caps[0] != caps[1]:
        taken = ', '.join(f'{k} {"unknown" if cap is None else f"{cap:g} min"}'
                          for k, cap in zip(('reference', 'this run'), caps))
        warnings.append(f'the runs were taken at different time caps ({taken}), so time-cap ends and agent seconds '
                        'are not comparable')
    healths = {'reference': ref['health'], 'this': rep['health']}
    medians = {'reference': ref['speed']['output_tokens_per_s_median'], 'this': rep['speed']['output_tokens_per_s_median']}
    totals = {'reference': ref['speed']['output_tokens_per_s_total'], 'this': rep['speed']['output_tokens_per_s_total']}
    speed = {**medians, 'reference_total': totals['reference'], 'this_total': totals['this'],
             'reference_concurrency': ref['speed']['concurrency'],
             'this_concurrency': rep['speed']['concurrency'],
             'concurrency_differs': ref['speed']['concurrency'] != rep['speed']['concurrency'],
             'slowdown': None if None in totals.values() else round(totals['reference'] / totals['this'], 2)}
    return {'speed': speed, 'this': rep['run']['label'], 'reference': ref['run']['label'], 'shared': len(shared),
            'shared_tasks': len(shared),
            'valid': bool(shared) and all(h['verdict'] == 'healthy' for h in healths.values()), 'health': healths,
            'only_this': [i for i in mine if i not in theirs], 'only_reference': [i for i in theirs if i not in mine],
            'budgets': {k: {'budgets': run['budgets'], 'source': run['budgets_source']} for k, run in runs.items()},
            'call_attribution': {k: run['call_attribution'] for k, run in runs.items()}, 'warnings': warnings,
            'metrics': metrics, 'first_edit': first_edit,
            'tasks': [{'id': i, 'reference': {k: theirs[i][k] for k in keys}, 'this': {k: mine[i][k] for k in keys}}
                      for i in shared]}


def names(ids: list[str]) -> str:
    return ', '.join(ids) if ids else 'none'


def compare_speed_lines(speed: dict) -> list[str]:
    lines = [f'Speed: reference {fmt(speed["reference_total"])} output tokens per second, this run '
             f'{fmt(speed["this_total"])}, '
             f'slowdown {fmt(speed["slowdown"], 2)}.']
    if speed['concurrency_differs']:
        lines.append(f'The runs differ in concurrency (reference {speed["reference_concurrency"]}, this run '
                     f'{speed["this_concurrency"]}), so resolved counts at the same time cap are not comparable '
                     'until the time cap is scaled by the slowdown.')
    return lines


def render_compare(cmp: dict) -> str:
    budgets, calls = cmp['budgets'], cmp['call_attribution']
    sick = [f'{who} {cmp[key]} is unhealthy ({"; ".join(cmp["health"][key]["reasons"])})'
            for who, key in (('this run', 'this'), ('the reference', 'reference'))
            if cmp['health'][key]['verdict'] == 'unhealthy']
    problems = sick + ([] if cmp['shared_tasks'] else ['the runs share no task'])
    lines = [f'Comparison not valid for a decision: {"; ".join(problems)}.', ''] if problems else []
    lines += [f'# Comparison: {cmp["this"]} against reference {cmp["reference"]}', '',
             f'Shared tasks: {cmp["shared"]}. Only in this run: {names(cmp["only_this"])}. '
             f'Only in the reference: {names(cmp["only_reference"])}.',
             f'Budgets: reference {budgets["reference"]["budgets"]} ({budgets["reference"]["source"] or "not found"}); '
             f'this run {budgets["this"]["budgets"]} ({budgets["this"]["source"] or "not found"}).',
             f'Model-call attribution: reference {calls["reference"] or "none"}; this run {calls["this"] or "none"}.',
             *(f'warning: {w}' for w in cmp['warnings']),
             *compare_speed_lines(cmp['speed']),
             'A metric uses the shared tasks that both runs know, shown as n. Counts are summed and seconds are '
             'averaged per task. This comparison makes no claim about significance.', '',
             '| metric | n | reference | this run | difference |', '|---|---|---|---|---|']
    for row in cmp['metrics']:
        lines.append(f'| {row["metric"]} | {row["n"]} of {cmp["shared"]} | {fmt(row["reference"], 2)} '
                     f'| {fmt(row["this"], 2)} | {fmt(row["diff"], 2)} |')
    edit = cmp['first_edit']
    lines += ['', f'First edit: both runs edited in {edit["both"]} tasks, only this run in {edit["only_this"]}, only the '
              f'reference in {edit["only_reference"]}, neither in {edit["neither"]}, unknown for {edit["unknown"]}.', '',
              '## Per task, reference / this run', '',
              '| id | resolved | end | agent s | first edit call | long steps |', '|---|---|---|---|---|---|']
    for task in cmp['tasks']:
        def pair(key, digits=1):
            return f'{fmt(task["reference"][key], digits)} / {fmt(task["this"][key], digits)}'
        lines.append(f'| {task["id"]} | {pair("resolved")} | {pair("end")} | {pair("agent_s")} '
                     f'| {pair("first_edit_call")} | {pair("long_steps")} |')
    return '\n'.join(lines) + '\n'


def run_date(run_dir: Path, results: Path) -> str:
    for base in (run_dir, results.parent.parent, results.parent):
        stamp = base / 'pushed_at.txt'
        if stamp.is_file():
            return stamp.read_text().strip()[:10]
    return time.strftime('%Y-%m-%d')


def experiments_row(rep: dict, date: str) -> str:
    run, cls = rep['run'], rep['classes']
    model = run['model'] or 'unknown'
    short = re.match(r'gemma-4-(\w+)-it', model)
    budgets = run['budgets'] or {}
    parts = [f'{budgets[k]} {label}' for k, label in (('max_tool_calls', 'calls'), ('max_turns', 'turns'),
                                                       ('max_time_minutes', 'min')) if budgets.get(k) is not None]
    agent = rep['agent_seconds']['mean']
    durations = [t['duration_s'] for t in rep['tasks'] if t['duration_s'] is not None]
    per_task = ', '.join(([f'agent {agent:.0f}'] if agent is not None else []) +
                         ([f'task {statistics.fmean(durations):.0f}'] if durations else [])) or 'n/a'
    ends = ', '.join(f'{end.replace("_", " ")} {cls[f"end_{end}"]["count"]}' for end in END_CLASSES
                     if cls[f'end_{end}']['count'])
    unknown = cls['end_submit']['unknown']
    notes = (f'ends: {ends or "unknown"}' + (f', unknown {unknown}' if unknown else '') +
             f'; no edit {fmt(cls["no_edit"]["count"])}; report.md in the run directory')
    cells = [date, run['label'], short.group(1).upper() if short else model, ', '.join(parts) or 'budgets unknown',
             f'{run["tasks"]} dev', f'{run["resolved"]}/{run["tasks"]}', per_task, notes]
    return '| ' + ' | '.join(str(c).replace('|', '/') for c in cells) + ' |'


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run_dir', type=Path)
    ap.add_argument('--tasks', type=Path, default=DEFAULT_TASKS, help='tasks.jsonl with the gold patches')
    ap.add_argument('--caps', default=DEFAULT_CAPS, help='caps in minutes for the cap curve')
    ap.add_argument('--compare', type=Path, metavar='OTHER_RUN_DIR',
                    help='reference run: also write compare.md and compare.json against it')
    args = ap.parse_args(argv)
    caps = [float(c) for c in args.caps.split(',') if c.strip()]
    try:
        rep = build_report(args.run_dir, args.tasks, caps)
        ref = build_report(args.compare, args.tasks, caps) if args.compare else None
    except FileNotFoundError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    run_dir = args.run_dir
    (run_dir / 'report.json').write_text(json.dumps(rep, indent=1) + '\n')
    (run_dir / 'report.md').write_text(render_md(rep))
    results = Path(rep['run']['results_dir'])
    status = 0
    meta = read_json(results / 'run_meta.json')
    if not isinstance(meta, dict):
        print('note: no run_meta.json, so no timing_meta.json', file=sys.stderr)
    elif not (rep['run']['budgets'] or {}).get('max_time_minutes'):
        print('error: max_time_minutes not found in run_meta.json, run_cfg or the submission eval_config.yaml; '
              'timing_meta.json not written', file=sys.stderr)
        status = 1
    else:
        (run_dir / 'timing_meta.json').write_text(
            json.dumps(timing_meta(meta, rep, results.parent / 'submission'), indent=1) + '\n')
    print(experiments_row(rep, run_date(run_dir, results)))
    print(health_line(rep['health']))
    if ref is not None:
        cmp = compare_reports(rep, ref)
        (run_dir / 'compare.json').write_text(json.dumps(cmp, indent=1) + '\n')
        text = render_compare(cmp)
        (run_dir / 'compare.md').write_text(text)
        print('\n' + text, end='')
    return status


if __name__ == '__main__':
    sys.exit(main())
