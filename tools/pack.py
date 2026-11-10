"""Validate, compile and zip a submission directory the way the scorer does.

Checks run offline with no model: directory limits and file types
(adk_submission.validate_directory), the single-base-model rule, YAML
compilation into an ADK agent tree against the harness tool registry
(compile_submission), the eval_config keys, and a worst-case runtime
projection against the 12-hour global budget. With --timing it sizes the
time cap instead from the timing_meta.json files that tools/report.py writes
for measured dev runs (see timing.py, ADR-009 and ADR-011), after checking
that the runs belong together and to this submission's model.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path

import yaml
from adk_submission import compile_submission, discover_adapters, discover_declared_models, validate_directory
from google.adk.tools.function_tool import FunctionTool
from google.adk.utils.instructions_utils import _is_valid_state_name
from swegemma.cli import _build_cli_model_registry
from swegemma.config import ALLOWED_SUBMISSION_EXTENSIONS, build_submission_limits
from swegemma.context import SwegemmaContext
from swegemma.tools import create_tools

import report
import timing

ALLOWED_MODELS = {
    'gemma-4-31b-it-qat-w4a16-ct',
    'gemma-4-12b-it-qat-w4a16-ct',
    'gemma-4-e4b-it-qat-w4a16-ct',
    'gemma-4-e2b-it-qat-w4a16-ct',
}
EVAL_KEYS = {'timeout_seconds', 'max_tool_calls', 'max_time_minutes', 'max_turns'}
GLOBAL_BUDGET_HOURS = 12.0
SAFE_BUDGET_HOURS = 10.5
DEFAULT_SETUP_SECONDS = 45.0
DEFAULT_STARTUP_MINUTES = 20.0
# Same pattern ADK uses to find placeholders in an instruction.
PLACEHOLDER = re.compile(r'{+[^{}]*}+')
# Session state the harness sets for every task. 'hints' is set only when a task has hints.
STATE_ALWAYS = {'problem_description'}
STATE_SOMETIMES = {'hints'}


def walk_agents(agent):
    yield agent
    for sub in getattr(agent, 'sub_agents', None) or []:
        yield from walk_agents(sub)
    for tool in getattr(agent, 'tools', None) or []:
        inner = getattr(tool, 'agent', None)
        if inner is not None:
            yield from walk_agents(inner)


def placeholder_problems(agent) -> list[str]:
    """ADK fills {name} from session state on every call and raises on an unknown name, which ends the task."""
    problems = []
    text = agent.instruction if isinstance(getattr(agent, 'instruction', None), str) else ''
    for match in PLACEHOLDER.finditer(text):
        name = match.group().lstrip('{').rstrip('}').strip()
        optional = name.endswith('?')
        name = name.removesuffix('?')
        if name.startswith('artifact.'):
            problems.append(f'agent {agent.name}: placeholder {match.group()!r} reads an artifact, which the harness does not provide')
        elif not _is_valid_state_name(name) or name in STATE_ALWAYS:
            continue
        elif not optional:
            problems.append(f'agent {agent.name}: placeholder {match.group()!r} is not set by the harness for every task '
                            f'and would end the task; write it as {{{name}?}} or remove the braces')
        elif name not in STATE_SOMETIMES:
            print(f'warning: agent {agent.name}: optional placeholder {match.group()!r} is unknown to the harness and renders as empty text')
    return problems


def _has_array(schema) -> bool:
    if isinstance(schema, dict):
        if str(schema.get('type', '')).lower().endswith('array') or 'items' in schema:
            return True
        return any(_has_array(v) for v in schema.values())
    if isinstance(schema, (list, tuple)):
        return any(_has_array(v) for v in schema)
    return False


def array_tool_problems(agent) -> list[str]:
    """The scorer's vLLM tool parser can hang on array arguments and stall the server for the rest of a run."""
    problems = []
    for tool in getattr(agent, 'tools', None) or []:
        if getattr(tool, 'agent', None) is not None:
            continue
        name = getattr(tool, 'name', None) or getattr(tool, '__name__', '?')
        try:
            wrapped = tool if hasattr(tool, '_get_declaration') else FunctionTool(tool)
            decl = wrapped._get_declaration()
        except Exception as exc:
            print(f'warning: agent {agent.name}: could not inspect tool {name}: {exc}')
            continue
        if decl is not None and _has_array(decl.model_dump(exclude_none=True).get('parameters')):
            problems.append(f'agent {agent.name}: tool {name} takes an array argument')
    return problems


def check(submission: Path, hidden_tasks: int, setup_seconds: float, startup_minutes: float,
          measured: timing.Result | None = None) -> list[str]:
    problems: list[str] = []
    for p in sorted(submission.rglob('*')):
        if p.is_file() and p.suffix.lower() not in ALLOWED_SUBMISSION_EXTENSIONS:
            problems.append(f'file without an allowed extension: {p.relative_to(submission)}')
    if problems:
        return problems
    limits, gen_constraints = build_submission_limits()
    validate_directory(submission, limits=limits)

    models = discover_declared_models(submission)
    if len(models) != 1:
        problems.append(f'expected exactly one base model, found {sorted(models)}')
    elif next(iter(models)) not in ALLOWED_MODELS:
        problems.append(f'model {next(iter(models))!r} is not an allowed competition model')

    adapters = discover_adapters(submission)
    adapter_map = getattr(adapters, 'adapters', None) or {}
    for name, info in adapter_map.items():
        rank = getattr(info, 'rank', None)
        print(f'adapter {name}: rank={rank}')

    registry = _build_cli_model_registry(submission_dir=submission)
    tools = create_tools(SwegemmaContext(docker_manager=None))
    agent = compile_submission(
        submission,
        tool_registry=tools,
        model_registry=registry,
        limits=limits,
        generation_constraints=gen_constraints,
        adapter_manifest=adapters,
    )
    print(f'compiled root agent: {agent.name} ({type(agent).__name__})')
    for node in walk_agents(agent):
        problems += placeholder_problems(node)
        problems += array_tool_problems(node)

    eval_cfg = submission / 'eval_config.yaml'
    if eval_cfg.exists():
        data = yaml.safe_load(eval_cfg.read_text()) or {}
        section = data.get('evaluation', {})
        extra = set(section) - EVAL_KEYS
        if extra:
            problems.append(f'eval_config.yaml has keys the scorer ignores: {sorted(extra)}')
        minutes = float(section.get('max_time_minutes', 60))
        print(f'eval_config: {section}')
        if measured is not None:
            print(timing.format_cap(measured, minutes))
            problems += timing.judge_cap(measured, minutes)
            warning = timing.cap_warning(measured, minutes)
            if warning:
                print(f'warning: max_time_minutes {minutes:g}: {warning}')
        else:
            worst = startup_minutes / 60 + hidden_tasks * (minutes * 60 + setup_seconds) / 3600
            print(f'worst case runtime for {hidden_tasks} tasks: {worst:.1f} h '
                  f'(agent cap {minutes} min + setup {setup_seconds:.0f} s per task, startup {startup_minutes:.0f} min)')
            if worst > GLOBAL_BUDGET_HOURS:
                problems.append(f'worst-case runtime {worst:.1f} h exceeds the {GLOBAL_BUDGET_HOURS:.0f} h global budget')
            elif worst > SAFE_BUDGET_HOURS:
                print(f'warning: worst case above the {SAFE_BUDGET_HOURS} h safety line; relies on tasks finishing early')
    else:
        problems.append('eval_config.yaml missing: scorer defaults are 60 min and 100 calls per task')
    return problems


def zip_submission(submission: Path, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in submission.rglob('*') if p.is_file())
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            rel = p.relative_to(submission)
            if p.suffix.lower() not in ALLOWED_SUBMISSION_EXTENSIONS:
                raise SystemExit(f'disallowed extension in submission: {rel}')
            info = zipfile.ZipInfo(str(rel), date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, p.read_bytes())
    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
        assert 'agent.yaml' in names, 'agent.yaml must be at the zip root'
        total = sum(i.file_size for i in zf.infolist())
    print(f'wrote {out} ({out.stat().st_size / 1e6:.2f} MB on disk, {total / 1e6:.2f} MB unpacked, {len(names)} files)')


def load_runs(paths: list[Path]) -> list[dict]:
    runs = []
    for path in paths:
        try:
            run = json.loads(path.read_text(encoding='utf-8'))
        except OSError as exc:
            raise timing.TimingError(f'cannot read {path}: {exc.strerror}')
        except ValueError as exc:
            raise timing.TimingError(f'{path} is not valid JSON: {exc}')
        if not isinstance(run, dict):
            raise timing.TimingError(f'{path} does not hold a JSON object')
        runs.append(run)
    return runs


def parse_caps(text: str) -> list[float]:
    try:
        caps = [float(c) for c in text.split(',') if c.strip()]
    except ValueError:
        raise timing.TimingError(f'--caps takes minutes separated by commas, got {text!r}')
    if not caps:
        raise timing.TimingError('--caps names no candidate cap')
    return caps


def measure(args: argparse.Namespace, submission: Path) -> timing.Result:
    """Project the candidate caps from the runs and print what they are; refusals raise TimingError."""
    runs = load_runs(args.timing)
    result = timing.project(runs, caps=parse_caps(args.caps), hidden_tasks=args.hidden_tasks,
                            hidden_factor=args.hidden_factor, startup_minutes=args.startup_minutes,
                            measured_cap_minutes=args.measured_cap_minutes)
    models = discover_declared_models(submission)
    full, config = report.submission_hashes(submission)
    # A submission that does not declare exactly one model gets its PROBLEM line from check().
    warnings = timing.gate(runs, next(iter(models)) if len(models) == 1 else None, config, args.allow_small_run)
    print(timing.format_table(result))
    print(f'packing {submission.name}: submission {full[:8]}, config {config[:8]}')
    for warning in warnings:
        print(f'warning: {warning}')
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('submission', nargs='?', default='submission')
    ap.add_argument('--out', default='submission.zip')
    ap.add_argument('--no-zip', action='store_true')
    ap.add_argument('--hidden-tasks', type=int, default=120)
    ap.add_argument('--setup-seconds', type=float, default=None,
                    help=f'measured container setup per task (default {DEFAULT_SETUP_SECONDS:g}; '
                         'ignored with --timing)')
    ap.add_argument('--startup-minutes', type=float, default=None,
                    help=f'vLLM startup allowance (default {DEFAULT_STARTUP_MINUTES:g}; '
                         'with --timing the measured value)')
    ap.add_argument('--timing', nargs='+', type=Path, metavar='TIMING_META',
                    help='size max_time_minutes from the timing_meta.json that tools/report.py writes for each '
                         'sequential dev run (ADR-009, ADR-011)')
    ap.add_argument('--caps', default=','.join(f'{c:g}' for c in timing.DEFAULT_CAPS),
                    help='candidate caps in minutes for --timing')
    ap.add_argument('--hidden-factor', type=float, default=timing.HIDDEN_FACTOR_FLOOR,
                    help='hidden-set to dev per-task time ratio for --timing, never below 1.10')
    ap.add_argument('--measured-cap-minutes', type=float, default=None,
                    help='cap the runs were taken at, when timing_meta.json does not record it')
    ap.add_argument('--allow-small-run', action='store_true',
                    help=f'with --timing, accept runs of fewer than {timing.MIN_RUN_TASKS} tasks')
    args = ap.parse_args(argv)
    submission = Path(args.submission).resolve()
    measured = None
    if args.timing:
        if args.setup_seconds is not None:
            print('note: --setup-seconds is ignored with --timing; time outside the agent loop comes from the runs')
        try:
            measured = measure(args, submission)
        except timing.TimingError as exc:
            raise SystemExit(f'timing: {exc}')
    elif args.measured_cap_minutes is not None:
        print('note: --measured-cap-minutes is ignored without --timing')
    setup_seconds = DEFAULT_SETUP_SECONDS if args.setup_seconds is None else args.setup_seconds
    startup_minutes = DEFAULT_STARTUP_MINUTES if args.startup_minutes is None else args.startup_minutes
    problems = check(submission, args.hidden_tasks, setup_seconds, startup_minutes, measured)
    for p in problems:
        print(f'PROBLEM: {p}')
    if problems:
        sys.exit(1)
    if not args.no_zip:
        zip_submission(submission, Path(args.out))


if __name__ == '__main__':
    main()
