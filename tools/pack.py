"""Validate, compile and zip a submission directory the way the scorer does.

Checks run offline with no model: directory limits and file types
(adk_submission.validate_directory), the single-base-model rule, YAML
compilation into an ADK agent tree against the harness tool registry
(compile_submission), the eval_config keys, and a worst-case runtime
projection against the 12-hour global budget. With --timing it sizes the
time cap instead from the timing_meta.json files that tools/report.py writes
for measured dev runs (see timing.py, ADR-009 and ADR-011), after checking
that the runs belong together and to this submission's model, config and call, turn and command limits, and takes
the hidden factor's floor from the scored runs in data/scored_runs.json and, for the scored runs that name their dev
timing file, a paired bound that can make a cap eligible, as can the cap-shift bound from a scored run of the
submission's own config and limits (timing.py). With --variant-of REFERENCE instead it checks that the submission
is the reference with other prompt text and another time cap, and takes the all-at-cap bound against the scored runs
of the reference's config (timing.all_at_cap, ADR-012). A zip written after a passing check with --timing or
--variant-of gets a .gate.json record next to it, which names the one route that passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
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
REPO_ROOT = Path(__file__).resolve().parent.parent
SCORED_RUNS = REPO_ROOT / 'data' / 'scored_runs.json'
GLOBAL_BUDGET_HOURS = 12.0
SAFE_BUDGET_HOURS = 10.5
DEFAULT_SETUP_SECONDS = 45.0
DEFAULT_STARTUP_MINUTES = 20.0
# !include reads these as plain strings; a .yaml file under prompts/ is read as YAML and can carry tools or sampling.
PROMPT_TEXT_SUFFIXES = ('.md', '.txt')
CAP_LINE = re.compile(rb'(?m)^([ \t]*max_time_minutes:)[^\n]*')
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


def warn(sink: list[str] | None, text: str) -> None:
    print(f'warning: {text}')
    if sink is not None:
        sink.append(text)


def placeholder_problems(agent, warnings: list[str] | None = None) -> list[str]:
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
            warn(warnings, f'agent {agent.name}: optional placeholder {match.group()!r} is unknown to the harness '
                           'and renders as empty text')
    return problems


def _has_array(schema) -> bool:
    if isinstance(schema, dict):
        if str(schema.get('type', '')).lower().endswith('array') or 'items' in schema:
            return True
        return any(_has_array(v) for v in schema.values())
    if isinstance(schema, (list, tuple)):
        return any(_has_array(v) for v in schema)
    return False


def array_tool_problems(agent, warnings: list[str] | None = None) -> list[str]:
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
            warn(warnings, f'agent {agent.name}: could not inspect tool {name}: {exc}')
            continue
        if decl is not None and _has_array(decl.model_dump(exclude_none=True).get('parameters')):
            problems.append(f'agent {agent.name}: tool {name} takes an array argument')
    return problems


def eval_section(submission: Path) -> dict | None:
    cfg = submission / 'eval_config.yaml'
    if not cfg.exists():
        return None
    return (yaml.safe_load(cfg.read_text()) or {}).get('evaluation', {})


def submission_limits(submission: Path) -> dict[str, float] | None:
    """The limits that change how long a task runs, under the names eval.py records in budgets."""
    section = eval_section(submission)
    if section is None:
        return None
    absent = [key for key in timing.LIMIT_KEYS if section.get(key) is None]
    if absent:
        raise timing.TimingError(f'eval_config.yaml sets no {", ".join(absent)}, so the runs cannot be compared')
    return {key: float(section[key]) for key in timing.LIMIT_KEYS}


def check(submission: Path, hidden_tasks: int, setup_seconds: float, startup_minutes: float,
          measured: timing.Result | None = None, warnings: list[str] | None = None) -> list[str]:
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
        problems += placeholder_problems(node, warnings)
        problems += array_tool_problems(node, warnings)

    section = eval_section(submission)
    if section is not None:
        extra = set(section) - EVAL_KEYS
        if extra:
            problems.append(f'eval_config.yaml has keys the scorer ignores: {sorted(extra)}')
        value = section.get('max_time_minutes', 60)
        try:
            minutes = float(value)
        except (TypeError, ValueError):
            minutes = math.nan
        print(f'eval_config: {section}')
        if math.isnan(minutes):
            problems.append(f'max_time_minutes {value!r} in eval_config.yaml is not a number')
            return problems
        if measured is not None:
            print(timing.format_cap(measured, minutes))
            problems += timing.judge_cap(measured, minutes)
            warning = timing.cap_warning(measured, minutes)
            if warning:
                warn(warnings, f'max_time_minutes {minutes:g}: {warning}')
        else:
            worst = startup_minutes / 60 + hidden_tasks * (minutes * 60 + setup_seconds) / 3600
            print(f'worst case runtime for {hidden_tasks} tasks: {worst:.1f} h '
                  f'(agent cap {minutes} min + setup {setup_seconds:.0f} s per task, startup {startup_minutes:.0f} min)')
            if worst > GLOBAL_BUDGET_HOURS:
                problems.append(f'worst-case runtime {worst:.1f} h exceeds the {GLOBAL_BUDGET_HOURS:.0f} h global budget')
            elif worst > SAFE_BUDGET_HOURS:
                warn(warnings, f'worst case above the {SAFE_BUDGET_HOURS} h safety line; '
                          'relies on tasks finishing early')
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


def read_run(path: Path) -> tuple[dict, str]:
    """A timing file and the sha256 of the bytes that were parsed."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise timing.TimingError(f'cannot read {path}: {exc.strerror}')
    try:
        run = json.loads(data.decode('utf-8'))
    except ValueError as exc:
        raise timing.TimingError(f'{path} is not valid JSON: {exc}')
    if not isinstance(run, dict):
        raise timing.TimingError(f'{path} does not hold a JSON object')
    return run, hashlib.sha256(data).hexdigest()


def load_runs(paths: list[Path]) -> list[dict]:
    return [read_run(path)[0] for path in paths]


def load_scored_runs(path: Path) -> list:
    try:
        entries = json.loads(path.read_text(encoding='utf-8'))
    except OSError as exc:
        raise timing.TimingError(f'cannot read the scored runs {path}: {exc.strerror}')
    except ValueError as exc:
        raise timing.TimingError(f'{path} is not valid JSON: {exc}')
    if not isinstance(entries, list):
        raise timing.TimingError(f'{path} is not a list of scored runs')
    return entries


def load_references(entries: list) -> list[timing.Reference]:
    """The scored runs as references for the two bounds; a dev timing file that cannot be read is a reason."""
    references = []
    for number, entry in enumerate(entries, start=1):
        run, why, sha = None, None, None
        if isinstance(entry, dict) and entry.get('dev_timing_meta') is not None:
            path = REPO_ROOT / str(entry['dev_timing_meta'])
            try:
                run, sha = read_run(path)
            except timing.TimingError as exc:
                why = str(exc)
        references.append(timing.scored_reference(entry, number, run, why, sha))
    return references


def finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f'{text!r} is not a finite number')
    return value


def is_default_scored_runs(path: Path) -> bool:
    return path.resolve() == SCORED_RUNS.resolve()


def resolve_hidden_factor(requested: float | None, floor: timing.Floor) -> float:
    if requested is None:
        return floor.value
    if requested < floor.value:
        source = (f'set by scored run {floor.ref} (implied {floor.implied:.3f}, an upper bound)'
                  if floor.ref else 'the guess of ADR-009, which no scored run exceeds')
        raise timing.TimingError(f'hidden factor {requested:g} is below the {floor.value:.2f} floor, {source}')
    return requested


def floor_line(floor: timing.Floor) -> str:
    if floor.ref is None:
        return f'hidden factor floor {floor.value:.2f}: no scored run implies more'
    return (f'hidden factor floor {floor.value:.2f} is set by scored run {floor.ref} '
            f'(implied {floor.implied:.3f}, an upper bound)')


def parse_caps(text: str) -> list[float]:
    try:
        caps = [float(c) for c in text.split(',') if c.strip()]
    except ValueError:
        raise timing.TimingError(f'--caps takes minutes separated by commas, got {text!r}')
    if not caps:
        raise timing.TimingError('--caps names no candidate cap')
    return caps


def measure(args: argparse.Namespace, submission: Path) -> tuple[timing.Result, list[str], tuple[str, str]]:
    """Project the candidate caps from the runs and print what they are; refusals raise TimingError."""
    entries = load_scored_runs(args.scored_runs)
    floor = timing.hidden_factor_floor(entries)
    factor = resolve_hidden_factor(args.hidden_factor, floor)
    runs = load_runs(args.timing)
    full, config = report.submission_hashes(submission)
    limits = submission_limits(submission)
    result = timing.project(runs, caps=parse_caps(args.caps), hidden_tasks=args.hidden_tasks,
                            hidden_factor=factor, startup_minutes=args.startup_minutes,
                            measured_cap_minutes=args.measured_cap_minutes, references=load_references(entries),
                            config_sha256=config, limits=limits)
    result.floor = floor
    models = discover_declared_models(submission)
    # A submission that does not declare exactly one model gets its PROBLEM line from check().
    warnings = timing.gate(runs, next(iter(models)) if len(models) == 1 else None, config, args.allow_small_run,
                           limits)
    print(timing.format_table(result))
    print(floor_line(floor))
    print(f'packing {submission.name}: submission {full[:8]}, config {config[:8]}')
    warnings.extend(timing.reference_warnings(result.references))
    warnings.extend(timing.shift_warnings(entries))
    warnings.extend(timing.closed_route_warnings(result))
    if not is_default_scored_runs(args.scored_runs):
        warnings.append(f'scored runs file {args.scored_runs} is not the default data/scored_runs.json, so the '
                        'hidden-factor floor and the paired reference, and the cap-shift one, may not be the '
                        'repository\'s')
    for warning in warnings:
        print(f'warning: {warning}')
    return result, warnings, (full, config)


def _files(folder: Path) -> dict[str, Path]:
    return {p.relative_to(folder).as_posix(): p for p in folder.rglob('*') if p.is_file()}


def _eval_without_cap(path: Path) -> tuple[bytes, object]:
    """eval_config.yaml with the value of max_time_minutes cut from its line, and parsed without that key."""
    data = path.read_bytes()
    parsed = yaml.safe_load(data)
    if isinstance(parsed, dict) and isinstance(parsed.get('evaluation'), dict):
        parsed['evaluation'].pop('max_time_minutes', None)
    return CAP_LINE.sub(rb'\1', data), parsed


def prompt_only_problems(submission: Path, reference: Path) -> list[str]:
    """Why the submission is not the reference with other prompt text and another max_time_minutes; empty when it is.

    Every file outside prompts/ must be byte for byte the reference's, eval_config.yaml apart from the value of
    max_time_minutes, and a file under prompts/ may differ only when !include reads it as text."""
    if not reference.is_dir():
        return [f'reference {reference} is not a folder']
    ours, theirs = _files(submission), _files(reference)
    reasons = [f'{rel} is not in the reference' for rel in sorted(set(ours) - set(theirs))]
    reasons += [f'{rel} of the reference is missing' for rel in sorted(set(theirs) - set(ours))]
    for rel in sorted(set(ours) & set(theirs)):
        if rel == 'eval_config.yaml':
            if _eval_without_cap(ours[rel]) != _eval_without_cap(theirs[rel]):
                reasons.append(f'{rel} differs from the reference in more than the value of max_time_minutes')
        elif ours[rel].read_bytes() == theirs[rel].read_bytes():
            continue
        elif not rel.startswith('prompts/'):
            reasons.append(f'{rel} differs from the reference')
        elif Path(rel).suffix.lower() not in PROMPT_TEXT_SUFFIXES:
            reasons.append(f'{rel} differs from the reference and is not prompt text '
                           f'({", ".join(PROMPT_TEXT_SUFFIXES)})')
    return [f'{submission.name} is not a prompt-only variant of reference {reference}: {why}' for why in reasons]


def variant_gate(args: argparse.Namespace, submission: Path, warnings: list[str]) -> tuple[list[str], dict | None]:
    """The all-at-cap route for a prompt-only variant of args.variant_of; its problems, and when it passes the fields
    of the gate record that describe it. Refusals of the scored runs file raise TimingError."""
    reference = Path(args.variant_of).resolve()
    entries = load_scored_runs(args.scored_runs)
    references = load_references(entries)
    problems = prompt_only_problems(submission, reference)
    if problems:
        return problems, None
    value = (eval_section(submission) or {}).get('max_time_minutes', 60)
    # The other checks accept a quoted cap, but how the scorer reads one is not known, so this route does not vouch
    # for it.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        return [f'the all-at-cap bound takes max_time_minutes only as a positive number, not {value!r}'], None
    minutes = float(value)
    full, config = report.submission_hashes(submission)
    ref_config = report.submission_hashes(reference)[1]
    route = timing.all_at_cap(references, ref_config, submission_limits(submission), minutes, args.hidden_tasks)
    print(f'packing {submission.name}: submission {full[:8]}, config {config[:8]}, a prompt-only variant of '
          f'{reference.name} (config {ref_config[:8]})')
    for line in timing.format_all_at_cap(route):
        print(line)
    found = timing.all_at_cap_warnings(route)
    if not is_default_scored_runs(args.scored_runs):
        found.append(f'scored runs file {args.scored_runs} is not the default data/scored_runs.json, so the '
                     'all-at-cap bound may not be the repository\'s')
    for warning in found:
        warn(warnings, warning)
    if not route.eligible:
        return timing.judge_all_at_cap(route), None
    return [], {
        'submission_sha256': full,
        'config_sha256': config,
        'max_time_minutes': minutes,
        'eligible_by': timing.ALL_AT_CAP_ROUTE,
        'all_at_cap_bound_h': route.figure_h,
        'all_at_cap_limit_h': timing.ALL_AT_CAP_LIMIT_H,
        'all_at_cap_h_min': timing.H_MIN,
        'all_at_cap_reference': route.ref,
        'all_at_cap_runs': [{'ref': run.ref, 'cap_minutes': run.cap_minutes, 'interval_h': run.interval_h,
                             'bound_h': run.bound_h} for run in route.runs],
        'variant_of': str(reference),
        'variant_of_config_sha256': ref_config,
        'hidden_tasks': args.hidden_tasks,
    }


def write_variant_record(submission: Path, out: Path, fields: dict, warnings: list[str], scored_runs: Path) -> Path:
    """Vouch for the zip just written: its cap passed the all-at-cap route alone."""
    record = {
        'zip_sha256': hashlib.sha256(out.read_bytes()).hexdigest(),
        'submission': submission.name,
        **fields,
        'scored_runs_path': str(scored_runs),
        'scored_runs_sha256': hashlib.sha256(scored_runs.read_bytes()).hexdigest(),
        'scored_runs_default': is_default_scored_runs(scored_runs),
        'warnings': warnings,
        'created': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'verdict': 'pass',
    }
    return _write_record(out, record)


def write_gate_record(submission: Path, out: Path, measured: timing.Result, warnings: list[str],
                      hashes: tuple[str, str], scored_runs: Path) -> Path:
    """Vouch for the zip just written: the scorer's cap passed the timing gate against exactly these runs.

    hashes are the ones the gate compared to the runs; the caller has checked the submission still has them.
    """
    minutes = float((eval_section(submission) or {}).get('max_time_minutes', 60))
    row = measured.row(minutes)
    full, config = hashes
    paired = next((r for r in measured.references if r.ref == row.paired_ref), None) if row.paired_ref else None
    record = {
        'zip_sha256': hashlib.sha256(out.read_bytes()).hexdigest(),
        'submission': submission.name,
        'submission_sha256': full,
        'config_sha256': config,
        'max_time_minutes': minutes,
        'projection_h': row.projection_h,
        'worst_case_h': row.worst_h,
        'hidden_factor': measured.hidden_factor,
        'hidden_factor_floor': measured.floor.value,
        'hidden_factor_source': measured.floor.ref,
        'paired_bound_h': row.paired_h,
        'paired_bound_plain_h': row.paired_plain_h,
        'paired_bound_reweighted_h': row.paired_reweighted_h,
        'paired_resolved_share_ref': row.paired_share_ref,
        'paired_resolved_share_cand': row.paired_share_cand,
        'paired_reference': row.paired_ref,
        'cap_shift_bound_h': row.shift_h,
        'cap_shift_reference': row.shift_ref,
        'eligible_by': row.eligible_by,
        'paired_reference_dev_timing': paired.dev_timing_path if paired else None,
        'paired_reference_dev_timing_sha256': paired.dev_timing_sha256 if paired else None,
        'scored_runs_path': str(scored_runs),
        'scored_runs_sha256': hashlib.sha256(scored_runs.read_bytes()).hexdigest(),
        'scored_runs_default': is_default_scored_runs(scored_runs),
        'hidden_tasks': measured.hidden_tasks,
        'measured_cap_minutes': measured.measured_cap_minutes,
        'uncertain_rows': measured.uncertain_rows,
        'runs': [{'label': r.label, 'tasks': r.tasks, 'submission_sha256': r.submission_sha256}
                 for r in measured.runs],
        'warnings': warnings,
        'created': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'verdict': 'pass',
    }
    return _write_record(out, record)


def _write_record(out: Path, record: dict) -> Path:
    path = gate_record_path(out)
    # A reader must never find half a record, so it appears under its name in one step.
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    with os.fdopen(fd, 'w', encoding='utf-8') as handle:
        handle.write(json.dumps(record, indent=2) + '\n')
    os.replace(tmp, path)
    return path


def gate_record_path(out: Path) -> Path:
    return out.with_suffix('.gate.json')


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
    ap.add_argument('--hidden-factor', type=finite_float, default=None,
                    help='hidden-set to dev per-task time ratio for --timing (default and minimum: the floor '
                         'from the scored runs, at least 1.10)')
    ap.add_argument('--scored-runs', type=Path, default=SCORED_RUNS,
                    help='scored leaderboard runs that set the hidden-factor floor for --timing '
                         '(default data/scored_runs.json)')
    ap.add_argument('--measured-cap-minutes', type=float, default=None,
                    help='cap the runs were taken at, when timing_meta.json does not record it')
    ap.add_argument('--allow-small-run', action='store_true',
                    help=f'with --timing, accept runs of fewer than {timing.MIN_RUN_TASKS} tasks')
    ap.add_argument('--variant-of', type=Path, metavar='REFERENCE_DIR',
                    help='gate the submission as a prompt-only variant of this scored config folder by the all-at-cap '
                         'bound alone (ADR-012); not with --timing')
    args = ap.parse_args(argv)
    if args.variant_of is not None and args.timing:
        ap.error('--variant-of and --timing are two routes, and a gate record names one; give one of them')
    submission = Path(args.submission).resolve()
    measured = None
    warnings: list[str] = []
    gated: tuple[str, str] | None = None
    if args.timing:
        if args.setup_seconds is not None:
            print('note: --setup-seconds is ignored with --timing; time outside the agent loop comes from the runs')
        try:
            measured, warnings, gated = measure(args, submission)
        except timing.TimingError as exc:
            raise SystemExit(f'timing: {exc}')
    elif args.measured_cap_minutes is not None:
        print('note: --measured-cap-minutes is ignored without --timing')
    setup_seconds = DEFAULT_SETUP_SECONDS if args.setup_seconds is None else args.setup_seconds
    startup_minutes = DEFAULT_STARTUP_MINUTES if args.startup_minutes is None else args.startup_minutes
    problems = check(submission, args.hidden_tasks, setup_seconds, startup_minutes, measured, warnings)
    variant = None
    if args.variant_of is not None:
        try:
            refused, variant = variant_gate(args, submission, warnings)
        except timing.TimingError as exc:
            raise SystemExit(f'timing: {exc}')
        problems += refused
    for p in problems:
        print(f'PROBLEM: {p}')
    if problems:
        sys.exit(1)
    if not args.no_zip:
        out = Path(args.out)
        # Removed before the zip changes, so a record never outlives the bytes it vouched for.
        gate_record_path(out).unlink(missing_ok=True)
        zip_submission(submission, out)
        if measured is not None:
            if report.submission_hashes(submission) != gated:
                out.unlink()
                print('PROBLEM: the submission changed while packing, so the zip is not what the timing gate passed')
                sys.exit(1)
            print(f'gate record written to {write_gate_record(submission, out, measured, warnings, gated, args.scored_runs)}')
        if variant is not None:
            gated = (variant['submission_sha256'], variant['config_sha256'])
            if (report.submission_hashes(submission) != gated
                    or report.submission_hashes(args.variant_of.resolve())[1] != variant['variant_of_config_sha256']
                    or prompt_only_problems(submission, args.variant_of.resolve())):
                out.unlink()
                print('PROBLEM: the submission or its reference changed while packing, so the zip is not what the '
                      'all-at-cap route passed')
                sys.exit(1)
            print(f'gate record written to {write_variant_record(submission, out, variant, warnings, args.scored_runs)}')


if __name__ == '__main__':
    main()
