"""Choose the per-task time cap from measured sequential runs (ADR-009, amended by ADR-011).

Input is the parsed timing_meta.json that tools/report.py writes for each concurrency-1 dev run; a raw
run_meta.json of the current notebooks/eval/eval.py also works. The math is pure: no harness imports, no file
access.

For a candidate cap C, task i takes t_i = s_i + min(a_i, C), where a_i is its agent-loop seconds and
s_i = duration_s - a_i, clamped at 0, is the rest of the task: setup and verification. A task cut at the cap
counts C plus the overshoot o instead. setup_s and verify_s, when a run records them, are printed as information
and not used, so old and new runs share one definition (ADR-011).

A task whose agent time is only an upper bound (trace_upper_bound, time_cap) counts D + o at every cap and as a hit.
With s = D - a, its time at cap c is D when a <= c and D - a + c + o when a > c, so it never exceeds D + o
whatever the true a is, and the mean and the worst case cannot be understated by an agent time that is too high.
The sd and so the projection carry no such strict bound.

The hidden factor, scorer to dev per-task time, has a floor from the scored runs in data/scored_runs.json: the larger of
1.10 and the largest implied factor, each an upper bound (the interval includes any queue wait). The worst-case row
scales the time outside the agent loop by it; the three-sigma term uses dev spread unscaled.

A cap is eligible when the projection stays under 11 h and the plain worst case under 16 h, or when its paired
bound (below) is at most 11 h, or when its cap-shift bound (below) is at most 12.0 h, and the chosen cap is the largest
eligible one the runs can measure. The share of dev tasks that hit C is printed for every candidate and warned about at
10% or more, but it does not block a cap.
This departs from ADR-009 as written, which also asked for a share under 10%: the share falls as C rises while the
projection rises, so as a condition it could only veto, and a veto on every cap makes no submission safer
(.docs/adr/ADR-011-hit-share-is-a-warning.md).

The paired bound is T_ref + (N * (max over k >= 1 of D(k) + max(0, s_cand - s_ref)) + max(0, startup_cand -
startup_ref)) / 3600 against a scored run whose dev run is on file (dev_timing_meta: its label is the entry's dev_run,
its model the candidate's, it is healthy and its startup is the entry's). D(k) is the mean of min(k * a_cand,
60 * C + 5) minus that of min(k * a_ref, 60 * C_ref) over the dev tasks, taken at k = 1, at every kink and very large
k, where 5 s is the overrun of a command in flight (harness/agent_runner.py:725 and tools/execution.py:37 below). The
bound holds for every k of at least 1 and any overhead, because both cancel against the reference. It assumes that
hidden tasks stretch both configs' sessions alike and that the scorer slows both alike. Queue wait in the reference
interval only makes the bound larger. It is an estimate from the dev tasks: going from them to the hidden tasks adds a
sampling error it does not include (about 0.3 h at one standard deviation on today's data), and the limit of 11.0 h
leaves one hour for that and for night-to-night variation.
Sessions that do not solve their task run longer, and the hidden set has far more of them than dev, so a candidate that
solves more dev tasks than the reference looks faster than it will be. The bound is therefore also taken with both
configs weighted to the reference's public solve rate (the entry's public_resolved and public_tasks; the candidate's
share is capped at its own dev share), and the gate uses the larger of the two bounds.

The cap-shift bound is T_ref + N * max(0, C - C_ref) / 60 hours against a scored run of the candidate's own config and
limits: the entry's config_sha256 is the submission's, and so are its timeout_seconds, max_tool_calls and max_turns.
config_sha256 leaves those out with the rest of eval_config.yaml, and under one cap a higher limit lets a session run
longer (the first message of a session names all three, harness/agent_runner.py:347-358). The harness enforces
max_time_minutes per task in real time, so the same config under a higher cap takes at most the added cap time longer
on every task. With several scored runs of the config, C_ref is the largest scored cap that is at most C, or the
smallest scored cap when every one is above C. By the same model a night at a higher cap takes no less time, so each
run says that its night took at least its interval less N times its cap above C_ref; T_ref is the largest of these over
all the runs, at C_ref, under it and above it. A run at a higher cap that took more than a run under it plus the added
cap time, or less than that run, shows that the nights differ, and the slower night counts (ADR-012, amendment of
2026-11-13 and rulings 4 and 5). The bound uses no dev run and no factor. An entry whose dev timing file is on file
and records another config hash or another limit is refused, because the bound rests on what the entry types. An
entry that lacks its config hash, its cap or a limit could be the slower night, so while one is in the scored runs
file the route gives no figure at any cap; a row that would have had one names the entry, as do a warning line of
tools/pack.py and the gate record.
The figure is one night's interval plus a worst-case shift, not an upper bound. It assumes that the scored night
repeats: the scorer is as fast, a session that ended under the old cap ends there again, and a cut session runs as far
past its deadline as it did then (the paired bound adds the 5 s of a command in flight on every task, this one does
not). No session repeats in fact: the configs set no seed, and under another cap the first message differs, because it
names the cap (harness/agent_runner.py:343). At a cap at or under C_ref the figure is T_ref itself, which another night
can exceed. The limit is 12.0 h because T_ref is a whole interval from sending to score, and the scorer does not count
patch validation or queue wait in its 12 hours by the organizers' documentation as the forum quotes it (ADR-012,
amendment of 2026-11-14). What covers a slower night is that uncounted part: a margin that no run has measured.

The all-at-cap bound (all_at_cap) is a route of its own, taken by tools/pack.py --variant-of and never with the three
above. It is for a candidate that is a scored config with other prompt text and another cap: against each scored run R
of that config and limits it is T_R + N * (C + 5 s - H_MIN * C_R) / 60 hours, the figure is the largest, and the
limit is 12.0 h. T_R holds start-up, every session and every task's remainder; a session of the candidate cannot run
past its cap by more than a command in flight, and a prompt changes neither start-up nor remainder, so only the
session time of R, at least H_MIN * N * C_R, is taken out and the candidate's ceiling put in. H_MIN is a constant read
from two scored runs of one config and its limits, not from the file, and the route serves that family only.
Like the cap-shift figure it is an estimate, not an upper bound: T_R holds the start-up and remainder of R's night,
and the candidate's come from its own. A night 10 percent slower outside the sessions (about 2 h of the 11) costs
about 0.2 h. H_MIN comes from one pair of nights, and a figure moves 8.8 h per unit of H_MIN against the run at 4.4
minutes. What covers both is the part of the interval the scorer does not count (at least 0.81 h on the one night
observed) and the 0 s that the bound gives the sessions that end before the cap (about 0.8 h on the dev shares)
(ADR-012, amendment of 2026-11-14 on this route).

Why the model separates agent seconds from the rest (swegemma is the installed harness; paths are relative to
site-packages/swegemma, except google/..., adk_eval_core/... (site-packages) and asyncio/... (stdlib)):
- per_task duration_s is the whole task: evaluate.py:233 starts the clock before container setup, evaluate.py:363
  hands it to verification, and harness/verification.py:685 stops it after the tests ran. It covers setup, the
  agent loop and verification. Whether the scorer's 12 hours count verification is not verified (ADR-011), so
  s_i keeps it.
- max_time_minutes caps only the agent loop, but the loop's own clock is not
  the cap's clock. asyncio.timeout(time_minutes * 60) is created at
  harness/agent_runner.py:725 and fixes its deadline at that call
  (asyncio/timeouts.py:146, loop.time() + delay). The agent clock starts later,
  at harness/agent_runner.py:780 (context.start_agent_session), and freezes at
  :1046 (stop_agent_session). The between-turn checks (:867, :925) read
  context.elapsed_seconds, which is that agent clock (context.py:453-457), so
  they can only fire after the hard deadline has passed. The setup gap
  between :725 and :780 is milliseconds, so a cut task can record just under
  the cap, and CUT_TOLERANCE_S treats such a task as cut. The unwind up to
  :1046 can take seconds. run_command_tool is synchronous
  (tools/execution.py:149, :158), the harness drives the agent with
  runner.run_async (harness/agent_runner.py:806), and ADK awaits the tool
  call directly (google/adk/flows/llm_flows/functions.py:1100-1106), which
  runs a synchronous tool body to completion
  (google/adk/tools/function_tool.py:237-238). The timeout's cancel therefore
  arrives only after a command in flight returns. That command's timeout is
  max(5, int(remaining)) (tools/execution.py:37), so on the subprocess
  sandbox, which kills the process group at the timeout
  (adk_eval_core/sandbox/subprocess_sandbox.py:81, :112), a task can run
  about 5 s past the deadline. The overshoot term o carries this overrun.
  The Docker sandbox wraps commands in `timeout -k 5s` (sandbox/docker.py:705)
  and can add about 5 s more; the bound above is for the subprocess sandbox.
- agent_s_source says where a_i comes from: harness (the eval.py record of the harness agent timer; a raw
  run_meta.json has no source and is read the same way), trace, trace_upper_bound (the trace gave only a lower
  bound, so an upper bound stands in) or time_cap (no usable trace and the session ended at the cap). A null
  agent_s from the harness means the agent loop never started. The harness reports agent_duration as 0.0 in that
  case (context.py:438-439); the model counts it as zero agent seconds and the whole duration as s_i. Any other
  agent time that is not known is refused rather than read as zero: a null from another source, a lower bound
  (trace_lower_bound), a row whose eval.py record failed (record_error) unless tools/report.py rebuilt it from the
  trace, and a null in a run whose eval.py agent hook recorded no task.
"""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime

HIDDEN_TASKS = 120
CUT_TOLERANCE_S = 1.0
STARTUP_TOLERANCE_S = 1.0
HIDDEN_FACTOR_FLOOR = 1.10
EXCLUDED_CAP_MINUTES = 8.0
PROJECTION_LIMIT_H = 11.0
PAIRED_LIMIT_H = 11.0
# The scorer's 12 h, because the figure is a whole interval from sending to score and the scorer does not count
# validation or queue wait (ADR-012, amendment of 2026-11-14).
CAP_SHIFT_LIMIT_H = 12.0
# The all-at-cap figure is a whole interval from sending to score as well (ADR-012, amendment of 2026-11-14 on this
# route).
ALL_AT_CAP_LIMIT_H = 12.0
ALL_AT_CAP_ROUTE = 'all-at-cap bound'
# The least share of hidden sessions that run to the cap, from the two scored runs of v3 with 40 calls: the run at 4.4
# minutes was last seen PENDING 11.053056 h after it was sent (2026-11-14T00:03:37Z to 11:06:48Z) and the run at 4.0
# minutes first seen COMPLETE after 10.382500 h, so the 0.4 minutes more cap added at least 0.670556 h, of the 0.80 h it
# adds when every session runs to the cap: 0.838194, cut to three places and never rounded up, because a larger H_MIN
# gives a smaller figure. Not computed from data/scored_runs.json, which holds only the upper edge of each interval.
H_MIN = 0.838
# The config hash and limits of those two runs (58288400, 58324823). Another family ends a different share of its
# sessions before the cap (fewer calls end more of them early), so H_MIN says nothing about it.
H_MIN_CONFIG_SHA256 = '622b7d3cbb423c8a22944c0e2e11407456a337b6d8abeacf41aa4a7da47becbf'
H_MIN_LIMITS = {'timeout_seconds': 120, 'max_tool_calls': 40, 'max_turns': 60}
MAX_INTERVAL_H = 12.0
OVERRUN_S = 5.0
# Every session that started is at its ceiling.
K_LARGE = 1e9
HIT_SHARE_LIMIT = 0.10
WORST_CASE_LIMIT_H = 16.0
MIN_RUN_TASKS = 40
DEFAULT_CAPS = (4.5, 5.0, 5.5, 6.0, 6.5, 7.0)

UNCERTAIN_SOURCES = ('trace_upper_bound', 'time_cap')
KNOWN_SOURCES = (None, 'harness', 'trace', *UNCERTAIN_SOURCES)
LIMIT_KEYS = ('timeout_seconds', 'max_tool_calls', 'max_turns')
SHIFT_KEYS = ('config_sha256', 'cap_minutes', *LIMIT_KEYS)
SETUP_SOURCES = (
    'duration_s - agent_s (setup and verification)',
    'duration_s (agent loop never started)',
)
RAW_SOURCE = 'harness (raw run_meta.json)'
FLAG_CAP_SOURCE = '--measured-cap-minutes'


class TimingError(ValueError):
    pass


@dataclass
class Floor:
    value: float
    ref: str | None
    implied: float | None


@dataclass
class Reference:
    """A scored run and, when it is on file, its dev run; unavailable says why the paired bound cannot use it."""
    ref: str
    cap_minutes: float | None
    interval_h: float
    hidden_tasks: int
    startup_s: float
    run: dict | None
    unavailable: str | None
    dev_timing_path: str | None = None
    dev_timing_sha256: str | None = None
    pinned_sha256: object = None
    public_resolved: int | None = None
    public_tasks: int | None = None
    config_sha256: str | None = None
    limits: dict[str, float] | None = None


class _NotAvailable(Exception):
    pass


@dataclass
class Paired:
    """The paired bound in hours both ways, with the solve shares that weight the reweighted one."""
    plain_h: float
    reweighted_h: float
    share_ref: float
    share_cand: float

    @property
    def value(self) -> float:
        return max(self.plain_h, self.reweighted_h)

    @property
    def by(self) -> str:
        return 'reweighted' if self.reweighted_h > self.plain_h else 'plain'


@dataclass
class Row:
    cap: float
    measurable: bool
    mean_t: float = 0.0
    sd_t: float = 0.0
    projection_h: float = 0.0
    hit_share: float = 0.0
    worst_h: float = 0.0
    failed: list[str] = field(default_factory=list)
    hits: int = 0
    tasks: int = 0
    paired_h: float | None = None
    paired_ref: str | None = None
    paired: Paired | None = None
    paired_unavailable: list[tuple[str, str]] = field(default_factory=list)
    shift_h: float | None = None
    shift_ref: str | None = None
    shift_closed: list[str] = field(default_factory=list)

    @property
    def paired_plain_h(self) -> float | None:
        return None if self.paired is None else self.paired.plain_h

    @property
    def paired_reweighted_h(self) -> float | None:
        return None if self.paired is None else self.paired.reweighted_h

    @property
    def paired_by(self) -> str | None:
        return None if self.paired is None else self.paired.by

    @property
    def paired_share_ref(self) -> float | None:
        return None if self.paired is None else self.paired.share_ref

    @property
    def paired_share_cand(self) -> float | None:
        return None if self.paired is None else self.paired.share_cand

    @property
    def paired_ok(self) -> bool:
        return self.paired_h is not None and self.paired_h <= PAIRED_LIMIT_H

    @property
    def shift_ok(self) -> bool:
        return self.shift_h is not None and self.shift_h <= CAP_SHIFT_LIMIT_H

    @property
    def eligible(self) -> bool:
        return self.measurable and (not self.failed or self.paired_ok or self.shift_ok)

    @property
    def eligible_by(self) -> str | None:
        if not self.eligible:
            return None
        if not self.failed:
            return 'projection'
        return 'paired bound' if self.paired_ok else 'cap-shift bound'

    @property
    def hit_warning(self) -> str | None:
        if not self.measurable or self.hit_share < HIT_SHARE_LIMIT:
            return None
        return f'hit share {self.hit_share:.2f}: the cap binds for {self.hits} of {self.tasks} dev tasks'


@dataclass
class RunSummary:
    label: str
    tasks: int
    model: str | None
    cap: float
    cap_source: str
    startup_s: float
    startup_source: str
    sources: dict[str, int]
    submission_sha256: str | None


@dataclass
class Result:
    measured_cap_minutes: float
    startup_s: float
    startup_source: str
    hidden_tasks: int
    hidden_factor: float
    overshoot_s: float
    agent_s: list[float]
    setup_s: list[float]
    duration_s: list[float]
    uncertain: list[bool]
    task_ids: list[str | None]
    resolved: list[object]
    setup_sources: list[str]
    recorded_means: dict[str, tuple[float, int]]
    no_agent_ids: list[str]
    runs: list[RunSummary]
    notes: list[str]
    rows: list[Row]
    chosen: float | None
    floor: 'Floor | None' = None
    references: list[Reference] = field(default_factory=list)
    config_sha256: str | None = None
    limits: dict[str, float] | None = None

    @property
    def uncertain_rows(self) -> int:
        return sum(self.uncertain)

    def row(self, cap: float) -> Row:
        return _row(self, cap)


def _seconds(task: dict, key: str) -> float:
    # max(0.0, nan - agent) is 0.0 and a negative duration clamps to no setup time, so either would pass as a
    # shorter run than was measured.
    value = float(task[key])
    if not math.isfinite(value) or value < 0:
        raise TimingError(f'task {task.get("id")}: {key} {task[key]!r} is not a finite number of seconds, zero or more')
    return value


def _agent_s(task: dict, run: dict) -> float | None:
    """The task's agent seconds, None when the loop never started; agent time that is not known is refused."""
    source = task.get('agent_s_source')
    name = f'task {task.get("id")}'
    if 'record_error' in task and source in (None, 'harness'):
        raise TimingError(f'{name}: its eval.py record failed (record_error), so agent_s is not known; '
                          'pass the timing_meta.json that tools/report.py writes for the run')
    if source == 'trace_lower_bound':
        raise TimingError(f'{name}: agent_s is only a lower bound (trace_lower_bound); '
                          're-run tools/report.py on the run for an upper bound')
    if task['agent_s'] is not None:
        if source not in KNOWN_SOURCES:
            raise TimingError(f'{name}: agent_s_source {source} is not one the timing tool knows')
        return _seconds(task, 'agent_s')
    if source not in (None, 'harness'):
        raise TimingError(f'{name}: agent time is unknown (agent_s null, source {source})')
    if source is None and (run.get('recording') or {}).get('agent_hook') is False:
        raise TimingError(f'{name}: the eval.py agent hook recorded no task in run {run.get("label")}, so a null '
                          'agent_s does not mean the loop never started; pass the timing_meta.json that '
                          'tools/report.py writes for the run')
    return None


def _task_setup(task: dict, agent: float | None) -> tuple[float, str]:
    if task.get('duration_s') is None:
        raise TimingError(f'task {task.get("id")} has no duration_s')
    duration = _seconds(task, 'duration_s')
    if agent is None:
        return duration, SETUP_SOURCES[1]
    return max(0.0, duration - agent), SETUP_SOURCES[0]


def _run_cap(run: dict, flag: float | None) -> tuple[float, str]:
    budgets = run.get('budgets') or {}
    cfg = run.get('run_cfg') or {}
    for value, source in ((budgets.get('max_time_minutes'), 'budgets'), (cfg.get('max_time_minutes'), 'run_cfg'),
                          (flag, FLAG_CAP_SOURCE)):
        if value is not None:
            return float(value), source
    raise TimingError('run_meta does not record the time cap it was taken at; pass --measured-cap-minutes')


def _run_startup(run: dict) -> tuple[float, str]:
    if run.get('pre_vllm_s') is None:
        return float(run['vllm_startup_s']), ('vllm_startup_s only; pre_vllm_s is not recorded, so startup is '
                                              'understated by an unknown amount')
    return float(run['vllm_startup_s']) + float(run['pre_vllm_s']), 'vllm_startup_s + pre_vllm_s'


def _summarize(run: dict, number: int, flag: float | None) -> RunSummary:
    label = str(run.get('label') or f'run {number}')
    tasks = run.get('per_task')
    if not isinstance(tasks, list) or not tasks:
        raise TimingError(f'{label}: per_task is missing or empty')
    if not all(isinstance(t, dict) for t in tasks):
        raise TimingError(f'{label}: per_task holds an entry that is not an object')
    if run.get('vllm_startup_s') is None:
        raise TimingError(f'{label} does not record vllm_startup_s')
    concurrency = (run.get('run_cfg') or {}).get('concurrency')
    if concurrency != 1:
        raise TimingError(f'timing runs must use concurrency 1 (ADR-009), found {concurrency}')
    if any('agent_s' not in t for t in tasks):
        raise TimingError('a run_meta predates the agent-time field (per_task agent_s); '
                          're-take the run with the current notebooks/eval/eval.py')
    cap, cap_source = _run_cap(run, flag)
    startup, startup_source = _run_startup(run)
    sources = Counter(t.get('agent_s_source', RAW_SOURCE) for t in tasks)
    return RunSummary(label, len(tasks), run.get('model'), cap, cap_source, startup, startup_source,
                      dict(sorted(sources.items())), run.get('submission_sha256'))


def _row(result: Result, cap: float) -> Row:
    if cap > result.measured_cap_minutes:
        return Row(cap, measurable=False)
    c = 60 * cap
    n = len(result.agent_s)
    cut_at = c - CUT_TOLERANCE_S
    t = [d + result.overshoot_s if u else s + (a if a < cut_at else c + result.overshoot_s)
         for a, s, d, u in zip(result.agent_s, result.setup_s, result.duration_s, result.uncertain)]
    mean_t = statistics.fmean(t)
    sd_t = statistics.stdev(t)
    hidden = result.hidden_tasks
    projection = (result.startup_s + hidden * result.hidden_factor * mean_t
                  + 3 * sd_t * math.sqrt(hidden)) / 3600
    hits = sum(1 for a, u in zip(result.agent_s, result.uncertain) if u or a >= cut_at)
    # An uncertain row's own setup is unknown, and its whole duration bounds it.
    outside = statistics.fmean(d if u else s for s, d, u in zip(result.setup_s, result.duration_s, result.uncertain))
    worst = (result.startup_s + hidden * (c + result.overshoot_s + result.hidden_factor * outside)) / 3600
    failed = []
    if not projection < PROJECTION_LIMIT_H:
        failed.append('projection')
    if not worst < WORST_CASE_LIMIT_H:
        failed.append('worst case')
    row = Row(cap, True, mean_t, sd_t, projection, hits / n, worst, failed, hits, n)
    _pair(row, result)
    _shift(row, result)
    return row


Observations = dict[str, list[tuple[float, float, bool]]]


def _observations(agents: Sequence[float], setups: Sequence[float], task_ids: Sequence[str | None],
                  resolved: Sequence[object], side: str) -> Observations:
    if any(name is None for name in task_ids):
        raise _NotAvailable('a dev task has no id, and task ids are needed to match the two runs')
    if not all(isinstance(r, bool) for r in resolved):
        raise _NotAvailable(f'a {side} dev row has no boolean resolved flag')
    by_id: Observations = {}
    for name, a, s, r in zip(task_ids, agents, setups, resolved):
        by_id.setdefault(name, []).append((a, s, r))
    return by_id


def _reference_rows(ref: Reference, model: str | None) -> tuple[list[float], list[float], list[str | None],
                                                                list[object], float]:
    """The reference dev run's agent seconds, setup seconds, ids, resolved flags and overshoot, once it is known to
    be usable."""
    run = ref.run
    _check_health(run)
    if run.get('model') is None:
        raise _NotAvailable('the reference dev run records no model')
    if run.get('model') != model:
        raise _NotAvailable(f'the reference dev run used model {run.get("model")}, the candidate run {model}')
    cap, _ = _run_cap(run, None)
    if cap < ref.cap_minutes:
        raise _NotAvailable(f'the reference dev run was measured at {cap:g} min, under its cap of {ref.cap_minutes:g}')
    tasks = run.get('per_task')
    if not isinstance(tasks, list) or not tasks or not all(isinstance(t, dict) for t in tasks):
        raise _NotAvailable('the reference dev run has no per_task list')
    if any(t.get('agent_s_source') in UNCERTAIN_SOURCES for t in tasks):
        raise _NotAvailable('the reference dev run has a row counted at full duration (uncertain agent time)')
    agents = [_agent_s(t, run) for t in tasks]
    setups = [_task_setup(t, a)[0] for t, a in zip(tasks, agents)]
    over = [a - 60 * cap for a in agents if a is not None and a >= 60 * cap]
    overshoot = statistics.fmean(over) if over else 0.0
    return ([0.0 if a is None else a for a in agents], setups, [t.get('id') for t in tasks],
            [t.get('resolved') for t in tasks], overshoot)


def _reference_dev_time_h(ref: Reference, agents: list[float], setups: list[float], overshoot: float) -> float:
    """The reference's own run at k = 1 and its cap, counting a task's time the way the table does."""
    c = 60 * ref.cap_minutes
    cut_at = c - CUT_TOLERANCE_S
    mean_t = statistics.fmean(s + (a if a < cut_at else c + overshoot) for a, s in zip(agents, setups))
    return (ref.startup_s + ref.hidden_tasks * mean_t) / 3600


def _mean_over_tasks(by_id: Observations, k: float, ceiling: float) -> float:
    return statistics.fmean(statistics.fmean(min(k * a, ceiling) for a, _, _ in obs) for obs in by_id.values())


def _weighted_mean(by_id: Observations, k: float, ceiling: float, share: float) -> float:
    """share * mean over solved ids + (1 - share) * mean over unsolved ids; an id is solved only when every one of
    its observations is. Without a solved id the mean over the unsolved ones stands alone."""
    solved, unsolved = [], []
    for obs in by_id.values():
        mean = statistics.fmean(min(k * a, ceiling) for a, _, _ in obs)
        (solved if all(r for _, _, r in obs) else unsolved).append(mean)
    if not solved:
        return statistics.fmean(unsolved)
    return share * statistics.fmean(solved) + (1 - share) * statistics.fmean(unsolved)


def _solved_ids(by_id: Observations) -> int:
    return sum(1 for obs in by_id.values() if all(r for _, _, r in obs))


def _mean_setup(by_id: Observations) -> float:
    return statistics.fmean(statistics.fmean(s for _, s, _ in obs) for obs in by_id.values())


def _k_points(*runs: tuple[Observations, float]) -> set[float]:
    """D is piecewise linear in k with kinks where a session reaches its ceiling, so its maximum over k >= 1 is at
    one of these points, at 1, or in the limit."""
    points = {1.0, K_LARGE}
    for by_id, ceiling in runs:
        points.update(ceiling / a for obs in by_id.values() for a, _, _ in obs if a > 0 and ceiling / a >= 1.0)
    return points


def _paired_bound(result: Result, cap: float, ref: Reference) -> Paired:
    if ref.unavailable:
        raise _NotAvailable(ref.unavailable)
    if ref.public_resolved is None or ref.public_tasks is None:
        raise _NotAvailable('the scored run names no public_resolved and public_tasks, and the plain bound alone '
                            'understates for a candidate that solves more tasks')
    if ref.hidden_tasks != result.hidden_tasks:
        raise _NotAvailable(f'the entry has {ref.hidden_tasks} hidden tasks and the run asks for '
                            f'{result.hidden_tasks}')
    if result.uncertain_rows:
        raise _NotAvailable(f'{result.uncertain_rows} candidate dev rows are counted at full duration '
                            '(uncertain agent time)')
    cand = _observations(result.agent_s, result.setup_s, result.task_ids, result.resolved, 'candidate')
    try:
        agents, setups, names, flags, overshoot = _reference_rows(ref, result.runs[0].model)
        theirs = _observations(agents, setups, names, flags, 'reference')
        startup_ref, _ = _run_startup(ref.run)
    except TimingError as exc:
        raise _NotAvailable(f'the reference dev run cannot be read: {exc}')
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise _NotAvailable(f'the reference dev run is not well formed ({type(exc).__name__}: {exc})')
    if not math.isfinite(startup_ref) or abs(startup_ref - ref.startup_s) > STARTUP_TOLERANCE_S:
        raise _NotAvailable(f'the dev timing file records a startup of {startup_ref:g} s, but the entry says '
                            f'{ref.startup_s:g} s, so the entry does not describe that file')
    if set(cand) != set(theirs):
        raise _NotAvailable('the candidate and reference dev runs do not cover the same task ids')
    if _solved_ids(cand) == len(cand):
        raise _NotAvailable('the candidate dev run has no unresolved task, so unsolved sessions cannot be estimated')
    if _solved_ids(theirs) == len(theirs):
        raise _NotAvailable('the reference dev run has no unresolved task, so unsolved sessions cannot be estimated')
    floor_h = _reference_dev_time_h(ref, agents, setups, overshoot)
    if ref.interval_h < floor_h:
        raise _NotAvailable(f'the interval of {ref.interval_h:.2f} h is under the reference\'s own dev time of '
                            f'{floor_h:.2f} h at k = 1, so the scored run would have beaten our kernel')
    ceiling_cand = 60 * cap + OVERRUN_S
    ceiling_ref = 60 * ref.cap_minutes
    share_ref = ref.public_resolved / ref.public_tasks
    share_cand = min(share_ref, _solved_ids(cand) / len(cand))
    points = _k_points((cand, ceiling_cand), (theirs, ceiling_ref))
    plain = max(_mean_over_tasks(cand, k, ceiling_cand) - _mean_over_tasks(theirs, k, ceiling_ref) for k in points)
    reweighted = max(_weighted_mean(cand, k, ceiling_cand, share_cand) - _weighted_mean(theirs, k, ceiling_ref, share_ref)
                     for k in points)
    extra = max(0.0, _mean_setup(cand) - _mean_setup(theirs))
    startup = max(0.0, result.startup_s - ref.startup_s)
    plain_h, reweighted_h = (ref.interval_h + (ref.hidden_tasks * (worst + extra) + startup) / 3600
                             for worst in (plain, reweighted))
    if not math.isfinite(plain_h) or not math.isfinite(reweighted_h):
        raise _NotAvailable('the bound is not a finite number')
    return Paired(plain_h, reweighted_h, share_ref, share_cand)


def _pair(row: Row, result: Result) -> None:
    """The smallest paired bound over the scored runs that have one; the others say why they do not."""
    for ref in result.references:
        try:
            value = _paired_bound(result, row.cap, ref)
        except _NotAvailable as exc:
            row.paired_unavailable.append((ref.ref, str(exc)))
            continue
        if row.paired_h is None or value.value < row.paired_h:
            row.paired_h, row.paired_ref, row.paired = value.value, ref.ref, value


def _same_limits(ours: dict[str, float] | None, theirs: dict[str, float] | None) -> bool:
    """Whether both sides name all three limits and agree on them; a limit that is missing agrees with nothing."""
    if ours is None or theirs is None:
        return False
    return all(ours.get(key) is not None and ours.get(key) == theirs.get(key) for key in LIMIT_KEYS)


def _shift_bound(result: Result, cap: float, ref: Reference) -> float | None:
    """T_ref + N * max(0, C - C_ref) / 60 in hours against a scored run of the candidate's own config and limits,
    else None.

    The reference's dev run plays no part, so ref.unavailable is not asked."""
    if result.config_sha256 is None or ref.config_sha256 != result.config_sha256:
        return None
    # config_sha256 leaves eval_config.yaml out, and under one cap a higher call, turn or command limit lets a
    # session run longer than it did in the scored run.
    if not _same_limits(result.limits, ref.limits):
        return None
    if ref.cap_minutes is None or ref.hidden_tasks != result.hidden_tasks:
        return None
    # max(0, nan) is 0, so a cap that is not a number would count as one that adds no time.
    if not math.isfinite(cap):
        return None
    return ref.interval_h + result.hidden_tasks * max(0.0, cap - ref.cap_minutes) / 60


def _incomplete(references: Sequence[Reference]) -> list[str]:
    """The scored runs whose entries lack a key of SHIFT_KEYS, in file order.

    scored_reference refuses such a key when it is present and null, so a field left empty is a key the entry lacks."""
    return [ref.ref for ref in references if ref.config_sha256 is None or ref.cap_minutes is None or ref.limits is None]


def _closed_by(result: Result) -> list[str]:
    """The scored runs whose entries lack a key of SHIFT_KEYS; any one of them closes the route.

    A candidate without a config hash gets no figure anyway, so nothing is closed for it."""
    if result.config_sha256 is None:
        return []
    return _incomplete(result.references)


def _shift(row: Row, result: Result) -> None:
    """The cap-shift figure from every scored run of the candidate's config and limits.

    The cap that counts is the largest scored cap at most the row's, else the smallest above it. One night at a higher
    cap takes no less time than at a lower one and at most the added cap time more, so a run's interval less the cap
    time it had above the cap that counts is the least its night could have taken there. The largest of these, from
    runs at, under and above that cap alike, is the slowest night on file, and the figure adds to it the cap time from
    the cap that counts to the row's. On equal values a run at the cap that counts is named, then the first in the
    file (ADR-012, amendment of 2026-11-13 and rulings 4 and 5).

    An entry that lacks a key the route compares could be the slower night, so while one is on file no row gets a
    figure, and a row that would have had one names the entries in shift_closed."""
    runs = [ref for ref in result.references if _shift_bound(result, row.cap, ref) is not None]
    if not runs:
        return
    row.shift_closed = _closed_by(result)
    if row.shift_closed:
        return
    at_most = [ref.cap_minutes for ref in runs if ref.cap_minutes <= row.cap]
    scored_cap = max(at_most) if at_most else min(ref.cap_minutes for ref in runs)

    def at_scored_cap(ref: Reference) -> float:
        return ref.interval_h - result.hidden_tasks * max(0.0, ref.cap_minutes - scored_cap) / 60

    slowest = max(runs, key=lambda ref: (at_scored_cap(ref), ref.cap_minutes == scored_cap))
    row.shift_h = at_scored_cap(slowest) + result.hidden_tasks * max(0.0, row.cap - scored_cap) / 60
    row.shift_ref = slowest.ref


@dataclass
class AllAtCapRun:
    ref: str
    cap_minutes: float
    interval_h: float
    bound_h: float


@dataclass
class AllAtCap:
    """The all-at-cap route for one candidate cap: the bound against each matching scored run, in file order, the
    entries that close the route, and whether H_MIN was measured on the candidate's config and limits."""
    cap: float
    config_sha256: str
    limits: dict[str, float] | None
    hidden_tasks: int
    runs: list[AllAtCapRun]
    closed: list[str]
    measured: bool = True

    @property
    def slowest(self) -> AllAtCapRun | None:
        if not self.measured or self.closed or not self.runs:
            return None
        return max(self.runs, key=lambda run: run.bound_h)

    @property
    def figure_h(self) -> float | None:
        return None if self.slowest is None else self.slowest.bound_h

    @property
    def ref(self) -> str | None:
        return None if self.slowest is None else self.slowest.ref

    @property
    def eligible(self) -> bool:
        return self.figure_h is not None and self.figure_h <= ALL_AT_CAP_LIMIT_H


def all_at_cap(references: Sequence[Reference], config_sha256: str, limits: dict[str, float] | None, cap: float,
               hidden_tasks: int) -> AllAtCap:
    """The all-at-cap bound of a candidate whose files are those of the scored config config_sha256 except for prompt
    text and max_time_minutes; the caller has checked that, and limits are the candidate's.

    Against a scored run R of that config and limits, with cap C_R and interval T_R:

        bound_R = T_R + N * (C + 5 s - H_MIN * C_R) / 60 hours

    and the figure is the largest bound_R. T_R is start-up, plus over the N tasks the session times and the remainder
    of each task (set-up and the checks the scorer counts), plus any queue wait. A session of the candidate runs at
    most to its cap and a command in flight past it (OVERRUN_S, as in the paired bound), and the prompt changes
    neither the start-up nor the remainder. In R at least a share H_MIN of the sessions ran to C_R and the others took
    at least nothing, so its session times sum to at least H_MIN * N * C_R. The candidate's run therefore takes at most
    T_R - H_MIN * N * C_R + N * (C + 5 s). It does not cover another tool list, limit, sampling or model.

    What it assumes, with sizes (ADR-012, amendment of 2026-11-14 on this route):
    - The candidate's night is as fast as R's outside the sessions. T_R holds R's start-up and per-task remainder
      only; the candidate's come from its own night. They are about 2 h of the 11, so a night 10 percent slower there
      costs about 0.2 h, more than the 0.07 h between v19's figure at 4.0 minutes and the limit.
    - H_MIN holds for R. It comes from one pair of nights of one config and its limits (H_MIN_CONFIG_SHA256,
      H_MIN_LIMITS), read as alike in everything but the cap; any other family gets no figure. A figure moves
      N * C_R / 60 hours per unit of H_MIN, 8.8 h against the run at 4.4 minutes, so a difference outside the
      sessions between those two nights counts about 11 times: 24 s of it would put v19 at 4.0 minutes at 12.0 h.
    - A prompt does not change the time outside the session, nor lets a session run past its deadline by more than
      OVERRUN_S.
    The limit of 12.0 h rests on two reserves the figure leaves in: the part of the interval the scorer does not count
    (validation and queue wait, at least 0.81 h on the one night observed) and the 0 s it gives the sessions that end
    before the cap (about 150 s each when replayed at 240 s on the dev runs, about 0.8 h when 16 percent of 120
    sessions end early).

    An entry that lacks a key of SHIFT_KEYS could be a run of this config and the slower night, so it closes the
    route, as it closes the cap-shift route."""
    if not math.isfinite(cap) or cap <= 0:
        raise TimingError(f'max_time_minutes {cap!r} is not a positive number of minutes')
    measured = config_sha256 == H_MIN_CONFIG_SHA256 and _same_limits(limits, H_MIN_LIMITS)
    runs = [AllAtCapRun(ref.ref, ref.cap_minutes, ref.interval_h,
                        ref.interval_h + hidden_tasks * (cap + OVERRUN_S / 60 - H_MIN * ref.cap_minutes) / 60)
            for ref in references
            if measured and ref.config_sha256 == config_sha256 and _same_limits(limits, ref.limits)
            and ref.cap_minutes is not None and ref.hidden_tasks == hidden_tasks]
    return AllAtCap(cap, config_sha256, limits, hidden_tasks, runs, _incomplete(references), measured)


def _all_at_cap_closed_text(refs: list[str]) -> str:
    one = len(refs) == 1
    return (f'all-at-cap route closed: scored {"entry" if one else "entries"} {", ".join(refs)} '
            f'{"lacks a key" if one else "lack keys"} the route compares')


def all_at_cap_warnings(route: AllAtCap) -> list[str]:
    return [_all_at_cap_closed_text(route.closed)] if route.closed else []


def _limits_text(limits: dict[str, float] | None) -> str:
    given = limits or {}
    return ', '.join(f'{key} {given[key]:g}' if key in given else f'{key} unknown' for key in LIMIT_KEYS)


def _no_run_text(route: AllAtCap) -> str:
    return (f'no scored run of config {route.config_sha256[:8]} with {_limits_text(route.limits)} and '
            f'{route.hidden_tasks} hidden tasks')


def _unmeasured_text(route: AllAtCap) -> str:
    return (f'the share of sessions at the cap, H_MIN, has not been measured for config {route.config_sha256[:8]} with '
            f'{_limits_text(route.limits)}, only for config {H_MIN_CONFIG_SHA256[:8]} with {_limits_text(H_MIN_LIMITS)}')


def format_all_at_cap(route: AllAtCap) -> list[str]:
    lines = [f'{ALL_AT_CAP_ROUTE} at {route.cap:g} min, H_MIN {H_MIN:g}, {route.hidden_tasks} hidden tasks, '
             f'limit {ALL_AT_CAP_LIMIT_H:g} h:']
    lines += [f'  against {run.ref} (cap {run.cap_minutes:g} min, interval {run.interval_h:.4f} h): {run.bound_h:.2f} h'
              for run in route.runs]
    if not route.measured:
        lines.append(_unmeasured_text(route))
    elif route.closed:
        lines.append(_all_at_cap_closed_text(route.closed))
    elif route.figure_h is None:
        lines.append(_no_run_text(route))
    else:
        verdict = 'eligible' if route.eligible else f'over {ALL_AT_CAP_LIMIT_H:g} h'
        lines.append(f'all-at-cap figure {route.figure_h:.2f} h from {route.ref}: {verdict}')
    return lines


def judge_all_at_cap(route: AllAtCap) -> list[str]:
    if route.eligible:
        return []
    if not route.measured:
        why = _unmeasured_text(route)
    elif route.closed:
        why = _all_at_cap_closed_text(route.closed)
    elif route.figure_h is None:
        why = _no_run_text(route)
    else:
        why = f'figure {route.figure_h:.2f} h from {route.ref} is over {ALL_AT_CAP_LIMIT_H:g} h'
    return [f'max_time_minutes {route.cap:g} is not eligible by the {ALL_AT_CAP_ROUTE}: {why}']


def _scored_time(entry: dict, key: str, name: str) -> datetime:
    value = entry[key]
    try:
        moment = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        raise TimingError(f'{name}: {key} is not an ISO 8601 time: {value!r}')
    if moment.tzinfo is None:
        raise TimingError(f'{name}: {key} has no UTC offset: {value!r}')
    return moment


def _scored_number(entry: dict, key: str, name: str, positive: bool = True) -> float:
    value = entry[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise TimingError(f'{name}: {key} is not a number: {value!r}')
    if value < 0 or (positive and value == 0):
        raise TimingError(f'{name}: {key} must be {"positive" if positive else "not negative"}: {value!r}')
    return float(value)


def _public_counts(entry: dict, name: str) -> tuple[int | None, int | None]:
    """The reference's public result; a key that is present must be sound, and the pair must agree."""
    counts = []
    for key in ('public_resolved', 'public_tasks'):
        value = entry.get(key)
        if key in entry and (isinstance(value, bool) or not isinstance(value, int)):
            raise TimingError(f'{name}: {key} is not an integer: {value!r}')
        counts.append(value)
    resolved, tasks = counts
    if tasks is not None and tasks <= 0:
        raise TimingError(f'{name}: public_tasks must be positive: {tasks!r}')
    if resolved is not None and resolved < 0:
        raise TimingError(f'{name}: public_resolved must not be negative: {resolved!r}')
    if resolved is not None and tasks is not None and resolved > tasks:
        raise TimingError(f'{name}: public_resolved {resolved} is above public_tasks {tasks}')
    return resolved, tasks


def _config_hash(entry: dict, name: str) -> str | None:
    """The config hash of the scored submission, None when the entry gives none; one that is given must be sound."""
    value = entry.get('config_sha256')
    if 'config_sha256' in entry and (not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value)):
        raise TimingError(f'{name}: config_sha256 is not 64 lowercase hex characters: {value!r}')
    return value


def _scored_limits(entry: dict, name: str) -> dict[str, float] | None:
    """The call, turn and command limits of the scored submission, None unless the entry gives all three; one that
    is given must be sound."""
    given = {key: _scored_number(entry, key, name) for key in LIMIT_KEYS if key in entry}
    return given if len(given) == len(LIMIT_KEYS) else None


def _check_dev_file(name: str, run: dict, config: str | None, limits: dict[str, float] | None) -> None:
    """Refuse an entry whose config hash or limits are not the ones its dev timing file records.

    The cap-shift bound rests on what the entry types, and the dev timing file is the one record the entry names that
    can show a hash or a limit left over from another entry."""
    label, recorded = run.get('label'), run.get('config_sha256')
    if config is not None and recorded is not None and recorded != config:
        raise TimingError(f'{name}: config_sha256 is {config}, but its dev timing file (run {label!r}) records '
                          f'{recorded}')
    budgets = run.get('budgets')
    if limits is None or not isinstance(budgets, dict):
        return
    for key in LIMIT_KEYS:
        if budgets.get(key) is not None and budgets[key] != limits[key]:
            raise TimingError(f'{name}: {key} is {limits[key]:g}, but its dev timing file (run {label!r}) records '
                              f'{budgets[key]!r}')


def _implied_factor(entry: object, number: int) -> tuple[str, float]:
    if not isinstance(entry, dict):
        raise TimingError(f'scored run #{number} is not an object')
    ref = entry.get('ref')
    name = f'scored run {ref}' if isinstance(ref, str) and ref else f'scored run #{number}'
    for key in ('ref', 'sent_utc', 'scored_by_utc', 'dev_mean_task_s', 'startup_s', 'hidden_tasks'):
        if key not in entry:
            raise TimingError(f'{name}: {key} is missing')
    if not isinstance(ref, str) or not ref:
        raise TimingError(f'{name}: ref is not a non-empty string: {ref!r}')
    sent = _scored_time(entry, 'sent_utc', name)
    done = _scored_time(entry, 'scored_by_utc', name)
    interval = (done - sent).total_seconds()
    if interval <= 0:
        raise TimingError(f'{name}: the interval is not positive (scored_by_utc is not after sent_utc)')
    task_s = _scored_number(entry, 'dev_mean_task_s', name)
    startup = _scored_number(entry, 'startup_s', name, positive=False)
    hidden = _scored_number(entry, 'hidden_tasks', name)
    _public_counts(entry, name)
    implied = (interval - startup) / (hidden * task_s)
    if implied < 1.0:
        raise TimingError(f'{name}: the interval of {interval / 3600:.2f} h is under the dev time it would have to '
                          f'exceed, {(startup + hidden * task_s) / 3600:.2f} h, so the scorer would have been '
                          'faster than our kernel; check sent_utc and scored_by_utc')
    return ref, implied


def scored_reference(entry: dict, number: int, run: dict | None, unavailable: str | None,
                     sha256: str | None = None) -> Reference:
    """A scored run as a reference for the two bounds; run is its dev timing file, None when it is not on file. An
    entry whose config hash or limits that file contradicts is refused."""
    ref, _ = _implied_factor(entry, number)
    name = f'scored run {ref}'
    interval = _scored_time(entry, 'scored_by_utc', name) - _scored_time(entry, 'sent_utc', name)
    interval_h = interval.total_seconds() / 3600
    hidden = int(_scored_number(entry, 'hidden_tasks', name))
    startup = _scored_number(entry, 'startup_s', name, positive=False)
    if 'dev_timing_meta' not in entry:
        unavailable = 'the scored run names no dev_timing_meta'
    elif 'cap_minutes' not in entry:
        unavailable = 'the scored run names no cap_minutes'
    elif 'dev_run' not in entry:
        unavailable = 'the scored run names no dev_run'
    if unavailable is None and run is None:
        unavailable = 'the reference dev run is not on file'
    dev_run, label = entry.get('dev_run'), run.get('label') if run is not None else None
    if unavailable is None and (not isinstance(dev_run, str) or not dev_run or label != dev_run):
        unavailable = (f'the dev timing file is run {label!r}, '
                       f'but the scored run names dev_run {dev_run!r}, which must be a non-empty string that '
                       'is the file\'s label')
    pinned = entry.get('dev_timing_sha256')
    if unavailable is None and pinned is not None:
        if not isinstance(pinned, str):
            unavailable = f'dev_timing_sha256 is not a string: {pinned!r}'
        elif pinned != sha256:
            unavailable = (f'the dev timing file has sha256 {str(sha256)[:12]}, but the entry pins '
                           f'{pinned[:12]}')
    if unavailable is None and not 0 < interval_h <= MAX_INTERVAL_H:
        unavailable = f'the interval of {interval_h:.2f} h is not above 0 h and at most {MAX_INTERVAL_H:g} h'
    cap = _scored_number(entry, 'cap_minutes', name) if 'cap_minutes' in entry else None
    config, limits = _config_hash(entry, name), _scored_limits(entry, name)
    if run is not None:
        _check_dev_file(name, run, config, limits)
    return Reference(ref, cap, interval_h, hidden, startup, run, unavailable, entry.get('dev_timing_meta'), sha256,
                     pinned, entry.get('public_resolved'), entry.get('public_tasks'), config, limits)


def reference_warnings(references: Sequence[Reference]) -> list[str]:
    return [f'entry {r.ref} does not pin its dev timing file (no dev_timing_sha256)'
            for r in references if r.dev_timing_path is not None and r.pinned_sha256 is None]


def shift_warnings(entries: list) -> list[str]:
    """Name each scored run that no cap-shift bound can use, with the keys its entry lacks.

    The slowest night on file gives the figure, so the run that is left out may be the slower night, and any such
    entry closes the route (closed_route_warnings). The entries are ones that hidden_factor_floor and
    scored_reference accepted, so each has its ref and a key that is present is sound."""
    lacking = [(entry['ref'], [key for key in SHIFT_KEYS if key not in entry]) for entry in entries]
    return [f'entry {ref} cannot count for the cap-shift figure (no {", ".join(keys)})'
            for ref, keys in lacking if keys]


def implied_factors(entries: list) -> list[tuple[str, float]]:
    """Each scored run's (ref, implied hidden factor); an upper bound, since the interval includes any queue wait."""
    if not isinstance(entries, list):
        raise TimingError('the scored runs are not a list')
    return [_implied_factor(entry, k) for k, entry in enumerate(entries, start=1)]


def hidden_factor_floor(entries: list) -> Floor:
    """The larger of the old guess and the largest implied factor, rounded up to two decimals."""
    implied = implied_factors(entries)
    if not implied:
        return Floor(HIDDEN_FACTOR_FLOOR, None, None)
    ref, largest = max(implied, key=lambda pair: pair[1])
    # The rounding to 6 places keeps a factor that is exact to two decimals from being pushed up by float noise.
    value = math.ceil(round(largest * 100, 6)) / 100
    if value <= HIDDEN_FACTOR_FLOOR:
        return Floor(HIDDEN_FACTOR_FLOOR, None, largest)
    return Floor(value, ref, largest)


def project(runs: list[dict], caps: Sequence[float] = DEFAULT_CAPS, hidden_tasks: int = HIDDEN_TASKS,
            hidden_factor: float = HIDDEN_FACTOR_FLOOR, startup_minutes: float | None = None,
            measured_cap_minutes: float | None = None, references: Sequence[Reference] = (),
            config_sha256: str | None = None, limits: dict[str, float] | None = None) -> Result:
    if hidden_factor < HIDDEN_FACTOR_FLOOR:
        raise TimingError(f'hidden factor {hidden_factor} is below the {HIDDEN_FACTOR_FLOOR:.2f} floor (ADR-009)')
    if any(c >= EXCLUDED_CAP_MINUTES for c in caps):
        raise TimingError(f'a candidate of {EXCLUDED_CAP_MINUTES:.0f} minutes or more is not allowed (ADR-009)')
    if not runs:
        raise TimingError('no run given')
    summaries = [_summarize(run, k, measured_cap_minutes) for k, run in enumerate(runs, start=1)]
    caps_taken = {s.cap for s in summaries}
    if len(caps_taken) > 1:
        raise TimingError(f'runs were taken at different caps: {sorted(caps_taken)}')
    measured = summaries[0].cap
    pairs = [(t, run) for run in runs for t in run['per_task']]
    if len(pairs) < 2:
        raise TimingError('need at least 2 tasks for a standard deviation')
    agents = [_agent_s(t, run) for t, run in pairs]
    setups = [_task_setup(t, a) for (t, _), a in zip(pairs, agents)]
    agent_s = [0.0 if a is None else a for a in agents]
    used = {source for _, source in setups}
    cap_s = 60 * measured
    uncertain = [t.get('agent_s_source') in UNCERTAIN_SOURCES for t, _ in pairs]
    # An uncertain agent time is a stand-in, so it says nothing about how far a cut task overruns.
    over = [a - cap_s for a, u in zip(agent_s, uncertain) if a >= cap_s and not u]
    recorded = {key: [float(t[key]) for t, _ in pairs if t.get(key) is not None] for key in ('setup_s', 'verify_s')}
    notes = []
    if measured_cap_minutes is not None and all(s.cap_source != FLAG_CAP_SOURCE for s in summaries):
        notes.append('--measured-cap-minutes is ignored: every run records the cap it was taken at')
    result = Result(
        measured_cap_minutes=measured,
        startup_s=max(s.startup_s for s in summaries) if startup_minutes is None else startup_minutes * 60,
        startup_source='largest measured' if startup_minutes is None else '--startup-minutes',
        hidden_tasks=hidden_tasks,
        hidden_factor=hidden_factor,
        overshoot_s=statistics.fmean(over) if over else 0.0,
        agent_s=agent_s,
        setup_s=[s for s, _ in setups],
        duration_s=[float(t['duration_s']) for t, _ in pairs],
        uncertain=uncertain,
        task_ids=[t.get('id') for t, _ in pairs],
        resolved=[t.get('resolved') for t, _ in pairs],
        setup_sources=[s for s in SETUP_SOURCES if s in used],
        recorded_means={k: (statistics.fmean(v), len(v)) for k, v in recorded.items() if v},
        no_agent_ids=[str(t.get('id')) for (t, _), a in zip(pairs, agents) if a is None],
        runs=summaries,
        notes=notes,
        rows=[],
        chosen=None,
        references=list(references),
        config_sha256=config_sha256,
        limits=limits,
    )
    result.rows = [_row(result, cap) for cap in caps]
    eligible = [r.cap for r in result.rows if r.eligible]
    result.chosen = max(eligible) if eligible else None
    return result


def _check_config(runs: list[dict], config_sha256: str) -> None:
    for run in runs:
        recorded = run.get('config_sha256')
        if recorded is not None and not isinstance(recorded, str):
            raise TimingError(f'run {run.get("label")} has a config_sha256 that is not a string: {recorded!r}')
        if recorded is None:
            raise TimingError(f'run {run.get("label")} records no config_sha256; the submission has '
                              f'{config_sha256[:8]}')
        if recorded != config_sha256:
            raise TimingError(f'run {run.get("label")} measured config {recorded[:8]} (prompts or sampling), '
                              f'but the submission has {config_sha256[:8]}')


def _check_health(run: dict) -> None:
    health = run.get('health')
    if not isinstance(health, dict):
        raise TimingError(f'run {run.get("label")} records no health verdict; re-run tools/report.py on the run '
                          'to write timing_meta.json with one')
    if health.get('verdict') != 'healthy':
        reasons = health.get('reasons')
        detail = '; '.join(str(r) for r in reasons) if isinstance(reasons, list) and reasons else 'no reason given'
        raise TimingError(f'run {run.get("label")} is not healthy (verdict {health.get("verdict")!r}): {detail}')


def _check_limits(runs: list[dict], limits: dict[str, float]) -> None:
    for run in runs:
        budgets = run.get('budgets')
        if not isinstance(budgets, dict):
            raise TimingError(f'run {run.get("label")} records no budgets, so its call, turn and command limits '
                              'are not known')
        for key in LIMIT_KEYS:
            if budgets.get(key) is None:
                raise TimingError(f'run {run.get("label")}: {key} is not recorded in its budgets; '
                                  f'the submission has {limits[key]:g}')
            if isinstance(budgets[key], bool) or not isinstance(budgets[key], (int, float)):
                raise TimingError(f'run {run.get("label")}: {key} in its budgets is not a number: {budgets[key]!r}')
            if budgets[key] != limits[key]:
                raise TimingError(f'run {run.get("label")}: {key} was {budgets[key]:g}, '
                                  f'but the submission has {limits[key]:g}')


def gate(runs: list[dict], model: str | None, config_sha256: str | None, allow_small_run: bool = False,
         limits: dict[str, float] | None = None) -> list[str]:
    """Refuse runs that cannot size this submission's cap together; return warnings about what remains.

    model and config_sha256 describe the submission being packed, and limits holds its timeout_seconds,
    max_tool_calls and max_turns. config_sha256 leaves eval_config.yaml out, and the runs are used to change the time
    cap in it, so the limits are compared separately: they change how long a task runs.
    """
    labels = Counter(str(run.get('label')) for run in runs)
    twice = sorted(label for label, n in labels.items() if n > 1)
    if twice:
        raise TimingError(f'run {twice[0]} is given more than once')
    for run in runs:
        label = run.get('label')
        if model is not None and run.get('model') is None:
            raise TimingError(f'run {label} does not record its model; the submission declares {model}')
        if model is not None and run.get('model') != model:
            raise TimingError(f'run {label} used {run["model"]}, but the submission declares {model}')
        _check_health(run)
        n = len(run.get('per_task') or [])
        if n < MIN_RUN_TASKS and not allow_small_run:
            raise TimingError(f'run {label} has {n} tasks, fewer than {MIN_RUN_TASKS}; '
                              'pass --allow-small-run to use it anyway')
    hashes = {run.get('label'): run.get('submission_sha256') for run in runs}
    if len(set(hashes.values()) - {None}) > 1:
        raise TimingError('the runs measured different submissions: '
                          + ', '.join(f'{label} {sha[:8]}' for label, sha in hashes.items() if sha))
    warnings = [f'run {label} has no submission_sha256, so it cannot be checked against the other runs '
                'or the submission' for label, sha in hashes.items() if sha is None]
    if len(runs) == 1:
        warnings.append('only one run given; ADR-009 sizes the cap from two sequential dev40 runs')
    if config_sha256 is not None:
        _check_config(runs, config_sha256)
    if limits is not None:
        _check_limits(runs, limits)
    return warnings


def judge_cap(result: Result, cap: float) -> list[str]:
    if cap >= EXCLUDED_CAP_MINUTES:
        return [f'max_time_minutes {cap:g} is {EXCLUDED_CAP_MINUTES:.0f} minutes or more, which ADR-009 does not allow']
    row = result.row(cap)
    if not row.measurable:
        return [f'max_time_minutes {cap:g} is not measurable: the runs were taken at {result.measured_cap_minutes:g} min']
    if not row.eligible:
        return [f'max_time_minutes {cap:g} is not eligible under ADR-009 and ADR-011: failed {", ".join(row.failed)}'
                + _paired_failure(row) + _shift_failure(row)]
    return []


def _paired_failure(row: Row) -> str:
    if row.paired_h is None:
        return ''
    return (f'; paired bound {row.paired_h:.2f} h against {row.paired_ref} is over {PAIRED_LIMIT_H:g} h '
            f'({_both(row)}; {row.paired_by} sets it)')


def _both(row: Row) -> str:
    return f'plain {row.paired_plain_h:.2f} h, reweighted {row.paired_reweighted_h:.2f} h'


def _paired_text(row: Row) -> str:
    if row.paired_h is None:
        return 'paired bound not available'
    return (f'paired bound {row.paired_h:.2f} h against {row.paired_ref} '
            f'({_both(row)}; {row.paired_by} sets it)')


def _shift_text(row: Row) -> str:
    return f'cap-shift bound {row.shift_h:.2f} h from {row.shift_ref}'


def _closed_text(refs: list[str]) -> str:
    one = len(refs) == 1
    return (f'cap-shift route closed: scored {"entry" if one else "entries"} {", ".join(refs)} '
            f'{"lacks a key" if one else "lack keys"} the route compares')


def closed_route_warnings(result: Result) -> list[str]:
    """The line that names the entries closing the cap-shift route, for the output and the gate record."""
    closed = _closed_by(result)
    return [_closed_text(closed)] if closed else []


def _shift_failure(row: Row) -> str:
    if row.shift_h is None:
        return f'; {_closed_text(row.shift_closed)}' if row.shift_closed else ''
    return f'; {_shift_text(row)} is over {CAP_SHIFT_LIMIT_H:g} h'


def cap_warning(result: Result, cap: float) -> str | None:
    if cap >= EXCLUDED_CAP_MINUTES:
        return None
    return result.row(cap).hit_warning


def format_cap(result: Result, cap: float) -> str:
    """The row of the submission's own cap, printed also when it is not a candidate."""
    row = result.row(cap)
    if not row.measurable:
        return f'submission cap {cap:g} min: not measurable, the runs were taken at {result.measured_cap_minutes:g} min'
    shift = ''
    if row.shift_h is not None:
        shift = f', {_shift_text(row)}'
    elif row.shift_closed:
        shift = f', {_closed_text(row.shift_closed)}'
    return (f'submission cap {cap:g} min: projection {row.projection_h:.2f} h, hit share {row.hit_share:.2f}, '
            f'worst case {row.worst_h:.2f} h (mean t {row.mean_t:.1f} s, sd t {row.sd_t:.1f} s), '
            f'{_paired_text(row)}{shift}, {"eligible by " + row.eligible_by if row.eligible else "not eligible"}')


def _counts(counts: dict[str, int]) -> str:
    return ', '.join(f'{name} {n}' for name, n in counts.items())


def _verdict(row: Row) -> str:
    if row.eligible:
        rules = [] if row.failed else ['projection']
        if row.paired_ok:
            rules.append(f'paired bound against {row.paired_ref}, {row.paired_by} sets it: {_both(row)}')
        passed = ', '.join(rules)
        if row.shift_ok:
            # The paired rule holds commas of its own, so a semicolon sets the next rule off from its figures.
            passed += ('; ' if row.paired_ok else ', ' if passed else '') + _shift_text(row)
        return f'eligible ({passed})'
    return 'failed: ' + ', '.join(row.failed) + _paired_failure(row) + _shift_failure(row)


def _unavailable_lines(rows: list[Row]) -> list[str]:
    caps: dict[tuple[str, str], list[float]] = {}
    for r in rows:
        for key in r.paired_unavailable:
            caps.setdefault(key, []).append(r.cap)
    return [f'paired bound against {ref} not available at {", ".join(f"{c:g}" for c in at)} min: {why}'
            for (ref, why), at in caps.items()]


def format_table(result: Result) -> str:
    sources: Counter = Counter()
    for run in result.runs:
        sources.update(run.sources)
    lines = [
        f'timing: {len(result.agent_s)} tasks in {len(result.runs)} run{"s" if len(result.runs) > 1 else ""}, '
        f'measured at {result.measured_cap_minutes:g} min, startup {result.startup_s / 60:.1f} min '
        f'({result.startup_source}), hidden factor {result.hidden_factor:g}, {result.hidden_tasks} hidden tasks',
        f'agent_s sources: {_counts(dict(sorted(sources.items())))}; {result.uncertain_rows} counted at full '
        f'duration ({", ".join(UNCERTAIN_SOURCES)})',
    ]
    for run in result.runs:
        sha = f'submission {run.submission_sha256[:8]}' if run.submission_sha256 else 'submission sha256 missing'
        lines.append(f'run {run.label}: {run.tasks} tasks, model {run.model or "unknown"}, cap {run.cap:g} min '
                     f'({run.cap_source}), startup {run.startup_s:.1f} s ({run.startup_source}), '
                     f'agent_s {_counts(run.sources)}, {sha}')
    lines += [f'note: {note}' for note in result.notes]
    lines.append(f'time outside the agent loop: {"; ".join(result.setup_sources)}')
    if result.recorded_means:
        means = ', '.join(f'mean {key} {mean:.1f} s over {n} task{"s" if n > 1 else ""}'
                          for key, (mean, n) in result.recorded_means.items())
        lines.append(f'information only, not used: {means}')
    lines.append(f'overshoot past the measured cap: {result.overshoot_s:.1f} s')
    if result.no_agent_ids:
        lines.append(f'tasks whose agent loop never started (whole duration counted): {", ".join(result.no_agent_ids)}')
    lines.append(f'{"cap":>6} {"mean t":>8} {"sd t":>8} {"proj h":>8} {"hit":>6} {"worst h":>8} {"paired h":>8}  '
                 'verdict')
    for r in result.rows:
        if not r.measurable:
            lines.append(f'{r.cap:>6g} {"":>8} {"":>8} {"":>8} {"":>6} {"":>8} {"":>8}  not measurable')
            continue
        verdict = _verdict(r)
        paired = 'n/a' if r.paired_h is None else f'{r.paired_h:.2f}'
        if r.hit_warning:
            verdict += f'; warning: {r.hit_warning}'
        lines.append(f'{r.cap:>6g} {r.mean_t:>8.1f} {r.sd_t:>8.1f} {r.projection_h:>8.2f} '
                     f'{r.hit_share:>6.2f} {r.worst_h:>8.2f} {paired:>8}  {verdict}')
    measurable = [r for r in result.rows if r.measurable]
    lines += _unavailable_lines(measurable)
    if any(r.hit_warning for r in measurable):
        under = min((r.cap for r in measurable if not r.hit_warning), default=None)
        lines.append(f'hit share falls under {HIT_SHARE_LIMIT:.2f} first at {under:g} min' if under is not None else
                     f'hit share stays at {HIT_SHARE_LIMIT:.2f} or more at every measurable candidate')
    lines.append(f'chosen cap: {result.chosen:g} min' if result.chosen is not None else 'no candidate cap is eligible')
    return '\n'.join(lines)
