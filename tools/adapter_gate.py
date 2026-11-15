"""Readers of the adapter track's gates, applied to a pulled kernel run.

  adapter_gate.py g0 RUN_OUTPUT_DIR [--probe-only] [--largest-prompt N] [--json OUT]

g0 applies the rule of gate G0 (candidates/adapter-probe.notes.md, with its two amendments) to
results/probe/adapter_probe.json, results/probe/vllm_server_facts.json and results/llm_calls.json of the
entry that names the adapter. Each rule reads pass, rerun or stop, and a rerun names the rerun to make.
--probe-only reads a run that stopped after the probe: it has no task calls, so the routing rule is left out.
A run whose run_meta.json says probe_only: true is read so without the flag; the flag is refused for a run
whose run_meta.json does not say it.
Exit code 0 for pass, 2 for rerun or a reading by hand (also when the probe wrote no report), 3 for stop,
1 for a call the reader refuses or a file it cannot read.

  adapter_gate.py g1 SUMMARY_JSON --ref gemma [--scale-budget 53] (--sound-tasks N | --sound-list FILE) [--json OUT]

g1 applies the rule of gate G1 with amendments A1, A2 and A4 to the summary.json that
tools/kaggle_teacher.py summarize writes. A teacher passes when it verifies at least 5 tasks more than the
reference (6 when two teachers are read against one reference), counted over the tasks both arms ran, returns
thought text in at least 90 percent of the calls of its verified sessions, and its sessions that pass every filter
of A1, projected to the sound pool and the scale budget, number at least 400. The reference must return thought
text as often, or no teacher is read. --sound-list also holds the projection to 16 sessions per repository, with
the repositories of data/train/pool.jsonl.
No reading is given, and the exit code is 1, when the summary lacks its token budget B, when the install worked for
fewer than 75 percent of the tasks asked, when an arm ran fewer than 90 percent of the tasks asked or has a session
the budget guard skipped, or when more than 10 percent of an arm's calls were priced by fallback. Otherwise exit
code 0 when a teacher passes, 3 when none does. A task whose install failed (sweep arm deps) ran in no arm: it is
left out of the pairing and of the tasks asked and ran.

  adapter_gate.py g3 RUN_OUTPUT_DIR --off OFF_OUTPUT_DIR --peft CANARY_PEFT_JSON --training SUMMARY_JSON [--retried]

g3 applies the third check of gate G3 with amendment A7 to the entry `on` of a canary session (pushed with
kaggle_eval.py run --canary), its entry `off`, the output of train_lora.py canary on the training machine and the
summary.json of the training run. Rows: agreement (the served adapter-minus-base shift of the first position
agrees with PEFT's within 3 times the noise on at least 4 of 5 prompts, and both sides saw the same number of prompt
tokens), heldout (adapter loss at most 0.95 of the base's), the G0 rows effect (row 4), stable (row 6) and routing
(row 9) for the trained file, and against `off`: thought share not more than 10 points lower, no tool call written
as plain text, no session repeating one command more than 10 times, output tokens per call at most 1.2 times.
Exit code 0 when every row passes; 2 for the one retry G3 allows, with lora_alpha halved by train_lora.py rescale;
3 for stop (any failure after --retried, and a held-out loss that did not fall, which halving cannot change); 1 when
a file is missing, the probe has no canary to read, either side is not 5 prompts with one named first_request, the
served tokenizer is not the one train_render.py encodes with, or the two sides name another r or lora_alpha (after
a rescale, train_lora.py canary runs again on the rescaled adapter).

  adapter_gate.py g4 --base RUN_DIR --adapter RUN_DIR --entered-cap-min C --stream-factor F --startup-base S
                     --startup-adapter S [--draw2-base RUN_DIR --draw2-adapter RUN_DIR --draw2-stream-factor F
                     --draw2-startup-base S --draw2-startup-adapter S] [--free-quota-hours Q] [--json OUT]

g4 applies gate G4 to the two arms of a paired session (output directories of tools/kaggle_eval.py pull). The base
is read by replay (tools/frontier.py) at C_b = C / F at its own call limit; the adapter at the largest cap C_a not
above C_b, on a grid of 0.05 minutes down to 1 minute, at which its replayed mean task seconds plus
(startup_adapter - startup_base) / 120 is not above the base's at C_b. No such cap reads as b - c of 0 or less. b
counts the tasks only the adapter keeps at C_a, c those only the base keeps at C_b. The row of the first-draw table
is printed, and with the five --draw2 arguments both draws and the row of the both-draws table as amended on
2026-11-15: a sum of 3 or more with no draw below 1 that is not a step candidate is a small gain, so draws of 6 and
1 read small gain like 5 and 1, and a draw of 0 or less reads no gain shown whatever the sum. No reading,
and exit code 1, when the arms do not hold the same task ids, ran at another call limit or turn cap, a replay does
not reproduce its run (frontier.self_check), an arm is not healthy by tools/report.py, or C / F is above the cap an
arm ran at. Exit codes, one per reading: 0 second draw, 8 second draw only if 7 quota-hours are free
(--free-quota-hours not given; not 2, which argparse gives a usage error), 3 stop for good, 4 stop (b - c of 1 to 3
and fewer than 7 quota-hours free), 5 step candidate, 6 small gain, 7 no gain shown; with a second draw the code is
that of the both-draws row.

  adapter_gate.py g4e --base RUN_DIR --adapter RUN_DIR [--json OUT]

g4e applies G4-E of the bonus plan to the runs as they ran (no replay): b - c of 3 or more on the resolved task ids;
empty patches (report.py no_edit) at most the base's plus 2; schema-rejected calls at most 1.5 times the base's;
mean agent seconds (report.py agent_s, over the tasks where both arms have it) at most 1.3 times the base's. A
schema-rejected call is one the harness answered before any tool ran because it does not fit the declared tools:
report.py's unknown_tool_calls plus its tool_errors labelled 'missing argument'. Against a base of 0 the limit is 0,
so one such call reads out. Exit code 0 for enter, 3 for out, 1 for the refusals of g4 on task ids and health, or a
counter report.py could not decide for some task.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

# Thresholds of the G0 table: noise floor, rows 3 to 5 (effect), row 6 (stability), row 7 (speed), row 8.
NOISE_FLOOR = 0.05
NO_EFFECT_RATIO = 1.5
EFFECT_RATIO = 4.0
EFFECT_MIN = 0.5
UNSTABLE_RATIO = 3.0
SLOW_STOP = 1.35
SLOW_WARN = 1.15
LARGEST_PROMPT = 20258
# Second amendment: a prompt whose first token differs or whose top lists share fewer than this many
# candidates has moved, and this many moved prompts read as a probe that is too strong.
MOVED_SHARED = 5
MOVED_PROMPTS = 3
# First amendment: output tokens per second of the base config on a server without an adapter, by
# concurrency (31b-v3-dev40 and 31b-v3cap40-fresh-smoke3, output_tokens_per_s_total of tools/report.py).
REFERENCE_TPS = {1: 33.71, 3: 26.09}
# Below this the paired runs of Phase 4 drop to concurrency 2 or 1; it stops nothing.
KV_FOR_THREE = 48000
NO_ADAPTER = ('no adapter is listed by /v1/models; read results/probe/vllm_server.log: a format error of ours is '
              'fixed once and rerun with --probe-only (row 2), a second failure stops')
READINGS = ('pass', 'rerun', 'stop')
EXIT_CODES = {'pass': 0, 'rerun': 2, 'stop': 3}
# G1 with amendments A1 and A4: margin of one teacher (two teachers ask one more), thought share, projected
# sessions, the scale budget in dollars, sessions per task at scale and per repository after selection.
MARGIN_MIN = 5
REASONING_MIN = 0.90
YIELD_MIN = 400
# The 56 dollars of Phase 2 less the router's 5.5 percent fee on credit purchases, which A4 counts in the total.
SCALE_BUDGET = 53.0
RAN_MIN = 0.90
# The margins were set for 40 tasks; 30 of 40 is the floor at which they still mean something.
INSTALLED_MIN = 0.75
FALLBACK_MAX = 0.10
SCALE_SAMPLES = 2
REPO_CAP = 16
POOL = Path(__file__).resolve().parent.parent / 'data' / 'train' / 'pool.jsonl'
# G3 check 3 with A7: agreement within AGREE_RATIO times the noise on AGREE_MIN prompts, the held-out gain, and
# against entry off the thought share drop, the repeats of one command and the output tokens per call.
AGREE_RATIO = 3.0
AGREE_MIN = 4
HELDOUT_GAIN = 0.05
THOUGHT_DROP = 0.10
REPEAT_MAX = 10
TOKENS_RATIO = 1.2
# The served call form is call:NAME{; a bare 'call:' would also match words such as 'recall:'.
PLAIN_CALL = re.compile(r'<\|tool_call>|call:\w+\{')
# A7: the four probe prompts and one saved first request.
CANARY_SIZE = 5
FIRST_REQUEST = 'first_request'
ADAPTER_SETTINGS = ('r', 'lora_alpha')
G3_READINGS = ('pass', 'retry', 'stop')
G3_EXIT_CODES = {'pass': 0, 'retry': 2, 'stop': 3}
# G4: the start-up difference is spread over the tasks of one scorer run; C_a is searched on this grid down to the
# floor; the first-draw row of b - c of 1 to 3 needs this many free quota-hours for a second draw.
STARTUP_TASKS = 120
CAP_STEP = 0.05
CAP_FLOOR = 1.0
SECOND_DRAW_QUOTA = 7.0
SECOND_DRAW, IF_QUOTA = 'second draw', 'second draw if 7 quota-hours are free'
STOP_FOR_GOOD, STOP = 'stop for good', 'stop'
STEP, SMALL, NO_GAIN = 'step candidate', 'small gain', 'no gain shown'
G4_EXIT_CODES = {SECOND_DRAW: 0, IF_QUOTA: 8, STOP_FOR_GOOD: 3, STOP: 4, STEP: 5, SMALL: 6, NO_GAIN: 7}
G4_ACTIONS = {
    SECOND_DRAW: 'second draw E2 (same arms, new session)',
    IF_QUOTA: "second draw E2 only if 7 quota-hours are free after the config track's reserved runs; otherwise stop",
    STOP: "stop: fewer than 7 quota-hours are free after the config track's reserved runs",
    STOP_FOR_GOOD: 'stop for good',
    STEP: 'time gate, exact-zip run, entries; run 2 may be funded',
    SMALL: 'no more money; eligible for a slot through the six gates on a day without another new gated candidate',
    NO_GAIN: 'stop for good',
}
# G4-E of the bonus plan.
G4E_MARGIN = 3
G4E_EMPTY_EXTRA = 2
G4E_SCHEMA_RATIO = 1.5
G4E_SECONDS_RATIO = 1.3
G4E_EXIT_CODES = {'enter': 0, 'out': 3}


def row(rule: str, reading: str, detail: str) -> dict:
    return {'rule': rule, 'reading': reading, 'detail': detail}


def noise_of(prompt_row: dict) -> float:
    return max(prompt_row['noise_base'], NOISE_FLOOR)


def moved(cell: dict) -> bool:
    # A top list shorter than MOVED_SHARED cannot share that many, so the bar is the shorter list then.
    return not cell.get('same_first', True) or cell.get('shared_first', MOVED_SHARED) < min(
        MOVED_SHARED, cell.get('listed_first', MOVED_SHARED))


def canary_counts(canary: list, adapter: str) -> dict:
    """How many canary prompts read applied, silent, unstable and moved for one adapter."""
    counts = dict.fromkeys(('applied', 'silent', 'unstable', 'moved'), 0)
    for prompt_row in canary:
        cell, noise = prompt_row['adapters'][adapter], noise_of(prompt_row)
        is_moved = moved(cell)
        counts['moved'] += is_moved
        counts['applied'] += is_moved or (cell['effect'] > EFFECT_MIN and cell['effect'] > EFFECT_RATIO * noise)
        counts['silent'] += not is_moved and cell['effect'] <= NO_EFFECT_RATIO * noise
        counts['unstable'] += cell['noise_adapter'] > UNSTABLE_RATIO * noise
    return {'prompts': len(canary), **counts}


def effect_row(counts: dict) -> dict:
    n, applied = counts['prompts'], counts['applied']
    if n == 0:
        return row('effect', 'rerun', 'the probe has no canary rows; rerun with --probe-only')
    if counts['moved'] >= MOVED_PROMPTS:
        return row('effect', 'rerun', f'probe too strong: {counts["moved"]} of {n} prompts moved (first token '
                                      f'differs or fewer than {MOVED_SHARED} shared candidates), which is no '
                                      'silent no-op; rerun with --alpha 4')
    if applied >= n - 1:
        return row('effect', 'pass', f'applied on {applied} of {n} prompts (row 4)')
    if counts['silent'] == n:
        return row('effect', 'rerun', f'silent no-op: effect at most {NO_EFFECT_RATIO} times the noise on all {n} '
                                      'prompts (row 3); one rerun with --alpha 64; still no effect: stop')
    return row('effect', 'rerun', f'probe too weak: applied on {applied} of {n} prompts (row 5); '
                                  'one rerun with --alpha 64')


def stable_row(counts: dict) -> dict:
    n, unstable = counts['prompts'], counts['unstable']
    if unstable >= 3:
        return row('stable', 'rerun', f'unstable: adapter noise above {UNSTABLE_RATIO} times the noise on {unstable} '
                                      f'of {n} prompts (row 6); one rerun with --rank 8 --alpha 8, still unstable: stop')
    return row('stable', 'pass', f'adapter noise above {UNSTABLE_RATIO} times the noise on {unstable} of {n} prompts')


def speed_row(speed: dict, base: str, adapter: str, entry: dict | None) -> dict:
    try:
        b, a = speed[base], speed[adapter]
        decode = b['decode_tps'] / a['decode_tps']
        slowdowns = {'decode on the adapter server': decode,
                     'prefill on the adapter server': a['prefill_s'] / b['prefill_s']}
    except (KeyError, TypeError, ZeroDivisionError):
        return row('speed', 'rerun', f'no speed figures for {base} and {adapter}; rerun with --probe-only')
    reference = REFERENCE_TPS.get((entry or {}).get('concurrency'))
    if reference and (entry or {}).get('tokens_per_s'):
        # First amendment: decode is judged against the base on a server without an adapter only. Prefill has
        # no such reference, so the on-server prefill ratio still decides.
        key = (f'adapter entry against the base on a server without an adapter '
               f'({reference} at concurrency {entry["concurrency"]})')
        del slowdowns['decode on the adapter server']
        slowdowns = {key: reference / entry['tokens_per_s'], **slowdowns}
        note = (f'; decode on the adapter server {decode:.2f} is shown only, the entry decides decode; prefill is '
                'read on the adapter server because there is no prefill reference')
    else:
        note = ('; no adapter entry calls at concurrency 1 or 3 were read, so this compares on the adapter '
                'server only')
    worst = max(slowdowns.values())
    figures = ', '.join(f'{k} {v:.2f}' for k, v in slowdowns.items())
    if worst > SLOW_STOP:
        return row('speed', 'stop', f'slower than {SLOW_STOP} times the base: {figures}{note} (row 7); '
                                    'stop, unless a rerun with --rank 8 --alpha 8 is under 1.35')
    if worst > SLOW_WARN:
        return row('speed', 'pass', f'slowdown {worst:.2f}, between {SLOW_WARN} and {SLOW_STOP}: the cap and the '
                                    f'token budget B are sized with it; {figures}{note}')
    return row('speed', 'pass', f'slowdown {worst:.2f}: {figures}{note}')


def kv_row(kv: int | None, largest_prompt: int) -> dict:
    if kv is None:
        return row('kv cache', 'rerun', 'no GPU KV cache size line was found; read it from '
                                        'results/probe/vllm_server.log by hand, then apply row 8')
    if kv < largest_prompt:
        return row('kv cache', 'stop', f'{kv} tokens, below the largest prompt of {largest_prompt} (row 8)')
    note = (f'; below {KV_FOR_THREE}, the paired runs of Phase 4 use concurrency 2 or 1 and are re-costed first'
            if kv < KV_FOR_THREE else '')
    return row('kv cache', 'pass', f'{kv} tokens, at least the largest prompt of {largest_prompt}{note}')


def routing_row(call_models: list, adapters: list) -> dict:
    if not call_models:
        return row('routing', 'stop', 'no call of the adapter entry was recorded (row 9)')
    names = [m.removeprefix('openai/') if isinstance(m, str) else m for m in call_models]
    other = sorted({str(m) for m in names if m not in adapters})
    if other:
        wrong = sum(1 for m in names if m not in adapters)
        return row('routing', 'stop', f'{wrong} of {len(names)} calls went to another model: {", ".join(other[:3])} '
                                      '(row 9)')
    return row('routing', 'pass', f'all {len(names)} calls carry {", ".join(sorted(set(names)))}')


def g0_rows(probe: dict, facts: dict, call_models: list | None, largest_prompt: int = LARGEST_PROMPT,
            entry: dict | None = None) -> list[dict]:
    """The rows of G0; call_models None leaves out routing, entry is the adapter entry's speed if read."""
    adapters = probe.get('adapters') or []
    kv = kv_row(facts.get('kv_cache_tokens'), largest_prompt)
    if not adapters:
        rows = [row(rule, 'rerun', NO_ADAPTER) for rule in ('effect', 'stable', 'speed')] + [kv]
        return rows if call_models is None else rows + [row('routing', 'rerun', NO_ADAPTER)]
    adapter = adapters[0]
    counts = canary_counts(probe.get('canary') or [], adapter)
    rows = [effect_row(counts), stable_row(counts), speed_row(probe.get('speed') or {}, probe['base'], adapter, entry),
            kv]
    return rows if call_models is None else rows + [routing_row(call_models, adapters)]


def verdict(rows: list[dict]) -> str:
    return max((r['reading'] for r in rows), key=READINGS.index, default='pass')


def entry_speed(calls: list, concurrency: int | None) -> dict:
    """Output tokens per second of an entry's agent calls by totals, as tools/report.py's run_speed computes it."""
    used = [c for c in calls if c.get('kind') != 'compaction' and c.get('latency_s') and c.get('completion_tokens')]
    tps = round(sum(c['completion_tokens'] for c in used) / sum(c['latency_s'] for c in used), 2) if used else None
    return {'concurrency': concurrency, 'tokens_per_s': tps, 'calls': len(used)}


def read_json(path: Path, missing: str):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise SystemExit(f'{path}: {missing} ({e})')


def prompt_rows(probe: dict) -> list[dict]:
    adapters = probe.get('adapters') or []
    out = []
    for prompt_row in probe.get('canary') or []:
        cell = prompt_row['adapters'].get(adapters[0], {}) if adapters else {}
        out.append({'prompt': prompt_row['prompt'], 'effect': cell.get('effect'), 'noise_base': prompt_row['noise_base'],
                    'noise_adapter': cell.get('noise_adapter'), 'same_first': cell.get('same_first'),
                    'shared_first': cell.get('shared_first'), 'moved': moved(cell) if cell else None})
    return out


def cmd_g0(args: argparse.Namespace) -> int:
    results = Path(args.run_dir) / 'results'
    meta_path = results / 'run_meta.json'
    meta = read_json(meta_path, 'unreadable') if meta_path.exists() else None
    probe_only = args.probe_only
    if meta is not None:
        marked = meta.get('probe_only') is True
        if probe_only and not marked:
            raise SystemExit(f'{meta_path}: this run is not probe-only (no probe_only: true); '
                             'read it without --probe-only')
        if marked and not probe_only:
            # Every rerun of the table is probe-only; reading its empty call list would stop the route.
            print(f'{meta_path} says probe_only: true, so the run is read as probe-only')
        probe_only = marked
    probe_path = results / 'probe' / 'adapter_probe.json'
    if not probe_path.exists():
        detail = (f'the probe wrote no report ({probe_path} is missing); read the server start in '
                  'results/probe/vllm_server.log and the kernel log by hand (rows 1 and 2)')
        print(f'G0: rerun: {detail}')
        if args.json:
            Path(args.json).write_text(json.dumps({'verdict': 'rerun', 'rows': [row('probe', 'rerun', detail)]},
                                                  indent=1) + '\n')
        return EXIT_CODES['rerun']
    probe = read_json(probe_path, 'unreadable')
    facts_path = results / 'probe' / 'vllm_server_facts.json'
    facts = read_json(facts_path, 'unreadable') if facts_path.exists() else {}
    call_models, entry = None, None
    if not probe_only:
        calls = read_json(results / 'llm_calls.json', 'no llm_calls.json; pass --probe-only for a probe-only run')
        agent = [c for c in calls if c.get('kind') != 'compaction']
        # The compaction summarizer is the harness's own call, not the agent's, so routing reads agent calls.
        call_models = [c.get('model') for c in agent]
        concurrency = ((meta or {}).get('run_cfg') or {}).get('concurrency')
        entry = entry_speed(calls, int(concurrency) if concurrency is not None else None)
        print(f'agent calls {len(agent)}, compaction calls {len(calls) - len(agent)} to '
              f'{", ".join(sorted({str(c.get("model")) for c in calls if c.get("kind") == "compaction"})) or "none"}; '
              f'entry speed {entry}')
    rows = g0_rows(probe, facts, call_models, args.largest_prompt, entry)
    result = verdict(rows)
    for r in rows:
        print(f'{r["rule"]:9s} {r["reading"]:6s} {r["detail"]}')
    print('\nprompt  effect  noise_base  noise_adapter  same_first  shared_first  moved')
    prompts = prompt_rows(probe)
    for i, p in enumerate(prompts, 1):
        print(f'{i:6d}  {p["effect"]!s:6s}  {p["noise_base"]!s:10s}  {p["noise_adapter"]!s:13s}  '
              f'{p["same_first"]!s:10s}  {p["shared_first"]!s:12s}  {p["moved"]}')
    print(f'\nG0: {result}')
    if args.json:
        Path(args.json).write_text(json.dumps({'verdict': result, 'rows': rows, 'prompts': prompts,
                                               'entry': entry, 'facts': facts}, indent=1) + '\n')
    return EXIT_CODES[result]


def margin_min(teachers: int) -> int:
    # A4: two teachers read against one reference give two chances to pass by luck.
    return MARGIN_MIN + 1 if teachers >= 2 else MARGIN_MIN


def g1_projection(arm: dict, scale_budget: float, sound_tasks: int, samples: int,
                  repo_tasks: dict[str, int] | None = None) -> int:
    """Sessions passing every filter of A1 at scale: the sessions the budget buys on the sound pool, times the
    arm's share of such sessions, and at most REPO_CAP of them per repository when the repositories are known."""
    sessions = arm.get('sessions') or 0
    if not sessions:
        return 0
    if repo_tasks is not None:
        sound_tasks = sum(repo_tasks.values())
    ceiling = samples * sound_tasks
    per_session = arm['cost_usd'] / sessions
    bought = min(scale_budget / per_session, ceiling) if per_session > 0 else ceiling
    share = len(arm['kept']) / sessions
    if repo_tasks is None:
        return int(bought * share)
    fill = bought / ceiling if ceiling else 0.0
    return int(sum(min(REPO_CAP, samples * n * fill * share) for n in repo_tasks.values()))


def g1_rows(arms: dict, ref: str, scale_budget: float, sound_tasks: int, samples: int = SCALE_SAMPLES,
            repo_tasks: dict[str, int] | None = None) -> list[dict]:
    """One row per teacher: b, c and the margin against the reference, the thought share, the projection."""
    if ref not in arms:
        raise ValueError(f'reference arm {ref!r} is not in the summary, which has {", ".join(arms)}')
    reference = arms[ref]
    ref_share = reference.get('reasoning_share') or 0.0
    need = margin_min(len(arms) - 1)
    rows = []
    for name, arm in arms.items():
        if name == ref:
            continue
        # Paired over the tasks both arms ran, so a task one arm never ran is no gain for the other; a task whose
        # install failed ran in no arm.
        paired = (set(arm['ran_tasks']) & set(reference['ran_tasks'])) - install_failed(arms)
        mine, theirs = set(arm['verified']) & paired, set(reference['verified']) & paired
        b, c = len(mine - theirs), len(theirs - mine)
        share = arm.get('reasoning_share') or 0.0
        sessions = arm.get('sessions') or 0
        projected = g1_projection(arm, scale_budget, sound_tasks, samples, repo_tasks)
        reasons = []
        if ref_share < REASONING_MIN:
            reasons.append(f'the reference {ref} returned thought text in {ref_share:.0%} of its calls, below '
                           f'{REASONING_MIN:.0%}, so no teacher is read against it (A2)')
        if b - c < need:
            reasons.append(f'margin {b - c} (b {b}, c {c}) is below {need}')
        if share < REASONING_MIN:
            reasons.append(f'thought text in {share:.0%} of the calls of verified sessions, below {REASONING_MIN:.0%}')
        if projected < YIELD_MIN:
            reasons.append(f'projected {projected} sessions that pass every filter, below {YIELD_MIN}')
        rows.append({'arm': name, 'paired': len(paired), 'b': b, 'c': c, 'margin': b - c, 'margin_min': need,
                     'verified': len(arm['verified']),
                     'reasoning_share': share, 'sessions': sessions, 'kept': len(arm['kept']),
                     'dollars_per_session': arm['cost_usd'] / sessions if sessions else None,
                     'projected': projected, 'reading': 'stop' if reasons else 'pass',
                     'detail': '; '.join(reasons) if reasons else
                     f'margin {b - c} of at least {need}, thought share {share:.0%}, projected {projected}'})
    return rows


def g1_choice(rows: list[dict]) -> str | None:
    """The passing teacher with the largest margin, the cheaper one on a tie; None when none passes."""
    passing = [r for r in rows if r['reading'] == 'pass']
    if not passing:
        return None
    return max(passing, key=lambda r: (r['margin'], -(r['dollars_per_session'] or 0.0)))['arm']


def sound_repositories(sound_list: Path, pool: Path) -> dict[str, int]:
    ids = [line.strip() for line in sound_list.read_text().splitlines() if line.strip()]
    repos = {row['instance_id']: row['repo'] for row in map(json.loads, pool.read_text().splitlines()) if row}
    missing = [i for i in ids if i not in repos]
    if missing:
        raise SystemExit(f'{sound_list}: task ids not in {pool}: {", ".join(missing[:5])}')
    counts: dict[str, int] = {}
    for i in ids:
        counts[repos[i]] = counts.get(repos[i], 0) + 1
    return counts


def install_failed(arms: dict) -> set[str]:
    """The tasks whose install failed in sweep arm deps; the install is per task and shared by the arms."""
    return {t for arm in arms.values() for t in arm.get('install_failed_tasks') or ()}


def g1_problems(summary: dict) -> list[str]:
    """Why a summary gives no G1 reading: no token budget, an install that worked for under 75 percent of the
    tasks asked, an arm that ran too few of the tasks whose install worked or has sessions the budget guard skipped,
    an arm whose dollars rest on fallback prices."""
    problems = [] if summary.get('token_budget') is not None else [
        'the summary has no token budget B; rerun kaggle_teacher.py summarize --token-budget B']
    failed = install_failed(summary['arms'])
    asked = max((arm['tasks_asked'] for arm in summary['arms'].values()), default=0)
    if failed and asked - len(failed) < INSTALLED_MIN * asked:
        problems.append(f'the install worked for {asked - len(failed)} of {asked} tasks asked, below '
                        f'{INSTALLED_MIN:.0%}')
    for name, arm in summary['arms'].items():
        asked, ran = arm['tasks_asked'] - len(failed), len(set(arm['ran_tasks']) - failed)
        if ran < RAN_MIN * asked:
            problems.append(f'{name} ran {ran} of {asked} tasks{" whose install worked" if failed else ""}, below '
                            f'{RAN_MIN:.0%}')
        if arm['skipped_sessions']:
            problems.append(f'{name} has {arm["skipped_sessions"]} skipped sessions')
        if arm['cost_fallback_calls'] > FALLBACK_MAX * arm['calls']:
            problems.append(f'{name} priced {arm["cost_fallback_calls"]} of {arm["calls"]} calls by fallback, above '
                            f'{FALLBACK_MAX:.0%}')
    return problems


def cmd_g1(args: argparse.Namespace) -> int:
    summary = read_json(Path(args.summary), 'unreadable')
    repo_tasks = sound_repositories(Path(args.sound_list), Path(args.pool)) if args.sound_list else None
    sound_tasks = sum(repo_tasks.values()) if repo_tasks is not None else args.sound_tasks
    try:
        print(f'token budget B {summary.get("token_budget")}')
        for name, arm in summary['arms'].items():
            print(f'{name}: asked {arm["tasks_asked"]}, ran {len(arm["ran_tasks"])}, skipped '
                  f'{arm["skipped_sessions"]}, failed {arm["failed_sessions"]}, transient model errors '
                  f'{arm["transient_model_errors"]}; {arm["cost_fallback_calls"]} of {arm["calls"]} calls priced by '
                  f'fallback; {arm.get("install_skipped", 0)} sessions skipped for a failed install '
                  f'({len(arm.get("install_failed_tasks") or ())} tasks)')
        problems = g1_problems(summary)
        if problems:
            print('no G1 reading: ' + '; '.join(problems))
            return 1
        rows = g1_rows(summary['arms'], args.ref, args.scale_budget, sound_tasks, args.samples, repo_tasks)
    except (KeyError, TypeError, ValueError) as e:
        raise SystemExit(f'{args.summary}: {e!r}')
    print(f'reference {args.ref}: {len(summary["arms"][args.ref]["verified"])} verified, thought share '
          f'{summary["arms"][args.ref].get("reasoning_share")}; {sound_tasks} sound tasks, scale budget '
          f'{args.scale_budget:g} dollars, {args.samples} samples per task')
    print('arm        paired   b   c  margin  share  $/session  kept/sessions  projected  reading')
    for r in rows:
        cost = f'{r["dollars_per_session"]:.4f}' if r['dollars_per_session'] is not None else '-'
        print(f'{r["arm"]:10s} {r["paired"]:6d} {r["b"]:3d} {r["c"]:3d}  {r["margin"]:4d}    '
              f'{r["reasoning_share"]:.2f}  {cost:>9s}  {r["kept"]:>5d}/{r["sessions"]:<7d}  {r["projected"]:9d}  {r["reading"]}')
        print(f'           {r["detail"]}')
    choice = g1_choice(rows)
    print(f'\nG1: {choice or "stop"}')
    if args.json:
        Path(args.json).write_text(json.dumps({'choice': choice, 'rows': rows}, indent=1) + '\n')
    return EXIT_CODES['pass'] if choice else EXIT_CODES['stop']


def int_keys(table: dict) -> dict[int, float]:
    # JSON writes the token ids of a table as strings.
    return {int(t): lp for t, lp in table.items()}


def shift(base: dict, adapter: dict) -> dict[int, float]:
    """Adapter minus base log-probability over the tokens both tables list."""
    base, adapter = int_keys(base), int_keys(adapter)
    return {t: round(adapter[t] - base[t], 6) for t in base.keys() & adapter.keys()}


def agreement_row(peft: dict, served: dict, noise: float) -> dict:
    """PEFT's shift against the served shift of one prompt: the largest difference over the tokens both list passes
    at most AGREE_RATIO times the noise; no shared token is no agreement."""
    peft, served = int_keys(peft), int_keys(served)
    shared = peft.keys() & served.keys()
    difference = round(max(abs(peft[t] - served[t]) for t in shared), 4) if shared else None
    limit = round(AGREE_RATIO * noise, 4)
    return {'shared': len(shared), 'difference': difference, 'limit': limit,
            'pass': difference is not None and difference <= limit}


def peft_shift(row: dict) -> dict[int, float]:
    return shift(dict(zip(row['base']['ids'], row['base']['logprobs'])),
                 dict(zip(row['adapter']['ids'], row['adapter']['logprobs'])))


def canary_shape_problem(side: str, names: list) -> str | None:
    if len(names) != CANARY_SIZE or names.count(FIRST_REQUEST) != 1:
        return (f'the {side} canary has {len(names)} prompts named {names}; a canary is {CANARY_SIZE} prompts, one of '
                f'them {FIRST_REQUEST} (A7)')
    return None


def served_tokenizer_sha256() -> str:
    # Imported here, because train_render loads transformers and only g3 needs the constant.
    from train_render import TOKENIZER_SHA256
    return TOKENIZER_SHA256


def check_canary_sides(peft_canary: list[dict], probe: dict) -> None:
    """Raise ValueError unless both sides are a canary of A7 for the same adapter and the same tokenizer: then a
    difference in the agreement row is the server's, not a mismatch of the inputs."""
    if not probe.get('adapters'):
        raise ValueError('the probe lists no adapter')
    names = probe.get('canary_names')
    for side, side_names in (('PEFT', [row.get('name') for row in peft_canary]), ('served', names)):
        problem = canary_shape_problem(side, side_names if isinstance(side_names, list) else [])
        if problem:
            raise ValueError(problem)
    expected = served_tokenizer_sha256()
    if probe.get('tokenizer_sha256') != expected:
        raise ValueError(f'the served tokenizer.json has sha256 {probe.get("tokenizer_sha256")}, the canary prompts '
                         f'were encoded with {expected}; rerun train_render.py prompts with the served tokenizer')
    adapter = probe['adapters'][0]
    served = {k: (probe.get('adapter_settings') or {}).get(adapter, {}).get(k) for k in ADAPTER_SETTINGS}
    found = {k: {row.get(k) for row in peft_canary} for k in ADAPTER_SETTINGS}
    peft = {k: next(iter(v)) if len(v) == 1 else None for k, v in found.items()}
    if None in served.values() or None in peft.values() or served != peft:
        raise ValueError(f'the PEFT canary measured r {peft["r"]} lora_alpha {peft["lora_alpha"]}, the server '
                         f'served {adapter} with r {served["r"]} lora_alpha {served["lora_alpha"]}; both sides must '
                         'name the same adapter (after a rescale, run train_lora.py canary again on it)')


def prompt_agreements(peft_canary: list[dict], probe: dict) -> list[dict]:
    """agreement_row of each canary prompt, the served base against itself as the noise; a prompt the server failed
    or saw with another token count than PEFT does not agree."""
    requests = probe.get('canary_requests')
    if not requests:
        raise ValueError('the probe report has no canary_requests; push the run with kaggle_eval.py run --canary')
    broken = [r['error'] for r in requests if 'body' not in r]
    if broken:
        raise ValueError(f'the canary did not run in the kernel: {broken[0]}')
    names = [row.get('name') for row in peft_canary]
    if probe.get('canary_names') != names:
        raise ValueError(f'the served canary names {probe.get("canary_names")}, the PEFT canary {names}')
    if not probe.get('adapters'):
        raise ValueError('the probe lists no adapter')
    bodies = len({r['body'] for r in requests})
    if bodies != len(peft_canary):
        raise ValueError(f'the served canary has {bodies} prompts, the PEFT canary {len(peft_canary)}')
    cells = {(r['body'], r['model']): r for r in requests}
    out = []
    for index, row in enumerate(peft_canary):
        base, served = cells.get((index, probe['base'])), cells.get((index, probe['adapters'][0]))
        name = row.get('name') or str(index)
        failed = [cell.get('error', 'no tables') if cell else 'no row' for cell in (base, served)
                  if not cell or 'tables' not in cell]
        if failed:
            out.append({'prompt': name, 'pass': False, 'detail': f'served request failed: {failed[0]}'})
            continue
        repeat = base['tables'][1] if len(base['tables']) > 1 else base['tables'][0]
        noise = max(max((abs(v) for v in shift(base['tables'][0], repeat).values()), default=0.0), NOISE_FLOOR)
        agreed = {'prompt': name, 'noise': round(noise, 4),
                  **agreement_row(peft_shift(row), shift(base['tables'][0], served['tables'][0]), noise)}
        served_tokens = base.get('prompt_tokens')
        if served_tokens is not None and row.get('tokens') is not None and served_tokens != row['tokens']:
            agreed.update({'pass': False, 'detail': f'prompt tokens served {served_tokens}, PEFT {row["tokens"]}'})
        else:
            agreed['detail'] = (f'difference {agreed["difference"]} over {agreed["shared"]} shared tokens, '
                                f'limit {agreed["limit"]}')
        out.append(agreed)
    return out


def trace_stats(entry: str, run_dir: Path) -> dict:
    """Thought share, plain-text tool calls, the most repeated command and output tokens per call of an entry."""
    files = sorted((Path(run_dir) / 'results' / 'traces').glob('*.json'))
    if not files:
        raise ValueError(f'{run_dir}: no results/traces/*.json for entry {entry}')
    steps_with_usage = thought = plain = calls = tokens = 0
    repeats, repeat_command, repeat_session = 0, None, None
    for f in files:
        commands = Counter()
        for step in read_json(f, 'unreadable trace').get('steps') or []:
            if step.get('source') != 'agent':
                continue
            message = step.get('message') or ''
            if not step.get('tool_calls') and PLAIN_CALL.search(message):
                plain += 1
            commands.update(str((c.get('arguments') or {}).get('command')) for c in step.get('tool_calls') or []
                            if c.get('function_name') == 'run_command')
            completion = (step.get('metrics') or {}).get('completion_tokens')
            if completion is None:
                continue
            # A model call's usage sits on its first step, the thought when there is one.
            steps_with_usage += 1
            thought += (step.get('extra') or {}).get('event_type') == 'thinking' and bool(message)
            calls += step.get('llm_call_count') or 1
            tokens += completion
        if commands and commands.most_common(1)[0][1] > repeats:
            (repeat_command, repeats), repeat_session = commands.most_common(1)[0], f.stem
    return {'entry': entry, 'sessions': len(files), 'calls': calls,
            'thought_share': round(thought / steps_with_usage, 4) if steps_with_usage else None,
            'plain_tool_calls': plain, 'repeats': repeats, 'repeat_command': repeat_command,
            'repeat_session': repeat_session, 'tokens_per_call': round(tokens / calls, 2) if calls else None}


def session_rows(on_dir: Path, off_dir: Path) -> list[dict]:
    return [trace_stats('on', on_dir), trace_stats('off', off_dir)]


def behaviour_rows(on: dict, off: dict) -> list[dict]:
    """The four comparisons of G3 against entry off; ok is the rule's outcome."""
    if not on['calls'] or not off['calls']:
        raise ValueError(f'no model call in the traces of entry {"on" if not on["calls"] else "off"}')
    ratio = on['tokens_per_call'] / off['tokens_per_call']
    checks = [
        ('thought share', on['thought_share'] >= off['thought_share'] - THOUGHT_DROP,
         f'on {on["thought_share"]:.0%}, off {off["thought_share"]:.0%}; at most {THOUGHT_DROP * 100:g} points lower'),
        ('plain tool calls', on['plain_tool_calls'] == 0,
         f'{on["plain_tool_calls"]} steps of entry on write a tool call as text (off {off["plain_tool_calls"]})'),
        ('repeats', on['repeats'] <= REPEAT_MAX,
         f'most repeated command {on["repeats"]} times in {on["repeat_session"]}: {str(on["repeat_command"])[:80]!r}; '
         f'at most {REPEAT_MAX}'),
        ('tokens per call', ratio <= TOKENS_RATIO,
         f'on {on["tokens_per_call"]}, off {off["tokens_per_call"]}, ratio {ratio:.2f}; at most {TOKENS_RATIO}'),
    ]
    return [{'rule': rule, 'ok': ok, 'detail': detail} for rule, ok, detail in checks]


def g3_rows(peft_canary: list[dict], probe: dict, training_summary: dict, on_dir: Path, off_dir: Path,
            retried: bool) -> list[dict]:
    """The rows of G3 check 3. A failed row asks for the one retry, or stops after it; a held-out loss that did not
    fall stops at once, since it was measured in training and halving lora_alpha cannot change it."""
    check_canary_sides(peft_canary, probe)
    prompts = prompt_agreements(peft_canary, probe)
    agreed = sum(p['pass'] for p in prompts)
    misses = '; '.join(f'{p["prompt"]}: {p["detail"]}' for p in prompts if not p['pass'])
    heldout = training_summary.get('heldout') or {}
    base_loss, adapter_loss = heldout.get('base'), heldout.get('adapter')
    if not all(isinstance(v, (int, float)) for v in (base_loss, adapter_loss)):
        raise ValueError('the training summary has no held-out loss; train with --heldout')
    counts = canary_counts(probe.get('canary') or [], probe['adapters'][0])
    calls = read_json(Path(on_dir) / 'results' / 'llm_calls.json', 'no llm_calls.json in entry on')
    routing = routing_row([c.get('model') for c in calls if c.get('kind') != 'compaction'], probe['adapters'])
    checks = [
        {'rule': 'agreement', 'ok': agreed >= AGREE_MIN, 'prompts': prompts,
         'detail': f'{agreed} of {len(prompts)} prompts agree with PEFT within {AGREE_RATIO:g} times the noise, at '
                   f'least {AGREE_MIN} needed (A7){"; " + misses if misses else ""}'},
        {'rule': 'heldout', 'ok': adapter_loss <= (1 - HELDOUT_GAIN) * base_loss,
         'detail': f'adapter {adapter_loss:.4f}, base {base_loss:.4f}, ratio {adapter_loss / base_loss:.3f}; at most '
                   f'{1 - HELDOUT_GAIN:g}'},
        # Row 4 of the G0 table: for a trained adapter a moved prompt is an applied one, never a probe too strong.
        {'rule': 'effect', 'ok': counts['prompts'] > 0 and counts['applied'] >= counts['prompts'] - 1,
         'detail': f'applied on {counts["applied"]} of {counts["prompts"]} probe prompts (G0 row 4)'},
        # Row 6 of the G0 table; its rerun advice is G0's, the retry of G3 is the halved alpha.
        {'rule': 'stable', 'ok': stable_row(counts)['reading'] == 'pass',
         'detail': f'adapter noise above {UNSTABLE_RATIO:g} times the noise on {counts["unstable"]} of '
                   f'{counts["prompts"]} probe prompts (G0 row 6)'},
        {'rule': 'routing', 'ok': routing['reading'] == 'pass', 'detail': routing['detail']},
        *behaviour_rows(*session_rows(on_dir, off_dir)),
    ]
    rows = []
    for check in checks:
        ok = check.pop('ok')
        reading = 'pass' if ok else 'stop' if retried or check['rule'] == 'heldout' else 'retry'
        rows.append({'rule': check.pop('rule'), 'reading': reading, **check})
    return rows


def g3_verdict(rows: list[dict]) -> str:
    return max((r['reading'] for r in rows), key=G3_READINGS.index, default='pass')


def cmd_g3(args: argparse.Namespace) -> int:
    on = Path(args.run_dir)
    probe = read_json(on / 'results' / 'probe' / 'adapter_probe.json', 'no probe report in entry on')
    peft = read_json(Path(args.peft), 'unreadable')
    summary = read_json(Path(args.training), 'unreadable')
    try:
        rows = g3_rows(peft, probe, summary, on, Path(args.off), args.retried)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
        raise SystemExit(f'no G3 reading: {e!r}')
    print(f'served tokenizer sha256 {probe.get("tokenizer_sha256")}')
    for r in rows:
        print(f'{r["rule"]:16s} {r["reading"]:5s} {r["detail"]}')
    print('\nprompt  pass   shared  difference  limit')
    for p in rows[0]['prompts']:
        print(f'{p["prompt"]!s:6s}  {p["pass"]!s:5s}  {p.get("shared")!s:6s}  {p.get("difference")!s:10s}  '
              f'{p.get("limit")}')
    result = g3_verdict(rows)
    advice = {'pass': '', 'stop': '',
              'retry': '; the one retry, in this order: 1. train_lora.py rescale ADAPTER_DIR --alpha '
                       '<half lora_alpha>; 2. train_lora.py canary --adapter ADAPTER_DIR --out NEW_PEFT_JSON again on '
                       'the rescaled adapter, on a machine that holds the base; 3. a new canary session with the '
                       'rescaled adapter; then g3 --retried --peft NEW_PEFT_JSON'}
    print(f'\nG3: {result}{advice[result]}')
    return G3_EXIT_CODES[result]


def sign_test(b: int, c: int) -> float:
    """Two-sided sign test of b against c discordant pairs."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def replay_at(run: frontier.Run, cap: float) -> frontier.Cell:
    # Imported here, because kaggle_eval imports this module and report imports kaggle_eval.
    import frontier
    # The hidden factor only scales the projection, which G4 does not read.
    return frontier.replay(run.tasks, run.startup_s, cap, run.max_calls, 1.0)


def equal_time(base: frontier.Run, adapter: frontier.Run, entered_cap: float, stream_factor: float,
               startup_base: float, startup_adapter: float) -> dict:
    """One draw of G4 by the equal-time rule. c_a and margin are None when no cap down to CAP_FLOOR fits; then
    adapter_mean_s is the adapter's mean at the lowest cap tried."""
    import frontier
    c_b = entered_cap / stream_factor
    base_cell = replay_at(base, c_b)
    per_task = (startup_adapter - startup_base) / STARTUP_TASKS
    steps = max(0, math.floor((c_b - CAP_FLOOR) / CAP_STEP + 1e-9))
    c_a, cap, cell = None, c_b, None
    for i in range(steps + 1):
        cap = round(c_b - i * CAP_STEP, 9)
        cell = replay_at(adapter, cap)
        # Two runs with equal times must not be told apart by a rounding residue of their means.
        if cell.mean_s + per_task <= base_cell.mean_s + 1e-9:
            c_a = cap
            break
    base_kept = frontier.kept_ids(base.tasks, base_cell)
    adapter_kept = frontier.kept_ids(adapter.tasks, cell) if c_a is not None else set()
    b = sorted(adapter_kept - base_kept) if c_a is not None else []
    c = sorted(base_kept - adapter_kept) if c_a is not None else []
    return {'entered_cap_min': entered_cap, 'stream_factor': stream_factor, 'c_b': c_b, 'c_a': c_a,
            'lowest_cap_tried': cap, 'base_mean_s': base_cell.mean_s, 'adapter_mean_s': cell.mean_s,
            'startup_base_s': startup_base, 'startup_adapter_s': startup_adapter, 'startup_per_task_s': per_task,
            'base_kept': len(base_kept), 'adapter_kept': len(adapter_kept) if c_a is not None else None,
            'b': b, 'c': c, 'margin': len(b) - len(c) if c_a is not None else None,
            'sign_p': sign_test(len(b), len(c)) if c_a is not None else None,
            'base_full': {'cap_min': base.cap_min, 'kept': replay_at(base, base.cap_min).kept},
            'adapter_full': {'cap_min': adapter.cap_min, 'kept': replay_at(adapter, adapter.cap_min).kept}}


def first_draw_row(margin: int | None, free_quota: float | None) -> str:
    """The row of the first-draw table; a margin of None is an adapter that cannot match the base's time."""
    if margin is None or margin <= 0:
        return STOP_FOR_GOOD
    if margin >= 4:
        return SECOND_DRAW
    if free_quota is None:
        return IF_QUOTA
    return SECOND_DRAW if free_quota >= SECOND_DRAW_QUOTA else STOP


def both_draws_row(first: int | None, second: int | None) -> str:
    if first is None or second is None:
        return NO_GAIN
    total, low = first + second, min(first, second)
    if total >= 7 and low >= 2:
        return STEP
    if total >= 3 and low >= 1:
        return SMALL
    return NO_GAIN


def load_arm(run_dir: Path) -> tuple[frontier.Run, dict]:
    """The run as frontier.py replays it and its health verdict as tools/report.py decides it."""
    import frontier
    import report
    try:
        run = frontier.load_run(Path(run_dir))
        health = report.build_report(Path(run_dir), None, [])['health']
    except frontier.FrontierError as e:
        raise SystemExit(f'no reading: {e}')
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(f'no reading: cannot build the report of {run_dir}: {type(e).__name__} {e}')
    return run, health


def same_ids_problem(base: list[str], adapter: list[str]) -> str | None:
    only_base, only_adapter = sorted(set(base) - set(adapter)), sorted(set(adapter) - set(base))
    if not only_base and not only_adapter:
        return None
    return (f'the arms do not hold the same task ids: only in the base {", ".join(only_base) or "none"}; only in '
            f'the adapter {", ".join(only_adapter) or "none"}')


def health_problem(name: str, health: dict) -> str | None:
    if health['verdict'] == 'healthy':
        return None
    return f'{name} is not healthy by tools/report.py: {"; ".join(health["reasons"])}'


def g4_problems(arms: dict[str, tuple[frontier.Run, dict]], c_b: float) -> list[str]:
    """Why a draw gives no reading; arms maps 'base' and 'adapter' to load_arm's result."""
    import frontier
    (base, _), (adapter, _) = arms['base'], arms['adapter']
    problem = same_ids_problem([t.id for t in base.tasks], [t.id for t in adapter.tasks])
    problems = [problem] if problem else []
    for name, (run, health) in arms.items():
        check = frontier.self_check(run, 1.0)
        if check:
            problems.append(f'{name} {run.label}: {check}')
        problem = health_problem(f'{name} {run.label}', health)
        if problem:
            problems.append(problem)
        if c_b > run.cap_min + 1e-9:
            problems.append(f'{name} {run.label}: C_b = {c_b:.3f} min is above the cap it ran at, {run.cap_min:g} min')
    # Each arm is replayed at its own limits, so arms of two configs would be compared at two call limits.
    for what, field in (('call limit', 'max_calls'), ('turn cap', 'max_turns')):
        if getattr(base, field) != getattr(adapter, field):
            problems.append(f'the arms ran at another {what}: base {getattr(base, field)}, adapter '
                            f'{getattr(adapter, field)}')
    return problems


def draw_lines(draw: dict) -> list[str]:
    import report
    lines = [f'C_b = {draw["entered_cap_min"]:g} / {draw["stream_factor"]:g} = {draw["c_b"]:.3f} min: base mean task '
             f'seconds {draw["base_mean_s"]:.2f}, kept {draw["base_kept"]}',
             f'start-up difference per task: ({draw["startup_adapter_s"]:g} - {draw["startup_base_s"]:g}) / '
             f'{STARTUP_TASKS} = {draw["startup_per_task_s"]:.2f} s']
    total = draw['adapter_mean_s'] + draw['startup_per_task_s']
    if draw['c_a'] is None:
        lines.append(f'the adapter cannot match the base\'s time: at {draw["lowest_cap_tried"]:.3f} min its mean '
                     f'{draw["adapter_mean_s"]:.2f} + {draw["startup_per_task_s"]:.2f} = {total:.2f} s is above '
                     f'{draw["base_mean_s"]:.2f} s; read as b - c of 0 or less')
    else:
        lines += [f'C_a = {draw["c_a"]:.3f} min: adapter mean task seconds {draw["adapter_mean_s"]:.2f} + '
                  f'{draw["startup_per_task_s"]:.2f} = {total:.2f}, not above {draw["base_mean_s"]:.2f}; kept '
                  f'{draw["adapter_kept"]}',
                  f'b {len(draw["b"])} (only the adapter keeps at C_a): {report.names(draw["b"])}',
                  f'c {len(draw["c"])} (only the base keeps at C_b): {report.names(draw["c"])}',
                  f'b - c = {draw["margin"]}']
    p = '-' if draw['sign_p'] is None else f'{draw["sign_p"]:.3f}'
    lines.append(f'for the record: sign test p {p} (two-sided, b against c); kept at the full caps: base '
                 f'{draw["base_full"]["kept"]} at {draw["base_full"]["cap_min"]:g} min, adapter '
                 f'{draw["adapter_full"]["kept"]} at {draw["adapter_full"]["cap_min"]:g} min')
    return lines


def positive(value: float, flag: str) -> float:
    if not math.isfinite(value) or value <= 0:
        raise SystemExit(f'no reading: {flag} must be a positive number, not {value:g}')
    return value


def g4_draws(args: argparse.Namespace) -> list[tuple]:
    """(base dir, adapter dir, stream factor, start-up of the base, of the adapter) of each draw asked for."""
    draws = [(args.base, args.adapter, args.stream_factor, args.startup_base, args.startup_adapter)]
    second = {'--draw2-base': args.draw2_base, '--draw2-adapter': args.draw2_adapter,
              '--draw2-stream-factor': args.draw2_stream_factor, '--draw2-startup-base': args.draw2_startup_base,
              '--draw2-startup-adapter': args.draw2_startup_adapter}
    missing = [flag for flag, value in second.items() if value is None]
    if len(missing) < len(second):
        if missing:
            raise SystemExit(f'no reading: the second draw needs all five --draw2 arguments; missing '
                             f'{", ".join(missing)}')
        draws.append(tuple(second.values()))
    for _, _, factor, _, _ in draws:
        positive(factor, 'the stream factor')
    return draws


def cmd_g4(args: argparse.Namespace) -> int:
    import report
    positive(args.entered_cap_min, '--entered-cap-min')
    loaded = []
    for base_dir, adapter_dir, factor, startup_base, startup_adapter in g4_draws(args):
        loaded.append(({'base': load_arm(base_dir), 'adapter': load_arm(adapter_dir)}, factor, startup_base,
                       startup_adapter))
    problems = []
    for number, (arms, factor, _, _) in enumerate(loaded, 1):
        for name, (run, health) in arms.items():
            print(f'draw {number} {name} {run.label}: {len(run.tasks)} tasks, ran at {run.cap_min:g} min and '
                  f'{run.max_calls} calls; {report.health_line(health)}')
        problems += [f'draw {number}: {p}' for p in g4_problems(arms, args.entered_cap_min / factor)]
    if problems:
        print('no G4 reading: ' + '; '.join(problems))
        return 1
    draws = []
    for number, (arms, factor, startup_base, startup_adapter) in enumerate(loaded, 1):
        draw = equal_time(arms['base'][0], arms['adapter'][0], args.entered_cap_min, factor, startup_base,
                          startup_adapter)
        draws.append(draw)
        print(f'\ndraw {number}')
        print('\n'.join(f'  {line}' for line in draw_lines(draw)))
    first = first_draw_row(draws[0]['margin'], args.free_quota_hours)
    margin = draws[0]['margin']
    quota = '' if args.free_quota_hours is None else f', {args.free_quota_hours:g} quota-hours free'
    print(f'\nfirst draw (E1): b - c {"of 0 or less" if margin is None else margin}{quota}: {first}: '
          f'{G4_ACTIONS[first]}')
    both = None
    if len(draws) == 2:
        both = both_draws_row(draws[0]['margin'], draws[1]['margin'])
        margins = [d['margin'] for d in draws]
        total = '-' if None in margins else sum(margins)
        shown = ' and '.join('cannot match' if m is None else str(m) for m in margins)
        print(f'both draws: b - c {shown}, sum {total}: {both}: {G4_ACTIONS[both]}')
    result = both or first
    print(f'\nG4: {result}')
    if args.json:
        Path(args.json).write_text(json.dumps({'reading': result, 'first_draw': first, 'both_draws': both,
                                               'free_quota_hours': args.free_quota_hours, 'draws': draws},
                                              indent=1) + '\n')
    return G4_EXIT_CODES[result]


def schema_rejected(task: dict) -> int | None:
    """Calls the harness answered before any tool ran: an unknown tool, or a call without a mandatory argument."""
    if task.get('unknown_tool_calls') is None or task.get('tool_errors') is None:
        return None
    missing = sum(labels.get('missing argument', 0) for labels in task['tool_errors'].values())
    return task['unknown_tool_calls'] + missing


def g4e_rows(base_tasks: list[dict], adapter_tasks: list[dict]) -> dict:
    """The four conditions of G4-E on the tasks of report.py's two reports; ValueError when a counter is unknown."""
    arms = {'base': {t['id']: t for t in base_tasks}, 'adapter': {t['id']: t for t in adapter_tasks}}
    unknown = [f'{name} {tid} ({what})' for name, tasks in arms.items() for tid, t in tasks.items()
               for what, value in (('empty patch', t.get('no_edit')), ('schema-rejected calls', schema_rejected(t)))
               if value is None]
    if unknown:
        raise ValueError(f'report.py could not decide: {", ".join(unknown[:5])}')
    resolved = {name: {tid for tid, t in tasks.items() if t['resolved']} for name, tasks in arms.items()}
    b, c = sorted(resolved['adapter'] - resolved['base']), sorted(resolved['base'] - resolved['adapter'])
    empty = {name: sum(t['no_edit'] is True for t in tasks.values()) for name, tasks in arms.items()}
    schema = {name: sum(schema_rejected(t) for t in tasks.values()) for name, tasks in arms.items()}
    paired = [tid for tid in arms['base'] if arms['base'][tid].get('agent_s') is not None
              and (arms['adapter'].get(tid) or {}).get('agent_s') is not None]
    if not paired:
        raise ValueError('no task has agent seconds in both arms')
    seconds = {name: sum(tasks[tid]['agent_s'] for tid in paired) / len(paired) for name, tasks in arms.items()}
    ratio = seconds['adapter'] / seconds['base'] if seconds['base'] else math.inf
    # A ratio of exactly 1.3 in decimal can land a few ulps above it in floating point.
    checks = [
        ('margin', len(b) - len(c) >= G4E_MARGIN,
         f'b {len(b)}, c {len(c)}, b - c {len(b) - len(c)}; at least {G4E_MARGIN}'),
        ('empty patches', empty['adapter'] <= empty['base'] + G4E_EMPTY_EXTRA,
         f'adapter {empty["adapter"]}, base {empty["base"]}; at most the base\'s plus {G4E_EMPTY_EXTRA}'),
        ('schema-rejected calls', schema['adapter'] <= G4E_SCHEMA_RATIO * schema['base'],
         f'adapter {schema["adapter"]}, base {schema["base"]}; at most {G4E_SCHEMA_RATIO:g} times the base\'s, '
         f'{G4E_SCHEMA_RATIO * schema["base"]:g}'),
        ('mean agent seconds', ratio <= G4E_SECONDS_RATIO + 1e-9,
         f'adapter {seconds["adapter"]:.1f}, base {seconds["base"]:.1f} over {len(paired)} tasks, ratio {ratio:.3f}; '
         f'at most {G4E_SECONDS_RATIO:g}'),
    ]
    rows = [{'rule': rule, 'reading': 'pass' if ok else 'fail', 'detail': detail} for rule, ok, detail in checks]
    return {'rows': rows, 'b': b, 'c': c, 'empty': empty, 'schema': schema, 'seconds': seconds}


def cmd_g4e(args: argparse.Namespace) -> int:
    import report
    reports = {}
    for name, run_dir in (('base', args.base), ('adapter', args.adapter)):
        try:
            reports[name] = report.build_report(Path(run_dir), None, [])
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise SystemExit(f'no reading: cannot build the report of {run_dir}: {type(e).__name__} {e}')
        rep = reports[name]
        print(f'{name} {rep["run"]["label"]}: {len(rep["tasks"])} tasks, {rep["run"]["resolved"]} resolved; '
              f'{report.health_line(rep["health"])}')
    problems = [same_ids_problem(*[[t['id'] for t in reports[n]['tasks']] for n in ('base', 'adapter')])]
    problems += [health_problem(f'{n} {reports[n]["run"]["label"]}', reports[n]['health']) for n in reports]
    try:
        found = g4e_rows(reports['base']['tasks'], reports['adapter']['tasks']) if not any(problems) else None
    except ValueError as e:
        problems.append(str(e))
    problems = [p for p in problems if p]
    if problems:
        print('no G4-E reading: ' + '; '.join(problems))
        return 1
    for r in found['rows']:
        print(f'{r["rule"]:22s} {r["reading"]:4s}  {r["detail"]}')
    print(f'b: {", ".join(found["b"]) or "none"}\nc: {", ".join(found["c"]) or "none"}')
    result = 'enter' if all(r['reading'] == 'pass' for r in found['rows']) else 'out'
    print(f'\nG4-E: {result}')
    if args.json:
        Path(args.json).write_text(json.dumps({'reading': result, **found}, indent=1) + '\n')
    return G4E_EXIT_CODES[result]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    g0 = sub.add_parser('g0', help='apply the rule of gate G0 to a pulled run')
    g0.add_argument('run_dir', metavar='RUN_OUTPUT_DIR', help='output directory of the entry that names the adapter')
    g0.add_argument('--probe-only', action='store_true', help='the run stopped after the probe; leave out routing')
    g0.add_argument('--largest-prompt', type=int, default=LARGEST_PROMPT,
                    help='tokens the KV cache must hold (default: %(default)s)')
    g0.add_argument('--json', help='also write the rows and the per-prompt table to this file')
    g0.set_defaults(fn=cmd_g0)
    g1 = sub.add_parser('g1', help='apply the rule of gate G1 to a summarized teacher pilot')
    g1.add_argument('summary', metavar='SUMMARY_JSON', help='results/teacher/<label>/summary.json')
    g1.add_argument('--ref', required=True, help='name of the reference arm')
    g1.add_argument('--scale-budget', type=float, default=SCALE_BUDGET,
                    help='call dollars of the scale phase (default %(default)g: the 56 dollars of A4 less the '
                         '5.5 percent purchase fee)')
    g1.add_argument('--samples', type=int, default=SCALE_SAMPLES, help='sessions per task at scale')
    sound = g1.add_mutually_exclusive_group(required=True)
    sound.add_argument('--sound-tasks', type=int, help='number of sound pool tasks')
    sound.add_argument('--sound-list', help='the sound list; also holds the projection to 16 per repository')
    g1.add_argument('--pool', default=str(POOL), help='pool list with the repository of each task')
    g1.add_argument('--json', help='also write the rows to this file')
    g1.set_defaults(fn=cmd_g1)
    g3 = sub.add_parser('g3', help='apply check 3 of gate G3 to a canary session of a trained adapter')
    g3.add_argument('run_dir', metavar='RUN_OUTPUT_DIR', help='output directory of entry on, which names the adapter')
    g3.add_argument('--off', required=True, help='output directory of entry off of the same session')
    g3.add_argument('--peft', required=True, help='output of train_lora.py canary for the same prompts')
    g3.add_argument('--training', required=True, help='summary.json of the training run')
    g3.add_argument('--retried', action='store_true', help='the adapter already had its one retry at half alpha')
    g3.set_defaults(fn=cmd_g3)
    g4 = sub.add_parser('g4', help='apply gate G4 to the two arms of a paired session')
    g4.add_argument('--base', required=True, help='output directory of arm base')
    g4.add_argument('--adapter', required=True, help='output directory of arm adapter')
    g4.add_argument('--entered-cap-min', type=float, required=True, help='the cap the entry would carry, in minutes')
    g4.add_argument('--stream-factor', type=float, required=True, help='the session\'s stream factor f')
    g4.add_argument('--startup-base', type=float, required=True, help='server start-up seconds without the adapter')
    g4.add_argument('--startup-adapter', type=float, required=True, help='server start-up seconds with the adapter')
    for flag in ('base', 'adapter'):
        g4.add_argument(f'--draw2-{flag}', help=f'output directory of arm {flag} of the second draw')
    for flag in ('stream-factor', 'startup-base', 'startup-adapter'):
        g4.add_argument(f'--draw2-{flag}', type=float, help=f'--{flag} of the second draw')
    g4.add_argument('--free-quota-hours', type=float,
                    help='quota-hours free after the config track\'s reserved runs; decides b - c of 1 to 3')
    g4.add_argument('--json', help='also write the draws and the readings to this file')
    g4.set_defaults(fn=cmd_g4)
    g4e = sub.add_parser('g4e', help='apply G4-E of the bonus plan to the two arms of a paired session')
    g4e.add_argument('--base', required=True, help='output directory of arm base')
    g4e.add_argument('--adapter', required=True, help='output directory of arm adapter')
    g4e.add_argument('--json', help='also write the rows to this file')
    g4e.set_defaults(fn=cmd_g4e)
    args = parser.parse_args(argv)
    sys.exit(args.fn(args))


if __name__ == '__main__':
    main()
