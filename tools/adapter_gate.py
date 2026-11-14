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
"""

from __future__ import annotations

import argparse
import json
import sys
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
    args = parser.parse_args(argv)
    sys.exit(args.fn(args))


if __name__ == '__main__':
    main()
