"""The behavioural guard of the retrain on the base model's own sessions (.docs/sdd/2026-11-17-selfdistill/method.md
section 3, ruled in plan.md): answers sampled at the served settings from held-out prompts, with the base model and
with the adapter at two strengths, judged by lines written before the run.

  train_guard.py prompts --served DIR [--served DIR ...] --provenance SET.provenance.jsonl --template T \\
                 --tokenizer TOK --out guard_prompts.jsonl                      (here, before the pod)
  train_guard.py run --model DIR --adapter DIR --prompts FILE --out SAMPLES.jsonl [--alphas 16,8] [--samples 2]
                 [--batch 4] [--seed 0] [--time-limit-minutes M]                (on the training card)
  train_guard.py judge SAMPLES.jsonl                                            (anywhere)

prompts: the served prompt (token ids) of agent calls 1, 5 and 10 of every session, resolved or not, of the projects
the selection held out, and of every call, in any session read, whose thought was cut at its budget or looped. It
refuses runs that hold a bench-val project, as tools/train_select.py does.

run: loads the served weights dequantized with the adapter (train_lora.py beside this file), and per batch of prompts
samples each arm in turn (adapter off, then lora_alpha 16 and 8 by the LoRA scaling), so a run stopped by its time
limit leaves the arms balanced. Sampling is the served one: temperature 0.2, top_p 0.95, top_k 64, a thought closed
by the script at 2,048 tokens as the server's budget closes it, then at most 512 more tokens, stops at
<|tool_response> and <turn|>. Each sample is appended to the samples file at once.

judge: per arm the share of thoughts cut at the budget, the share looped (the detector of the selection), median, p90
and mean thought tokens, the share of answers that are a valid tool call (declared name, declared arguments that
parse, ended by a stop), and at the call-5 and call-10 prompts the share whose call is a source edit. An adapter arm
is killed by any of: cut share above the base's plus 2 points, looped share above the base's plus 2 points, valid
share below the base's by more than 5 points, median thought outside 0.5 to 1.5 times the base's. An arm that is not
killed shows an effect when its source-edit share at calls 5 and 10 is at least 10 points above the base's or its
mean thought is at least 15 percent below; otherwise it is 'no-effect'. The last line is 'guard: pass ARM ...' (exit
0) or 'guard: stop' (exit 1).

judge uses the standard library only; run needs what remote_setup.sh installs; prompts needs this repository.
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

HERE = Path(__file__).resolve().parent
# Copies of tools/train_render.py, which the training machine does not get; a test keeps them equal.
THOUGHT = re.compile(r'^<\|channel>thought\n(.*?)<channel\|>', re.S)
CALL = re.compile(r'<\|tool_call>call:(\w+)\{(.*?)\}<tool_call\|>', re.S)
ARG = re.compile(r'(\w+):(?:<\|"\|>(.*?)<\|"\|>|([^,}]*))', re.S)
CHANNEL_OPEN, CHANNEL_CLOSE, TOOL_RESPONSE, TURN_END, PAD = 100, 101, 50, 106, 0
STOP_TEXTS = ('<|tool_response>', '<turn|>')
THOUGHT_BUDGET = 2048
AFTER_THOUGHT = 512
THOUGHT_MARGIN = 16
SAMPLING = {'temperature': 0.2, 'top_p': 0.95, 'top_k': 64}
PROMPT_CALLS = {1: 'call1', 5: 'call5', 10: 'call10'}
EDIT_TOOLS = ('edit_file', 'write_file')
BASE = 'base'
# The lines of plan.md section 3, step 2.
CUT_MARGIN = 0.02
LOOP_MARGIN = 0.02
VALID_MARGIN = 0.05
MEDIAN_RANGE = (0.5, 1.5)
EDIT_GAIN = 0.10
THOUGHT_DROP = 0.15


def looped(thought: str) -> bool:
    """train_select.looped, copied for the training machine."""
    lines = [line.strip() for line in thought.split('\n') if line.strip()]
    if len(lines) < 6:
        return False
    tail = Counter(lines[len(lines) // 2:])
    return tail.most_common(1)[0][1] >= 3 and len(tail) <= (len(lines) - len(lines) // 2) / 2


def split_answer(text: str) -> tuple[str, str]:
    """The thought (empty without one) and what follows it."""
    found = THOUGHT.match(text)
    return (found.group(1), text[found.end():]) if found else ('', text)


def parsed_calls(answer: str) -> list[tuple[str, dict | None]]:
    """(name, arguments) per tool call block; arguments None when a bare value is not JSON."""
    calls = []
    for name, body in CALL.findall(answer):
        values: dict | None = {}
        for key, quoted, bare in ARG.findall(body):
            if quoted or not bare:
                values[key] = quoted
                continue
            try:
                values[key] = json.loads(bare)
            except ValueError:
                values = None
                break
        calls.append((name, values))
    return calls


def valid_call(text: str, tools: dict, stopped: bool) -> bool:
    """A tool call the harness could run: declared name, declared arguments that parse, and a stop after it."""
    _, answer = split_answer(text)
    calls = parsed_calls(answer)
    return (stopped and bool(calls) and answer.rstrip().endswith(STOP_TEXTS[0])
            and all(args is not None and name in tools and set(args) <= set(tools[name]) for name, args in calls))


def source_edit(text: str) -> bool:
    """An edit or write of a .py path outside tests and repro scripts, as the selection counts a source edit."""
    for name, args in parsed_calls(split_answer(text)[1]):
        path = str((args or {}).get('filepath') or '')
        if name in EDIT_TOOLS and path.endswith('.py') and 'test' not in path.lower() and 'repro' not in path.lower():
            return True
    return False


def measures(rows: list[dict]) -> dict:
    tokens = sorted(r['thought_tokens'] for r in rows)
    late = [r for r in rows if r['kind'] in ('call5', 'call10')]
    share = lambda items, test: sum(1 for r in items if test(r)) / len(items) if items else 0.0  # noqa: E731
    return {'samples': len(rows),
            'cut': share(rows, lambda r: r['cut']),
            'looped': share(rows, lambda r: looped(split_answer(r['text'])[0])),
            'valid': share(rows, lambda r: valid_call(r['text'], r['tools'], r['stopped'])),
            'median_thought': statistics.median(tokens) if tokens else 0,
            'p90_thought': tokens[int(0.9 * (len(tokens) - 1))] if tokens else 0,
            'mean_thought': statistics.fmean(tokens) if tokens else 0,
            'late_samples': len(late),
            'late_edit': share(late, lambda r: source_edit(r['text']))}


def verdict(arm: dict, base: dict) -> dict:
    kill = []
    if arm['cut'] > base['cut'] + CUT_MARGIN:
        kill.append(f'cut share {arm["cut"]:.3f} above the base {base["cut"]:.3f} plus {CUT_MARGIN}')
    if arm['looped'] > base['looped'] + LOOP_MARGIN:
        kill.append(f'looped share {arm["looped"]:.3f} above the base {base["looped"]:.3f} plus {LOOP_MARGIN}')
    if arm['valid'] < base['valid'] - VALID_MARGIN:
        kill.append(f'valid share {arm["valid"]:.3f} below the base {base["valid"]:.3f} by more than {VALID_MARGIN}')
    low, high = (base['median_thought'] * f for f in MEDIAN_RANGE)
    if not low <= arm['median_thought'] <= high:
        kill.append(f'median thought {arm["median_thought"]:.0f} outside {low:.0f} to {high:.0f}')
    # Rounded, so a gain of exactly 10 points is not lost to a float that lands a hair under it.
    edit_gain = round(arm['late_edit'] - base['late_edit'], 9)
    drop = round(1 - arm['mean_thought'] / base['mean_thought'], 9) if base['mean_thought'] else 0.0
    effect = edit_gain >= EDIT_GAIN or drop >= THOUGHT_DROP
    return {'verdict': 'kill' if kill else 'pass' if effect else 'no-effect', 'kill': kill,
            'edit_gain': edit_gain, 'thought_drop': drop}


def judge(rows: list[dict]) -> dict:
    by_arm: dict[str, list[dict]] = {}
    for row in rows:
        by_arm.setdefault(row['arm'], []).append(row)
    if BASE not in by_arm:
        raise SystemExit(f'no samples of the {BASE} arm; every line is read against it')
    base = measures(by_arm[BASE])
    arms = [{'arm': name, **measures(items), **verdict(measures(items), base)}
            for name, items in sorted(by_arm.items()) if name != BASE]
    return {'base': base, 'arms': arms, 'pass': [a['arm'] for a in arms if a['verdict'] == 'pass']}


def read_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def cmd_judge(args) -> int:
    result = judge(read_jsonl(args.samples))
    columns = ('samples', 'cut', 'looped', 'valid', 'median_thought', 'p90_thought', 'mean_thought', 'late_edit')
    print('arm ' + ' '.join(columns))
    for name, m in [(BASE, result['base'])] + [(a['arm'], a) for a in result['arms']]:
        print(name + ' ' + ' '.join(f'{m[c]:.3f}' if isinstance(m[c], float) else str(m[c]) for c in columns))
    for a in result['arms']:
        why = '; '.join(a['kill']) if a['kill'] else (f'edit share at calls 5 and 10 {a["edit_gain"]:+.3f}, mean '
                                                      f'thought {-a["thought_drop"]:+.1%}')
        print(f'{a["arm"]} {a["verdict"]}: {why}')
    if result['pass']:
        print(f'guard: pass {" ".join(result["pass"])}')
        return 0
    print('guard: stop')
    return 1


def prompt_picks(agent_calls: int, cut: set, looped: set, held_out: bool = True) -> dict[int, str]:
    """Agent call index to prompt kind: calls 1, 5 and 10 of a held-out session, and every cut or looped call."""
    picks = {n - 1: kind for n, kind in PROMPT_CALLS.items() if held_out and n <= agent_calls}
    picks.update({k: 'cut' for k in cut})
    picks.update({k: 'looped' for k in looped})
    return picks


def cmd_prompts(args) -> int:
    sys.path.insert(0, str(HERE.parent))
    import train_exclude as te
    import train_render as tr
    import train_select as ts

    template = Path(args.template).read_text()
    tok = tr.load_tokenizer(args.tokenizer)
    # The training machine refuses prompts encoded with another tokenizer than its model's.
    digest = hashlib.sha256(Path(args.tokenizer).read_bytes()).hexdigest()
    sessions = [s for run in args.served for s in ts.load_sessions(Path(run), ts.served_arm(Path(run)))]
    pool = {row['instance_id']: row for row in te.read_jsonl(Path(args.pool))}
    if ts.bench_val_refusal(sessions, Path(args.bench_val), pool):
        return 1
    held = {ts.project_of(p['repo']) for p in read_jsonl(args.provenance) if p['set'] == 'heldout'}
    if not held:
        raise SystemExit(f'{args.provenance} holds no held-out session')
    count = lambda text: len(tok.encode(text, add_special_tokens=False).ids) if text else 0  # noqa: E731
    rows, kinds = [], Counter()
    for session in sessions:
        agent = [k for k, c in enumerate(session['calls']) if c.get('kind', 'agent') == 'agent']
        thoughts = [session['calls'][k]['response_record'].get('reasoning') or '' for k in agent]
        cut = {i for i, (k, t) in enumerate(zip(agent, thoughts))
               if count(t) >= ts.thought_budget(session['calls'][k], THOUGHT_BUDGET) - THOUGHT_MARGIN}
        loops = {i for i, t in enumerate(thoughts) if looped(t)}
        picks = prompt_picks(len(agent), cut, loops, ts.project_of(session['repo']) in held)
        for i, kind in sorted(picks.items()):
            request = session['session'].requests[agent[i]]
            text = tr.render(request['messages'], request.get('tools'), template, tr.thinking_of(request.get('params')))
            tools = ts.declared_parameters(request)
            rows.append({'name': f'{session["id"]}#{agent[i]}', 'kind': kind, 'project': ts.project_of(session['repo']),
                         'resolved': session['resolved'], 'tools': {k: sorted(v) for k, v in tools.items()},
                         'tokenizer_sha256': digest,
                         'input_ids': tok.encode(text, add_special_tokens=False).ids})
            kinds[kind] += 1
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    longest = max((len(r['input_ids']) for r in rows), default=0)
    print(f'{len(rows)} prompts from {len(sessions)} sessions, held-out projects {sorted(held)}: {dict(kinds)}; '
          f'longest {longest} tokens; written to {args.out}')
    return 0


def budget_processor(prompt_length: int, budget: int):
    """A logits processor that closes a thought at BUDGET generated tokens, as the server's thinking budget does."""
    import torch
    from transformers import LogitsProcessor

    class ThoughtBudget(LogitsProcessor):
        def __call__(self, input_ids, scores):
            made = input_ids[:, prompt_length:]
            if made.shape[1] < budget:
                return scores
            open_ = made[:, 0] == CHANNEL_OPEN
            closed = (made == CHANNEL_CLOSE).any(dim=1)
            force = open_ & ~closed
            if force.any():
                scores[force] = -torch.inf
                scores[force, CHANNEL_CLOSE] = 0.0
            return scores

    return ThoughtBudget()


def set_alpha(model, alpha: int, rank: int) -> None:
    for module in model.modules():
        scaling = getattr(module, 'scaling', None)
        if isinstance(scaling, dict) and 'default' in scaling:
            scaling['default'] = alpha / rank


def sample_rows(tokens: list[int], decode) -> dict:
    """What judge reads of one generated sequence: the text up to and with its stop, the thought length, the cut."""
    end = next((i for i, t in enumerate(tokens) if t in (TOOL_RESPONSE, TURN_END)), None)
    kept = tokens[:end + 1] if end is not None else [t for t in tokens if t != PAD]
    thought = 0
    if kept and kept[0] == CHANNEL_OPEN:
        thought = kept.index(CHANNEL_CLOSE) - 1 if CHANNEL_CLOSE in kept else len(kept) - 1
    return {'thought_tokens': thought, 'cut': thought >= THOUGHT_BUDGET - THOUGHT_MARGIN, 'stopped': end is not None,
            'text': decode(kept), 'generated': len(kept)}


def cmd_run(args) -> int:
    import torch
    from tokenizers import Tokenizer

    sys.path.insert(0, str(HERE))
    import train_lora as tl

    prompts = read_jsonl(args.prompts)
    tokenizer_path = Path(args.model) / 'tokenizer.json'
    digest = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    stale = [p['name'] for p in prompts if p.get('tokenizer_sha256') != digest]
    if stale:
        raise SystemExit(f'{len(stale)} prompts were encoded with another tokenizer than {tokenizer_path} ({digest})')
    alphas = [int(a) for a in args.alphas.split(',')]
    rank = json.loads((Path(args.adapter) / 'adapter_config.json').read_text())['r']
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    # The markers are special tokens, and judge reads the calls and stops by them.
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)  # noqa: E731
    started = time.time()
    model = tl.load_exported(tl.load_base(Path(args.model), args.device), Path(args.adapter))
    for config in (model.config, model.config.get_text_config()):
        config.use_cache = True
    model.eval()
    print(f'guard: loaded in {time.time() - started:.0f} s; {len(prompts)} prompts, arms base and alpha '
          f'{", ".join(map(str, alphas))}, {args.samples} samples each', flush=True)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]['input_ids']))
    batches = [order[i:i + args.batch] for i in range(0, len(order), args.batch)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arms = [(BASE, None)] + [(f'alpha{a}', a) for a in alphas]
    for b, batch in enumerate(batches):
        if args.time_limit_minutes is not None and (time.time() - started) / 60 > args.time_limit_minutes:
            print(f'guard: time limit reached before batch {b + 1} of {len(batches)}', flush=True)
            break
        width = max(len(prompts[i]['input_ids']) for i in batch)
        ids = torch.tensor([[PAD] * (width - len(prompts[i]['input_ids'])) + prompts[i]['input_ids'] for i in batch])
        mask = (torch.arange(width)[None, :] >= torch.tensor([width - len(prompts[i]['input_ids']) for i in batch])
                [:, None]).long()
        for arm, alpha in arms:
            torch.manual_seed(args.seed * 1000 + b)
            began = time.time()
            options = dict(input_ids=ids.to(tl._input_device(model)), attention_mask=mask.to(tl._input_device(model)),
                           do_sample=True, **SAMPLING, max_new_tokens=THOUGHT_BUDGET + 1 + AFTER_THOUGHT,
                           num_return_sequences=args.samples, eos_token_id=[TOOL_RESPONSE, TURN_END],
                           pad_token_id=PAD, use_cache=True,
                           logits_processor=[budget_processor(width, THOUGHT_BUDGET)])
            with torch.no_grad():
                if alpha is None:
                    with model.disable_adapter():
                        made = model.generate(**options)
                else:
                    set_alpha(model, alpha, rank)
                    made = model.generate(**options)
            lines = []
            for j, sequence in enumerate(made[:, width:].tolist()):
                prompt = prompts[batch[j // args.samples]]
                lines.append({'arm': arm, 'alpha': alpha, 'prompt': prompt['name'], 'kind': prompt['kind'],
                              'sample': j % args.samples, 'tools': prompt['tools'], **sample_rows(sequence, decode)})
            with out.open('a') as f:
                f.write(''.join(json.dumps(line) + '\n' for line in lines))
            print(f'guard: batch {b + 1}/{len(batches)} {arm}: {len(lines)} samples, '
                  f'{sum(x["generated"] for x in lines)} tokens in {time.time() - began:.0f} s', flush=True)
    return cmd_judge(argparse.Namespace(samples=str(out)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prompts', help='the guard prompts of the held-out projects, as token ids')
    p.add_argument('--served', action='append', required=True, help='pulled served run; repeat')
    p.add_argument('--provenance', required=True, help='<set>.provenance.jsonl of tools/train_select.py build')
    p.add_argument('--template', required=True)
    p.add_argument('--tokenizer', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--pool', default=str(HERE.parent.parent / 'data' / 'train' / 'pool.jsonl'))
    p.add_argument('--bench-val', default=str(HERE.parent.parent / 'results' / 'bench' / 'bench-val.txt'))
    p.set_defaults(func=cmd_prompts)
    r = sub.add_parser('run', help='sample the arms on the training card, then judge')
    r.add_argument('--model', required=True)
    r.add_argument('--adapter', required=True, help='an exported checkpoint; its lora_alpha is replaced per arm')
    r.add_argument('--prompts', required=True)
    r.add_argument('--out', required=True, help='samples file, appended to')
    r.add_argument('--alphas', default='16,8')
    r.add_argument('--samples', type=int, default=2)
    r.add_argument('--batch', type=int, default=4)
    r.add_argument('--seed', type=int, default=0)
    r.add_argument('--device', default='cuda')
    r.add_argument('--time-limit-minutes', type=float)
    r.set_defaults(func=cmd_run)
    j = sub.add_parser('judge', help='the verdict of a samples file')
    j.add_argument('samples')
    j.set_defaults(func=cmd_judge)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
