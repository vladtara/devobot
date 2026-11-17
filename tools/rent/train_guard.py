"""The behavioural guard of the retrain on the base model's own sessions (.docs/sdd/2026-11-17-selfdistill/method.md
section 3, ruled in plan.md and revised there for the A/B on training targets): answers sampled at the served
settings from held-out prompts, with the base model and with one adapter, judged by lines written before the run.
Each of the two adapters is run and judged against the base on its own.

  train_guard.py prompts --served DIR [--served DIR ...] --provenance SET.provenance.jsonl --template T \\
                 --tokenizer TOK --out guard_prompts.jsonl [--cut-cap 30]       (here, before the pod)
  train_guard.py smoke --model DIR --adapter DIR --prompts FILE --out SAMPLES.jsonl [--alphas 16]
                                                                                (on the card, before training)
  train_guard.py run --model DIR --adapter DIR --prompts FILE --out SAMPLES.jsonl [--alphas 16] [--samples 2]
                 [--batch 4] [--seed 0] [--time-limit-minutes 40]               (on the card, after training)
  train_guard.py judge SAMPLES.jsonl                                            (anywhere)

prompts: the served prompt (token ids) of agent calls 1, 5 and 10 of every session, resolved or not, of the projects
the selection held out, and of every call, in any session read, whose thought was cut at the entry's budget of 2,048
tokens or looped. A thought cut at a variant's shorter budget is not a cut of the entry. The cut and looped prompts
are capped at --cut-cap, taken in a seeded hash order of their names, because each runs to the budget and they would
otherwise fill the guard's time. It refuses runs that hold a bench-val project, as tools/train_select.py does, and a
--served folder whose path holds results/kaggle or fresh.

smoke: one batch of two prompts, the longest and the shortest of the file (left padding, the cache at the longest
length), every arm, any adapter folder; it prints per arm the seconds, tokens per second and peak memory, and ends
with 'smoke: PASS' (exit 0) when every arm wrote every sample, each with a generated token, and each adapter arm
answered at least one sample unlike the base (else the adapter is not applied), or 'smoke: FAIL' (exit 1).

run: loads the served weights dequantized with the adapter (train_lora.py beside this file), and per batch of prompts
samples each arm in turn (adapter off, then lora_alpha 16 by the LoRA scaling, or each of --alphas), so a run stopped
by its time limit leaves the arms balanced. A batch holds ordinary prompts only or cut and looped ones only, by
length, since a batch lasts as long as its longest answer and a cut prompt's answer runs to the budget; the two kinds
take turns, so a run stopped by its time limit has read both. Sampling
is the served one: temperature 0.2, top_p 0.95, top_k 64, a thought closed by the script at 2,048 tokens as the
server's budget closes it, then at most 512 more tokens, stops at <|tool_response> and <turn|>. Each sample is
appended to the samples file at once. No batch starts past --time-limit-minutes from the start, load included.

judge: per arm the share of thoughts cut at the budget, the share looped (the detector of the selection), median, p90
and mean thought tokens, the share of answers that are a valid tool call (declared name, declared arguments that
parse, ended by a stop), and at the call-5 and call-10 prompts the share whose call is a source edit. An adapter arm
is killed by any of: cut share above the base's plus 2 points, looped share above the base's plus 2 points, valid
share below the base's by more than 5 points, each only when a one-sided Fisher exact test of the arm's count against
the base's also gives p below 0.05; median thought outside 0.5 to 1.5 times the base's. Each difference is rounded to
9 places before it is compared, so a line reached exactly does not kill. An arm that is not killed shows
an effect when its source-edit share at calls 5 and 10 is at least 10 points above the base's or its mean thought is
at least 15 percent below; otherwise it is 'no-effect', which is reported and does not stop it: under the A/B of
plan.md only a kill stops an adapter, and the serving check decides the rest. The last line is 'guard: pass ARM
(effect|no-effect) ...' for the arms not killed (exit 0), or 'guard: stop' when every adapter arm is killed (exit
1).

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
from math import comb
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
# Two samples of 60 to 90 exceed a 2-point line by chance in about a third of runs of an adapter that behaves as
# the base (ab-review.md R1); the count test holds that to 1 to 3 percent.
KILL_P = 0.05
MEDIAN_RANGE = (0.5, 1.5)
EDIT_GAIN = 0.10
THOUGHT_DROP = 0.15
CUT_CAP = 30
TIME_LIMIT_MINUTES = 40.0
LATE_KINDS = ('cut', 'looped')
# rent_gpu.REFUSED_SOURCES; a test keeps them equal.
REFUSED_SOURCES = ('results/kaggle', 'fresh')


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
    count = lambda items, test: sum(1 for r in items if test(r))  # noqa: E731
    share = lambda items, test: count(items, test) / len(items) if items else 0.0  # noqa: E731
    cut = count(rows, lambda r: r['cut'])
    loops = count(rows, lambda r: looped(split_answer(r['text'])[0]))
    valid = count(rows, lambda r: valid_call(r['text'], r['tools'], r['stopped']))
    n = len(rows) or 1
    return {'samples': len(rows), 'cut_count': cut, 'looped_count': loops, 'valid_count': valid,
            'cut': cut / n, 'looped': loops / n, 'valid': valid / n,
            'median_thought': statistics.median(tokens) if tokens else 0,
            'p90_thought': tokens[int(0.9 * (len(tokens) - 1))] if tokens else 0,
            'mean_thought': statistics.fmean(tokens) if tokens else 0,
            'late_samples': len(late),
            'late_edit': share(late, lambda r: source_edit(r['text']))}


def fisher_more(a: int, n_a: int, b: int, n_b: int) -> float:
    """One-sided Fisher exact p: the chance that A or more of the A + B events fall in the arm's N_A samples when
    they fall at random over the N_A + N_B samples of both arms."""
    k = a + b
    return sum(comb(n_a, x) * comb(n_b, k - x) for x in range(a, min(k, n_a) + 1)) / comb(n_a + n_b, k)


def verdict(arm: dict, base: dict) -> dict:
    """Shares are counts over counts, so 0.14 - 0.12 lands a hair above 0.02 in floating point; every difference is
    rounded first, as plan.md draws its lines in whole points."""
    kill = []
    p_cut = fisher_more(arm['cut_count'], arm['samples'], base['cut_count'], base['samples'])
    if round(arm['cut'] - base['cut'], 9) > CUT_MARGIN and p_cut < KILL_P:
        kill.append(f'cut share {arm["cut"]:.3f} above the base {base["cut"]:.3f} plus {CUT_MARGIN}, p {p_cut:.3f}')
    p_loop = fisher_more(arm['looped_count'], arm['samples'], base['looped_count'], base['samples'])
    if round(arm['looped'] - base['looped'], 9) > LOOP_MARGIN and p_loop < KILL_P:
        kill.append(f'looped share {arm["looped"]:.3f} above the base {base["looped"]:.3f} plus {LOOP_MARGIN}, '
                    f'p {p_loop:.3f}')
    p_valid = fisher_more(arm['samples'] - arm['valid_count'], arm['samples'], base['samples'] - base['valid_count'],
                          base['samples'])
    if round(base['valid'] - arm['valid'], 9) > VALID_MARGIN and p_valid < KILL_P:
        kill.append(f'valid share {arm["valid"]:.3f} below the base {base["valid"]:.3f} by more than {VALID_MARGIN}, '
                    f'p {p_valid:.3f}')
    low, high = (round(base['median_thought'] * f, 9) for f in MEDIAN_RANGE)
    if not low <= round(arm['median_thought'], 9) <= high:
        kill.append(f'median thought {arm["median_thought"]:.0f} outside {low:.0f} to {high:.0f}')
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
    return {'base': base, 'arms': arms, 'pass': [a['arm'] for a in arms if a['verdict'] != 'kill']}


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
        shown = {a['arm']: 'effect' if a['verdict'] == 'pass' else a['verdict'] for a in result['arms']}
        print('guard: pass ' + ' '.join(f'{arm} ({shown[arm]})' for arm in result['pass']))
        return 0
    print('guard: stop')
    return 1


def prompt_picks(agent_calls: int, cut: set, looped: set, held_out: bool = True) -> dict[int, str]:
    """Agent call index to prompt kind: calls 1, 5 and 10 of a held-out session, and every cut or looped call."""
    picks = {n - 1: kind for n, kind in PROMPT_CALLS.items() if held_out and n <= agent_calls}
    picks.update({k: 'cut' for k in cut})
    picks.update({k: 'looped' for k in looped})
    return picks


def cap_prompts(rows: list[dict], cap: int) -> list[dict]:
    """ROWS with at most CAP cut or looped prompts, those first in a fixed hash order of their names, so the pick
    does not depend on the order the runs were read in; the rows keep their file order."""
    late = sorted((r for r in rows if r['kind'] in LATE_KINDS),
                  key=lambda r: hashlib.sha256(f'guard:{r["name"]}'.encode()).hexdigest())
    dropped = {id(r) for r in late[cap:]}
    return [r for r in rows if id(r) not in dropped]


def cmd_prompts(args) -> int:
    sys.path.insert(0, str(HERE.parent))
    import train_exclude as te
    import train_render as tr
    import train_select as ts

    # A prompt's name is its session id, which does not name the run folder, so the bundle's origin check cannot see
    # a competition or fresh run; it is refused here by its folder.
    refused = [run for run in args.served if any(piece in str(Path(run).resolve()).lower()
                                                 for piece in REFUSED_SOURCES)]
    if refused:
        raise SystemExit(f'--served {", ".join(refused)}: a competition or fresh task\'s run '
                         f'({" or ".join(REFUSED_SOURCES)} in its path) gives no guard prompt')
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
        cut = {i for i, t in enumerate(thoughts) if count(t) >= THOUGHT_BUDGET - THOUGHT_MARGIN}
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
    late = sum(kinds[k] for k in LATE_KINDS)
    rows = cap_prompts(rows, args.cut_cap)
    kinds = Counter(r['kind'] for r in rows)
    print(f'{late} cut or looped calls found, {sum(kinds[k] for k in LATE_KINDS)} kept (--cut-cap {args.cut_cap})')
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


def batch_order(prompts: list[dict], size: int) -> list[list[int]]:
    """Batches of prompt indices, each of one group (the ordinary prompts, or the cut and looped ones) by length, the
    two groups taking turns while both last."""
    def batches(late: bool) -> list[list[int]]:
        found = sorted((i for i, p in enumerate(prompts) if (p['kind'] in LATE_KINDS) == late),
                       key=lambda i: len(prompts[i]['input_ids']))
        return [found[i:i + size] for i in range(0, len(found), size)]

    ordinary, late = batches(False), batches(True)
    turns = [b for pair in zip(ordinary, late) for b in pair]
    shorter = min(len(ordinary), len(late))
    return turns + ordinary[shorter:] + late[shorter:]


def smoke_picks(prompts: list[dict]) -> list[int]:
    lengths = [len(p['input_ids']) for p in prompts]
    return [lengths.index(max(lengths)), lengths.index(min(lengths))]


def smoke_problems(rows: list[dict], arms: list[str], names: list[str], samples: int) -> list[str]:
    """What the smoke run failed to show: every arm wrote SAMPLES answers per prompt, each with a generated token,
    and every adapter arm answered at least one sample unlike the base."""
    problems = []
    by_arm = {arm: [r for r in rows if r['arm'] == arm] for arm in arms}
    base = {(r['prompt'], r['sample']): r['text'] for r in by_arm[BASE]}
    for arm, found in by_arm.items():
        if len(found) != len(names) * samples:
            problems.append(f'{arm}: {len(found)} samples, expected {len(names) * samples}')
            continue
        empty = sum(1 for r in found if not r['generated'])
        if empty:
            problems.append(f'{arm}: {empty} samples generated no token')
        elif arm != BASE and all(base.get((r['prompt'], r['sample'])) == r['text'] for r in found):
            problems.append(f'{arm} answers every sample as the base does: the adapter is not applied')
    return problems


def load_guard(args) -> tuple:
    """The prompts, checked against the model's tokenizer, the model with the adapter, its rank, a decoder, and the
    time the load started."""
    from tokenizers import Tokenizer

    sys.path.insert(0, str(HERE))
    import train_lora as tl

    prompts = read_jsonl(args.prompts)
    tokenizer_path = Path(args.model) / 'tokenizer.json'
    digest = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    stale = [p['name'] for p in prompts if p.get('tokenizer_sha256') != digest]
    if stale:
        raise SystemExit(f'{len(stale)} prompts were encoded with another tokenizer than {tokenizer_path} ({digest})')
    rank = json.loads((Path(args.adapter) / 'adapter_config.json').read_text())['r']
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    # The markers are special tokens, and judge reads the calls and stops by them.
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)  # noqa: E731
    started = time.time()
    model = tl.load_exported(tl.load_base(Path(args.model), args.device), Path(args.adapter))
    for config in (model.config, model.config.get_text_config()):
        config.use_cache = True
    model.eval()
    return prompts, model, rank, decode, started, tl


def sample_batch(model, tl, prompts: list[dict], batch: list[int], arm: str, alpha: int | None, rank: int,
                 args, decode, seed: int) -> list[dict]:
    """The rows of one arm on one batch, sampled from the left-padded prompts."""
    import torch

    width = max(len(prompts[i]['input_ids']) for i in batch)
    ids = torch.tensor([[PAD] * (width - len(prompts[i]['input_ids'])) + prompts[i]['input_ids'] for i in batch])
    mask = (torch.arange(width)[None, :] >= torch.tensor([width - len(prompts[i]['input_ids']) for i in batch])
            [:, None]).long()
    torch.manual_seed(seed)
    options = dict(input_ids=ids.to(tl._input_device(model)), attention_mask=mask.to(tl._input_device(model)),
                   do_sample=True, **SAMPLING, max_new_tokens=THOUGHT_BUDGET + 1 + AFTER_THOUGHT,
                   num_return_sequences=args.samples, eos_token_id=[TOOL_RESPONSE, TURN_END],
                   pad_token_id=PAD, use_cache=True, logits_processor=[budget_processor(width, THOUGHT_BUDGET)])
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
    return lines


def append_lines(out: Path, lines: list[dict]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('a') as f:
        f.write(''.join(json.dumps(line) + '\n' for line in lines))


def arms_of(args) -> list[tuple[str, int | None]]:
    return [(BASE, None)] + [(f'alpha{a}', a) for a in (int(x) for x in args.alphas.split(','))]


def peak_memory() -> str:
    import torch
    if not torch.cuda.is_available():
        return 'peak_gib=none'
    return 'peak_gib=' + ','.join(f'{torch.cuda.max_memory_allocated(i) / 2**30:.1f}'
                                  for i in range(torch.cuda.device_count()))


def cmd_smoke(args) -> int:
    prompts, model, rank, decode, started, tl = load_guard(args)
    batch = smoke_picks(prompts)
    arms = arms_of(args)
    print(f'smoke: loaded in {time.time() - started:.0f} s; prompts {", ".join(prompts[i]["name"] for i in batch)} '
          f'of {", ".join(str(len(prompts[i]["input_ids"])) for i in batch)} tokens; arms '
          f'{", ".join(a for a, _ in arms)}, {args.samples} samples each', flush=True)
    rows = []
    for arm, alpha in arms:
        began = time.time()
        try:
            lines = sample_batch(model, tl, prompts, batch, arm, alpha, rank, args, decode, args.seed * 1000)
        except Exception as exc:
            print(f'smoke: {arm} ERROR {type(exc).__name__}: {str(exc)[:300]}', flush=True)
            print('smoke: FAIL')
            return 1
        seconds = time.time() - began
        made = sum(x['generated'] for x in lines)
        append_lines(Path(args.out), lines)
        rows += lines
        print(f'smoke: {arm}: {len(lines)} samples, {made} tokens in {seconds:.0f} s, {made / seconds:.1f} tokens/s, '
              f'longest answer {max(x["generated"] for x in lines)} tokens, {peak_memory()}', flush=True)
    problems = smoke_problems(rows, [a for a, _ in arms], [prompts[i]['name'] for i in batch], args.samples)
    for problem in problems:
        print(f'smoke: {problem}')
    print('smoke: FAIL' if problems else 'smoke: PASS')
    return 1 if problems else 0


def cmd_run(args) -> int:
    prompts, model, rank, decode, started, tl = load_guard(args)
    arms = arms_of(args)
    batches = batch_order(prompts, args.batch)
    print(f'guard: loaded in {time.time() - started:.0f} s; {len(prompts)} prompts in {len(batches)} batches, arms '
          f'{", ".join(a for a, _ in arms)}, {args.samples} samples each, time limit {args.time_limit_minutes:g} '
          f'minutes', flush=True)
    out = Path(args.out)
    for b, batch in enumerate(batches):
        if (time.time() - started) / 60 > args.time_limit_minutes:
            print(f'guard: time limit reached before batch {b + 1} of {len(batches)}', flush=True)
            break
        for arm, alpha in arms:
            began = time.time()
            lines = sample_batch(model, tl, prompts, batch, arm, alpha, rank, args, decode, args.seed * 1000 + b)
            append_lines(out, lines)
            print(f'guard: batch {b + 1}/{len(batches)} {arm}: {len(lines)} samples, '
                  f'{sum(x["generated"] for x in lines)} tokens in {time.time() - began:.0f} s, {peak_memory()}',
                  flush=True)
    return cmd_judge(argparse.Namespace(samples=str(out)))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prompts', help='the guard prompts of the held-out projects, as token ids')
    p.add_argument('--served', action='append', required=True, help='pulled served run; repeat')
    p.add_argument('--provenance', required=True, help='<set>.provenance.jsonl of tools/train_select.py build')
    p.add_argument('--template', required=True)
    p.add_argument('--tokenizer', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--cut-cap', type=int, default=CUT_CAP, help='most cut or looped prompts kept')
    p.add_argument('--pool', default=str(HERE.parent.parent / 'data' / 'train' / 'pool.jsonl'))
    p.add_argument('--bench-val', default=str(HERE.parent.parent / 'results' / 'bench' / 'bench-val.txt'))
    p.set_defaults(func=cmd_prompts)
    sampling = argparse.ArgumentParser(add_help=False)
    sampling.add_argument('--model', required=True)
    sampling.add_argument('--adapter', required=True, help='an exported adapter folder; its lora_alpha is replaced '
                                                           'per arm')
    sampling.add_argument('--prompts', required=True)
    sampling.add_argument('--out', required=True, help='samples file, appended to')
    sampling.add_argument('--alphas', default='16', help='adapter strengths beside the base, comma separated')
    sampling.add_argument('--samples', type=int, default=2)
    sampling.add_argument('--seed', type=int, default=0)
    sampling.add_argument('--device', default='cuda')
    sm = sub.add_parser('smoke', parents=[sampling], help='two prompts through every arm, before training')
    sm.set_defaults(func=cmd_smoke)
    r = sub.add_parser('run', parents=[sampling], help='sample the arms on the training card, then judge')
    r.add_argument('--batch', type=int, default=4)
    r.add_argument('--time-limit-minutes', type=float, default=TIME_LIMIT_MINUTES,
                   help='no batch starts past this many minutes from the start, load included')
    r.set_defaults(func=cmd_run)
    j = sub.add_parser('judge', help='the verdict of a samples file')
    j.add_argument('samples')
    j.set_defaults(func=cmd_judge)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
