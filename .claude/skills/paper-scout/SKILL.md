---
name: paper-scout
description: Use when looking for papers, measured results or testable hypotheses in computer science and machine learning - transformers, large language models, coding agents, agent systems, tool use, agent harnesses and scaffolds, SWE-bench-style evaluation - or when checking that a cited paper exists and says what is claimed.
---

# Paper scout

Find papers through free public APIs, verify each one before citing it, and turn a measured result into a hypothesis that can be tested here. The tool needs no key and uses the standard library only.

## Tool

```sh
S=.claude/skills/paper-scout/scripts/papers.py
python3 -I $S search 'coding agent "tool calls" SWE-bench' --since 2024 --cat cs.SE,cs.CL,cs.AI,cs.LG --limit 8
python3 -I $S search 'agent harness context compaction' --source arxiv --since 2025
python3 -I $S get 2510.16786            # arXiv id or doi:...; exit 1 if it does not exist
```

| Source | Good for | Limits |
|---|---|---|
| `arxiv` | newest preprints, category filter, date filter | relevance ranking is plain; one call per 3 s |
| `s2` (Semantic Scholar) | citation counts, venues, older work | keyless clients get 429 in bursts; the tool backs off and retries |
| `openalex` | DOIs, venues, citation counts | a shared free daily budget per IP; its key needs an email, so never request one without the owner's yes |

`--source all` (the default) queries all three and drops duplicate titles. Queries hold topic words only, never a person's name, email or project name.

arXiv categories: `cs.CL` language models, `cs.LG` and `stat.ML` learning, `cs.AI` agents and planning, `cs.SE` coding agents and program repair, `cs.MA` multi-agent, `cs.IR` retrieval, `cs.PL` program synthesis. Useful phrases: "tool use", "function calling", "scaffold", "harness", "agent-computer interface", "test-time compute", "context compaction", "patch validation", "issue resolution", "reproduction test". For negative evidence add "ablation", "does not improve" or "replication".

## Before reading a paper as new

In devobot about 200 arXiv papers are already in the notes:

```sh
grep -rl '2510.16786' .docs                      # the id is already noted somewhere
grep -rho 'arxiv.org/abs/[0-9.]*' .docs | sort -u | wc -l
```

Notes live in `.docs/research/` (topic notes under `research_notes/`). Cite each paper you use by its id in your report, so the next grep finds it.

## From a paper to a hypothesis

For each paper you keep, write these five lines, from the abstract or the paper, not from memory:

1. Claim and number: the measured effect with its baseline ("63 to 65 percent on 100 SWE-bench Verified tasks").
2. Setup: model and size, trained or prompted, harness, budget (turns, time, tokens), benchmark.
3. Mechanism: what the change does to the agent's behaviour.
4. Transfer: does the setup hold here? Gemma 4 31B, prompt and command-template changes only (no training), 28 to 32 tool calls, 8 minutes, hidden tasks from unseen repositories. A result shown only with training, or only on frontier models, or only at a much larger budget, is marked as not transferring.
5. Test: the cheapest check in our own records first (see `devobot-research`), the rule written before any run.

A paper that changes nothing in these five lines is not cited.

## Verification

- Run `get` on every id before it goes into a report. A paper that `get` cannot find is not cited.
- Quote numbers from the abstract or the page you read, and say which.
- A preprint is a claim, not a result: say "preprint" when it has no venue.

## Common mistakes

- Citing from memory without `get`.
- Reporting a gain measured on a trained or much larger model as if it applied to a prompted 31B model.
- Reading a paper the notes already summarise.
- Asking OpenAlex or another service for a key with the owner's email.
