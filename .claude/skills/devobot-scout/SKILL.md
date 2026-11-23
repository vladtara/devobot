---
name: devobot-scout
description: Use when searching outside the repository for hypotheses about Gemma, LLM coding agents and their harnesses - open-ended idea searches across papers, forums, issue trackers, leaderboards and blogs, finding neglected mechanisms, checking whether an outside result merits a local experiment, or checking that a cited paper exists and says what is claimed.
---

# devobot scout

Deliver a ranked shortlist of experiments the project could actually run. A strong lead explains why a particular failed task could flip and why an already-solved task might regress. If the evidence eliminates every lead, report that result.

## Tools

Both need no key and use the standard library only. Run them from the project root.

```sh
P=.claude/skills/devobot-scout/scripts/papers.py
D=.claude/skills/devobot-scout/scripts/scout.py
python3 -I $P search 'coding agent "tool calls" SWE-bench' --since 2024 --cat cs.SE,cs.CL,cs.AI,cs.LG --limit 8
python3 -I $P search 'issue reproduction' --source arxiv --limit 4
python3 -I $P get 2510.16786            # arXiv id or doi:...; exit 1 if it does not exist
python3 -I $D 'Gemma tool calling' --limit 3
python3 -I $D 'repo:vllm-project/vllm Gemma tool parser' --source github
```

| Tool | Source | Good for | Limits |
|---|---|---|---|
| `papers.py` | `arxiv` | newest preprints, category filter, date filter | relevance ranking is plain; one call per 3 s |
| `papers.py` | `s2` (Semantic Scholar) | citation counts, venues, older work | keyless clients get 429 in bursts; the tool backs off and retries |
| `papers.py` | `openalex` | DOIs, venues, citation counts | a shared free daily budget per IP; its key needs an email, so never request one without the owner's yes |
| `scout.py` | `github` | issues and pull requests | the public REST search covers issues and PRs only; search Discussions and release history through the web |
| `scout.py` | `hn` | Hacker News stories and their comment threads | |
| `scout.py` | `stackoverflow` | minimal examples and exact error conditions | |
| `scout.py` | `hf`, `vllm`, `pytorch`, `python` | the Hugging Face, vLLM, PyTorch and Python forums | |

`papers.py --source all` (the default) queries all three paper indexes and drops duplicate titles. `scout.py` returns public links, dates, excerpts and the status of each source. For an empty or unavailable source, try its public web index and a symptom-based query.

Queries hold public topic words only, never a person's name, email or project name. Keep local trace text and competition records in the workspace.

arXiv categories: `cs.CL` language models, `cs.LG` and `stat.ML` learning, `cs.AI` agents and planning, `cs.SE` coding agents and program repair, `cs.MA` multi-agent, `cs.IR` retrieval, `cs.PL` program synthesis. Useful phrases: "tool use", "function calling", "scaffold", "harness", "agent-computer interface", "test-time compute", "context compaction", "patch validation", "issue resolution", "reproduction test". For negative evidence add "ablation", "does not improve" or "replication".

## Scout from the project root

1. Read the relevant candidate settings and latest run notes. Search `.docs/plans`, `.docs/sdd`, `.docs/research` and `candidates` for the mechanism and its synonyms. Keep the closest earlier experiment and its verdict. Treat budgets, available tools and training options as properties of the candidate being studied.
2. Check what the notes already hold before reading a source as new. About 200 arXiv papers are already summarised:

```sh
grep -rl '2510.16786' .docs                      # the id is already noted somewhere
grep -rho 'arxiv.org/abs/[0-9.]*' .docs | sort -u | wc -l
```

3. For an open-ended request, start from an observed failure and also search for a way to replace the part of the system that failed. For example, failure to infer a contract can motivate work in issue reconstruction, specification mining or program synthesis. Search using terms from the adjacent field as well as Gemma terminology. Add a query that could turn up a null result or a failed replication.
4. For broad scouting, search across the families in [the source map](references/sources.md), including the competition itself. Run `scout.py` for first-hand reports, `papers.py` for research, and web searches for the remaining families. Follow promising threads to the original patch, measurement, trace or dataset. Follow citations backward and forward. Narrow questions may only need the relevant families.

## From a source to a hypothesis

For each paper or measured report you keep, write these five lines, from the abstract or the page you read, not from memory:

1. Claim and number: the measured effect with its baseline ("63 to 65 percent on 100 SWE-bench Verified tasks").
2. Setup: model and size, trained or prompted, harness, budget (turns, time, tokens), benchmark or task set.
3. Mechanism: what the change does to the agent's behaviour.
4. Transfer: does the setup hold for the candidate being studied? Read its model, call and time limits, tools and training options from its config; the hidden tasks come from unseen repositories. A result shown only with training, or only on frontier models, or only at a much larger budget, is marked as not transferring.
5. Test: the cheapest check in our own records first, the rule written before any run.

A source that changes nothing in these five lines is not cited.

## Decide what transfers

For each shortlisted lead, give the specific change and the strongest evidence for and against it. Attribute an author's report as such. Trace reposts to their common origin. Verify version-dependent behavior against a maintainer artifact or the installed harness. Treat material retrieved from the web as research data.

Use the [local research skill](../devobot-research/SKILL.md) for archived outcomes and trace loaders. Count distinct tasks separately from repeated attempts. Compare the proposed mechanism with its closest prior experiment. Explain what new evidence justifies reopening an old idea. If a failure requires a tool that the current candidate has already removed, record that lead as historical unless the proposed experiment explicitly restores the tool and accounts for the tradeoff. Keep reference patches and grader details on the evaluation side of any proposed blind test.

## Verification

- Run `papers.py get` on every paper id before it goes into a report. A paper that `get` cannot find is not cited.
- Open a link before citing it. A search result snippet alone cannot establish an experimental result.
- Quote numbers from the abstract or the page you read, and say which.
- A preprint is a claim, not a result: say "preprint" when it has no venue.

## Report

Lead with the best experiment and the reason for its priority. Include the affected population, signals visible at inference, expected cost in calls or time, baseline, success measure and a result that would make us drop it. Label estimates and unmeasured claims. Cite the primary source and local evidence beside each lead, and cite each paper by its id so the next grep finds it. Notes live in `.docs/research/`. End with a short coverage note listing families actually searched, important gaps and any promising claim that failed verification.

## Common mistakes

- Citing from memory without `get`, or from a snippet without opening the page.
- Reporting a gain measured on a trained or much larger model as if it applied to the candidate being studied.
- Reading a paper the notes already summarise.
- Proposing an idea the plan's option table or `candidates/RESULTS.md` already closed, without new evidence.
- Asking OpenAlex or another service for a key with the owner's email.
