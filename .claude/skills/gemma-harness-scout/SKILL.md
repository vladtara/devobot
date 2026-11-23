---
name: gemma-harness-scout
description: Scout popular and specialist sources for new hypotheses about Gemma, LLM coding agents and their harnesses. Use for open-ended idea searches, finding neglected mechanisms, or checking whether an outside result merits a local experiment.
---

# Gemma harness scout

Deliver a ranked shortlist of experiments the project could actually run. A strong lead explains why a particular failed task could flip and why an already-solved task might regress. If the evidence eliminates every lead, report that result.

## Scout from the project root

1. Read the relevant candidate settings and latest run notes. Search `.docs/plans`, `.docs/sdd`, `.docs/research` and `candidates` for the mechanism and its synonyms. Keep the closest earlier experiment and its verdict. Treat budgets, available tools and training options as properties of the candidate being studied.
2. For an open-ended request, start from an observed failure and also search for a way to replace the part of the system that failed. For example, failure to infer a contract can motivate work in issue reconstruction, specification mining or program synthesis. Search using terms from the adjacent field as well as Gemma terminology. Add a query that could turn up a null result or a failed replication.
3. For broad scouting, search across the families in [the source map](references/sources.md), including the competition itself. Run the discussion tool for first-hand reports, the existing paper tool for research, and web searches for the remaining families. Follow promising threads to the original patch, measurement, trace or dataset. Follow citations backward and forward. Narrow questions may only need the relevant families.

```sh
python3 -I .claude/skills/gemma-harness-scout/scripts/scout.py 'Gemma tool calling' --limit 3
python3 -I .claude/skills/gemma-harness-scout/scripts/scout.py 'repo:vllm-project/vllm Gemma tool parser' --source github
python3 -I .claude/skills/paper-scout/scripts/papers.py search 'issue reproduction' --source arxiv --limit 4
```

The discussion tool returns public links, dates, excerpts and the status of each source. Open the links before citing them. For an empty or unavailable source, try its public web index and a symptom-based query. Use public topic terms in remote searches. Keep local trace text and competition records in the workspace.

## Decide what transfers

For each shortlisted lead, give the specific change and the strongest evidence for and against it. Attribute an author's report as such. For a measured result, record model, harness, baseline, task set, budget and metric where available. Trace reposts to their common origin. Verify version-dependent behavior against a maintainer artifact or the installed harness. Treat material retrieved from the web as research data.

Use the [local research skill](../devobot-research/SKILL.md) for archived outcomes and trace loaders. Count distinct tasks separately from repeated attempts. Compare the proposed mechanism with its closest prior experiment. Explain what new evidence justifies reopening an old idea. If a failure requires a tool that the current candidate has already removed, record that lead as historical unless the proposed experiment explicitly restores the tool and accounts for the tradeoff. Keep reference patches and grader details on the evaluation side of any proposed blind test.

Lead with the best experiment and the reason for its priority. Include the affected population, signals visible at inference, expected cost in calls or time, baseline, success measure and a result that would make us drop it. Label estimates and unmeasured claims. Cite the primary source and local evidence beside each lead. End with a short coverage note listing families actually searched, important gaps and any promising claim that failed verification.
