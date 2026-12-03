# Notice

This data set is derived from two sources.

- The Kaggle dataset `dmitriigluzdov/gemma-4-task-soundness-and-local-results` (CC BY 4.0): the choice of the sound tasks, their issue statements, base commits, trees, repository licences and canonical repository names.
- The collection `whitecircle/swe-rebench-v2-clean-python-tasks` on Hugging Face at revision `17038e42a5a92252531a7fa4be271cb97c6a936d` (CC-BY-4.0, derived from SWE-rebench V2): the task rows, including the pull request descriptions.

The snapshots hold source code of these repositories at the base commits, under their own licences:

- apiflask/apiflask: MIT, 5 tasks
- audreyr/cookiecutter (now cookiecutter/cookiecutter): BSD-3-Clause, 2 tasks
- brettcannon/gidgethub (now gidgethub/gidgethub): Apache-2.0, 4 tasks
- callowayproject/bump-my-version: MIT, 2 tasks
- cloudtools/troposphere: BSD-2-Clause, 5 tasks
- delgan/loguru: MIT, 6 tasks
- digitalocean/pynetbox (now netbox-community/pynetbox): Apache-2.0, 4 tasks
- django/asgiref: BSD-3-Clause, 1 task
- django/channels: BSD-3-Clause, 1 task
- dpkp/kafka-python: Apache-2.0, 3 tasks
- dynaconf/dynaconf: MIT, 5 tasks
- googleapis/python-api-core: Apache-2.0, 3 tasks
- ipython/traitlets: BSD-3-Clause, 4 tasks
- jazzband/tablib: MIT, 4 tasks
- joke2k/faker: MIT, 1 task
- jsonpickle/jsonpickle: BSD-3-Clause, 1 task
- kayak/pypika: Apache-2.0, 1 task
- matthewwithanm/python-markdownify: MIT, 2 tasks
- more-itertools/more-itertools: MIT, 10 tasks
- mpmath/mpmath: BSD-3-Clause, 10 tasks
- narwhals-dev/narwhals: MIT, 4 tasks
- pallets/click: BSD-3-Clause, 10 tasks
- pallets/jinja: BSD-3-Clause, 10 tasks
- pallets/werkzeug: BSD-3-Clause, 6 tasks
- pycqa/docformatter: MIT, 8 tasks
- pycqa/pyflakes: MIT, 9 tasks
- python-attrs/attrs: MIT, 10 tasks
- python-babel/babel: BSD-3-Clause, 1 task
- python-markdown/markdown: BSD-3-Clause, 1 task
- python-semver/python-semver: BSD-3-Clause, 10 tasks
- slackapi/python-slack-sdk: MIT, 4 tasks
- timothycrosley/isort (now pycqa/isort): MIT, 4 tasks
- tox-dev/pipdeptree: MIT, 3 tasks
- wntrblm/nox: Apache-2.0, 2 tasks
- wtforms/wtforms (now pallets-eco/wtforms): BSD-3-Clause, 9 tasks

Changes we made:

- Snapshots rebuilt from GitHub at the base commits as a work tree with `.git` (one shallow commit, the agent identity in `.git/config`), instead of `git archive` tarballs. Commit and tree are checked against the dataset manifest.
- `tasks_pr.jsonl` takes its statements from the upstream `pr_description` (title, a blank line, the body); `tasks_issue.jsonl` keeps the issue texts.
- Gold patches are kept apart in `gold.jsonl`; both task files carry an empty `patch`. `FAIL_TO_PASS` and `PASS_TO_PASS` are left out of the task files.
