import json

import train_exclude as te

MANIFEST = {'tasks': {'pallets__click-2800': {'repo': 'pallets/click', 'canonical_repo': 'pallets/click',
                                              'base_commit': 'a' * 40},
                      'old__markdownify-152': {'repo': 'old/markdownify', 'canonical_repo': 'new/python-markdownify',
                                               'base_commit': 'b' * 40}}}
COMPETITION = [{'instance_id': 'rich_3043', 'repo': 'Textualize/rich', 'base_commit': 'c' * 40,
                'patch': '--- a/x\n+++ b/x\n@@\n+    return 1\n'}]
GOLD = {'pallets__click-2800': '--- a/y\n+++ b/y\n@@\n+value = compute()\n-old\n'}
BLOCKS = te.build_blocks(MANIFEST, COMPETITION, GOLD, packages=frozenset({'rich', 'src/click'}))


def row(**over):
    base = {'instance_id': 'someone__tool-7', 'repo': 'someone/tool', 'base_commit': 'd' * 40, 'license': 'MIT',
            'patch': 'diff --git a/z b/z\n+x = 1\n'}
    return {**base, **over}


def test_a_clean_row_passes():
    assert te.row_reason(row(), BLOCKS) is None and te.pool_reason(row()) is None


def test_both_spellings_of_a_renamed_repository_are_blocked():
    assert te.row_reason(row(repo='Old/Markdownify'), BLOCKS) == 'repo'
    assert te.row_reason(row(repo='new/python-markdownify'), BLOCKS) == 'repo'
    assert te.row_reason(row(repo='willmcgugan/rich'), BLOCKS) == 'repo'


def test_a_fork_under_another_owner_is_blocked_by_project_name():
    assert te.row_reason(row(repo='forker/click'), BLOCKS) == 'project'


def test_a_validation_base_commit_is_blocked_whatever_the_repository_says():
    assert te.row_reason(row(base_commit='c' * 40), BLOCKS) == 'commit'


def test_a_row_with_the_added_lines_of_a_validation_gold_patch_is_blocked():
    copied = 'diff --git a/q b/q\n--- a/q\n+++ b/q\n@@\n+value = compute()\n'
    assert te.row_reason(row(patch=copied), BLOCKS) == 'gold-equal'


def test_a_row_without_a_repository_is_never_accepted():
    assert te.row_reason(row(repo=None), BLOCKS) == 'no-repo'
    assert te.row_reason(row(repo='tool'), BLOCKS) == 'no-repo'


def test_tool_paths_in_a_blocked_package_drop_the_session():
    assert te.paths_reason(['README.md', '/workspace/rich/console.py'], BLOCKS) == 'package-path'
    assert te.paths_reason(['./src/click/core.py'], BLOCKS) == 'package-path'
    assert te.paths_reason(['src/tool/core.py', 'tests/test_rich.py'], BLOCKS) is None


def test_pool_filters_and_counts_per_clause():
    rows = [row(), row(repo='pallets/click'), row(license='GPL-3.0'), row(patch='x' * 9000), row(repo=None)]
    kept, reasons = te.split_rows(rows, BLOCKS)
    assert len(kept) == 1 and dict(reasons) == {'repo': 1, 'licence': 1, 'patch-size': 1, 'no-repo': 1}


def test_the_former_name_of_a_renamed_validation_repository_is_blocked():
    assert te.row_reason(row(repo='slackapi/python-slackclient'), BLOCKS) == 'repo'


def test_a_row_whose_gold_or_test_patch_touches_a_blocked_package_is_blocked():
    gold = 'diff --git a/src/click/core.py b/src/click/core.py\n+++ b/src/click/core.py\n+y = 2\n'
    test = 'diff --git a/rich/console.py b/rich/console.py\n+z = 3\n'
    assert te.row_reason(row(patch=gold), BLOCKS) == 'patch-package'
    assert te.row_reason(row(test_patch=test), BLOCKS) == 'patch-package'
    assert te.row_reason(row(test_patch='diff --git a/tests/test_rich.py b/tests/test_rich.py\n+w = 4\n'),
                         BLOCKS) is None
    kept, reasons = te.split_rows([row(), row(patch=gold)], BLOCKS)
    assert len(kept) == 1 and dict(reasons) == {'patch-package': 1}


def test_a_validation_pull_request_of_the_same_project_is_blocked():
    # build_blocks puts every pull pair's project in projects too, so the pull clause is reached only on its own.
    blocks = te.Blocks(repos=frozenset(), projects=frozenset(), commits=frozenset(),
                       pulls=frozenset({('tool', 7)}), gold=frozenset(), packages=frozenset())
    assert te.row_reason(row(), blocks) == 'pull'
    assert te.row_reason(row(instance_id='someone__tool-8'), blocks) is None


def test_a_validation_patch_that_adds_no_line_does_not_block_deleting_patches():
    blocks = te.build_blocks(MANIFEST, COMPETITION, {'pallets__click-2800': '--- a/y\n+++ b/y\n@@\n-old\n'})
    assert frozenset() not in blocks.gold
    assert te.row_reason(row(patch='diff --git a/z b/z\n--- a/z\n+++ b/z\n@@\n-gone\n'), blocks) is None


def test_the_package_list_drops_generic_names_and_keeps_the_rest():
    archives = [['./pkg/__init__.py', './tests/__init__.py', './src/utils/__init__.py', './README.md'],
                ['proj/__init__.py', 'google/__init__.py', 'src/lib/__init__.py', 'src/lib/sub/__init__.py']]
    kept, dropped = te.package_list(archives)
    assert kept == ['pkg', 'proj', 'src/lib'] and dropped == ['google', 'src/utils', 'tests']


def test_the_real_package_list_keeps_validation_packages_and_drops_generic_names():
    packages = set(json.loads(te.PACKAGES_FILE.read_text())['packages'])
    assert {'rich', 'fastapi', 'src/requests', 'src/httpx', 'src/click'} <= packages
    assert not packages & te.GENERIC_DIRS
    assert not {p.removeprefix('src/') for p in packages} & te.GENERIC_DIRS
