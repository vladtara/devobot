import json
import subprocess

import pytest

import drift_check


def test_parse_wheel_name_plain():
    assert drift_check.parse_wheel_name('swegemma-0.2.11-py3-none-any.whl') == ('swegemma', '0.2.11')


def test_parse_wheel_name_normalizes_underscores():
    assert drift_check.parse_wheel_name('adk_submission-0.2.13-py3-none-any.whl') == ('adk-submission', '0.2.13')
    assert drift_check.parse_wheel_name('adk_eval_core-0.1.0-py3-none-any.whl') == ('adk-eval-core', '0.1.0')


def test_parse_wheel_name_post_release_with_platform_tags():
    name = 'xgrammar-0.2.5.post1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl'
    assert drift_check.parse_wheel_name(name) == ('xgrammar', '0.2.5.post1')


def test_parse_wheel_name_rejects_non_wheels():
    assert drift_check.parse_wheel_name('README.md') is None
    assert drift_check.parse_wheel_name('swegemma-0.2.11.tar.gz') is None


FILES = [
    'adk_eval_core-0.1.0-py3-none-any.whl',
    'adk_submission-0.2.13-py3-none-any.whl',
    'swegemma-0.2.11-py3-none-any.whl',
    'anthropic-1.4.0-py3-none-any.whl',
]


def test_wheelhouse_versions_keeps_only_tracked_packages():
    assert drift_check.wheelhouse_versions(FILES) == {
        'swegemma': '0.2.11',
        'adk-submission': '0.2.13',
        'adk-eval-core': '0.1.0',
    }


def test_compare_all_match():
    installed = {'swegemma': '0.2.11', 'adk-submission': '0.2.13', 'adk-eval-core': '0.1.0'}
    rows = drift_check.compare(drift_check.wheelhouse_versions(FILES), installed)
    assert [r['package'] for r in rows] == ['swegemma', 'adk-submission', 'adk-eval-core']
    assert all(r['match'] for r in rows)
    assert drift_check.exit_code(rows) == 0


def test_compare_flags_version_difference():
    installed = {'swegemma': '0.2.12', 'adk-submission': '0.2.13', 'adk-eval-core': '0.1.0'}
    rows = drift_check.compare(drift_check.wheelhouse_versions(FILES), installed)
    assert [r['match'] for r in rows] == [False, True, True]
    assert drift_check.exit_code(rows) == 1


def test_compare_missing_wheel_counts_as_drift():
    installed = {'swegemma': '0.2.11', 'adk-submission': '0.2.13', 'adk-eval-core': '0.1.0'}
    rows = drift_check.compare(drift_check.wheelhouse_versions(FILES[:2]), installed)
    assert rows[0]['wheelhouse'] is None
    assert rows[0]['match'] is False
    assert drift_check.exit_code(rows) == 1


def test_format_lines_one_per_package():
    rows = [
        {'package': 'swegemma', 'wheelhouse': '0.2.11', 'installed': '0.2.11', 'match': True},
        {'package': 'adk-submission', 'wheelhouse': '0.2.14', 'installed': '0.2.13', 'match': False},
        {'package': 'adk-eval-core', 'wheelhouse': None, 'installed': '0.1.0', 'match': False},
    ]
    lines = drift_check.format_lines(rows)
    assert len(lines) == 3
    assert lines[0].startswith('ok') and 'swegemma' in lines[0]
    assert lines[1].startswith('DRIFT') and '0.2.14' in lines[1] and '0.2.13' in lines[1]
    assert 'missing' in lines[2]
    json.dumps(rows)


def test_parse_listing_page_reads_names_and_token():
    text = (
        'Next Page Token = abc123\n'
        'name        size  creationDate\n'
        '----------  ----  ------------\n'
        'a-1.0-py3-none-any.whl  10  2026-10-12 19:51:41.560000\n'
        'b-2.0-py3-none-any.whl  20  2026-10-12 19:51:41.999000\n'
    )
    names, token = drift_check.parse_listing_page(text)
    assert names == ['a-1.0-py3-none-any.whl', 'b-2.0-py3-none-any.whl']
    assert token == 'abc123'


def missing_cli(*args, **kwargs):
    raise FileNotFoundError(2, 'No such file or directory', 'kaggle')


def failing_cli(cmd, **kwargs):
    raise subprocess.CalledProcessError(1, cmd, output='', stderr='401 - Unauthorized\nmore detail\n')


@pytest.mark.parametrize('run, message', [(missing_cli, 'kaggle CLI was not found'), (failing_cli, '401')])
def test_failed_kaggle_call_exits_2_not_1(monkeypatch, capsys, run, message):
    monkeypatch.setattr(drift_check.subprocess, 'run', run)
    assert drift_check.main([]) == 2
    captured = capsys.readouterr()
    assert captured.out == '' and captured.err.count('\n') == 1 and message in captured.err


def test_parse_listing_page_last_page_has_no_token():
    text = 'name  size  creationDate\n----  ----  ----\nc-3.0-py3-none-any.whl  5  2026-10-12 19:51:41\n'
    names, token = drift_check.parse_listing_page(text)
    assert names == ['c-3.0-py3-none-any.whl']
    assert token is None
