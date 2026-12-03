import io
import json
import tarfile
from pathlib import Path

import pytest

import locate_check as lc

SOURCE = 'def compression_wrapper(file_obj, mode):\n    return file_obj\n'
FILES = {
    'pkg/compression.py': SOURCE,
    'pkg/opener.py': 'from pkg import compression\n\n\ndef open_stream(raw):\n'
                     "    return compression.compression_wrapper(raw, 'rb')\n",
    'pkg/zebra.py': 'def stripes():\n    return 7\n',
    'tests/test_compression.py': 'def test_wrapper():\n    assert compression_wrapper(1, 2) == 1\n',
}
PATCH = ('diff --git a/CHANGELOG.md b/CHANGELOG.md\n--- a/CHANGELOG.md\n+++ b/CHANGELOG.md\n@@ -1 +1,2 @@\n+x\n'
         'diff --git a/pkg/compression.py b/pkg/compression.py\n--- a/pkg/compression.py\n'
         '+++ b/pkg/compression.py\n@@ -1 +1 @@\n-a\n+b\n'
         'diff --git a/pkg/added.py b/pkg/added.py\nnew file mode 100644\n--- /dev/null\n+++ b/pkg/added.py\n')


def archive(path: Path, files: dict[str, str]) -> Path:
    with tarfile.open(path, 'w:gz') as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def write_rows(path: Path, rows: list[dict]) -> Path:
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return path


@pytest.fixture
def data(tmp_path):
    snapshots = tmp_path / 'snapshots'
    snapshots.mkdir()
    archive(snapshots / 'acme__pkg-1.tgz', FILES)
    archive(snapshots / 'acme__pkg-2.tgz', FILES)
    tasks = tmp_path / 'tasks.txt'
    tasks.write_text('acme__pkg-1\nacme__pkg-2\n')
    rows = write_rows(tmp_path / 'rows.jsonl', [
        {'instance_id': 'acme__pkg-1', 'problem_statement': 'compression_wrapper drops the mode\n\nIt returns '
                                                            'file_obj.\n<!-- stripes stripes stripes -->'},
        {'instance_id': 'acme__pkg-2', 'problem_statement': 'stripes should return eight'},
        {'instance_id': 'other__repo-9', 'problem_statement': 'not in the list'}])
    gold = write_rows(tmp_path / 'gold.jsonl', [{'instance_id': 'acme__pkg-1', 'patch': PATCH},
                                                {'instance_id': 'acme__pkg-2', 'patch': PATCH}])
    return {'snapshots': snapshots, 'tasks': tasks, 'rows': rows, 'gold': gold, 'work': tmp_path / 'work'}


def test_patch_files_are_the_python_files_by_their_old_name():
    assert lc.patch_files(PATCH) == ['pkg/added.py', 'pkg/compression.py']
    assert lc.patch_files('') == []


def test_the_statement_splits_into_title_and_the_rest():
    assert lc.split_statement('  Title line\r\n\r\nBody one\nBody two\n') == ('Title line', '\r\nBody one\nBody two')
    title, body = lc.split_statement('Title\n' + 'é' * lc.MAX_TEXT_BYTES)
    assert title == 'Title' and len(body.encode()) <= lc.MAX_TEXT_BYTES and set(body) == {'é'}


def test_first_rank_is_one_based_and_zero_when_no_reference_is_ranked():
    assert lc.first_rank(['a.py', 'b.py', 'c.py'], ['c.py', 'b.py']) == 2
    assert lc.first_rank(['a.py'], ['z.py']) == 0 and lc.first_rank([], ['z.py']) == 0
    assert lc.paths_of('locate: no result (no source file matches the title)') == []


def test_a_snapshot_is_unpacked_once_into_its_own_new_directory(data):
    dest = lc.unpack(data['snapshots'] / 'acme__pkg-1.tgz', data['work'] / 'acme__pkg-1')
    assert (dest / 'pkg' / 'compression.py').read_text() == SOURCE
    (dest / 'marker').write_text('kept')
    assert lc.unpack(data['snapshots'] / 'acme__pkg-1.tgz', dest) == dest and (dest / 'marker').exists()
    (data['work'] / 'acme__pkg-2.part').mkdir()
    with pytest.raises(SystemExit, match='interrupted'):
        lc.unpack(data['snapshots'] / 'acme__pkg-2.tgz', data['work'] / 'acme__pkg-2')


def test_a_snapshot_that_names_a_path_outside_its_directory_is_refused(tmp_path):
    bad = archive(tmp_path / 'bad.tgz', {'../escaped.py': 'x = 1\n'})
    with pytest.raises(tarfile.FilterError):
        lc.unpack(bad, tmp_path / 'work' / 'bad')
    assert not (tmp_path / 'work' / 'escaped.py').exists() and not (tmp_path / 'work' / 'bad').exists()


def test_a_task_is_scored_against_the_reference_files_that_exist_in_the_snapshot(data):
    row = lc.check_task('acme__pkg-1', 'compression_wrapper drops the mode\n\nIt returns file_obj.', PATCH,
                        lc.SCRIPT, data['snapshots'], data['work'])
    assert row['task'] == 'acme__pkg-1' and row['source_files'] == 3 and row['reference_files'] == 1
    assert row['rank_title'] == 1 and row['rank_statement'] == 1
    assert 0 < row['chars_default'] < row['chars_evidence'] <= 6000
    assert row['callers'] == 1 and row['tests'] == 1
    miss = lc.check_task('acme__pkg-2', 'stripes should return eight', PATCH, lc.SCRIPT, data['snapshots'],
                         data['work'])
    assert miss['rank_title'] == 2 and miss['rank_statement'] == 2


def test_a_script_that_fails_stops_the_check(data, tmp_path):
    broken = tmp_path / 'broken.py'
    broken.write_text('import sys\nsys.stderr.write("boom")\n')
    with pytest.raises(SystemExit, match='empty stderr'):
        lc.check_task('acme__pkg-1', 'title', PATCH, broken, data['snapshots'], data['work'])


def rows():
    return [{'task': 'a', 'source_files': 10, 'reference_files': 1, 'rank_title': 1, 'rank_statement': 2,
             'seconds_default': 0.1, 'seconds_evidence': 0.2, 'chars_default': 900, 'chars_evidence': 1500,
             'callers': 1, 'tests': 0},
            {'task': 'b', 'source_files': 20, 'reference_files': 1, 'rank_title': 6, 'rank_statement': 5,
             'seconds_default': 0.5, 'seconds_evidence': 0.6, 'chars_default': 1100, 'chars_evidence': 2500,
             'callers': 2, 'tests': 2},
            {'task': 'c', 'source_files': 30, 'reference_files': 0, 'rank_title': 0, 'rank_statement': 0,
             'seconds_default': 0.3, 'seconds_evidence': 0.4, 'chars_default': 1000, 'chars_evidence': 2000,
             'callers': 0, 'tests': 0}]


def test_the_summary_counts_hits_times_and_sizes():
    lines = lc.summary_lines(rows())
    assert lines[0] == 'tasks: 3; with a reference Python file in the snapshot: 2'
    assert lines[1] == 'title alone: first place 1 of 3, first five 1 of 3'
    assert lines[2] == 'whole statement: first place 0 of 3, first five 2 of 3'
    assert lines[3] == 'seconds, default mode: median 0.30; slowest b 0.50, c 0.30, a 0.10'
    assert lines[5] == 'characters, default mode: median 1000, maximum 1100'
    assert lines[6] == 'characters, evidence mode: median 2000, maximum 2500'
    assert lines[7] == 'evidence mode: 2 tasks with a caller shown, 1 with a test shown'


def test_the_audit_comparison_names_the_tasks_whose_outcome_differs(tmp_path):
    audit = tmp_path / 'audit.tsv'
    audit.write_text(
        'dataset\ttask\tsource_files_searched\treference_source_in_snapshot\tfirst_reference_rank\t'
        'title_only_first_reference_rank\n'
        'pool72\ta\t10\t1\t2\t1\npool72\tb\t21\t1\t9\t3\nofficial_dev40\tc\t30\t0\t\t\n')
    table = lc.read_audit(audit)
    assert sorted(table) == ['a', 'b']
    lines = lc.audit_lines(rows(), table)
    assert lines[0].endswith('audit first place 0, audit first five 1; same rank 1, same first-five outcome 1')
    assert lines[1] == '  in the first five here and not in the audit: b'
    assert lines[2] == '  in the first five in the audit and not here: none'
    assert lines[3].endswith('audit first place 1, audit first five 2; same rank 1, same first-five outcome 1')
    assert lines[5] == '  in the first five in the audit and not here: b'
    assert lines[6] == 'audit, source files searched: same count on 1 of 2 tasks'


def test_the_whole_check_runs_from_the_command_line_and_writes_the_table(data, tmp_path, capsys):
    out = tmp_path / 'rows.tsv'
    lc.main(['--work', str(data['work']), '--tasks', str(data['tasks']), '--snapshots', str(data['snapshots']),
             '--rows', str(data['rows']), '--gold', str(data['gold']), '--out', str(out)])
    printed = capsys.readouterr().out.splitlines()
    assert printed[1] == 'title alone: first place 1 of 2, first five 2 of 2'
    assert printed[2] == 'whole statement: first place 1 of 2, first five 2 of 2'
    table = out.read_text().splitlines()
    assert table[0].split('\t') == lc.COLUMNS and [line.split('\t')[0] for line in table[1:]] == ['acme__pkg-1',
                                                                                                'acme__pkg-2']
    assert sorted(p.name for p in data['work'].iterdir()) == ['acme__pkg-1', 'acme__pkg-2']


def test_a_task_missing_from_the_rows_is_refused(data):
    data['tasks'].write_text('acme__pkg-1\nacme__pkg-404\n')
    with pytest.raises(SystemExit, match='acme__pkg-404'):
        lc.main(['--work', str(data['work']), '--tasks', str(data['tasks']), '--snapshots', str(data['snapshots']),
                 '--rows', str(data['rows']), '--gold', str(data['gold'])])
