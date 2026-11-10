import pytest

import submit_when_clear as swc

OWN = 'next entry'
WATCHED_MSG = 'v0 entry'


def row(ref, description, status, score='', date='2026-11-10 13:47:19.687000'):
    return {
        'ref': ref, 'fileName': 'submission.zip', 'date': date,
        'description': description, 'status': f'SubmissionStatus.{status}',
        'publicScore': score, 'privateScore': '',
    }


def by_ref(rows, ref='100'):
    return swc.decide(rows, OWN, after=ref)


def by_message(rows):
    return swc.decide(rows, OWN, after_message=WATCHED_MSG)


def test_own_message_already_present_is_done():
    rows = [row('101', OWN, 'PENDING'), row('100', 'old', 'COMPLETE', '0.5')]
    d = by_ref(rows)
    assert d.action == 'done'


def test_own_message_checked_before_watched_ref_lookup():
    assert by_ref([row('101', OWN, 'COMPLETE', '0.4')], ref='999').action == 'done'


def test_watched_ref_missing_stops():
    d = by_ref([row('7', 'other', 'COMPLETE', '0.5')])
    assert d.action == 'stop'
    assert '100' in d.reason


def test_watched_message_not_yet_present_waits():
    d = by_message([row('7', 'other', 'COMPLETE', '0.5')])
    assert d.action == 'wait'
    assert d.ref is None
    assert WATCHED_MSG in d.reason


def test_empty_listing_with_message_waits():
    assert by_message([]).action == 'wait'


def test_watched_pending_waits():
    d = by_ref([row('100', 'old', 'PENDING')])
    assert d.action == 'wait'
    assert d.ref == '100'


def test_watched_complete_but_other_pending_waits():
    rows = [row('100', 'old', 'COMPLETE', '0.5'), row('55', 'x', 'PENDING')]
    d = by_ref(rows)
    assert d.action == 'wait'
    assert '55' in d.reason


def test_watched_errored_stops():
    d = by_ref([row('100', 'old', 'ERROR')])
    assert d.action == 'stop'


def test_watched_complete_without_score_stops():
    d = by_ref([row('100', 'old', 'COMPLETE', '  ')])
    assert d.action == 'stop'


def test_watched_complete_with_score_and_nothing_pending_submits():
    d = by_ref([row('100', 'old', 'COMPLETE', '0.5'), row('99', 'x', 'ERROR')])
    assert d.action == 'submit'
    assert '0.5' in d.reason


def test_two_with_watched_message_uses_later_one():
    rows = [
        row('10', WATCHED_MSG, 'ERROR', date='2026-11-09 08:00:00.000000'),
        row('11', WATCHED_MSG, 'COMPLETE', '0.6', date='2026-11-10 08:00:00.000000'),
    ]
    d = by_message(rows)
    assert d.ref == '11'
    assert d.action == 'submit'


def test_later_watched_message_pending_waits_even_if_earlier_complete():
    rows = [
        row('11', WATCHED_MSG, 'PENDING', date='2026-11-10 08:00:00.000000'),
        row('10', WATCHED_MSG, 'COMPLETE', '0.6', date='2026-11-09 08:00:00.000000'),
    ]
    d = by_message(rows)
    assert d.ref == '11'
    assert d.action == 'wait'


def test_status_without_prefix_and_lowercase_is_parsed():
    r = row('100', 'old', 'x', '0.5')
    r['status'] = 'complete'
    assert by_ref([r]).action == 'submit'


def parse(*argv):
    return swc.build_parser().parse_args(['--zip', 'z', '--message', 'm', *argv])


def test_after_only_is_accepted():
    assert parse('--after', '1').after == '1'


def test_after_message_only_is_accepted():
    assert parse('--after-message', 'text').after_message == 'text'


def test_both_options_is_an_argument_error():
    with pytest.raises(SystemExit) as exc:
        parse('--after', '1', '--after-message', 'text')
    assert exc.value.code == 2


def test_neither_option_is_an_argument_error():
    with pytest.raises(SystemExit) as exc:
        parse()
    assert exc.value.code == 2
