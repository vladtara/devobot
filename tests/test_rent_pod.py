import fcntl
import getpass
import json
import os
import pwd
import re
import shlex
import socket
import subprocess
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import rent_pod as rp

KEY = 'rpa_TESTKEY0123456789ABCDEFGHIJ'
S3_SECRET = 'S3SECRETVALUE987654321'
KEY_FILE_TEXT = (f'# runpod, written by the owner\ns3_access_key: user_2abc\ns3_secret: {S3_SECRET}\n\n'
                 f'key: {KEY}\n# end\n')
START = datetime(2026, 11, 16, 8, 0, 0, tzinfo=timezone.utc)
L40S = {'id': 'NVIDIA L40S', 'displayName': 'L40S', 'memoryInGb': 48, 'secureCloud': True, 'communityCloud': True,
        'securePrice': 1.09, 'communityPrice': 0.79,
        'lowestPrice': {'uninterruptablePrice': 1.09, 'stockStatus': 'Low'}}
H100 = {'id': 'NVIDIA H100 80GB HBM3', 'displayName': 'H100 SXM', 'memoryInGb': 80, 'secureCloud': True,
        'communityCloud': True, 'securePrice': 2.99, 'communityPrice': 2.69,
        'lowestPrice': {'uninterruptablePrice': 2.99, 'stockStatus': 'High'}}
A40 = {'id': 'NVIDIA A40', 'displayName': 'A40', 'memoryInGb': 48, 'secureCloud': True, 'communityCloud': True,
       'securePrice': 0.59, 'communityPrice': 0.35,
       'lowestPrice': {'uninterruptablePrice': None, 'stockStatus': None}}
SMALL = {'id': 'NVIDIA GeForce RTX 4090', 'displayName': 'RTX 4090', 'memoryInGb': 24, 'secureCloud': True,
         'communityCloud': True, 'securePrice': 0.69, 'communityPrice': 0.34,
         'lowestPrice': {'uninterruptablePrice': 0.69, 'stockStatus': 'High'}}
CHECKED_BODY = {
    'name': 'train-1',
    'image': 'runpod/pytorch:2.1.0-cu1281-torch2121-ubuntu2404',
    'cloud': 'SECURE',
    'gpu': {'id': 'NVIDIA L40S', 'count': 1},
    'disk': 50,
    'mounts': {'persistent': {'size': 150, 'path': '/workspace'}},
    'ports': ['22/tcp'],
    'startSsh': True,
}
DIRECT = {'host': '195.26.233.3', 'port': 34446, 'username': 'root', 'command': 'ssh root@195.26.233.3 -p 34446'}
PROXY = {'command': 'ssh 7xk2pod-64411f2a@ssh.runpod.io', 'host': 'ssh.runpod.io', 'port': 22,
         'username': '7xk2pod-64411f2a'}
# Taken before the fixture below replaces them, for the one test of the socket function on loopback.
REAL_TCP_CHECK = rp.tcp_check
REAL_CREATE_CONNECTION = socket.create_connection


class Cloud:
    """Plays the provider. Every request is recorded; pods live in self.pods. A route's queue in self.script
    (key 'METHOD /path' or 'graphql myself' / 'graphql gpuTypes') answers first, one entry per request: a
    (status, payload) pair, an exception to raise, or a function of the request."""

    def __init__(self, clock):
        self.clock = clock
        self.calls = []
        self.pods = {}
        self.script = {}
        self.gpus = [H100, L40S, A40, SMALL]
        self.data_centers = ['US-GA-2', 'EUR-IS-4', 'CA-MTL-3', 'EUR-IS-5']
        self.stock = {'NVIDIA L40S': {'EUR-IS-5': (1.09, 'Low'), 'CA-MTL-3': (1.19, 'High')}}
        self.balance, self.spend_now = 150, 0
        self.cost = None
        self.delete_effect = 'terminate'
        self.on_get = None
        self.serial = 0

    def add_pod(self, pod_id='pod1', status='RUNNING', name='train-1', cost=1.09, gpu='NVIDIA L40S'):
        self.pods[pod_id] = {'id': pod_id, 'name': name, 'status': status, 'cost': cost, 'gpu': {'id': gpu},
                             'ssh': {'proxy': None, 'direct': None}, 'runtime': None}
        return self.pods[pod_id]

    def requests(self, method=None, path=None):
        return [c for c in self.calls if (method is None or c['method'] == method)
                and (path is None or c['path'] == path)]

    def __call__(self, method, url, headers, body, timeout):
        payload = json.loads(body) if body else None
        path = url.removeprefix(rp.REST) if url.startswith(rp.REST + '/v2') else url
        call = {'method': method, 'url': url, 'path': path, 'headers': dict(headers), 'body': payload,
                'raw': body, 'at': self.clock.t}
        self.calls.append(call)
        route = f'{method} {path.split("?")[0]}'
        if url == rp.GRAPHQL:
            query = payload['query']
            route = 'graphql ' + ('myself' if 'myself' in query else 'dataCenterPrices' if 'dataCenterId:' in query
                                  else 'dataCenters' if 'dataCenters' in query else 'gpuTypes')
        queue = self.script.get(route)
        if queue:
            answer = queue.pop(0)
            if isinstance(answer, BaseException):
                raise answer
            if callable(answer):
                answer = answer(call)
            if answer is not None:
                return encode(answer)
        return encode(self.default(route, call))

    def default(self, route, call):
        if route == 'graphql myself':
            return 200, {'data': {'myself': {'clientBalance': self.balance, 'currentSpendPerHr': self.spend_now,
                                             'spendLimit': 80}}}
        if route == 'graphql gpuTypes':
            return 200, {'data': {'gpuTypes': self.gpus}}
        if route == 'graphql dataCenters':
            return 200, {'data': {'dataCenters': [{'id': d} for d in self.data_centers]}}
        if route == 'graphql dataCenterPrices':
            query = call['body']['query']
            gpu = re.search(r'gpuTypes\(input: \{id: "([^"]*)"\}\)', query).group(1)
            fields = {}
            for alias, dc in re.findall(r'(d[0-9]+): lowestPrice\(input: \{gpuCount: 1, secureCloud: true, '
                                        r'dataCenterId: "([^"]*)"\}\)', query):
                price, stock = self.stock.get(gpu, {}).get(dc, (None, None))
                fields[alias] = {'uninterruptablePrice': price, 'stockStatus': stock}
            known = gpu in {g['id'] for g in self.gpus}
            return 200, {'data': {'gpuTypes': [{'id': gpu, **fields}] if known else []}}
        if route == 'GET /v2/pods':
            listed = [{**p, 'ssh': {'proxy': None, 'direct': None}, 'runtime': None} for p in self.pods.values()]
            return 200, {'pods': listed, 'pagination': {'nextCursor': None, 'hasNextPage': False}}
        if route == 'POST /v2/pods':
            self.serial += 1
            body = call['body']
            price = next(g['lowestPrice']['uninterruptablePrice'] for g in self.gpus if g['id'] == body['gpu']['id'])
            pod = self.add_pod(f'pod{self.serial}', 'PROVISIONING', body['name'], self.cost or price,
                               body['gpu']['id'])
            if body.get('dataCenterIds'):
                pod['dataCenterId'] = body['dataCenterIds'][0]
            return 201, dict(pod)
        pod_id = call['path'].rsplit('/', 1)[-1]
        pod = self.pods.get(pod_id)
        if route.startswith('GET /v2/pods/'):
            if pod is None:
                return 404, {'detail': 'pod not found', 'status': 404, 'title': 'Not Found'}
            if self.on_get:
                self.on_get(pod)
            return 200, dict(pod)
        if route.startswith('DELETE /v2/pods/'):
            if pod is None:
                return 404, {'detail': 'pod not found', 'status': 404, 'title': 'Not Found'}
            if self.delete_effect == 'terminate':
                pod['status'] = 'TERMINATED'
            elif self.delete_effect == 'vanish':
                del self.pods[pod_id]
            return 204, None
        raise AssertionError(f'unexpected request {route}')


def encode(answer):
    status, payload = answer
    return status, b'' if payload is None else json.dumps(payload).encode()


class Clock:
    def __init__(self):
        self.t = START
        self.sleeps = []

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.t += timedelta(seconds=seconds)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError('a test tried to open a connection')
    monkeypatch.setattr(socket, 'create_connection', refuse)
    monkeypatch.setattr(urllib.request, 'urlopen', refuse)
    monkeypatch.setattr(urllib.request.OpenerDirector, 'open', refuse)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    key_file = tmp_path / 'gpu_key'
    key_file.write_text(KEY_FILE_TEXT)
    monkeypatch.setattr(rp, 'KEY_FILE', key_file)
    monkeypatch.setattr(rp, 'RECORDS', tmp_path / 'records')
    # The checkout that runs the tests counts as the main one, so the suite also runs in a worktree.
    monkeypatch.setattr(rp, 'MAIN_CHECKOUT', Path(rp.__file__).resolve().parent.parent, raising=False)
    clock = Clock()
    monkeypatch.setattr(rp, 'now', clock.now)
    monkeypatch.setattr(rp, 'sleep', clock.sleep)
    cloud = Cloud(clock)
    monkeypatch.setattr(rp, 'transport', cloud)
    tcp = {'word': 'open', 'words': [], 'calls': []}

    def tcp_check(host, port):
        tcp['calls'].append((host, port))
        return tcp['words'].pop(0) if tcp['words'] else tcp['word']
    monkeypatch.setattr(rp, 'tcp_check', tcp_check)
    return {'tmp': tmp_path, 'cloud': cloud, 'clock': clock, 'tcp': tcp, 'records': tmp_path / 'records'}


def create_argv(name='train-1', gpu='NVIDIA L40S', hours='4', dollars='10', *extra):
    return ['create', '--name', name, '--gpu', gpu, '--max-hours', hours, '--max-dollars', dollars, *extra]


def created(lab, *extra) -> dict:
    assert rp.main([*create_argv(), *extra]) == 0
    return record(lab)


def record(lab, name='train-1') -> dict:
    return json.loads((lab['records'] / f'{name}.json').read_text())


def make_record(lab, name='train-1', pod_id='pod1', hours=4, dollars=10.0, cost=1.09, **extra):
    lab['records'].mkdir(parents=True, exist_ok=True)
    rec = {'name': name, 'pod_id': pod_id, 'state': 'created', 'gpu': 'NVIDIA L40S', 'price': 1.09, 'cost': cost,
           'cloud': 'SECURE', 'image': rp.DEFAULT_IMAGE, 'volume_gb': 150, 'disk_gb': 50,
           'storage_per_hour': 200 * rp.STORAGE_PER_GB_HOUR, 'created': START.isoformat(), 'max_hours': hours,
           'max_dollars': dollars, 'deadline': (START + timedelta(hours=hours)).isoformat(), **extra}
    (lab['records'] / f'{name}.json').write_text(json.dumps(rec))
    return rec


def failed(argv) -> str:
    with pytest.raises(SystemExit) as exc:
        rp.main(argv)
    assert exc.value.code not in (0, None)
    return str(exc.value.code)


# The key


def test_the_key_is_the_value_of_the_key_line_and_only_it_is_sent(lab):
    assert rp.read_key() == KEY
    rp.main(['balance'])
    call = lab['cloud'].calls[0]
    assert call['url'] == rp.GRAPHQL and call['headers']['Authorization'] == f'Bearer {KEY}'
    assert S3_SECRET not in json.dumps(call['headers']) and S3_SECRET not in call['raw'].decode()


@pytest.mark.parametrize('text, what', [('s3_secret: x\n', 'no line starting with "key=" or "key:"'),
                                        ('key: rpa_bad key with spaces\n', 'characters a key does not have'),
                                        ('key: "rpa_quoted0123456789"\n', 'characters a key does not have')])
def test_a_key_file_without_a_clean_key_line_is_refused_before_any_request(lab, text, what):
    rp.KEY_FILE.write_text(text)
    message = failed(['balance'])
    assert what in message and 'rpa_' not in message and lab['cloud'].calls == []


@pytest.mark.parametrize('line', ['key={}\n', 'key = {}\n', 'key: {}\n', '  key={}  \n'])
def test_the_key_line_may_use_an_equals_sign_or_a_colon(lab, line):
    rp.KEY_FILE.write_text('# storage\naccessKey=user_x\nsecretAccessKey=rps_y\n\n' + line.format(KEY))
    assert rp.read_key() == KEY


def test_a_missing_key_file_is_refused(lab):
    rp.KEY_FILE.unlink()
    assert 'cannot be read' in failed(['list'])


def test_the_key_appears_in_no_output_record_or_request_body_over_a_whole_run(lab, capsys):
    lab['cloud'].on_get = lambda pod: pod['status'] == 'TERMINATED' or pod.update(
        status='RUNNING', ssh={'proxy': None, 'direct': DIRECT})
    created(lab, '--yes')
    for argv in (['wait', '--name', 'train-1'], ['status', '--name', 'train-1'], ['deadman', '--name', 'train-1'],
                 ['list'], ['prices'], ['balance'], ['remove', '--name', 'train-1']):
        assert rp.main(argv) == 0
    out = capsys.readouterr()
    written = ''.join(p.read_text() for p in lab['records'].rglob('*'))
    bodies = ''.join(c['raw'].decode() for c in lab['cloud'].calls if c['raw'])
    for text in (out.out, out.err, written, bodies):
        assert KEY not in text and KEY[4:] not in text and S3_SECRET not in text
    assert 'removed: pod pod1 is gone' in out.out


def test_an_error_that_echoes_the_key_is_scrubbed(lab):
    lab['cloud'].script['GET /v2/pods'] = [OSError(f'Invalid header value Bearer {KEY}')]
    message = failed(['list'])
    assert KEY not in message and '<key>' in message


def test_an_answer_that_echoes_the_key_is_scrubbed(lab):
    lab['cloud'].script['POST /v2/pods'] = [(422, {'detail': f'bad token {KEY}', 'status': 422})]
    message = failed([*create_argv(), '--yes'])
    assert KEY not in message and 'bad token <key>' in message


def test_an_unexpected_exception_is_scrubbed(lab, monkeypatch):
    def broken(args):
        raise RuntimeError(f'something with {KEY} in it')
    monkeypatch.setattr(rp, 'cmd_list', broken)
    message = failed(['list'])
    assert KEY not in message and 'RuntimeError' in message


def test_requests_carry_a_generic_agent_and_no_host_name_user_or_local_path(lab):
    created(lab, '--yes')
    for call in lab['cloud'].calls:
        assert call['headers']['User-Agent'] == rp.USER_AGENT and 'python' not in rp.USER_AGENT.lower()
        sent = call['url'] + (call['raw'].decode() if call['raw'] else '')
        assert str(Path.home()) not in sent and socket.gethostname() not in sent
        assert getpass.getuser() not in sent


def test_the_transport_does_not_follow_a_redirect():
    handler = rp._NoRedirect()
    assert handler.redirect_request(None, None, 302, 'Found', {}, 'https://elsewhere.example') is None


# create: refusals


def no_create(lab):
    assert lab['cloud'].requests('POST', '/v2/pods') == []
    assert not (lab['records'] / 'train-1.json').exists()


@pytest.mark.parametrize('hours', ['12.01', '13', '100', '1e9', 'nan', 'inf', '-inf', '0', '-1'])
def test_the_ceiling_of_12_hours_cannot_be_passed(lab, hours):
    with pytest.raises(SystemExit):
        rp.main([*create_argv(hours=hours, dollars='60'), '--yes'])
    assert lab['cloud'].calls == []


@pytest.mark.parametrize('dollars', ['60.01', '61', '1000', 'nan', 'inf', '0', '-5'])
def test_the_ceiling_of_60_dollars_cannot_be_passed(lab, dollars):
    with pytest.raises(SystemExit):
        rp.main([*create_argv(hours='1', dollars=dollars), '--yes'])
    assert lab['cloud'].calls == []


def test_no_flag_of_create_reaches_the_ceilings(lab, capsys):
    assert (rp.MAX_HOURS, rp.MAX_DOLLARS) == (12, 60)
    options = {o for a in rp.parser()._subparsers._group_actions[0].choices['create']._actions
               for o in a.option_strings}
    assert options == {'-h', '--help', '--name', '--gpu', '--max-hours', '--max-dollars', '--cloud', '--image',
                       '--volume-gb', '--disk-gb', '--data-center', '--serve-port', '--yes'}
    failed([*create_argv(), '--cloud', 'COMMUNITY'])
    assert 'COMMUNITY' in capsys.readouterr().err and lab['cloud'].calls == []


def test_the_ceilings_hold_inside_the_function_too(lab):
    args = rp.parser().parse_args(create_argv())
    args.max_hours = float('nan')
    with pytest.raises(SystemExit, match='12'):
        rp.cmd_create(args)
    args.max_hours, args.max_dollars = 4.0, 61.0
    with pytest.raises(SystemExit, match='60'):
        rp.cmd_create(args)
    assert lab['cloud'].calls == []


def test_create_refuses_a_name_that_has_a_record(lab):
    make_record(lab)
    assert 'record' in failed([*create_argv(), '--yes'])
    assert lab['cloud'].requests('POST', '/v2/pods') == []


@pytest.mark.parametrize('status', ['RUNNING', 'PROVISIONING', 'STARTING', 'EXITED', 'ERROR', 'UNKNOWN'])
def test_create_refuses_while_the_account_has_a_pod_not_terminated(lab, status):
    lab['cloud'].add_pod('old7', status, name='other')
    message = failed([*create_argv(), '--yes'])
    assert 'old7' in message and status in message
    no_create(lab)


def test_a_terminated_pod_does_not_block_create(lab):
    lab['cloud'].add_pod('old7', 'TERMINATED', name='other')
    assert created(lab, '--yes')['pod_id'] == 'pod1'


def test_create_refuses_a_gpu_not_in_the_price_list(lab):
    assert 'not in the price list' in failed([*create_argv(gpu='NVIDIA L40'), '--yes'])
    no_create(lab)


def test_create_refuses_a_gpu_without_an_on_demand_price_now(lab):
    assert 'no on-demand price now' in failed([*create_argv(gpu='NVIDIA A40'), '--yes'])
    no_create(lab)


@pytest.mark.parametrize('lowest', [{'uninterruptablePrice': 1.09, 'stockStatus': None},
                                    {'uninterruptablePrice': 0, 'stockStatus': 'Low'}, None])
def test_create_refuses_a_price_without_stock_or_of_zero(lab, lowest):
    lab['cloud'].gpus = [{**L40S, 'lowestPrice': lowest}]
    assert 'no on-demand price now' in failed([*create_argv(), '--yes'])
    no_create(lab)


def test_create_refuses_when_price_times_hours_is_above_the_ceiling(lab):
    message = failed([*create_argv(gpu='NVIDIA H100 80GB HBM3', hours='4', dollars='11'), '--yes'])
    assert 'above the ceiling 11.00' in message
    no_create(lab)


def test_the_storage_counts_in_the_cost_at_h_hours(lab):
    # 1.09 x 4 = 4.36 fits 4.40, but the 200 GB of disk add about 0.11 over 4 hours.
    assert 'above the ceiling 4.40' in failed([*create_argv(hours='4', dollars='4.40'), '--yes'])
    no_create(lab)


def test_create_refuses_a_ceiling_above_the_balance_minus_5(lab):
    lab['cloud'].balance = 14
    assert 'balance 14.00 minus 5' in failed([*create_argv(dollars='10'), '--yes'])
    no_create(lab)


def test_create_refuses_while_the_account_spends_already(lab):
    lab['cloud'].spend_now = 0.4
    assert 'spends 0.40 dollars per hour' in failed([*create_argv(), '--yes'])
    no_create(lab)


@pytest.mark.parametrize('name', ['../x', 'a b', '', '-lead', 'x' * 65, getpass.getuser() + '-run',
                                  socket.gethostname().split('.')[0] + '-1'])
def test_create_refuses_a_name_that_is_not_a_plain_label_or_names_this_machine(lab, name):
    with pytest.raises(SystemExit):
        rp.main([*create_argv(name=name), '--yes'])
    assert lab['cloud'].requests('POST', '/v2/pods') == []


def test_create_refuses_a_volume_below_10_gb(lab):
    assert '--volume-gb' in failed([*create_argv(), '--volume-gb', '5', '--yes'])


# create: dry run and the request


def test_the_dry_run_prints_the_plan_and_sends_no_post(lab, capsys):
    assert rp.main(create_argv()) == 0
    out = capsys.readouterr().out
    assert out.rstrip().endswith('dry run: nothing was created')
    for piece in ('NVIDIA L40S', '48 GB', '1.09 dollars per hour', 'SECURE', rp.DEFAULT_IMAGE, '150 GB',
                  'cost at 4 h', '4.47 dollars', 'ceiling      10.00', '150.00 dollars now', '140.00 after',
                  'data center: the scheduler chooses'):
        assert piece in out
    no_create(lab)
    for call in lab['cloud'].requests('POST'):
        assert call['url'] == rp.GRAPHQL and call['body']['query'].startswith('query {')


def test_the_create_body_is_the_checked_sequence_without_env(lab):
    created(lab, '--yes')
    posts = lab['cloud'].requests('POST', '/v2/pods')
    assert len(posts) == 1
    body = posts[0]['body']
    assert sorted(body) == sorted(CHECKED_BODY)
    for key, value in CHECKED_BODY.items():
        assert body[key] == value, key
    assert 'env' not in body and 'queue' not in body and 'dataCenterIds' not in body
    assert posts[0]['headers']['Content-Type'] == 'application/json'


def test_create_with_a_serve_port_asks_that_tcp_port_beside_ssh_and_nothing_else(lab):
    created(lab, '--serve-port', '8000', '--yes')
    [post] = lab['cloud'].requests('POST', '/v2/pods')
    assert post['body'] == {**CHECKED_BODY, 'ports': ['22/tcp', '8000/tcp']}


def test_the_dry_run_names_the_serve_port_only_when_one_is_asked(lab, capsys):
    assert rp.main(create_argv()) == 0
    assert 'serve port' not in capsys.readouterr().out
    assert rp.main([*create_argv(), '--serve-port', '8000']) == 0
    assert '  serve port   8000/tcp beside 22/tcp' in capsys.readouterr().out
    no_create(lab)


@pytest.mark.parametrize('port', ['22', '0', '65536'])
def test_create_refuses_a_serve_port_that_is_ssh_or_no_port(lab, port):
    assert 'serve-port' in failed([*create_argv(), '--serve-port', port, '--yes'])
    no_create(lab)


def test_the_queries_are_the_ones_measured(lab):
    rp.main(['balance'])
    rp.main(['prices'])
    queries = [c['body']['query'] for c in lab['cloud'].calls]
    assert queries == ['query { myself { clientBalance currentSpendPerHr spendLimit } }',
                       'query { gpuTypes { id displayName memoryInGb secureCloud communityCloud securePrice '
                       'communityPrice lowestPrice(input: {gpuCount: 1, secureCloud: true}) { uninterruptablePrice '
                       'stockStatus } } }']


def test_a_201_writes_the_record_with_the_deadline(lab, capsys):
    lab['clock'].t = START
    rec = created(lab, '--yes')
    assert rec['pod_id'] == 'pod1' and rec['name'] == 'train-1' and rec['gpu'] == 'NVIDIA L40S'
    assert rec['price'] == 1.09 and rec['cost'] == 1.09 and rec['max_hours'] == 4 and rec['max_dollars'] == 10
    assert rec['created'] == START.isoformat() and rec['deadline'] == (START + timedelta(hours=4)).isoformat()
    assert 'watchdog --name train-1' in capsys.readouterr().out


def test_a_cost_more_than_5_percent_above_the_list_removes_the_pod(lab, capsys):
    lab['cloud'].cost = 1.2
    message = failed([*create_argv(), '--yes'])
    assert '1.2' in message and '1.09' in message
    assert lab['cloud'].requests('DELETE', '/v2/pods/pod1')
    assert 'removed: pod pod1 is gone' in capsys.readouterr().out
    assert 'removed' in record(lab)


def test_a_cost_within_5_percent_keeps_the_pod(lab):
    lab['cloud'].cost = 1.14
    assert created(lab, '--yes')['cost'] == 1.14
    assert lab['cloud'].requests('DELETE') == []


def test_a_201_without_a_cost_removes_the_pod(lab):
    lab['cloud'].script['POST /v2/pods'] = [lambda call: (201, {**lab['cloud'].add_pod('pod9', 'PROVISIONING'),
                                                                'cost': None})]
    failed([*create_argv(), '--yes'])
    assert lab['cloud'].requests('DELETE', '/v2/pods/pod9')


@pytest.mark.parametrize('trouble', [TimeoutError('timed out'), ConnectionResetError('reset'),
                                     (502, {'detail': 'bad gateway'}), (503, None)])
def test_a_create_without_an_answer_lists_and_adopts_and_never_posts_again(lab, capsys, trouble):
    def lost(call):
        lab['cloud'].default('POST /v2/pods', call)
        if isinstance(trouble, BaseException):
            raise trouble
        return trouble
    lab['cloud'].script['POST /v2/pods'] = [lost]
    assert rp.main([*create_argv(), '--yes']) == 0
    assert len(lab['cloud'].requests('POST', '/v2/pods')) == 1
    rec = record(lab)
    assert rec['pod_id'] == 'pod1' and rec['state'] == 'adopted' and rec['cost'] == 1.09
    assert rec['created'] == START.isoformat()
    assert 'adopted' in capsys.readouterr().out


def test_a_create_without_an_answer_and_no_pod_reports_nothing_created(lab):
    lab['cloud'].script['POST /v2/pods'] = [TimeoutError('timed out')]
    message = failed([*create_argv(), '--yes'])
    assert 'nothing was created' in message
    assert len(lab['cloud'].requests('POST', '/v2/pods')) == 1
    assert len(lab['cloud'].requests('GET', '/v2/pods')) == 1 + 3
    assert record(lab)['state'] == 'not-created'


def test_a_create_without_an_answer_and_no_list_says_unknown(lab):
    lab['cloud'].script['POST /v2/pods'] = [TimeoutError('timed out')]
    lab['cloud'].script['GET /v2/pods'] = [None] + [OSError('network down')] * 3
    message = failed([*create_argv(), '--yes'])
    assert 'unknown' in message and 'list' in message
    assert record(lab)['state'] == 'unknown'
    assert len(lab['cloud'].requests('POST', '/v2/pods')) == 1


def test_two_pods_of_the_name_after_a_lost_answer_are_both_removed(lab):
    def lost(call):
        lab['cloud'].default('POST /v2/pods', call)
        lab['cloud'].default('POST /v2/pods', call)
        raise TimeoutError('timed out')
    lab['cloud'].script['POST /v2/pods'] = [lost]
    assert 'pod1' in failed([*create_argv(), '--yes'])
    assert {p['status'] for p in lab['cloud'].pods.values()} == {'TERMINATED'}


@pytest.mark.parametrize('status, detail', [(400, 'There are no longer any instances available'),
                                            (401, 'unauthorized'),
                                            (402, 'Insufficient balance'), (403, 'access denied'),
                                            (422, 'Request validation failed.'), (429, 'rate limit exceeded')])
def test_a_refused_create_is_reported_with_its_detail_and_not_retried(lab, status, detail):
    lab['cloud'].script['POST /v2/pods'] = [(status, {'title': 'x', 'status': status, 'detail': detail})]
    message = failed([*create_argv(), '--yes'])
    assert str(status) in message and detail in message and 'nothing was created' in message
    assert len(lab['cloud'].requests('POST', '/v2/pods')) == 1
    assert len(lab['cloud'].requests('GET', '/v2/pods')) == 1
    assert not (lab['records'] / 'train-1.json').exists()


def test_a_202_keeps_the_record_and_fails_loudly(lab):
    lab['cloud'].script['POST /v2/pods'] = [(202, {'id': 'q1'})]
    assert 'queued' in failed([*create_argv(), '--yes'])
    assert record(lab)['state'] in ('queued', 'unknown', 'not-created')


# wait


def test_wait_polls_until_running_with_ssh_and_an_open_port(lab, capsys):
    make_record(lab)
    pod = lab['cloud'].add_pod('pod1', 'PROVISIONING')
    states = iter(['STARTING', 'RUNNING', 'RUNNING', 'RUNNING'])

    def advance(p):
        p['status'] = next(states)
        if p['status'] == 'RUNNING' and lab['clock'].sleeps.count(10) >= 2:
            p['ssh'] = {'proxy': None, 'direct': DIRECT}
    lab['cloud'].on_get = advance
    assert rp.main(['wait', '--name', 'train-1', '--identity', '/k/id']) == 0
    out = capsys.readouterr().out
    assert '--host 195.26.233.3 --port 34446 --user root --identity /k/id' in out
    rec = record(lab)
    assert (rec['host'], rec['port'], rec['user']) == ('195.26.233.3', 34446, 'root')
    assert lab['tcp']['calls'] == [('195.26.233.3', 34446)]
    assert set(lab['clock'].sleeps) == {10} and pod['status'] == 'RUNNING'
    assert lab['cloud'].requests('DELETE') == []


def test_wait_keeps_polling_while_the_port_is_closed(lab, monkeypatch):
    make_record(lab)
    lab['cloud'].add_pod('pod1', 'RUNNING')['ssh'] = {'proxy': None, 'direct': DIRECT}
    answers = iter(['refused', 'timed out', 'open'])
    monkeypatch.setattr(rp, 'tcp_check', lambda host, port: next(answers))
    assert rp.main(['wait', '--name', 'train-1']) == 0
    assert lab['clock'].sleeps == [10, 10]


def test_wait_removes_the_pod_on_error(lab, capsys):
    make_record(lab)
    lab['cloud'].add_pod('pod1', 'ERROR')
    assert 'ERROR' in failed(['wait', '--name', 'train-1'])
    assert lab['cloud'].requests('DELETE', '/v2/pods/pod1')
    assert 'removed: pod pod1 is gone' in capsys.readouterr().out


def test_wait_fails_loudly_when_the_removal_after_an_error_is_not_proven(lab, capsys):
    make_record(lab)
    lab['cloud'].add_pod('pod1', 'ERROR')
    lab['cloud'].delete_effect = 'ignore'
    assert 'NOT proven gone' in failed(['wait', '--name', 'train-1'])
    assert 'removed: pod' not in capsys.readouterr().out


def test_wait_removes_the_pod_when_the_timeout_passes(lab, capsys):
    make_record(lab)
    lab['cloud'].add_pod('pod1', 'RUNNING')
    message = failed(['wait', '--name', 'train-1', '--timeout-min', '2'])
    assert 'no SSH' in message and '2 min' in message
    assert lab['clock'].t >= START + timedelta(minutes=2)
    assert lab['cloud'].requests('DELETE', '/v2/pods/pod1')
    assert 'removed: pod pod1 is gone' in capsys.readouterr().out


def test_wait_survives_a_failed_poll(lab):
    make_record(lab)
    lab['cloud'].add_pod('pod1', 'RUNNING')['ssh'] = {'proxy': None, 'direct': DIRECT}
    lab['cloud'].script['GET /v2/pods/pod1'] = [OSError('network down'), (500, None)]
    assert rp.main(['wait', '--name', 'train-1']) == 0


@pytest.mark.parametrize('minutes', ['0', '61', 'nan'])
def test_wait_refuses_a_timeout_outside_1_to_60_minutes(lab, minutes):
    make_record(lab)
    with pytest.raises(SystemExit):
        rp.main(['wait', '--name', 'train-1', '--timeout-min', minutes])
    assert lab['cloud'].calls == []


# remove


def test_remove_prints_the_proof_line_after_both_checks(lab, capsys):
    make_record(lab)
    lab['cloud'].add_pod('pod1', 'RUNNING')
    lab['clock'].t = START + timedelta(hours=1)
    assert rp.main(['remove', '--name', 'train-1']) == 0
    out = capsys.readouterr().out
    assert 'removed: pod pod1 is gone' in out and 'balance 150.00' in out
    methods = [(c['method'], c['path']) for c in lab['cloud'].calls if c['url'] != rp.GRAPHQL]
    assert methods[:3] == [('DELETE', '/v2/pods/pod1'), ('GET', '/v2/pods/pod1'), ('GET', '/v2/pods')]
    rec = record(lab)
    assert rec['removed'] == (START + timedelta(hours=1)).isoformat()
    assert rec['spend_estimate'] == pytest.approx(1.09 + 200 * rp.STORAGE_PER_GB_HOUR, abs=1e-3)


def test_remove_fails_when_the_pod_stays_listed(lab, capsys):
    make_record(lab)
    lab['cloud'].add_pod('pod1', 'RUNNING')
    lab['cloud'].delete_effect = 'ignore'
    message = failed(['remove', '--name', 'train-1'])
    assert 'NOT' in message and 'RUNNING' in message and 'pod1' in message
    assert 'removed: pod' not in capsys.readouterr().out
    assert lab['clock'].t - START >= timedelta(seconds=rp.PROOF_SECONDS)
    assert 'removed' not in record(lab)


def test_remove_needs_the_list_check_too(lab, capsys):
    make_record(lab)
    lab['cloud'].add_pod('pod1', 'RUNNING')
    lab['cloud'].script['GET /v2/pods/pod1'] = [(404, {'detail': 'pod not found'})] * 100
    lab['cloud'].delete_effect = 'ignore'
    failed(['remove', '--name', 'train-1'])
    assert 'removed: pod' not in capsys.readouterr().out


def test_remove_proves_once_the_list_catches_up(lab, capsys):
    make_record(lab)
    lab['cloud'].add_pod('pod1', 'RUNNING')
    lab['cloud'].delete_effect = 'vanish'
    stale = {'pods': [{'id': 'pod1', 'status': 'RUNNING'}], 'pagination': {'hasNextPage': False}}
    lab['cloud'].script['GET /v2/pods'] = [(200, stale), (200, stale)]
    assert rp.main(['remove', '--name', 'train-1']) == 0
    assert 'removed: pod pod1 is gone' in capsys.readouterr().out
    assert lab['clock'].sleeps == [10, 10]


@pytest.mark.parametrize('argv', [['remove', '--name', 'train-1'], ['remove', '--id', 'gone42']])
def test_a_404_on_delete_counts_as_gone_and_is_proven(lab, capsys, argv):
    # The id came from the provider, since a record holds it; an id no record holds is the unknown-id case.
    make_record(lab, pod_id='gone42')
    assert rp.main(argv) == 0
    assert lab['cloud'].requests('GET', '/v2/pods/gone42') and lab['cloud'].requests('GET', '/v2/pods')
    assert 'removed: pod gone42 is gone' in capsys.readouterr().out
    assert 'removed' in record(lab)


def test_remove_retries_a_delete_that_got_no_answer(lab, capsys):
    lab['cloud'].add_pod('pod5', 'RUNNING')
    lab['cloud'].script['DELETE /v2/pods/pod5'] = [TimeoutError('timed out')]
    assert rp.main(['remove', '--id', 'pod5']) == 0
    assert len(lab['cloud'].requests('DELETE', '/v2/pods/pod5')) == 2


def test_remove_by_id_updates_the_record_that_holds_it(lab):
    make_record(lab, name='run-a', pod_id='pod3')
    lab['cloud'].add_pod('pod3', 'RUNNING')
    rp.main(['remove', '--id', 'pod3'])
    assert 'removed' in record(lab, 'run-a')


def test_remove_refuses_an_id_that_could_change_the_path(lab):
    assert 'id' in failed(['remove', '--id', '../pods'])
    assert lab['cloud'].calls == []


# watchdog


def test_the_watchdog_removes_the_pod_at_the_deadline(lab, capsys):
    make_record(lab, hours=1, dollars=50)
    lab['cloud'].add_pod('pod1', 'RUNNING')
    assert rp.main(['watchdog', '--name', 'train-1', '--poll-seconds', '60']) == 0
    out = capsys.readouterr().out
    assert 'deadline' in out and 'removed: pod pod1 is gone' in out
    first = lab['cloud'].requests('DELETE', '/v2/pods/pod1')[0]['at']
    assert START + timedelta(hours=1) <= first <= START + timedelta(hours=1, minutes=1)
    assert '08:00:00 UTC RUNNING, 60 min left, spend 0.00 of 50.00 dollars' in out


def test_the_watchdog_removes_the_pod_above_the_spend_ceiling(lab, capsys):
    make_record(lab, hours=4, dollars=2.0)
    lab['cloud'].add_pod('pod1', 'RUNNING', cost=1.09)
    lab['cloud'].on_get = lambda pod: pod.update(cost=2.18)
    assert rp.main(['watchdog', '--name', 'train-1']) == 0
    out = capsys.readouterr().out
    assert 'spend ceiling' in out and 'removed: pod pod1 is gone' in out
    first = lab['cloud'].requests('DELETE', '/v2/pods/pod1')[0]['at']
    assert first < START + timedelta(hours=1)


def test_the_watchdog_survives_failed_polls_and_then_applies_the_rules(lab, capsys):
    make_record(lab, hours=1, dollars=50)
    lab['cloud'].add_pod('pod1', 'RUNNING')
    lab['cloud'].script['GET /v2/pods/pod1'] = [OSError('network down')] * 3 + [(500, {'detail': 'oops'})]
    assert rp.main(['watchdog', '--name', 'train-1', '--poll-seconds', '30']) == 0
    out = capsys.readouterr().out
    assert out.count('poll failed') == 4 and 'removed: pod pod1 is gone' in out


def test_the_watchdog_lines_carry_no_key_from_an_answer(lab, capsys):
    make_record(lab, hours=1, dollars=50)
    lab['cloud'].add_pod('pod1', 'RUNNING')
    lab['cloud'].script['GET /v2/pods/pod1'] = [(500, {'detail': f'echo {KEY}'}), OSError(f'Bearer {KEY}')]
    rp.main(['watchdog', '--name', 'train-1'])
    out = capsys.readouterr().out
    assert out.count('<key>') == 2 and KEY not in out


def test_the_watchdog_removes_past_the_deadline_even_while_polls_fail(lab, capsys):
    make_record(lab, hours=1, dollars=50)
    lab['cloud'].add_pod('pod1', 'RUNNING')
    lab['clock'].t = START + timedelta(hours=2)
    lab['cloud'].script['GET /v2/pods/pod1'] = [OSError('network down')]
    assert rp.main(['watchdog', '--name', 'train-1']) == 0
    assert 'removed: pod pod1 is gone' in capsys.readouterr().out


def test_the_watchdog_keeps_going_when_a_removal_is_not_proven(lab, capsys):
    make_record(lab, hours=1, dollars=50)
    lab['cloud'].add_pod('pod1', 'RUNNING')
    lab['clock'].t = START + timedelta(hours=2)
    lab['cloud'].delete_effect = 'ignore'
    lab['cloud'].script['DELETE /v2/pods/pod1'] = [None] * 40 + [lambda call: lab['cloud'].pods['pod1'].update(
        status='TERMINATED')]
    assert rp.main(['watchdog', '--name', 'train-1']) == 0
    out = capsys.readouterr().out
    assert 'REMOVAL NOT PROVEN' in out and 'removed: pod pod1 is gone' in out


def test_the_watchdog_exits_when_the_pod_is_gone(lab, capsys):
    make_record(lab)
    lab['cloud'].add_pod('pod1', 'RUNNING')
    lab['cloud'].script['GET /v2/pods/pod1'] = [None, None, lambda call: lab['cloud'].pods['pod1'].update(
        status='TERMINATED')]
    assert rp.main(['watchdog', '--name', 'train-1']) == 0
    assert 'is gone' in capsys.readouterr().out
    # Gone on two polls in a row, so one stale answer cannot end the guard.
    assert lab['cloud'].requests('DELETE') == [] and lab['clock'].sleeps == [60, 60, 60]


def test_the_watchdog_caps_a_record_edited_past_the_ceilings(lab, capsys):
    make_record(lab, hours=100, dollars=1000)
    lab['cloud'].add_pod('pod1', 'RUNNING')
    lab['cloud'].on_get = lambda pod: pod.update(cost=1.0)
    rp.main(['watchdog', '--name', 'train-1', '--poll-seconds', '300'])
    first = lab['cloud'].requests('DELETE', '/v2/pods/pod1')[0]['at']
    assert first <= START + timedelta(hours=12, minutes=5)


@pytest.mark.parametrize('seconds', ['5', '301'])
def test_the_watchdog_refuses_a_poll_outside_10_to_300_seconds(lab, seconds):
    make_record(lab)
    with pytest.raises(SystemExit):
        rp.main(['watchdog', '--name', 'train-1', '--poll-seconds', seconds])


# status, deadman, the read-only commands


def test_status_shows_the_spend_and_the_minutes_left(lab, capsys):
    make_record(lab)
    pod = lab['cloud'].add_pod('pod1', 'RUNNING')
    pod['runtime'] = {'uptime': 1800}
    lab['clock'].t = START + timedelta(hours=2)
    assert rp.main(['status', '--name', 'train-1']) == 0
    out = capsys.readouterr().out
    spend = 2 * (1.09 + 200 * rp.STORAGE_PER_GB_HOUR)
    assert 'RUNNING' in out and 'up 30 min' in out and '1.09 dollars per hour' in out
    assert f'spend {spend:.2f} of 10.00 dollars' in out and '120 min to the deadline' in out
    assert 'balance 150.00' in out


def test_status_prints_the_serve_address_once_the_answer_maps_the_port(lab, capsys):
    make_record(lab)
    pod = lab['cloud'].add_pod('pod1', 'RUNNING')
    pod['ports'] = ['22/tcp', '8000/tcp']
    pod['runtime'] = {'uptime': 600, 'ports': [{'private': 22, 'public': 34446, 'type': 'tcp', 'ip': '195.26.233.3'}]}
    assert rp.main(['status', '--name', 'train-1']) == 0
    assert 'serve address' not in capsys.readouterr().out
    pod['runtime']['ports'].append({'private': 8000, 'public': 41234, 'type': 'tcp', 'ip': '195.26.233.3'})
    assert rp.main(['status', '--name', 'train-1']) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith('serve address')]
    assert lines == ['serve address: http://195.26.233.3:41234']
    pod['runtime']['ports'][-1].update(private='8000', public='41234')
    assert rp.main(['status', '--name', 'train-1']) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith('serve address')]
    assert lines == ['serve address: http://195.26.233.3:41234']


def test_status_prints_no_serve_address_for_a_pod_with_ssh_only(lab, capsys):
    make_record(lab)
    pod = lab['cloud'].add_pod('pod1', 'RUNNING')
    pod['ports'] = ['22/tcp']
    pod['runtime'] = {'uptime': 600, 'ports': [{'private': 22, 'public': 34446, 'type': 'tcp', 'ip': '195.26.233.3'}]}
    assert rp.main(['status', '--name', 'train-1']) == 0
    assert 'serve address' not in capsys.readouterr().out


SSH_AT = {'host': '195.26.233.3', 'port': 34446, 'user': 'root'}


def deadman_command(lab, capsys, *extra) -> tuple[str, list[str], str]:
    assert rp.main(['deadman', '--name', 'train-1', *extra]) == 0
    out = capsys.readouterr().out
    command = out.splitlines()[0]
    return out, shlex.split(command), command


def test_the_deadman_ssh_has_the_options_of_the_gpu_tool_with_its_connect_and_alive_limits():
    import rent_gpu
    assert rp.SSH_OPTIONS == rent_gpu.SSH_OPTIONS
    for option in ('ConnectTimeout=20', 'ServerAliveInterval=15', 'ServerAliveCountMax=3'):
        assert option in rp.SSH_OPTIONS


def test_deadman_prints_the_whole_ssh_command_so_nothing_runs_on_this_machine(lab, capsys):
    make_record(lab, hours=2, **SSH_AT)
    lab['clock'].t = START + timedelta(minutes=30)
    out, argv, command = deadman_command(lab, capsys, '--identity', '/k/id')
    assert argv[:-1] == ['ssh', '-p', '34446', '-i', '/k/id', *rp.SSH_OPTIONS, 'root@195.26.233.3']
    line = argv[-1]
    # The shell that runs the printed command gives ssh one argument holding the whole remote line, so no part of
    # it runs on this machine; with the old bare line pasted into '...' the inner quotes split it.
    assert subprocess.run(['sh', '-n', '-c', command]).returncode == 0
    assert subprocess.run(['sh', '-n', '-c', line]).returncode == 0
    assert 'sleep' in line and '5400' in line and str(int((START + timedelta(hours=2)).timestamp())) in line
    assert 'runpodctl remove pod "$id" || runpodctl pod delete "$id"' in line
    assert 'curl' in line and '-X DELETE' in line and 'Bearer $RUNPOD_API_KEY' in line
    assert 'https://api.runpod.io/v2/pods/$id' in line and '/workspace/' in line
    assert line.startswith('nohup setsid sh -c ') and line.rstrip().endswith('/workspace/deadman.log')
    assert 'not documented' in out and 'runpodctl remove pod' in out and 'watchdog' in out and 'id from the environment' in out
    assert lab['cloud'].calls == []


def test_deadman_refuses_a_record_without_the_ssh_address(lab, capsys):
    make_record(lab)
    assert 'run wait first' in failed(['deadman', '--name', 'train-1'])


def deadman_script(lab, capsys) -> str:
    make_record(lab, **SSH_AT)
    lab['clock'].t = START + timedelta(hours=5)
    _, argv, _ = deadman_command(lab, capsys)
    return shlex.split(argv[-1])[4]


def run_script(script, tmp_path, pod_env, codes=(0, 0)):
    stub = tmp_path / 'bin'
    stub.mkdir(exist_ok=True)
    for tool, code in zip(('runpodctl', 'curl'), codes):
        (stub / tool).write_text(f'#!/bin/sh\necho "{tool} $*"\nexit {code}\n')
        (stub / tool).chmod(0o755)
    env = {'PATH': f'{stub}:/usr/bin:/bin', **pod_env}
    return subprocess.run(['sh', '-c', script], env=env, capture_output=True, text=True, timeout=20).stdout


def test_the_deadman_armed_line_says_the_id_came_from_the_pod(lab, capsys, tmp_path):
    out = run_script(deadman_script(lab, capsys), tmp_path, {'RUNPOD_POD_ID': 'pod1'})
    assert 'deadman armed: pod pod1 (id from the environment) is removed in 0 s' in out
    assert 'runpodctl remove pod pod1' in out and 'runpodctl pod delete' not in out


def test_the_deadman_falls_back_to_curl_then_to_stop(lab, capsys, tmp_path):
    out = run_script(deadman_script(lab, capsys), tmp_path, {'RUNPOD_POD_ID': 'pod1', 'RUNPOD_API_KEY': 'k'}, (1, 22))
    assert out.index('runpodctl remove pod pod1') < out.index('runpodctl pod delete pod1') < out.index(
        'curl -fsS -X DELETE') < out.index('runpodctl stop pod pod1')


def test_the_deadman_does_not_arm_on_another_pod(lab, capsys, tmp_path):
    out = run_script(deadman_script(lab, capsys), tmp_path, {'RUNPOD_POD_ID': 'other9'})
    assert 'deadman NOT armed: this machine is pod other9, not pod1' in out
    assert 'runpodctl' not in out and 'deadman armed' not in out


def test_balance_prints_the_three_figures(lab, capsys):
    assert rp.main(['balance']) == 0
    assert capsys.readouterr().out.strip() == ('balance 150.00 dollars, spending 0.00 dollars per hour now, '
                                               'spend limit 80 dollars per hour')


def test_prices_lists_the_cards_of_40_gb_or_more_by_secure_price(lab, capsys):
    assert rp.main(['prices']) == 0
    rows = [line for line in capsys.readouterr().out.splitlines() if line.startswith('NVIDIA')]
    assert [r.split('  ')[0] for r in rows] == ['NVIDIA A40', 'NVIDIA L40S', 'NVIDIA H100 80GB HBM3']
    assert 'Low' in rows[1] and '1.09' in rows[1] and '0.79' in rows[1] and '48' in rows[1]
    assert rows[0].split()[-2:] == ['-', '-']
    rp.main(['prices', '--min-gb', '60'])
    assert 'NVIDIA L40S' not in capsys.readouterr().out


def test_list_shows_every_pod(lab, capsys):
    lab['cloud'].add_pod('pod1', 'RUNNING')
    lab['cloud'].add_pod('pod2', 'TERMINATED', name='old', gpu='NVIDIA A40', cost=0.59)
    assert rp.main(['list']) == 0
    out = capsys.readouterr().out
    assert 'pod1' in out and 'train-1' in out and 'RUNNING' in out and '1.09' in out and 'NVIDIA L40S' in out
    assert 'pod2' in out and 'TERMINATED' in out


def test_list_follows_the_next_page(lab, capsys):
    first = {'pods': [{'id': 'p1', 'name': 'a', 'status': 'RUNNING', 'cost': 1, 'gpu': {'id': 'g'}}],
             'pagination': {'nextCursor': 'c2', 'hasNextPage': True}}
    lab['cloud'].script['GET /v2/pods'] = [(200, first)]
    lab['cloud'].add_pod('p2', 'RUNNING', name='b')
    rp.main(['list'])
    assert 'p1' in capsys.readouterr().out
    assert lab['cloud'].requests('GET')[1]['url'].endswith('/v2/pods?cursor=c2')



# Review findings: a create in doubt, the watchdog under strain, records, answers off the documented path


def lost_create(lab):
    lab['cloud'].script['POST /v2/pods'] = [TimeoutError('timed out')]
    assert 'nothing was created' in failed([*create_argv(), '--yes'])
    assert record(lab)['state'] == 'not-created'


@pytest.mark.parametrize('state', ['creating', 'unknown', 'not-created', 'queued', 'duplicate'])
def test_create_refuses_while_any_record_is_in_doubt(lab, state):
    make_record(lab, name='old-1', pod_id=None, state=state)
    for extra in ([], ['--yes']):
        message = failed([*create_argv(), *extra])
        assert 'old-1' in message and 'forget' in message
    no_create(lab)


def test_after_a_lost_create_a_new_name_is_refused_so_a_late_pod_never_has_a_twin(lab):
    lost_create(lab)
    assert 'train-1' in failed([*create_argv(name='train-2'), '--yes'])
    assert len(lab['cloud'].requests('POST', '/v2/pods')) == 1


def test_a_create_while_another_create_holds_the_lock_is_refused(lab):
    lab['records'].mkdir(parents=True)
    with open(lab['records'] / '.create.lock', 'a') as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert 'another create' in failed([*create_argv(), '--yes'])
    no_create(lab)


def test_forget_frees_a_record_in_doubt_only_late_enough_and_with_no_pod_of_its_name(lab, capsys):
    lost_create(lab)
    assert '10 min' in failed(['forget', '--name', 'train-1'])
    lab['clock'].t += timedelta(minutes=11)
    lab['cloud'].add_pod('late1', 'PROVISIONING', name='train-1')
    assert 'late1' in failed(['forget', '--name', 'train-1'])
    lab['cloud'].pods['late1']['status'] = 'TERMINATED'
    assert rp.main(['forget', '--name', 'train-1']) == 0
    assert not (lab['records'] / 'train-1.json').exists()
    assert rp.main([*create_argv(name='train-2'), '--yes']) == 0


def test_forget_refuses_a_record_that_holds_a_pod(lab):
    make_record(lab)
    assert 'remove' in failed(['forget', '--name', 'train-1'])
    assert (lab['records'] / 'train-1.json').exists()


def test_the_watchdog_and_status_flag_an_alive_pod_that_is_not_theirs(lab, monkeypatch, capsys):
    make_record(lab, hours=1, dollars=50)
    lab['cloud'].add_pod('pod1', 'RUNNING')
    late = lab['cloud'].add_pod('late1', 'RUNNING', name='train-0')
    assert rp.main(['status', '--name', 'train-1']) == 0
    assert 'UNGUARDED POD late1 (train-0, RUNNING' in capsys.readouterr().out
    after = {'n': 0}

    def sleep(seconds):
        # The owner removes late1 three polls after the watchdog removed its own pod.
        if lab['cloud'].pods['pod1']['status'] == 'TERMINATED':
            after['n'] += 1
            if after['n'] == 3:
                late['status'] = 'TERMINATED'
        lab['clock'].sleep(seconds)
    monkeypatch.setattr(rp, 'sleep', sleep)
    assert rp.main(['watchdog', '--name', 'train-1']) == 0
    out = capsys.readouterr().out
    # 61 polls up to the deadline, then 3 more while late1 is alive and nothing guards it.
    assert out.count('UNGUARDED POD late1') == 64 and 'remove --id late1' in out
    assert 'removed: pod pod1 is gone' in out and 'watchdog ends' in out.strip().splitlines()[-1]
    assert lab['cloud'].requests('DELETE', '/v2/pods/late1') == []


def test_a_create_answered_200_with_a_pod_goes_the_lost_answer_way(lab, capsys):
    lab['cloud'].script['POST /v2/pods'] = [lambda call: (200, lab['cloud'].default('POST /v2/pods', call)[1])]
    assert rp.main([*create_argv(), '--yes']) == 0
    rec = record(lab)
    assert rec['state'] == 'adopted' and rec['pod_id'] == 'pod1'
    assert len(lab['cloud'].requests('POST', '/v2/pods')) == 1


def test_the_watchdog_does_not_end_on_one_stale_gone_answer(lab, capsys):
    make_record(lab, hours=1, dollars=50)
    lab['cloud'].add_pod('pod1', 'RUNNING')
    # One poll's worth of stale answers: 404 to the poll and to the proof's own GET, and an empty list.
    lab['cloud'].script['GET /v2/pods/pod1'] = [(404, {'detail': 'pod not found'})] * 2
    lab['cloud'].script['GET /v2/pods'] = [(200, {'pods': [], 'pagination': {'hasNextPage': False}})]
    assert rp.main(['watchdog', '--name', 'train-1']) == 0
    out = capsys.readouterr().out
    assert 'gone on two polls in a row' not in out
    assert lab['cloud'].requests('DELETE', '/v2/pods/pod1') and 'removed: pod pod1 is gone' in out


def test_the_watchdog_outlives_a_key_file_that_cannot_be_read_for_a_while(lab, monkeypatch, capsys):
    make_record(lab, hours=1, dollars=50)
    lab['cloud'].add_pod('pod1', 'RUNNING')
    sleeps = {'n': 0}

    def sleep(seconds):
        sleeps['n'] += 1
        if sleeps['n'] == 2:
            rp.KEY_FILE.unlink()
        if sleeps['n'] == 5:
            rp.KEY_FILE.write_text(KEY_FILE_TEXT)
        lab['clock'].sleep(seconds)
    monkeypatch.setattr(rp, 'sleep', sleep)
    assert rp.main(['watchdog', '--name', 'train-1']) == 0
    out = capsys.readouterr().out
    assert 'cannot be read' in out and 'removed: pod pod1 is gone' in out


class BrokenStdout:
    def write(self, text):
        raise BrokenPipeError(32, 'Broken pipe')

    def flush(self):
        raise BrokenPipeError(32, 'Broken pipe')


def test_the_watchdog_keeps_guarding_when_its_output_pipe_breaks(lab, monkeypatch):
    make_record(lab, hours=1, dollars=50)
    lab['cloud'].add_pod('pod1', 'RUNNING')
    monkeypatch.setattr('sys.stdout', BrokenStdout())
    assert rp.main(['watchdog', '--name', 'train-1']) == 0
    assert lab['cloud'].pods['pod1']['status'] == 'TERMINATED'
    assert 'removed' in record(lab)


def test_a_lost_create_with_duplicates_tries_to_remove_every_one(lab):
    cloud = lab['cloud']

    def lost(call):
        cloud.add_pod('dupA', 'PROVISIONING', 'train-1')
        cloud.add_pod('dupB', 'PROVISIONING', 'train-1')
        raise TimeoutError('timed out')
    cloud.script['POST /v2/pods'] = [lost]
    cloud.script['DELETE /v2/pods/dupA'] = [(500, {'detail': 'boom'})] * 50
    message = failed([*create_argv(), '--yes'])
    assert 'NOT proven gone' in message and 'dupA' in message and 'dupB (' not in message
    assert cloud.pods['dupB']['status'] == 'TERMINATED'
    assert record(lab)['state'] == 'duplicate'


def test_two_removed_duplicates_leave_a_record_that_no_longer_blocks(lab):
    def lost(call):
        lab['cloud'].default('POST /v2/pods', call)
        lab['cloud'].default('POST /v2/pods', call)
        raise TimeoutError('timed out')
    lab['cloud'].script['POST /v2/pods'] = [lost]
    failed([*create_argv(), '--yes'])
    assert record(lab)['state'] == 'duplicate-removed'
    assert rp.main([*create_argv(name='train-2'), '--yes']) == 0


def test_the_watchdog_does_not_overwrite_what_remove_wrote(lab, monkeypatch):
    make_record(lab)
    lab['cloud'].add_pod('pod1', 'RUNNING')
    first = {'done': False}

    def sleep(seconds):
        if not first['done']:
            first['done'] = True
            assert rp.main(['remove', '--name', 'train-1']) == 0
        lab['clock'].sleep(seconds)
    monkeypatch.setattr(rp, 'sleep', sleep)
    assert rp.main(['watchdog', '--name', 'train-1']) == 0
    rec = record(lab)
    assert 'removed' in rec and 'spend_estimate' in rec and 'gone_seen' not in rec


def test_a_removal_by_the_watchdog_keeps_the_address_wait_stored(lab, monkeypatch):
    make_record(lab, hours=1, dollars=50)
    lab['cloud'].add_pod('pod1', 'RUNNING')
    first = {'done': False}

    def sleep(seconds):
        if not first['done']:
            first['done'] = True
            rec = record(lab)
            rec.update(SSH_AT)
            (lab['records'] / 'train-1.json').write_text(json.dumps(rec))
        lab['clock'].sleep(seconds)
    monkeypatch.setattr(rp, 'sleep', sleep)
    assert rp.main(['watchdog', '--name', 'train-1']) == 0
    rec = record(lab)
    assert 'removed' in rec and rec['host'] == SSH_AT['host'] and rec['port'] == SSH_AT['port']


@pytest.mark.parametrize('trouble', [RuntimeError('boom'), KeyboardInterrupt()])
def test_an_unexpected_end_of_the_post_still_lets_the_list_decide(lab, capsys, trouble):
    def lost(call):
        lab['cloud'].default('POST /v2/pods', call)
        raise trouble
    lab['cloud'].script['POST /v2/pods'] = [lost]
    assert rp.main([*create_argv(), '--yes']) == 0
    assert record(lab)['state'] == 'adopted' and len(lab['cloud'].requests('POST', '/v2/pods')) == 1


def test_an_interrupted_post_with_no_pod_leaves_a_record_in_doubt(lab):
    lab['cloud'].script['POST /v2/pods'] = [KeyboardInterrupt()]
    assert 'nothing was created' in failed([*create_argv(), '--yes'])
    assert record(lab)['state'] == 'not-created'


def test_status_shows_whether_the_watchdog_is_alive(lab, capsys):
    make_record(lab)
    lab['cloud'].add_pod('pod1', 'RUNNING')
    rp.main(['status', '--name', 'train-1'])
    assert 'no watchdog heartbeat' in capsys.readouterr().out
    lab['cloud'].script['GET /v2/pods/pod1'] = [lambda call: lab['cloud'].pods['pod1'].update(status='TERMINATED')]
    assert rp.main(['watchdog', '--name', 'train-1']) == 0
    rp.main(['status', '--name', 'train-1'])
    assert 'watchdog last polled 0 min ago' in capsys.readouterr().out
    lab['clock'].t += timedelta(minutes=30)
    rp.main(['status', '--name', 'train-1'])
    assert 'STALE' in capsys.readouterr().out


def test_wait_accepts_a_port_given_as_digits(lab, capsys):
    make_record(lab)
    lab['cloud'].add_pod('pod1', 'RUNNING')['ssh'] = {'direct': {**DIRECT, 'port': '34446'}}
    assert rp.main(['wait', '--name', 'train-1']) == 0
    assert record(lab)['port'] == 34446 and lab['tcp']['calls'] == [('195.26.233.3', 34446)]


def test_a_list_that_says_more_pages_but_gives_no_cursor_is_an_error(lab):
    page = {'pods': [], 'pagination': {'nextCursor': None, 'hasNextPage': True}}
    lab['cloud'].script['GET /v2/pods'] = [(200, page)]
    assert 'cursor' in failed(['list'])


def test_remove_by_id_passes_over_a_record_file_that_is_not_an_object(lab, capsys):
    lab['records'].mkdir(parents=True)
    (lab['records'] / 'junk.json').write_text('[1, 2]')
    lab['cloud'].add_pod('pod3', 'RUNNING')
    assert rp.main(['remove', '--id', 'pod3']) == 0
    assert 'removed: pod pod3 is gone' in capsys.readouterr().out


# Review round 2: one place for records, any alive pod after a lost create, a last look, answers, unreadable records


def set_mtime(path, at):
    os.utime(path, (at.timestamp(), at.timestamp()))


def test_records_live_in_the_main_checkout_whatever_checkout_runs_the_tool():
    home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    assert rp.MAIN_CHECKOUT == (home / 'dev' / 'devobot').resolve()
    assert rp.RECORDS == rp.MAIN_CHECKOUT / 'results' / 'rent' / 'pods'
    assert rp.HERE == Path(rp.__file__).resolve()


ALL_COMMANDS = [['balance'], ['prices'], ['list'], create_argv(), [*create_argv(), '--yes'],
                ['wait', '--name', 'train-1'], ['status', '--name', 'train-1'], ['remove', '--name', 'train-1'],
                ['remove', '--id', 'pod1'], ['watchdog', '--name', 'train-1'], ['deadman', '--name', 'train-1'],
                ['forget', '--name', 'train-1']]


@pytest.mark.parametrize('where', ['worktree', 'nested'])
@pytest.mark.parametrize('argv', ALL_COMMANDS, ids=lambda a: ' '.join(a[:2]) + (' yes' if '--yes' in a else ''))
def test_every_command_refuses_to_run_from_a_copy_outside_the_main_checkout(lab, monkeypatch, argv, where):
    main = lab['tmp'] / 'main'
    # A worktree elsewhere, or one nested inside the main checkout: neither is the main checkout's own file.
    copy = lab['tmp'] / 'wt' if where == 'worktree' else main / '.claude' / 'worktrees' / 'x'
    monkeypatch.setattr(rp, 'MAIN_CHECKOUT', main, raising=False)
    monkeypatch.setattr(rp, 'HERE', copy / 'tools' / 'rent_pod.py', raising=False)
    make_record(lab, **SSH_AT)
    lab['cloud'].add_pod('pod1', 'RUNNING')
    message = failed(argv)
    assert 'main checkout' in message and str(main / 'tools' / 'rent_pod.py') in message
    assert lab['cloud'].calls == []


def test_the_main_checkout_file_itself_runs(lab, monkeypatch, capsys):
    main = lab['tmp'] / 'main'
    monkeypatch.setattr(rp, 'MAIN_CHECKOUT', main)
    monkeypatch.setattr(rp, 'HERE', main / 'tools' / 'rent_pod.py')
    assert rp.main(['list']) == 0
    assert 'no pods' in capsys.readouterr().out


def test_after_a_lost_create_one_alive_pod_of_another_name_is_adopted(lab, capsys):
    cloud = lab['cloud']

    def lost(call):
        cloud.add_pod('podX', 'PROVISIONING', name='TRAIN-1x')
        raise TimeoutError('timed out')
    cloud.script['POST /v2/pods'] = [lost]
    assert rp.main([*create_argv(), '--yes']) == 0
    rec = record(lab)
    assert rec['pod_id'] == 'podX' and rec['state'] == 'adopted' and rec['listed_name'] == 'TRAIN-1x'
    out = capsys.readouterr().out
    assert 'adopted: pod podX' in out and 'listed as TRAIN-1x, not train-1' in out
    assert len(cloud.requests('POST', '/v2/pods')) == 1 and cloud.requests('DELETE') == []


def test_after_a_lost_create_two_alive_pods_of_any_names_are_all_removed(lab):
    cloud = lab['cloud']

    def lost(call):
        cloud.add_pod('podA', 'PROVISIONING', name='train-1')
        cloud.add_pod('podB', 'PROVISIONING', name='other')
        raise TimeoutError('timed out')
    cloud.script['POST /v2/pods'] = [lost]
    message = failed([*create_argv(), '--yes'])
    assert 'podA' in message and 'podB' in message and 'all were removed' in message
    assert {p['status'] for p in cloud.pods.values()} == {'TERMINATED'}
    assert record(lab)['state'] == 'duplicate-removed'


def test_after_a_lost_create_with_no_alive_pod_the_record_stays_in_doubt(lab):
    lab['cloud'].add_pod('old7', 'TERMINATED', name='other')
    lab['cloud'].script['POST /v2/pods'] = [TimeoutError('timed out')]
    message = failed([*create_argv(), '--yes'])
    assert 'no pod is alive at the account' in message and 'nothing was created' in message
    assert record(lab)['state'] == 'not-created'


def test_forget_refuses_while_any_pod_is_alive_whatever_its_name(lab):
    lost_create(lab)
    lab['clock'].t += timedelta(minutes=11)
    lab['cloud'].add_pod('late9', 'RUNNING', name='TRAIN-1x')
    assert 'late9' in failed(['forget', '--name', 'train-1'])
    assert (lab['records'] / 'train-1.json').exists()
    lab['cloud'].pods['late9']['status'] = 'TERMINATED'
    assert rp.main(['forget', '--name', 'train-1']) == 0


def test_the_watchdog_stays_while_an_unguarded_pod_is_alive_and_does_not_remove_it(lab, monkeypatch, capsys):
    make_record(lab, pod_id='ghost')
    pod7 = lab['cloud'].add_pod('pod7', 'RUNNING', name='train-1')
    polls = {'n': 0}

    def sleep(seconds):
        polls['n'] += 1
        if polls['n'] == 6:
            pod7['status'] = 'TERMINATED'
        lab['clock'].sleep(seconds)
    monkeypatch.setattr(rp, 'sleep', sleep)
    assert rp.main(['watchdog', '--name', 'train-1']) == 0
    out = capsys.readouterr().out
    lines = out.strip().splitlines()
    # One line per poll while pod7 was alive: poll 1, then polls 2 to 6 after ghost was gone twice.
    assert out.count('UNGUARDED POD pod7') == 6 and out.count('the watchdog stays') == 5
    assert 'no other pod is alive at the account; the watchdog ends' in lines[-1]
    assert lab['cloud'].requests('DELETE') == []


def test_the_watchdog_does_not_end_while_its_last_look_at_the_account_fails(lab, capsys):
    make_record(lab, pod_id='ghost')
    # Poll 1 reads the list twice, poll 2 reads it for the proof and then fails its last look, poll 3 fails too.
    lab['cloud'].script['GET /v2/pods'] = [None, None, None, OSError('down'), OSError('down')]
    assert rp.main(['watchdog', '--name', 'train-1']) == 0
    out = capsys.readouterr().out
    assert out.count('the watchdog stays while the account cannot be read') == 2
    assert lab['clock'].sleeps == [60, 60, 60] and 'the watchdog ends' in out.strip().splitlines()[-1]


def test_a_pod_another_record_holds_does_not_keep_the_watchdog_alive(lab, capsys):
    make_record(lab, hours=1, dollars=50)
    make_record(lab, name='run-b', pod_id='pod2')
    lab['cloud'].add_pod('pod1', 'RUNNING')
    lab['cloud'].add_pod('pod2', 'RUNNING', name='run-b')
    assert rp.main(['watchdog', '--name', 'train-1']) == 0
    out = capsys.readouterr().out
    assert 'UNGUARDED' not in out and 'removed: pod pod1 is gone' in out
    assert lab['cloud'].pods['pod2']['status'] == 'RUNNING'


@pytest.mark.parametrize('pods, shown', [(['pod1'], 'pod1 (train-1, RUNNING'), ([], 'none')])
def test_remove_by_id_of_an_id_the_provider_never_knew_prints_no_proof_and_fails(lab, capsys, pods, shown):
    for pod_id in pods:
        lab['cloud'].add_pod(pod_id, 'RUNNING')
    message = failed(['remove', '--id', 'pod11'])
    assert 'pod pod11 is unknown to the provider' in message and f'Alive pods at the account: {shown}' in message
    assert 'removed: pod' not in capsys.readouterr().out
    assert all(p['status'] == 'RUNNING' for p in lab['cloud'].pods.values())


def test_remove_by_id_of_a_pod_seen_alive_that_then_vanishes_is_proven(lab, capsys):
    lab['cloud'].add_pod('pod5', 'RUNNING')
    lab['cloud'].script['DELETE /v2/pods/pod5'] = [(404, {'detail': 'pod not found'})]
    lab['cloud'].delete_effect = 'vanish'
    assert rp.main(['remove', '--id', 'pod5']) == 0
    assert 'removed: pod pod5 is gone' in capsys.readouterr().out


OFF_LIST = [301, 302, 404, 408, 409, 413, 418, 451]


@pytest.mark.parametrize('status', OFF_LIST)
def test_a_create_answer_outside_the_refusals_lets_the_list_decide_and_adopts(lab, status):
    def answered(call):
        lab['cloud'].default('POST /v2/pods', call)
        return status, {'detail': 'something'}
    lab['cloud'].script['POST /v2/pods'] = [answered]
    assert rp.main([*create_argv(), '--yes']) == 0
    rec = record(lab)
    assert rec['state'] == 'adopted' and rec['pod_id'] == 'pod1'
    assert len(lab['cloud'].requests('POST', '/v2/pods')) == 1


@pytest.mark.parametrize('status', OFF_LIST)
def test_a_create_answer_outside_the_refusals_with_no_pod_keeps_the_record_in_doubt(lab, status):
    lab['cloud'].script['POST /v2/pods'] = [(status, {'detail': 'something'})]
    message = failed([*create_argv(), '--yes'])
    assert f'answered {status}' in message and 'forget' in message
    assert record(lab)['state'] == 'not-created'
    assert len(lab['cloud'].requests('GET', '/v2/pods')) == 1 + 3


def overpriced_and_stuck(lab, capsys) -> str:
    lab['cloud'].cost = 2.0
    lab['cloud'].delete_effect = 'ignore'
    message = failed([*create_argv(), '--yes'])
    assert 'removed: pod' not in capsys.readouterr().out
    lab['cloud'].delete_effect = 'terminate'
    return message


def test_an_unproven_removal_after_the_cost_check_names_the_command_to_run_now(lab, capsys):
    message = overpriced_and_stuck(lab, capsys)
    assert 'NOT proven gone' in message and 'run python tools/rent_pod.py remove --id pod1 now' in message
    assert 'do not start the watchdog and wait as if the create had worked' in message
    rec = record(lab)
    assert rec['pod_id'] == 'pod1' and rec['state'] == 'cost-refused' and 'removed' not in rec
    assert rp.main(['remove', '--name', 'train-1']) == 0
    assert 'removed: pod pod1 is gone' in capsys.readouterr().out


def test_a_watchdog_started_after_a_failed_cost_check_removes_the_pod_at_its_first_poll(lab, capsys):
    overpriced_and_stuck(lab, capsys)
    started = lab['clock'].t
    assert rp.main(['watchdog', '--name', 'train-1']) == 0
    out = capsys.readouterr().out
    assert 'the cost check after create failed: removing pod pod1' in out and 'removed: pod pod1 is gone' in out
    assert [c['at'] for c in lab['cloud'].requests('DELETE') if c['at'] >= started][0] == started


@pytest.mark.parametrize('text', ['{not json', '[1, 2]', '"x"', ''])
def test_a_file_that_is_not_a_record_blocks_create_and_forget_frees_it_by_the_file_age(lab, capsys, text):
    lab['records'].mkdir(parents=True)
    path = lab['records'] / 'old-1.json'
    path.write_text(text)
    set_mtime(path, START - timedelta(minutes=5))
    message = failed([*create_argv(), '--yes'])
    assert 'old-1.json (not readable as a record)' in message and 'forget' in message
    no_create(lab)
    message = failed(['forget', '--name', 'old-1'])
    assert '5 min old' in message and 'unexpected' not in message
    set_mtime(path, START - timedelta(minutes=11))
    lab['cloud'].add_pod('late1', 'RUNNING', name='other')
    assert 'late1' in failed(['forget', '--name', 'old-1'])
    lab['cloud'].pods['late1']['status'] = 'TERMINATED'
    assert rp.main(['forget', '--name', 'old-1']) == 0
    assert 'not readable as a record' in capsys.readouterr().out
    assert not path.exists() and len(list(lab['records'].glob('old-1.*.forgotten'))) == 1
    assert rp.main([*create_argv(), '--yes']) == 0


@pytest.mark.parametrize('created', [None, 'not a time', '2026-11-16T07:00:00', 7])
def test_forget_takes_the_file_age_when_the_record_cannot_say(lab, created):
    rec = make_record(lab, name='old-1', pod_id=None, state='creating')
    if created is None:
        del rec['created']
    else:
        rec['created'] = created
    path = lab['records'] / 'old-1.json'
    path.write_text(json.dumps(rec))
    set_mtime(path, START - timedelta(minutes=5))
    assert '5 min old' in failed(['forget', '--name', 'old-1'])
    set_mtime(path, START - timedelta(minutes=11))
    assert rp.main(['forget', '--name', 'old-1']) == 0


@pytest.mark.parametrize('argv', [['status', '--name', 'train-1'], ['remove', '--name', 'train-1'],
                                  ['watchdog', '--name', 'train-1'], ['wait', '--name', 'train-1'],
                                  ['deadman', '--name', 'train-1']])
def test_a_record_that_is_not_json_gives_a_plain_refusal(lab, argv):
    lab['records'].mkdir(parents=True)
    (lab['records'] / 'train-1.json').write_text('{not json')
    message = failed(argv)
    assert 'unexpected' not in message and 'not readable as a record' in message
    assert lab['cloud'].calls == []


# T16: the data center of a pod, and why a pod is not reachable


def test_prices_for_one_gpu_gives_each_data_center_with_a_price_now_in_id_order(lab, capsys):
    lab['cloud'].stock['NVIDIA L40S'] = {'US-GA-2': (1.29, 'Medium'), 'CA-MTL-3': (1.19, 'High'),
                                         'EUR-IS-5': (1.09, 'Low')}
    assert rp.main(['prices', '--gpu', 'NVIDIA L40S']) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ['data', 'center', 'now', 'stock']
    assert [r.split() for r in lines[1:]] == [['CA-MTL-3', '1.19', 'High'], ['EUR-IS-5', '1.09', 'Low'],
                                              ['US-GA-2', '1.29', 'Medium']]
    calls = lab['cloud'].calls
    assert len(calls) == 2 and calls[0]['body']['query'] == 'query { dataCenters { id } }'
    query = calls[1]['body']['query']
    assert query.startswith('query { gpuTypes(input: {id: "NVIDIA L40S"}) { id d0: lowestPrice(input: {gpuCount: 1, '
                            'secureCloud: true, dataCenterId: "CA-MTL-3"}) { uninterruptablePrice stockStatus }')
    assert re.findall(r'dataCenterId: "([^"]+)"', query) == ['CA-MTL-3', 'EUR-IS-4', 'EUR-IS-5', 'US-GA-2']


@pytest.mark.parametrize('gpu', ['NVIDIA A40', 'NVIDIA NO SUCH CARD'])
def test_prices_for_one_gpu_says_so_when_no_data_center_lists_it(lab, capsys, gpu):
    assert rp.main(['prices', '--gpu', gpu]) == 0
    assert capsys.readouterr().out.strip() == f'no data center lists {gpu} now'
    assert len(lab['cloud'].calls) == 2


def test_prices_for_one_gpu_passes_over_an_alias_answered_null(lab, capsys):
    def answer(call):
        return 200, {'data': {'gpuTypes': [{'id': 'NVIDIA L40S', 'd0': None, 'd1': 'odd',
                                            'd2': {'uninterruptablePrice': 1.09, 'stockStatus': 'Low'}}]}}
    lab['cloud'].data_centers = ['CA-MTL-3', 'EUR-IS-4', 'EUR-IS-5']
    lab['cloud'].script['graphql dataCenterPrices'] = [answer]
    rp.main(['prices', '--gpu', 'NVIDIA L40S'])
    assert [r.split()[0] for r in capsys.readouterr().out.splitlines()[1:]] == ['EUR-IS-5']


def test_prices_without_gpu_is_as_before(lab, capsys):
    assert rp.main(['prices']) == 0
    assert len(lab['cloud'].calls) == 1 and 'gpuTypes { id displayName' in lab['cloud'].calls[0]['body']['query']


def test_the_create_body_with_a_data_center_gains_only_its_id(lab, capsys):
    rec = created(lab, '--data-center', 'EUR-IS-5', '--yes')
    body = lab['cloud'].requests('POST', '/v2/pods')[0]['body']
    expected = {**CHECKED_BODY, 'dataCenterIds': ['EUR-IS-5']}
    assert sorted(body) == sorted(expected)
    for key, value in expected.items():
        assert body[key] == value, key
    assert 'data center: EUR-IS-5' in capsys.readouterr().out
    assert rec['price'] == 1.09


def test_create_refuses_a_data_center_without_a_price_now_and_names_those_with_one(lab):
    message = failed([*create_argv(), '--data-center', 'EUR-IS-4', '--yes'])
    assert 'no on-demand price in EUR-IS-4 now' in message and 'CA-MTL-3, EUR-IS-5' in message
    assert 'nothing was created' in message
    no_create(lab)


def test_create_in_a_data_center_names_none_when_no_data_center_has_the_gpu(lab):
    lab['cloud'].stock = {}
    assert 'data centers with one now: none' in failed([*create_argv(), '--data-center', 'EUR-IS-5'])
    no_create(lab)


@pytest.mark.parametrize('dc', ['eur-is-5', 'EUR-IS-123', 'EUR_IS_5', 'EUR-IS-5 ', 'E-IS-5', 'EURO1-IS-5',
                                'EUR-IS-5"}) { x', ''])
def test_create_refuses_a_malformed_data_center_before_any_request(lab, dc):
    assert 'data center' in failed([*create_argv(), '--data-center', dc, '--yes'])
    assert lab['cloud'].calls == []


def test_the_cost_check_uses_the_price_of_the_chosen_data_center(lab, capsys):
    lab['cloud'].stock['NVIDIA L40S']['US-GA-2'] = (2.50, 'Low')
    message = failed([*create_argv(dollars='10'), '--data-center', 'US-GA-2', '--yes'])
    assert '2.50 dollars per hour' in message and 'above the ceiling 10.00' in message
    no_create(lab)
    lab['cloud'].cost = 2.5
    rec = created(lab, '--data-center', 'US-GA-2', '--max-dollars', '11', '--yes')
    assert rec['price'] == 2.5 and rec['cost'] == 2.5 and lab['cloud'].requests('DELETE') == []
    assert '2.50 dollars per hour (secure on-demand now in US-GA-2, stock Low)' in capsys.readouterr().out


def test_a_cost_above_the_data_center_price_removes_the_pod(lab):
    lab['cloud'].stock['NVIDIA L40S']['US-GA-2'] = (2.50, 'Low')
    lab['cloud'].cost = 2.7
    message = failed([*create_argv(dollars='12'), '--data-center', 'US-GA-2', '--yes'])
    assert '2.7' in message and '2.5' in message and lab['cloud'].requests('DELETE', '/v2/pods/pod1')


def test_the_record_takes_the_data_center_from_the_create_answer(lab, capsys):
    rec = created(lab, '--data-center', 'EUR-IS-5', '--yes')
    assert rec['data_center'] == 'EUR-IS-5' and rec['data_center_asked'] == 'EUR-IS-5'
    assert lab['cloud'].requests('GET', '/v2/pods/pod1') == []
    assert 'created: pod pod1 in EUR-IS-5' in capsys.readouterr().out


def test_an_adopted_pod_takes_the_data_center_of_its_list_entry(lab, capsys):
    cloud = lab['cloud']

    def lost(call):
        cloud.add_pod('podX', 'PROVISIONING')['dataCenterId'] = 'EUR-IS-5'
        raise TimeoutError('timed out')
    cloud.script['POST /v2/pods'] = [lost]
    assert rp.main([*create_argv(), '--yes']) == 0
    rec = record(lab)
    assert rec['state'] == 'adopted' and rec['data_center'] == 'EUR-IS-5'
    assert cloud.requests('GET', '/v2/pods/podX') == []


def test_status_names_an_unknown_data_center_the_same_way_for_a_live_and_a_gone_pod(lab, capsys):
    make_record(lab)
    lab['cloud'].add_pod('pod1', 'RUNNING')
    assert rp.main(['status', '--name', 'train-1']) == 0
    assert 'in data center not known,' in capsys.readouterr().out
    del lab['cloud'].pods['pod1']
    assert rp.main(['status', '--name', 'train-1']) == 0
    assert 'not found by the provider (gone), data center not known\n' in capsys.readouterr().out


def test_the_record_takes_the_data_center_from_the_first_get_and_status_and_list_print_it(lab, capsys):
    rec = created(lab, '--yes')
    assert rec['data_center'] is None and rec['data_center_asked'] is None
    lab['cloud'].on_get = lambda pod: pod.update(status='RUNNING', dataCenterId='EUR-IS-4',
                                                 ssh={'proxy': PROXY, 'direct': DIRECT})
    assert rp.main(['status', '--name', 'train-1']) == 0
    assert 'pod pod1 RUNNING in data center EUR-IS-4' in capsys.readouterr().out
    assert record(lab)['data_center'] == 'EUR-IS-4'
    lab['cloud'].pods['pod1'].pop('dataCenterId')
    lab['cloud'].on_get = None
    assert rp.main(['list']) == 0
    assert capsys.readouterr().out.split() == ['pod1', 'train-1', 'RUNNING', '1.09/h', 'NVIDIA', 'L40S', 'EUR-IS-4']


def test_wait_saves_the_data_center_of_its_first_get(lab, capsys):
    make_record(lab)
    lab['cloud'].add_pod('pod1', 'RUNNING').update(dataCenterId='EUR-IS-4', ssh={'proxy': PROXY, 'direct': DIRECT})
    assert rp.main(['wait', '--name', 'train-1']) == 0
    assert record(lab)['data_center'] == 'EUR-IS-4'


def test_the_watchdog_saves_the_data_center_too(lab, capsys):
    make_record(lab, hours=1, dollars=50)
    lab['cloud'].add_pod('pod1', 'RUNNING')['dataCenterId'] = 'EUR-IS-4'
    assert rp.main(['watchdog', '--name', 'train-1']) == 0
    rec = record(lab)
    assert rec['data_center'] == 'EUR-IS-4' and 'removed' in rec


def test_wait_names_the_three_tcp_outcomes_and_the_data_center_on_each_poll(lab, capsys):
    make_record(lab)
    lab['cloud'].add_pod('pod1', 'RUNNING').update(dataCenterId='EUR-IS-4', ssh={'proxy': PROXY, 'direct': DIRECT})
    lab['tcp']['words'] = ['timed out', 'refused']
    assert rp.main(['wait', '--name', 'train-1']) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == '08:00:00 UTC RUNNING, TCP to 195.26.233.3:34446 timed out, data center EUR-IS-4'
    assert lines[2] == '08:00:10 UTC RUNNING, TCP to 195.26.233.3:34446 refused, data center EUR-IS-4'
    assert lines[3] == 'ssh ready: pod pod1 at 195.26.233.3:34446 (TCP open), data center EUR-IS-4'


def test_a_poll_line_before_the_data_center_is_known_does_not_name_one(lab, capsys):
    make_record(lab)
    lab['cloud'].add_pod('pod1', 'STARTING')
    lab['cloud'].on_get = lambda pod: pod.update(status='RUNNING', ssh={'proxy': None, 'direct': DIRECT}) \
        if lab['clock'].sleeps else None
    assert rp.main(['wait', '--name', 'train-1']) == 0
    assert capsys.readouterr().out.splitlines()[1] == '08:00:00 UTC status STARTING, ssh.direct not set yet'


def test_the_tcp_check_tells_open_and_refused_on_loopback_only(monkeypatch):
    def loopback_only(address, *args, **kwargs):
        assert address[0] == '127.0.0.1'
        return REAL_CREATE_CONNECTION(address, *args, **kwargs)
    monkeypatch.setattr(socket, 'create_connection', loopback_only)
    with socket.socket() as listening, socket.socket() as closed:
        listening.bind(('127.0.0.1', 0))
        listening.listen(1)
        # Bound but not listening: the kernel answers a connect with a reset, as a host with no sshd does.
        closed.bind(('127.0.0.1', 0))
        assert REAL_TCP_CHECK('127.0.0.1', listening.getsockname()[1]) == 'open'
        assert REAL_TCP_CHECK('127.0.0.1', closed.getsockname()[1]) == 'refused'


@pytest.mark.parametrize('error, word', [(socket.timeout('timed out'), 'timed out'),
                                         (TimeoutError('timed out'), 'timed out'),
                                         (ConnectionRefusedError(111, 'refused'), 'refused'),
                                         (OSError(113, 'No route to host'), 'unreachable'),
                                         (socket.gaierror(-2, 'Name or service not known'), 'unreachable')])
def test_the_tcp_check_keeps_its_connect_limit_and_names_the_outcome(monkeypatch, error, word):
    seen = []

    def connect(address, timeout=None):
        seen.append(timeout)
        raise error
    monkeypatch.setattr(socket, 'create_connection', connect)
    assert REAL_TCP_CHECK('195.26.233.3', 34446) == word
    assert seen == [5] and rp.TCP_SECONDS == 5


def stuck(lab, address_after=60, word='refused', hours=4):
    make_record(lab, hours=hours)
    pod = lab['cloud'].add_pod('pod1', 'RUNNING')
    pod.update(dataCenterId='EUR-IS-4', ssh={'proxy': PROXY, 'direct': None})
    lab['tcp']['word'] = word
    lab['cloud'].on_get = lambda p: p['ssh'].update(direct=DIRECT) \
        if lab['clock'].t >= START + timedelta(seconds=address_after) else None
    return pod


def test_wait_says_why_at_its_limit_with_the_proxy_line_and_removes_the_pod(lab, capsys):
    stuck(lab)
    message = failed(['wait', '--name', 'train-1', '--timeout-min', '3'])
    assert 'no SSH after 3 min' in message and 'pod pod1 was removed' in message
    assert 'The last TCP check of 195.26.233.3:34446 gave refused' in message
    assert 'the host answers and nothing listens on the port' in message
    assert re.search(r'\. [a-z]', message) is None
    assert 'the address was known since 08:01:00 UTC (2 min)' in message
    assert 'ssh 7xk2pod-64411f2a@ssh.runpod.io' in message
    assert "opens a shell through the provider's relay and carries no rsync or scp" in message
    assert 'to look inside, not to run the chain' in message
    assert lab['cloud'].requests('DELETE', '/v2/pods/pod1')
    assert 'removed: pod pod1 is gone' in capsys.readouterr().out


def test_wait_at_its_limit_says_when_no_address_was_ever_given(lab, capsys):
    stuck(lab, address_after=10 ** 6, word='open')
    message = failed(['wait', '--name', 'train-1', '--timeout-min', '1'])
    assert 'The answers never gave an address in ssh.direct, so no TCP check was made' in message
    assert re.search(r'\. [a-z]', message) is None
    assert 'ssh 7xk2pod-64411f2a@ssh.runpod.io' in message and lab['tcp']['calls'] == []


def test_wait_at_its_limit_names_a_timed_out_check(lab, capsys):
    stuck(lab, word='timed out')
    message = failed(['wait', '--name', 'train-1', '--timeout-min', '2'])
    assert 'gave timed out (no answer within 5 s)' in message


def test_wait_at_its_limit_explains_an_unreachable_word_without_claiming_a_cause(lab):
    stuck(lab, word='unreachable')
    message = failed(['wait', '--name', 'train-1', '--timeout-min', '2'])
    assert 'gave unreachable (the connect failed otherwise: no route, a name that does not resolve, or a reset)' \
        in message


def heartbeat(lab, age_seconds=0, pid=None, poll=60, name='train-1'):
    lab['records'].mkdir(parents=True, exist_ok=True)
    stamp = (lab['clock'].t - timedelta(seconds=age_seconds)).isoformat()
    (lab['records'] / f'{name}.heartbeat').write_text(f'{stamp} {os.getpid() if pid is None else pid} {poll}\n')


class FreshBeat:
    """Plays a watchdog of this process that polled at every step of the fake clock."""

    def __init__(self, lab):
        self.lab, self.sleep = lab, lab['clock'].sleep
        heartbeat(lab)

    def __call__(self, seconds):
        self.sleep(seconds)
        heartbeat(self.lab)


def test_wait_with_keep_on_timeout_sends_no_delete_and_says_so_in_capitals(lab, capsys, monkeypatch):
    stuck(lab)
    monkeypatch.setattr(rp, 'sleep', FreshBeat(lab))
    message = failed(['wait', '--name', 'train-1', '--timeout-min', '2', '--keep-on-timeout'])
    assert 'POD pod1 IS KEPT, NOT REMOVED' in message and '238 MIN LEFT TO ITS DEADLINE' in message
    assert 'watchdog last polled 0 min ago' in message and 'STALE' not in message
    assert 'The last TCP check of 195.26.233.3:34446 gave refused' in message
    assert 'ssh 7xk2pod-64411f2a@ssh.runpod.io' in message and 'watchdog' in message
    assert 'remove --name train-1' in message
    assert lab['cloud'].requests('DELETE') == [] and 'removed' not in record(lab)
    assert 'removed: pod' not in capsys.readouterr().out


@pytest.mark.parametrize('beat, why', [(None, 'no watchdog heartbeat for train-1'),
                                       ({'age_seconds': 181}, 'the watchdog heartbeat of train-1 is stale (3 min old'),
                                       ({'age_seconds': -60}, 'the watchdog heartbeat of train-1 is stale'),
                                       ({'poll': 'nan'}, 'the watchdog heartbeat of train-1 is stale'),
                                       ({'pid': 2 ** 31 - 1}, 'the watchdog process 2147483647 of train-1 is not'),
                                       ({'pid': 0}, 'the watchdog process 0 of train-1 is not running'),
                                       ({'pid': -1}, 'the watchdog process -1 of train-1 is not running')])
def test_keep_on_timeout_removes_the_pod_when_no_watchdog_polls_for_it(lab, capsys, beat, why):
    stuck(lab)
    if beat is not None:
        # Written at the end of the wait, so only what the case names makes it unfit.
        lab['cloud'].script['GET /v2/pods/pod1'] = [None] * 12 + [lambda call: heartbeat(lab, **beat)]
    message = failed(['wait', '--name', 'train-1', '--timeout-min', '2', '--keep-on-timeout'])
    assert 'KEPT' not in message and 'pod pod1 was removed' in message
    assert f'The pod is not kept (--keep-on-timeout): {why}' in message
    assert 'and nothing else would remove it' in message
    assert lab['cloud'].requests('DELETE', '/v2/pods/pod1') and 'removed' in record(lab)
    assert why in capsys.readouterr().out


def test_keep_on_timeout_does_not_keep_a_pod_past_its_deadline(lab, capsys, monkeypatch):
    stuck(lab, hours=1)
    lab['clock'].t = START + timedelta(minutes=58)
    monkeypatch.setattr(rp, 'sleep', FreshBeat(lab))
    message = failed(['wait', '--name', 'train-1', '--timeout-min', '15', '--keep-on-timeout'])
    assert 'was removed' in message and 'KEPT' not in message and 'its deadline has come' in message
    assert lab['cloud'].requests('DELETE', '/v2/pods/pod1')


def test_keep_on_timeout_still_removes_a_pod_that_went_to_error(lab):
    make_record(lab)
    lab['cloud'].add_pod('pod1', 'ERROR')
    assert 'ERROR' in failed(['wait', '--name', 'train-1', '--keep-on-timeout'])
    assert lab['cloud'].requests('DELETE', '/v2/pods/pod1')


@pytest.mark.parametrize('extra, end', [([], 'at that limit it removes the pod'),
                                        (['--keep-on-timeout'], 'at that limit it keeps the pod')])
def test_wait_first_states_its_limit_and_what_it_does_there(lab, capsys, extra, end):
    make_record(lab)
    lab['cloud'].add_pod('pod1', 'RUNNING')['ssh'] = {'proxy': None, 'direct': DIRECT}
    assert rp.main(['wait', '--name', 'train-1', *extra]) == 0
    first = capsys.readouterr().out.splitlines()[0]
    assert first.startswith('08:00:00 UTC wait: polls pod pod1 every 10 s until 08:15:00 UTC (15 min); ')
    assert end in first and 'guard' not in first


def test_wait_first_line_says_at_once_whether_a_watchdog_would_let_it_keep_the_pod(lab, capsys):
    make_record(lab)
    lab['cloud'].add_pod('pod1', 'RUNNING')['ssh'] = {'proxy': None, 'direct': DIRECT}
    assert rp.main(['wait', '--name', 'train-1', '--keep-on-timeout']) == 0
    first = capsys.readouterr().out.splitlines()[0]
    assert 'only if a watchdog still polls for it then, and removes it otherwise' in first
    assert first.endswith('now: no watchdog heartbeat for train-1')
    heartbeat(lab)
    assert rp.main(['wait', '--name', 'train-1', '--keep-on-timeout']) == 0
    assert 'now: watchdog last polled 0 min ago' in capsys.readouterr().out.splitlines()[0]


def test_wait_first_line_names_the_deadline_when_it_comes_first(lab, capsys):
    make_record(lab, hours=1)
    lab['clock'].t = START + timedelta(minutes=50)
    lab['cloud'].add_pod('pod1', 'RUNNING')['ssh'] = {'proxy': None, 'direct': DIRECT}
    assert rp.main(['wait', '--name', 'train-1']) == 0
    assert 'until 09:00:00 UTC (the deadline of the pod)' in capsys.readouterr().out.splitlines()[0]


def test_a_proxy_line_with_odd_characters_is_not_printed(lab):
    stuck(lab).update(ssh={'proxy': {'command': 'ssh x@y; rm -rf ~'}, 'direct': None})
    message = failed(['wait', '--name', 'train-1', '--timeout-min', '1'])
    assert 'rm -rf' not in message and 'no proxy line' in message


def test_the_key_appears_in_no_output_of_the_new_paths(lab, capsys):
    outputs = []
    lab['cloud'].script['graphql dataCenters'] = [(200, {'data': {'dataCenters': [{'id': 'EUR-IS-5'}]},
                                                         'note': KEY})]
    assert rp.main(['prices', '--gpu', 'NVIDIA L40S']) == 0
    outputs.append(failed([*create_argv(), '--data-center', 'EUR-IS-4']))
    lab['cloud'].script['POST /v2/pods'] = [lambda call: (201, {**lab['cloud'].default('POST /v2/pods', call)[1],
                                                                'dataCenterId': 'EUR-IS-5'})]
    created(lab, '--data-center', 'EUR-IS-5', '--yes')
    lab['cloud'].pods['pod1'].update(status='RUNNING', ssh={'proxy': PROXY, 'direct': DIRECT})
    lab['tcp']['word'] = 'refused'
    lab['cloud'].script['GET /v2/pods/pod1'] = [(500, {'detail': f'echo {KEY}'}), OSError(f'Bearer {KEY}')]
    outputs.append(failed(['wait', '--name', 'train-1', '--timeout-min', '1', '--keep-on-timeout']))
    assert rp.main(['status', '--name', 'train-1']) == 0
    assert rp.main(['list']) == 0
    outputs.append(failed(['wait', '--name', 'train-1', '--timeout-min', '1']))
    out = capsys.readouterr()
    written = ''.join(p.read_text() for p in lab['records'].rglob('*'))
    for text in (out.out, out.err, written, *outputs):
        assert KEY not in text and KEY[4:] not in text and S3_SECRET not in text
    assert '<key>' in out.out
