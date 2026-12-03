"""Create one GPU pod at RunPod through its REST API, find its SSH address, guard its cost and remove it with proof.
tools/rent_gpu.py then works on the pod over SSH. See .docs/research/2026-11-15-runpod/check.md for the API facts.

  python tools/rent_pod.py balance
  python tools/rent_pod.py prices [--min-gb N | --gpu "GPU ID"]
  python tools/rent_pod.py list
  python tools/rent_pod.py create --name NAME --gpu "GPU ID" --max-hours H --max-dollars D [--data-center ID]
      [--serve-port PORT] [--yes]
  python tools/rent_pod.py wait --name NAME [--timeout-min 15] [--identity PATH] [--keep-on-timeout]
  python tools/rent_pod.py status --name NAME
  python tools/rent_pod.py remove --name NAME | --id ID
  python tools/rent_pod.py watchdog --name NAME [--poll-seconds 60]
  python tools/rent_pod.py deadman --name NAME [--identity PATH]
  python tools/rent_pod.py forget --name NAME

The API key is the value of the `key=` line of ~/.config/devobot/gpu_key, read for each request, never written and
never printed. create refuses a name with a record, a record in doubt (a create whose outcome is not known), any
pod of the account not TERMINATED, an account that spends already, a GPU without an on-demand price now, a cost at
H hours above D, D above the balance minus 5 dollars, and H above 12 or D above 60 (ceilings in the code, no flag
passes them). With --data-center the price of that data center counts, and a data center without one now is
refused; prices --gpu lists the data centers with a price now. Without --yes it only prints the plan. wait removes
the pod at its limit unless --keep-on-timeout is given and a watchdog polls for the pod, and says whether the SSH
port refused or did not answer. --serve-port also asks a public TCP port for that port of the pod, and status then
prints `serve address: http://IP:PORT` once the pod's answer maps it.
Each pod has a record in results/rent/pods/NAME.json of the main checkout ~/dev/devobot, and every command refuses
to run from any other copy of this file; remove prints `removed: pod ID is gone` only after the proof.
"""

from __future__ import annotations

import argparse
import fcntl
import getpass
import http.client
import json
import math
import os
import pwd
import re
import shlex
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve()
# Records, the doubt block and the create lock guard only when every run shares them. A fixed path rather than the
# git common directory, which joins the worktrees of one clone but would give a second clone its own records and
# lock. The home comes from the password database, so a changed HOME does not move it and no login is written here.
MAIN_CHECKOUT = (Path(pwd.getpwuid(os.getuid()).pw_dir) / 'dev' / 'devobot').resolve()
KEY_FILE = Path.home() / '.config' / 'devobot' / 'gpu_key'
RECORDS = MAIN_CHECKOUT / 'results' / 'rent' / 'pods'
REST = 'https://api.runpod.io'
GRAPHQL = 'https://api.runpod.io/graphql'
USER_AGENT = 'pod-client/1.0'
# A larger run is a code change with a review, never a flag.
MAX_HOURS = 12
MAX_DOLLARS = 60
BALANCE_RESERVE = 5
COST_TOLERANCE = 0.05
# Container and volume disk each bill 0.10 dollars per GB per month while the pod runs (pods.md, section 3).
STORAGE_PER_GB_HOUR = 0.10 / 730
DEFAULT_IMAGE = 'runpod/pytorch:2.1.0-cu1281-torch2121-ubuntu2404'
DEFAULT_IDENTITY = '~/.ssh/zenBook'
REQUEST_SECONDS = 30
TCP_SECONDS = 5
TCP_MEANING = {'refused': 'the host answers and nothing listens on the port',
               'timed out': f'no answer within {TCP_SECONDS} s',
               'unreachable': 'the connect failed otherwise: no route, a name that does not resolve, or a reset'}
WAIT_POLL_SECONDS = 10
MAX_WAIT_MINUTES = 60
PROOF_SECONDS = 120
PROOF_POLL_SECONDS = 10
LOST_CREATE_LISTINGS = 3
# Answers to the create that prove nothing was created; any other answer may hide a pod, so the list decides.
CREATE_REFUSALS = (400, 401, 402, 403, 422, 429)
# States of a record with no pod id whose create may still land; each blocks every create until forget.
DOUBTFUL = ('creating', 'unknown', 'not-created', 'queued', 'duplicate')
FORGET_AFTER_MINUTES = 10
CREATE_LOCK = '.create.lock'
DEADMAN_LOG = '/workspace/deadman.log'
# The options tools/rent_gpu.py uses, so the deadman's ssh behaves like the other ssh calls.
SSH_OPTIONS = ('-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', '-o', 'ServerAliveInterval=15', '-o',
               'ServerAliveCountMax=3', '-o', 'StrictHostKeyChecking=accept-new')
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}')
POD_ID = re.compile(r'[A-Za-z0-9_-]{1,64}')
# The owner's file writes the line as `key=...`; `key: ...` is accepted too.
KEY_LINE = re.compile(r'\s*key\s*[:=]\s*(.*?)\s*')
KEY_VALUE = re.compile(r'[A-Za-z0-9_-]{8,256}')
HOST = re.compile(r'[A-Za-z0-9.:-]{1,255}')
DATA_CENTER = re.compile(r'[A-Z]{2,4}-[A-Z]{2,4}-[0-9]{1,2}')
# A provider value is only shown and stored, so a looser form than the option's is taken.
DATA_CENTER_SEEN = re.compile(r'[A-Za-z0-9_-]{1,32}')
# Printed for a person to paste, so a line with shell syntax in it is not shown.
PROXY_COMMAND = re.compile(r'ssh [A-Za-z0-9._@:-]{1,200}( -[A-Za-z] [A-Za-z0-9._@:/~-]{1,200})*')
BALANCE_QUERY = 'query { myself { clientBalance currentSpendPerHr spendLimit } }'
GPU_QUERY = ('query { gpuTypes { id displayName memoryInGb secureCloud communityCloud securePrice communityPrice '
             'lowestPrice(input: {gpuCount: 1, secureCloud: true}) { uninterruptablePrice stockStatus } } }')
DATA_CENTERS_QUERY = 'query { dataCenters { id } }'


class ApiError(Exception):
    """The provider answered, but not with what the command needs; the text is already free of the key."""


class NoAnswer(ApiError):
    """No HTTP answer came back, so a request that changes something may or may not have taken effect."""


class UnknownPod(ApiError):
    """remove --id named an id the provider never showed alive and never accepted a DELETE for: perhaps a typo."""


def now() -> datetime:
    return datetime.now(timezone.utc)


def sleep(seconds: float) -> None:
    time.sleep(seconds)


def iso(at: datetime) -> str:
    return at.astimezone(timezone.utc).isoformat(timespec='seconds')


def clock(at: datetime) -> str:
    return f'{at.astimezone(timezone.utc):%H:%M:%S} UTC'


def number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def read_key() -> str:
    """The value of the first `key=` or `key:` line. The lines before it (storage credentials, comments) are passed
    over and not kept, and the file is not read past it."""
    try:
        with KEY_FILE.open() as f:
            for line in f:
                match = KEY_LINE.fullmatch(line.rstrip('\n'))
                if match:
                    if not KEY_VALUE.fullmatch(match.group(1)):
                        raise SystemExit(f'{KEY_FILE}: the key line holds characters a key does not have')
                    return match.group(1)
    except OSError as exc:
        raise SystemExit(f'{KEY_FILE}: cannot be read ({type(exc).__name__})') from None
    raise SystemExit(f'{KEY_FILE}: no line starting with "key=" or "key:"')


def scrub(text: str, key: str | None = None) -> str:
    if key is None:
        try:
            key = read_key()
        except SystemExit:
            return text
    return text.replace(key, '<key>')


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the Authorization header to another address; it comes back as an error instead."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def transport(method: str, url: str, headers: dict, body: bytes | None, timeout: float) -> tuple[int, bytes]:
    """Every HTTP request passes here, so tests replace this one function and open no connection."""
    opener = urllib.request.build_opener(_NoRedirect)
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with opener.open(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def call(method: str, url: str, body: dict | None = None) -> tuple[int, object]:
    key = read_key()
    headers = {'Authorization': f'Bearer {key}', 'User-Agent': USER_AGENT, 'Accept': 'application/json'}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers['Content-Type'] = 'application/json'
    shown = url.removeprefix(REST)
    try:
        status, raw = transport(method, url, headers, data, REQUEST_SECONDS)
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise NoAnswer(scrub(f'{method} {shown}: no answer ({type(exc).__name__}: {exc})', key)) from None
    text = scrub((raw or b'').decode('utf-8', 'replace'), key)
    try:
        payload = json.loads(text) if text.strip() else None
    except ValueError:
        payload = {'detail': text[:300]}
    return status, payload


def rest(method: str, path: str, body: dict | None = None) -> tuple[int, object]:
    return call(method, REST + path, body)


def problem(payload) -> str:
    if isinstance(payload, dict):
        parts = [str(payload[k]) for k in ('title', 'detail') if payload.get(k)]
        if isinstance(payload.get('errors'), list):
            parts += [e.get('message', str(e)) if isinstance(e, dict) else str(e) for e in payload['errors'][:3]]
        if parts:
            return '; '.join(parts)[:500]
    return 'no detail' if payload is None else str(payload)[:300]


def graphql(query: str) -> dict:
    status, payload = call('POST', GRAPHQL, {'query': query})
    if status != 200 or not isinstance(payload, dict) or payload.get('errors') or not isinstance(
            payload.get('data'), dict):
        raise ApiError(f'GraphQL query answered {status}: {problem(payload)}')
    return payload['data']


def account() -> dict:
    me = graphql(BALANCE_QUERY).get('myself')
    if not isinstance(me, dict) or number(me.get('clientBalance')) is None:
        raise ApiError(f'GraphQL myself gave no balance: {str(me)[:200]}')
    return me


def balance_line(me: dict) -> str:
    spend, limit = number(me.get('currentSpendPerHr')), me.get('spendLimit')
    return (f'balance {number(me["clientBalance"]):.2f} dollars, spending '
            f'{"unknown" if spend is None else f"{spend:.2f}"} dollars per hour now, spend limit {limit} dollars '
            f'per hour')


def gpu_types() -> list[dict]:
    types = graphql(GPU_QUERY).get('gpuTypes')
    if not isinstance(types, list):
        raise ApiError('GraphQL gpuTypes gave no list')
    return [t for t in types if isinstance(t, dict)]


def now_price(gpu: dict) -> float | None:
    """The secure on-demand price for one GPU now; None when the card has no stock."""
    low = gpu.get('lowestPrice') if isinstance(gpu.get('lowestPrice'), dict) else {}
    price = number(low.get('uninterruptablePrice'))
    if price is None or price <= 0 or not low.get('stockStatus'):
        return None
    return price


def data_center_query(gpu: str, ids: list[str]) -> str:
    """One alias per data center; json.dumps gives a GraphQL string literal, so no id or GPU name can end it."""
    fields = ' '.join(f'd{i}: lowestPrice(input: {{gpuCount: 1, secureCloud: true, dataCenterId: {json.dumps(dc)}}}) '
                      f'{{ uninterruptablePrice stockStatus }}' for i, dc in enumerate(ids))
    return f'query {{ gpuTypes(input: {{id: {json.dumps(gpu)}}}) {{ id {fields} }} }}'


def data_center_prices(gpu: str) -> dict[str, tuple[float, str]]:
    """Data center id to (secure on-demand price, stock word) of one GPU type, for those with a price now. Two
    requests: the ids, then one query with an alias per data center."""
    listed = graphql(DATA_CENTERS_QUERY).get('dataCenters')
    if not isinstance(listed, list):
        raise ApiError('GraphQL dataCenters gave no list')
    ids = sorted({d['id'] for d in listed if isinstance(d, dict) and isinstance(d.get('id'), str)
                  and DATA_CENTER_SEEN.fullmatch(d['id'])})
    if not ids:
        return {}
    types = graphql(data_center_query(gpu, ids)).get('gpuTypes')
    if not isinstance(types, list):
        raise ApiError('GraphQL gpuTypes gave no list')
    card = next((t for t in types if isinstance(t, dict) and t.get('id') == gpu), {})
    found = {}
    for i, dc in enumerate(ids):
        price = now_price({'lowestPrice': card.get(f'd{i}')})
        if price is not None:
            found[dc] = (price, str(card[f'd{i}']['stockStatus']))
    return found


def data_center_of(pod: dict) -> str | None:
    dc = pod.get('dataCenterId')
    return dc if isinstance(dc, str) and DATA_CENTER_SEEN.fullmatch(dc) else None


def list_pods() -> list[dict]:
    pods, cursor = [], None
    for _ in range(50):
        path = '/v2/pods' + (f'?cursor={urllib.parse.quote(str(cursor))}' if cursor else '')
        status, payload = rest('GET', path)
        if status != 200 or not isinstance(payload, dict) or not isinstance(payload.get('pods'), list):
            raise ApiError(f'GET /v2/pods answered {status}: {problem(payload)}')
        pods += [p for p in payload['pods'] if isinstance(p, dict)]
        page = payload.get('pagination') if isinstance(payload.get('pagination'), dict) else {}
        if not page.get('hasNextPage'):
            return pods
        cursor = page.get('nextCursor')
        if not cursor:
            # A partial list would let the removal proof miss a pod on a later page.
            raise ApiError('GET /v2/pods says more pages follow but gives no cursor')
    raise ApiError('GET /v2/pods: more than 50 pages')


def alive(pod: dict) -> bool:
    return pod.get('status') != 'TERMINATED'


def check_id(pod_id) -> str:
    if not isinstance(pod_id, str) or not POD_ID.fullmatch(pod_id):
        raise SystemExit(f'pod id {pod_id!r}: use letters, digits, underscore, hyphen')
    return pod_id


def get_pod(pod_id: str) -> tuple[int, dict]:
    status, payload = rest('GET', f'/v2/pods/{check_id(pod_id)}')
    return status, payload if isinstance(payload, dict) else {}


def check_name(name: str) -> str:
    """A plain label, since it names the record file; and one that does not carry this machine's name or the
    login, since it is sent to the provider."""
    if not NAME.fullmatch(name):
        raise SystemExit(f'name {name!r}: use 1 to 64 letters, digits, dot, underscore, hyphen, starting with a '
                         f'letter or digit')
    private = {socket.gethostname().split('.')[0].lower(), getpass.getuser().lower()}
    if any(len(p) >= 3 and p in name.lower() for p in private):
        raise SystemExit(f'name {name!r}: it carries the name of this machine or of the login; choose another')
    return name


def record_path(name: str) -> Path:
    return RECORDS / f'{check_name(name)}.json'


def save(record: dict) -> None:
    path = record_path(record['name'])
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, indent=1) + '\n')
    os.replace(tmp, path)


def read_record(path: Path) -> dict | None:
    """The record in the file, or None when the file is not JSON or not a JSON object."""
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def load(name: str, live: bool = True) -> dict:
    path = record_path(name)
    if not path.is_file():
        raise SystemExit(f'no record {path}')
    record = read_record(path)
    if record is None:
        raise SystemExit(f'{path} is not readable as a record (not JSON, or not a JSON object); run list, remove '
                         f'any alive pod with remove --id, then python tools/rent_pod.py forget --name {name}')
    if live and not record.get('pod_id'):
        raise SystemExit(f'{path} holds no pod id (state {record.get("state")}); run list and use remove --id')
    return record


def latest(record: dict) -> dict:
    """The record as it is on disk now: a long-running command must not save its own old copy over what remove,
    wait or another command wrote since."""
    return read_record(record_path(record['name'])) or record


def all_records() -> list[tuple[Path, dict | None]]:
    """Every record file, with None for one that cannot be read as a record."""
    return [(path, read_record(path)) for path in (sorted(RECORDS.glob('*.json')) if RECORDS.is_dir() else [])]


def say(text: str) -> None:
    """print for the guard paths: a closed output pipe must not stop a removal or the watchdog."""
    try:
        print(text, flush=True)
    except OSError:
        pass


def ceiling(value, cap: float) -> float:
    """A record value capped by the code's ceiling; a value that is not a positive number counts as 0, so the
    watchdog removes the pod at once rather than trusting a broken record."""
    value = number(value)
    return 0.0 if value is None or value <= 0 else min(value, cap)


def limits(record: dict) -> tuple[datetime, float]:
    created = datetime.fromisoformat(record['created'])
    deadline = created + timedelta(hours=ceiling(record.get('max_hours'), MAX_HOURS))
    try:
        deadline = min(deadline, datetime.fromisoformat(record['deadline']))
    except (KeyError, TypeError, ValueError):
        pass
    return deadline, ceiling(record.get('max_dollars'), MAX_DOLLARS)


def spend(record: dict, at: datetime, live_cost=None) -> float:
    """Seconds since creation at the highest hourly rate known, plus the disks; billing may start later, so this
    errs high."""
    hours = max((at - datetime.fromisoformat(record['created'])).total_seconds(), 0) / 3600
    rates = [r for r in (number(record.get('cost')), number(record.get('price')), number(live_cost)) if r is not None]
    storage = number(record.get('storage_per_hour')) or 0.0
    return hours * (max(rates) + storage)


def gone_now(pod_id: str) -> tuple[bool, bool, bool, str]:
    """Both checks of the proof: the pod answers 404 or TERMINATED (by id), and the list no longer has it alive.
    Gives (proven, gone by id, seen alive by either check, what was seen)."""
    status, pod = get_pod(pod_id)
    by_id = status == 404 or (status == 200 and pod.get('status') == 'TERMINATED')
    seen = f'GET answered {status}' + (f' status {pod.get("status")}' if status == 200 else '')
    listed = [p for p in list_pods() if p.get('id') == pod_id and alive(p)]
    seen += f', list shows it {listed[0].get("status")}' if listed else ', list does not show it alive'
    return by_id and not listed, by_id, bool(listed) or (status == 200 and not by_id), seen


def remove_pod(pod_id: str, known: bool = True) -> None:
    """DELETE, then the proof, repeated for up to PROOF_SECONDS; the DELETE goes again while the pod is still seen
    alive, since a lost or refused DELETE leaves it billing. With known False (an id no record holds), an id that
    no check ever showed alive and no DELETE was accepted for is reported as unknown, not as removed."""
    start = now()
    rounds, delete, accepted, seen_alive = [], True, False, False
    while True:
        seen, proven = [], False
        if delete:
            try:
                status, payload = rest('DELETE', f'/v2/pods/{check_id(pod_id)}')
                accepted = accepted or status in (200, 202, 204)
                seen.append(f'DELETE answered {status}' + ('' if status in (200, 202, 204, 404)
                                                           else f' ({problem(payload)})'))
            except NoAnswer as exc:
                seen.append(str(exc))
        try:
            proven, by_id, was_alive, what = gone_now(pod_id)
            seen.append(what)
            seen_alive = seen_alive or was_alive
            delete = not by_id
        except ApiError as exc:
            seen.append(str(exc))
        if proven:
            if known or accepted or seen_alive:
                return
            raise UnknownPod(f'pod {pod_id} is unknown to the provider: no DELETE was accepted and neither GET nor '
                             f'the list showed it alive ({"; ".join(seen)}). It may be a wrong id; nothing is '
                             f'proven removed')
        rounds.append('; '.join(seen))
        if (now() - start).total_seconds() >= PROOF_SECONDS:
            raise ApiError(f'pod {pod_id} is NOT proven gone after {PROOF_SECONDS} s; it may still bill. Last seen: '
                           + ' | '.join(rounds[-3:]))
        sleep(PROOF_POLL_SECONDS)


def learn_data_center(record: dict, pod: dict) -> dict:
    """The record as on disk, with the data center of a GET answer saved when it had none. A failed save is passed
    over: the data center only informs, and the guards must not stop for it."""
    dc = data_center_of(pod)
    if dc is None or record.get('data_center'):
        return record
    try:
        record = latest(record)
        if not record.get('data_center'):
            record['data_center'] = dc
            save(record)
    except OSError:
        pass
    return record


def removed(pod_id: str, record: dict | None, known: bool = True) -> None:
    remove_pod(pod_id, known)
    at = now()
    if record is not None:
        record = latest(record)
        record.update(removed=iso(at), spend_estimate=round(spend(record, at), 4))
        save(record)
    say(f'removed: pod {pod_id} is gone')
    if record is not None:
        say(f'estimated spend {record["spend_estimate"]:.2f} dollars')
    try:
        say(balance_line(account()))
    except (ApiError, SystemExit) as exc:
        say(f'balance not read: {exc}')


def finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f'{text}: give a finite number')
    return value


def cmd_balance(args: argparse.Namespace) -> int:
    print(balance_line(account()))
    return 0


def money(value) -> str:
    value = number(value)
    return '-' if value is None else f'{value:.2f}'


def cmd_prices(args: argparse.Namespace) -> int:
    if args.gpu is not None:
        return prices_by_data_center(args.gpu)
    rows = [t for t in gpu_types() if (number(t.get('memoryInGb')) or 0) >= args.min_gb]
    rows.sort(key=lambda t: (number(t.get('securePrice')) is None, number(t.get('securePrice')) or 0))
    width = max([len(str(t.get('id'))) for t in rows] + [2])
    print(f'{"id":<{width}}  {"GB":>4}  {"secure":>6}  {"community":>9}  {"now":>6}  stock')
    for t in rows:
        low = t.get('lowestPrice') if isinstance(t.get('lowestPrice'), dict) else {}
        print(f'{str(t.get("id")):<{width}}  {t.get("memoryInGb")!s:>4}  {money(t.get("securePrice")):>6}  '
              f'{money(t.get("communityPrice")):>9}  {money(low.get("uninterruptablePrice")):>6}  '
              f'{low.get("stockStatus") or "-"}')
    if not rows:
        print(f'no GPU type with {args.min_gb} GB or more')
    return 0


def prices_by_data_center(gpu: str) -> int:
    found = data_center_prices(gpu)
    if not found:
        print(f'no data center lists {gpu} now')
        return 0
    width = max(len(dc) for dc in [*found, 'data center'])
    print(f'{"data center":<{width}}  {"now":>6}  stock')
    for dc in sorted(found):
        price, stock = found[dc]
        print(f'{dc:<{width}}  {price:>6.2f}  {stock}')
    return 0


def gpu_id(pod: dict) -> str:
    return str(pod['gpu'].get('id')) if isinstance(pod.get('gpu'), dict) else '-'


def cmd_list(args: argparse.Namespace) -> int:
    pods = list_pods()
    recorded = {rec['pod_id']: rec.get('data_center') for _, rec in all_records() if rec and rec.get('pod_id')}
    for p in pods:
        dc = data_center_of(p) or recorded.get(p.get('id')) or '-'
        print(f'{p.get("id")}  {p.get("name")}  {p.get("status")}  {money(p.get("cost"))}/h  {gpu_id(p)}  {dc}')
    if not pods:
        print('no pods')
    return 0


def refuse(text: str) -> None:
    raise SystemExit(f'refused: {text}; nothing was created')


def create_body(args: argparse.Namespace) -> dict:
    """The fields of the checked sequence (check.md, step 2) and no others. No env: the account's registered key
    reaches the pod through startSsh, and the key's comment is personal."""
    body = {'name': args.name, 'image': args.image, 'cloud': args.cloud, 'gpu': {'id': args.gpu, 'count': 1},
            'disk': args.disk_gb, 'mounts': {'persistent': {'size': args.volume_gb, 'path': '/workspace'}},
            'ports': ['22/tcp'], 'startSsh': True}
    if args.serve_port is not None:
        body['ports'].append(f'{args.serve_port}/tcp')
    if args.data_center is not None:
        body['dataCenterIds'] = [args.data_center]
    return body


def cmd_create(args: argparse.Namespace) -> int:
    if not args.yes:
        return plan_and_create(args)
    RECORDS.mkdir(parents=True, exist_ok=True)
    # One create at a time on this machine, whatever the names; the kernel drops the lock if the process dies.
    with open(RECORDS / CREATE_LOCK, 'a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            refuse('another create is running on this machine; one at a time')
        return plan_and_create(args)


def in_doubt() -> list[str]:
    shown = []
    for path, rec in all_records():
        if rec is None:
            shown.append(f'{path.name} (not readable as a record)')
        elif not rec.get('pod_id') and rec.get('state') in DOUBTFUL:
            shown.append(f'{rec.get("name")} ({rec.get("state")})')
    return shown


def plan_and_create(args: argparse.Namespace) -> int:
    hours, dollars = args.max_hours, args.max_dollars
    if not (number(hours) is not None and 0 < hours <= MAX_HOURS):
        refuse(f'--max-hours {hours}: give more than 0 and at most {MAX_HOURS} (a ceiling in the code)')
    if not (number(dollars) is not None and 0 < dollars <= MAX_DOLLARS):
        refuse(f'--max-dollars {dollars}: give more than 0 and at most {MAX_DOLLARS} (a ceiling in the code)')
    if args.cloud != 'SECURE':
        refuse(f'--cloud {args.cloud}: only SECURE, whose on-demand price and stock the price query reads')
    if args.volume_gb < 10 or args.disk_gb < 1:
        refuse('--volume-gb needs at least 10 and --disk-gb at least 1')
    dc = args.data_center
    if dc is not None and not DATA_CENTER.fullmatch(dc):
        refuse(f'--data-center {dc!r}: a data center id has the form EUR-IS-5 (see prices --gpu)')
    if args.serve_port is not None and not (0 < args.serve_port < 65536 and args.serve_port != 22):
        refuse(f'--serve-port {args.serve_port}: give a TCP port from 1 to 65535 other than 22')
    path = record_path(args.name)
    if path.exists():
        refuse(f'a record {path} exists; choose a new name')
    doubt = in_doubt()
    if doubt:
        refuse(f'records in doubt: {", ".join(doubt)}. A pod may still land for them with no watchdog. Run list, '
               f'remove any pod of that name with remove --id, then python tools/rent_pod.py forget --name NAME')
    others = [p for p in list_pods() if alive(p)]
    if others:
        shown = ', '.join(f'{p.get("id")} ({p.get("name")}, {p.get("status")})' for p in others)
        refuse(f'the account has pods not TERMINATED: {shown}; one pod at a time')
    gpu = next((t for t in gpu_types() if t.get('id') == args.gpu), None)
    if gpu is None:
        refuse(f'GPU {args.gpu!r} is not in the price list; see the prices command for the ids')
    if dc is None:
        price, where = now_price(gpu), 'the scheduler chooses'
        if price is None:
            refuse(f'GPU {args.gpu!r} has no on-demand price now (no stock on the secure cloud)')
        stock = gpu['lowestPrice']['stockStatus']
    else:
        there, where = data_center_prices(args.gpu), dc
        if dc not in there:
            refuse(f'GPU {args.gpu!r} has no on-demand price in {dc} now; data centers with one now: '
                   f'{", ".join(sorted(there)) or "none"}')
        price, stock = there[dc]
    storage = (args.volume_gb + args.disk_gb) * STORAGE_PER_GB_HOUR
    cost = (price + storage) * hours
    if cost > dollars:
        refuse(f'{price:.2f} dollars per hour plus {storage:.3f} for the disks, for {hours:g} h, is {cost:.2f}, '
               f'above the ceiling {dollars:.2f}')
    me = account()
    balance, spending = number(me['clientBalance']), number(me.get('currentSpendPerHr'))
    if dollars > balance - BALANCE_RESERVE:
        refuse(f'the ceiling {dollars:.2f} is above the balance {balance:.2f} minus {BALANCE_RESERVE}')
    if spending is None or spending > 0:
        refuse(f'the account spends {money(spending)} dollars per hour already, on something not listed as a '
               f'pod here; find it at the provider first, or wait a few minutes after a removal')
    print(f'plan: pod {args.name}\n'
          f'  gpu          {args.gpu}, {gpu.get("memoryInGb")} GB\n'
          f'  price        {price:.2f} dollars per hour (secure on-demand now{"" if dc is None else f" in {dc}"}, '
          f'stock {stock})\n'
          f'  data center: {where}\n'
          f'  disks        {args.volume_gb} GB volume at /workspace, {args.disk_gb} GB container disk, '
          f'{storage:.3f} dollars per hour\n'
          f'  cloud        {args.cloud}\n'
          f'  image        {args.image}\n'
          f'  cost at {hours:g} h  {cost:.2f} dollars\n'
          f'  ceiling      {dollars:.2f} dollars (the watchdog removes the pod above it or after {hours:g} h)\n'
          f'  balance      {balance:.2f} dollars now, {balance - dollars:.2f} after the ceiling', flush=True)
    if args.serve_port is not None:
        print(f'  serve port   {args.serve_port}/tcp beside 22/tcp; status prints its public address', flush=True)
    if not args.yes:
        print('dry run: nothing was created')
        return 0
    created = now()
    record = {'name': args.name, 'pod_id': None, 'state': 'creating', 'gpu': args.gpu, 'price': price,
              'cost': None, 'cloud': args.cloud, 'image': args.image, 'volume_gb': args.volume_gb,
              'disk_gb': args.disk_gb, 'storage_per_hour': storage, 'created': iso(created), 'max_hours': hours,
              'max_dollars': dollars, 'deadline': iso(created + timedelta(hours=hours)), 'data_center': None,
              'data_center_asked': dc}
    RECORDS.mkdir(parents=True, exist_ok=True)
    try:
        # Exclusive, so a second create of the same name cannot send its own POST.
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        refuse(f'a record {path} exists; choose a new name')
    with os.fdopen(fd, 'w') as f:
        f.write(json.dumps(record, indent=1) + '\n')
    try:
        status, payload = rest('POST', '/v2/pods', create_body(args))
    except NoAnswer as exc:
        return after_lost_create(record, str(exc))
    except BaseException as exc:  # noqa: BLE001 - Ctrl-C or any error may come after the request left
        return after_lost_create(record, f'POST /v2/pods ended without an answer ({type(exc).__name__}: '
                                         f'{scrub(str(exc))})')
    pod = payload if isinstance(payload, dict) else {}
    if status == 202:
        record.update(state='queued', queued=str(pod.get('id')))
        save(record)
        raise SystemExit(f'POST /v2/pods answered 202: the provider queued the request although no queue was '
                         f'asked; a pod named {args.name} may still appear. Run list every minute and remove it '
                         f'with remove --id. {blocks(record)}')
    if status in CREATE_REFUSALS:
        path.unlink()
        raise SystemExit(f'the provider refused the create with {status}: {problem(payload)}; nothing was created '
                         f'and nothing is retried')
    # Any other answer (a 3xx, a 404, 408 or 409, a 2xx other than 201, a 5xx) may hide a pod: the list decides.
    if status != 201 or not (isinstance(pod.get('id'), str) and POD_ID.fullmatch(pod['id'])):
        return after_lost_create(record, f'POST /v2/pods answered {status}: {problem(payload)}')
    seen = data_center_of(pod)
    record.update(pod_id=pod['id'], cost=number(pod.get('cost')), state='created', data_center=seen)
    save(record)
    print(f'created: pod {pod["id"]}{f" in {seen}" if seen else ""}, record {path}', flush=True)
    if dc and seen and seen != dc:
        print(f'note: the provider placed the pod in {seen}, not in {dc} as asked', flush=True)
    return started(record)


def after_lost_create(record: dict, why: str) -> int:
    """The POST may have created a pod although no answer said so. It is never sent again: the list decides. No pod
    was alive a moment before, so every alive pod counts, whatever name the provider lists it under."""
    name = record['name']
    print(f'{why}; looking for any alive pod of the account (none was alive before the request) instead of sending '
          f'the create again', flush=True)
    found, errors, listed = [], [], False
    for i in range(LOST_CREATE_LISTINGS):
        if i:
            sleep(PROOF_POLL_SECONDS)
        try:
            found = [p for p in list_pods() if alive(p)]
            listed = True
        except ApiError as exc:
            errors.append(str(exc))
            continue
        if found:
            break
    if not listed:
        record['state'] = 'unknown'
        save(record)
        raise SystemExit(f'{why}; the pod list could not be read either ({errors[-1]}). Whether a pod was created is '
                         f'unknown: run list now and remove any alive pod with remove --id. {blocks(record)}')
    if not found:
        record['state'] = 'not-created'
        save(record)
        raise SystemExit(f'{why}; no pod is alive at the account, so nothing was created. The request may still land '
                         f'late, so run list again in a few minutes. {blocks(record)}')
    if len(found) > 1:
        ids = [str(p.get('id')) for p in found]
        record['state'] = 'duplicate'
        save(record)
        left = []
        for pod_id in ids:
            # Every pod gets its DELETE, even when an earlier one is not proven gone.
            try:
                removed(check_id(pod_id), None)
            except (ApiError, SystemExit) as exc:
                left.append(f'{pod_id} ({exc})')
        if left:
            raise SystemExit(f'{len(ids)} pods appeared after one create of {name} ({", ".join(ids)}); NOT proven '
                             f'gone: {"; ".join(left)}. Run remove --id for each. {blocks(record)}')
        record['state'] = 'duplicate-removed'
        save(record)
        raise SystemExit(f'{len(ids)} pods appeared after one create of {name} ({", ".join(ids)}); all were removed')
    pod = found[0]
    record.update(pod_id=check_id(pod.get('id')), cost=number(pod.get('cost')), state='adopted',
                  data_center=data_center_of(pod))
    note = ''
    if pod.get('name') != name:
        record['listed_name'] = pod.get('name')
        note = f', listed as {pod.get("name")}, not {name}'
    save(record)
    print(f'adopted: pod {pod["id"]} ({pod.get("status")}{note}) into {record_path(name)}', flush=True)
    return started(record)


def blocks(record: dict) -> str:
    return (f'The record stays and blocks every create; after {FORGET_AFTER_MINUTES} min, when list shows no pod '
            f'alive, run python tools/rent_pod.py forget --name {record["name"]}.')


def started(record: dict) -> int:
    """The cost check after a create: a pod billing more than 5 percent above the listed price is removed."""
    cost, price = number(record.get('cost')), record['price']
    if cost is None or cost > price * (1 + COST_TOLERANCE):
        pod_id, name = record['pod_id'], record['name']
        print(f'the pod costs {cost} dollars per hour against the listed {price}: removing it', flush=True)
        # Written before the removal, so a watchdog started after a failed removal removes the pod at once.
        record = latest(record)
        record['state'] = 'cost-refused'
        save(record)
        try:
            removed(pod_id, record)
        except (ApiError, SystemExit) as exc:
            text = exc.code if isinstance(exc, SystemExit) else exc
            raise SystemExit(f'{text}. Pod {pod_id} costs {cost} dollars per hour against the listed {price} and may '
                             f'still bill: run python tools/rent_pod.py remove --id {pod_id} now, and again until it '
                             f'prints "removed: pod {pod_id} is gone"; do not start the watchdog and wait as if the '
                             f'create had worked. The record keeps pod {pod_id} (state cost-refused), so remove '
                             f'--name {name} works too, and a watchdog started for it removes the pod at its first '
                             f'poll.') from None
        raise SystemExit(f'pod {pod_id} removed: its cost {cost} per hour is more than '
                         f'{COST_TOLERANCE:.0%} above the listed price {price}')
    name = record['name']
    print(f'cost {cost:.2f} dollars per hour, deadline {record["deadline"]}\n'
          f'next: python tools/rent_pod.py watchdog --name {name} (in the background), then '
          f'python tools/rent_pod.py wait --name {name}')
    return 0


def ssh_address(direct) -> tuple[str, int] | None:
    """Host and port of ssh.direct; the port is an int in the OAS example, and a string of digits is taken too."""
    if not isinstance(direct, dict) or not HOST.fullmatch(str(direct.get('host'))):
        return None
    port = direct.get('port')
    if isinstance(port, str) and re.fullmatch(r'[0-9]{1,5}', port):
        port = int(port)
    if isinstance(port, bool) or not isinstance(port, int) or not 0 < port < 65536:
        return None
    return str(direct['host']), port


def serve_addresses(pod: dict) -> list[tuple[int, str, int]]:
    """For each other TCP port the pod asked for, its public address once the answer maps it: runtime.ports holds
    {private, public, type, ip} as it does for 22 (api.md), checked the way ssh_address checks ssh.direct; like
    there, a port given as a string of digits is taken too."""
    asked = [int(p.split('/')[0]) for p in pod.get('ports') or [] if isinstance(p, str)
             and re.fullmatch(r'[0-9]{1,5}/tcp', p) and p != '22/tcp']
    runtime = pod.get('runtime') if isinstance(pod.get('runtime'), dict) else {}
    found = []
    for port in asked:
        for entry in runtime.get('ports') or []:
            if (isinstance(entry, dict) and str(entry.get('private')) == str(port) and entry.get('type') == 'tcp'
                    and isinstance(entry.get('ip'), str)):
                address = ssh_address({'host': entry.get('ip'), 'port': entry.get('public')})
                if address:
                    found.append((port, *address))
                    break
    return found


def tcp_check(host: str, port: int) -> str:
    """'open', 'refused' (the host answers, nothing listens), 'timed out' (no answer within TCP_SECONDS), or
    'unreachable' for any other error of the connect: no route, a name that does not resolve, a reset."""
    try:
        with socket.create_connection((host, port), timeout=TCP_SECONDS):
            return 'open'
    except ConnectionRefusedError:
        return 'refused'
    except (socket.timeout, TimeoutError):
        return 'timed out'
    except OSError:
        return 'unreachable'


def proxy_line(proxy) -> str | None:
    command = proxy.get('command') if isinstance(proxy, dict) else None
    return command if isinstance(command, str) and PROXY_COMMAND.fullmatch(command) else None


def why_no_ssh(word: str | None, address: tuple[str, int] | None, since: datetime | None, proxy: str | None) -> str:
    """What wait saw, for the message at its limit: the last TCP outcome, since when the address was known, and the
    provider's relay line, which reaches the pod even when its public port does not answer."""
    if address is None:
        text = 'The answers never gave an address in ssh.direct, so no TCP check was made'
    else:
        host, port = address
        known = f'the address was known since {clock(since)} ({(now() - since).total_seconds() / 60:.0f} min)'
        text = (f'The answers gave {host}:{port} in ssh.direct but the pod was not RUNNING at a poll, so no TCP '
                f'check was made; {known}' if word is None else
                f'The last TCP check of {host}:{port} gave {word} ({TCP_MEANING.get(word, word)}); {known}')
    if proxy is None:
        return f'{text}. There is no proxy line to show (none in the answer, or one with shell characters in it).'
    return (f"{text}. Proxy line of the answer: {proxy}\nIt opens a shell through the provider's relay and carries no "
            f'rsync or scp, so it serves to look inside, not to run the chain.')


def cmd_wait(args: argparse.Namespace) -> int:
    minutes = args.timeout_min
    if not (number(minutes) is not None and 0 < minutes <= MAX_WAIT_MINUTES):
        raise SystemExit(f'--timeout-min {minutes}: give more than 0 and at most {MAX_WAIT_MINUTES}')
    record = load(args.name)
    pod_id = record['pod_id']
    deadline, _ = limits(record)
    end = min(now() + timedelta(minutes=minutes), deadline)
    # Stated before the first poll, so the limit and what happens at it are seen before it comes (2026-11-16: two
    # pods were removed at it).
    at_limit = 'removes the pod'
    if args.keep_on_timeout:
        at_limit = ('keeps the pod (--keep-on-timeout) only if a watchdog still polls for it then, and removes it '
                    f'otherwise; now: {no_guard(record["name"], now()) or watchdog_seen(record["name"], now())}')
    print(f'{clock(now())} wait: polls pod {pod_id} every {WAIT_POLL_SECONDS} s until {clock(end)} '
          f'({"the deadline of the pod" if end == deadline else f"{minutes:g} min"}); at that limit it {at_limit}',
          flush=True)
    dc = record.get('data_center')
    word = address = since = proxy = None
    while True:
        ended = None
        try:
            status, pod = get_pod(pod_id)
            state = pod.get('status')
            ssh = pod.get('ssh') if isinstance(pod.get('ssh'), dict) else {}
            direct = ssh.get('direct')
            if status == 200:
                record = learn_data_center(record, pod)
                dc = record.get('data_center') or data_center_of(pod) or dc
                proxy = proxy_line(ssh.get('proxy')) or proxy
                if ssh_address(direct) and ssh_address(direct) != address:
                    address, since, word = ssh_address(direct), now(), None
            if status == 404 or state == 'TERMINATED':
                seen = ended = f'pod {pod_id} ended before SSH was reachable'
            elif status != 200:
                seen = f'GET answered {status}: {problem(pod)}'
            elif state in ('ERROR', 'EXITED'):
                seen = ended = f'pod {pod_id} went to {state}'
            elif state == 'RUNNING' and ssh_address(direct):
                host, port = address
                word = tcp_check(host, port)
                if word == 'open':
                    user = direct.get('username') if NAME.fullmatch(str(direct.get('username'))) else 'root'
                    record = latest(record)
                    record.update(host=host, port=port, user=user)
                    save(record)
                    identity = os.path.expanduser(args.identity)
                    print(f'ssh ready: pod {pod_id} at {host}:{port} (TCP open)'
                          f'{f", data center {dc}" if dc else ""}\n'
                          f'--host {host} --port {port} --user {user} --identity {identity}')
                    return 0
                seen = f'RUNNING, TCP to {host}:{port} {word}'
            else:
                seen = f'status {state}, ssh.direct {"set" if direct else "not set yet"}'
        except ApiError as exc:
            seen = str(exc)
        print(f'{clock(now())} {seen}' + (f', data center {dc}' if dc else ''), flush=True)
        if ended:
            print(f'{clock(now())} removing pod {pod_id}', flush=True)
            removed(pod_id, record)
            raise SystemExit(f'{ended}; it was removed')
        if now() >= end:
            return at_wait_limit(args, record, seen, why_no_ssh(word, address, since, proxy), deadline)
        sleep(WAIT_POLL_SECONDS)


def at_wait_limit(args: argparse.Namespace, record: dict, seen: str, why: str, deadline: datetime) -> int:
    pod_id, name, minutes, at = record['pod_id'], record['name'], args.timeout_min, now()
    refused = ''
    if args.keep_on_timeout:
        unguarded_why = no_guard(name, at)
        # The deadline is a ceiling of the pod, not of this wait, so --keep-on-timeout does not reach past it.
        if at >= deadline:
            refused = 'The pod is not kept (--keep-on-timeout): its deadline has come. '
        elif unguarded_why:
            # Only the watchdog process enforces the deadline and the dollar ceiling, and the in-pod timer needs SSH,
            # which never came: a pod kept without a polling watchdog would bill with no bound.
            refused = f'The pod is not kept (--keep-on-timeout): {unguarded_why}, and nothing else would remove it. '
        else:
            left = (deadline - at).total_seconds() / 60
            raise SystemExit(f'no SSH after {minutes:g} min ({seen}). {why}\nPOD {pod_id} IS KEPT, NOT REMOVED '
                             f'(--keep-on-timeout): {left:.0f} MIN LEFT TO ITS DEADLINE {iso(deadline)}. The '
                             f'watchdog removes it at the deadline or the dollar ceiling; {watchdog_seen(name, at)}. '
                             f'Remove it with python tools/rent_pod.py remove --name {name}')
    print(f'{clock(at)} no SSH within {minutes:g} min or the deadline came: removing pod {pod_id}'
          + (f'. {refused.strip()}' if refused else ''), flush=True)
    try:
        removed(pod_id, record)
    except (ApiError, SystemExit) as exc:
        raise SystemExit(f'{exc.code if isinstance(exc, SystemExit) else exc}. {refused}{why}') from None
    raise SystemExit(f'no SSH after {minutes:g} min ({seen}); pod {pod_id} was removed. {refused}{why}')


def cmd_status(args: argparse.Namespace) -> int:
    record = load(args.name)
    pod_id, at = record['pod_id'], now()
    deadline, dollars = limits(record)
    status, pod = get_pod(pod_id)
    if status == 404:
        print(f'pod {pod_id}: not found by the provider (gone), data center '
              f'{record.get("data_center") or "not known"}')
        live = None
    elif status != 200:
        raise ApiError(f'GET /v2/pods/{pod_id} answered {status}: {problem(pod)}')
    else:
        live = pod.get('cost')
        record = learn_data_center(record, pod)
        runtime = pod.get('runtime') if isinstance(pod.get('runtime'), dict) else {}
        uptime = number(runtime.get('uptime'))
        print(f'pod {pod_id} {pod.get("status")} in data center '
              f'{record.get("data_center") or data_center_of(pod) or "not known"}, '
              f'up {"-" if uptime is None else f"{uptime / 60:.0f} min"}, {money(live)} dollars per hour')
        for _, host, port in serve_addresses(pod):
            print(f'serve address: http://{host}:{port}')
    left = (deadline - at).total_seconds() / 60
    print(f'estimated spend {spend(record, at, live):.2f} of {dollars:.2f} dollars, {left:.0f} min to the deadline '
          f'{iso(deadline)}' + (f', removed {record["removed"]}' if record.get('removed') else ''))
    print(watchdog_seen(record['name'], at))
    try:
        for line in unguarded(pod_id):
            print(line)
    except ApiError as exc:
        print(f'other pods not checked: {exc}')
    print(balance_line(account()))
    return 0


def unguarded(pod_id: str) -> list[str]:
    """Pods alive at the account that neither this record nor another record not yet removed holds: no watchdog,
    deadline or deadman covers them."""
    held = {pod_id} | {rec['pod_id'] for _, rec in all_records()
                       if rec is not None and rec.get('pod_id') and not rec.get('removed')}
    return [f'UNGUARDED POD {p.get("id")} ({p.get("name")}, {p.get("status")}, {money(p.get("cost"))}/h): nothing '
            f'here watches it; remove it with python tools/rent_pod.py remove --id {p.get("id")}'
            for p in list_pods() if p.get('id') not in held and alive(p)]


def heartbeat_path(name: str) -> Path:
    return RECORDS / f'{check_name(name)}.heartbeat'


def heartbeat(name: str, at: datetime) -> tuple[float, str, float] | None:
    """Age in seconds, pid and poll seconds of the watchdog's last heartbeat, or None when there is none."""
    try:
        stamp, pid, poll = heartbeat_path(name).read_text().split()[:3]
        age = (at - datetime.fromisoformat(stamp)).total_seconds()
        poll = float(poll)
    except (OSError, ValueError, TypeError):
        return None
    return age, pid, poll


def stale(age: float, poll: float) -> bool:
    # Two missed polls and a minute of slack: the watchdog process is gone or this machine slept.
    return not (math.isfinite(poll) and 0 <= age <= 2 * poll + 60)


def watchdog_seen(name: str, at: datetime) -> str:
    seen = heartbeat(name, at)
    if seen is None:
        return f'no watchdog heartbeat: start python tools/rent_pod.py watchdog --name {name}'
    age, pid, poll = seen
    late = ' STALE: the watchdog is not polling; start it again' if stale(age, poll) else ''
    return f'watchdog last polled {age / 60:.0f} min ago (pid {pid}, every {poll:g} s){late}'


def no_guard(name: str, at: datetime) -> str | None:
    """Why no watchdog guards the pod of this record now, or None when one does: a fresh heartbeat written by a
    process still running on this machine."""
    seen = heartbeat(name, at)
    if seen is None:
        return f'no watchdog heartbeat for {name}'
    age, pid, poll = seen
    if stale(age, poll):
        return f'the watchdog heartbeat of {name} is stale ({age / 60:.0f} min old, polls every {poll:g} s)'
    # Signal 0 only asks whether the process exists; 0 and negative pids would name process groups instead.
    try:
        if not (pid.isdigit() and int(pid) > 0):
            raise ValueError(pid)
        os.kill(int(pid), 0)
    except PermissionError:
        pass
    except (ProcessLookupError, ValueError, OverflowError):
        return f'the watchdog process {pid} of {name} is not running'
    return None


def cmd_remove(args: argparse.Namespace) -> int:
    if args.name:
        record = load(args.name)
        pod_id = record['pod_id']
    else:
        pod_id, record = check_id(args.id), None
        for _, candidate in all_records():
            if candidate is not None and candidate.get('pod_id') == pod_id:
                record = candidate
    try:
        removed(check_id(pod_id), record, known=record is not None)
    except UnknownPod as exc:
        try:
            shown = ', '.join(f'{p.get("id")} ({p.get("name")}, {p.get("status")})'
                              for p in list_pods() if alive(p)) or 'none'
        except ApiError as err:
            shown = f'not read ({err}); run list'
        raise SystemExit(f'{exc}. Alive pods at the account: {shown}') from None
    return 0


def cmd_watchdog(args: argparse.Namespace) -> int:
    if not 10 <= args.poll_seconds <= 300:
        raise SystemExit(f'--poll-seconds {args.poll_seconds}: give 10 to 300')
    record = load(args.name, live=True)
    pod_id = check_id(record['pod_id'])
    deadline, dollars = limits(record)
    cost_refused = record.get('state') == 'cost-refused'
    gone_polls, own_gone = 0, False
    # The loop catches SystemExit too: read_key raises it, and a key file unreadable for a while must not end the
    # guard. Ctrl-C still ends it.
    while True:
        at, live, state, gone = now(), None, None, False
        if not own_gone:
            try:
                status, pod = get_pod(pod_id)
                if status == 404 or (status == 200 and pod.get('status') == 'TERMINATED'):
                    gone, _, _, seen = gone_now(pod_id)
                    state = 'gone by both checks' if gone else f'not proven gone ({seen})'
                elif status == 200:
                    state, live = str(pod.get('status')), pod.get('cost')
                    record = learn_data_center(record, pod)
                else:
                    state = f'poll failed: GET answered {status}: {problem(pod)}'
            except (Exception, SystemExit) as exc:  # noqa: BLE001 - the loop must outlive any one bad poll
                state = f'poll failed: {failure(exc)}'
            # Twice in a row, so one stale answer right after create cannot end the guard of a running pod.
            gone_polls = gone_polls + 1 if gone else 0
            if gone_polls >= 2:
                own_gone = True
                say(f'{clock(at)} pod {pod_id} is gone on two polls in a row')
                current = latest(record)
                if not current.get('removed'):
                    current['gone_seen'] = iso(at)
                    try:
                        save(current)
                    except OSError:
                        pass
        beat(args.name, at, args.poll_seconds)
        try:
            others, looked = unguarded(pod_id), True
        except (Exception, SystemExit) as exc:  # noqa: BLE001
            others, looked = [f'other pods not checked: {failure(exc)}'], False
        if own_gone:
            # A last look before the guard ends: a pod no record holds may be a create that landed under another
            # name or id, and nothing else on this machine watches it.
            if looked and not others:
                say(f'{clock(at)} no other pod is alive at the account; the watchdog ends')
                return 0
            why = 'another pod is alive that no record guards' if looked else 'the account cannot be read'
            say(f'{clock(at)} pod {pod_id} is gone; the watchdog stays while {why}')
            for line in others:
                say(f'{clock(at)} {line}')
            sleep(args.poll_seconds)
            continue
        estimate = spend(record, at, live)
        left = (deadline - at).total_seconds() / 60
        say(f'{clock(at)} {state}, {left:.0f} min left, spend {estimate:.2f} of {dollars:.2f} dollars')
        for line in others:
            say(f'{clock(at)} {line}')
        reason = 'the cost check after create failed' if cost_refused else 'the deadline passed' \
            if at >= deadline else 'the spend ceiling passed' if estimate > dollars else None
        if reason:
            say(f'{clock(at)} {reason}: removing pod {pod_id}')
            try:
                removed(pod_id, record)
                own_gone = True
                continue
            except (Exception, SystemExit) as exc:  # noqa: BLE001
                say(f'{clock(now())} REMOVAL NOT PROVEN: {failure(exc)}; trying again at the next poll')
        sleep(args.poll_seconds)


def failure(exc: BaseException) -> str:
    if isinstance(exc, ApiError):
        return str(exc)
    return f'{type(exc).__name__}: {scrub(str(exc))}'


def beat(name: str, at: datetime, poll: int) -> None:
    """The time of the last poll, which status shows, so a watchdog that died or slept is seen."""
    try:
        heartbeat_path(name).write_text(f'{iso(at)} {os.getpid()} {poll}\n')
    except OSError:
        pass


def cmd_deadman(args: argparse.Namespace) -> int:
    record = load(args.name)
    pod_id = check_id(record['pod_id'])
    address = ssh_address({'host': record.get('host'), 'port': record.get('port')})
    user = record.get('user') if NAME.fullmatch(str(record.get('user'))) else None
    if address is None or user is None:
        raise SystemExit(f'the record of {args.name} holds no SSH address; run wait first')
    deadline, _ = limits(record)
    seconds = max(int((deadline - now()).total_seconds()), 0)
    epoch = int(deadline.timestamp())
    # The pod's own clock and the delay before the line runs both shift the deadline; the sleep takes the earlier.
    # The armed line names where the id came from: only a pod's environment holds RUNPOD_POD_ID, and on another
    # pod the line refuses to arm.
    script = (f'set -a; [ -r /etc/rp_environment ] && . /etc/rp_environment; set +a; '
              f'id="${{RUNPOD_POD_ID:-}}"; from=environment; [ -n "$id" ] || {{ id={pod_id}; from=record; }}; '
              f'if [ "$id" != {pod_id} ]; then echo "$(date -u +%FT%TZ) deadman NOT armed: this machine is pod '
              f'$id, not {pod_id}"; exit 1; fi; '
              f's=$(( {epoch} - $(date +%s) )); [ "$s" -le {seconds} ] || s={seconds}; [ "$s" -ge 0 ] || s=0; '
              f'echo "$(date -u +%FT%TZ) deadman armed: pod $id (id from the $from) is removed in $s s"; '
              f'sleep "$s"; echo "$(date -u +%FT%TZ) removing pod $id"; '
              # runpodctl 1.14.15 of the image knows only the first form (it removed its own pod on 2026-11-16);
              # the documentation names the second.
              f'runpodctl remove pod "$id" || runpodctl pod delete "$id" || '
              f'curl -fsS -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" '
              f'"https://api.runpod.io/v2/pods/$id" || runpodctl stop pod "$id"')
    line = (f'nohup setsid sh -c {shlex.quote(script)} < /dev/null >> {DEADMAN_LOG} 2>&1 & sleep 1; '
            f'tail -n 1 {DEADMAN_LOG}')
    host, port = address
    # The whole ssh command, with the remote line as one quoted argument: a bare line pasted into '...' by hand
    # splits at its own quotes and most of it then runs on this machine.
    print(shlex.join(['ssh', '-p', str(port), '-i', os.path.expanduser(args.identity), *SSH_OPTIONS,
                      f'{user}@{host}', line]))
    print(f'\nRun the command above as it is, right after wait. It arms, on pod {pod_id} itself, the removal of '
          f'the pod at {iso(deadline)} ({seconds} s from now), which works even when this machine is offline. It '
          f'prints the armed line from {DEADMAN_LOG}, which must read "deadman armed: pod {pod_id} (id from the '
          f'environment)". "id from the record" means the pod\'s environment has no RUNPOD_POD_ID, so the in-pod '
          f'removal is less likely to work; "NOT armed" or no line means nothing is armed.\nThat a pod may remove '
          f'itself is not documented by the provider; "runpodctl remove pod" did it on 2026-11-16 (runpodctl '
          f'1.14.15). The line tries that, then runpodctl pod delete, then the same DELETE with curl, then '
          f'runpodctl stop pod, and logs each step to {DEADMAN_LOG}. The watchdog on this machine stays the main '
          f'guard.')
    return 0


def created_at(record: dict | None) -> datetime | None:
    try:
        at = datetime.fromisoformat(record['created'])
    except (KeyError, TypeError, ValueError):
        return None
    return at if at.tzinfo else None


def cmd_forget(args: argparse.Namespace) -> int:
    """Frees a record in doubt, or a file that cannot be read as a record, so create works again; only when a late
    create cannot plausibly land any more and no pod is alive at the account."""
    path = record_path(args.name)
    if not path.is_file():
        raise SystemExit(f'no record {path}')
    record = read_record(path)
    if record is not None and record.get('pod_id'):
        raise SystemExit(f'record {args.name} holds pod {record["pod_id"]}; use remove')
    created, since = created_at(record), 'its created time'
    if created is None:
        # A file edited since is younger by this measure, which errs on the side of waiting.
        created, since = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc), "the file's modification time"
    age = (now() - created).total_seconds() / 60
    if age < FORGET_AFTER_MINUTES:
        raise SystemExit(f'record {args.name} is {age:.0f} min old (from {since}); a late create may still land, so '
                         f'forget it after {FORGET_AFTER_MINUTES} min')
    others = [p for p in list_pods() if alive(p)]
    if others:
        shown = ', '.join(f'{p.get("id")} ({p.get("name")}, {p.get("status")})' for p in others)
        raise SystemExit(f'pods are alive at the account: {shown}; a create in doubt may have landed under any name, '
                         f'so remove them with remove --id first')
    kept = RECORDS / f'{args.name}.{int(now().timestamp())}.forgotten'
    os.replace(path, kept)
    what = 'not readable as a record' if record is None else f'state {record.get("state")}'
    print(f'forgotten: record {args.name} ({what}) moved to {kept}; no pod is alive at the account')
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('balance', allow_abbrev=False, help='balance, spend per hour, spend limit').set_defaults(
        fn=cmd_balance)
    p = sub.add_parser('prices', allow_abbrev=False, help='GPU types with their prices and stock')
    one = p.add_mutually_exclusive_group()
    one.add_argument('--min-gb', type=int, default=40)
    one.add_argument('--gpu', help='one GPU type id: its price and stock in each data center that has it now')
    p.set_defaults(fn=cmd_prices)
    sub.add_parser('list', allow_abbrev=False, help='every pod of the account').set_defaults(fn=cmd_list)
    c = sub.add_parser('create', allow_abbrev=False, help='plan, and with --yes create, one pod')
    c.add_argument('--name', required=True)
    c.add_argument('--gpu', required=True, help='a GPU type id from the prices command')
    c.add_argument('--max-hours', type=finite, required=True, help=f'at most {MAX_HOURS}')
    c.add_argument('--max-dollars', type=finite, required=True, help=f'at most {MAX_DOLLARS}')
    c.add_argument('--cloud', default='SECURE', choices=['SECURE'])
    c.add_argument('--image', default=DEFAULT_IMAGE)
    c.add_argument('--volume-gb', type=int, default=150)
    c.add_argument('--disk-gb', type=int, default=50)
    c.add_argument('--data-center', help='one data center id from prices --gpu; without it the scheduler chooses')
    c.add_argument('--serve-port', type=int, help='also ask a public TCP port for this port of the pod, beside 22')
    c.add_argument('--yes', action='store_true', help='create the pod; without it only the plan is printed')
    c.set_defaults(fn=cmd_create)
    w = sub.add_parser('wait', allow_abbrev=False,
                       help='poll until SSH answers; remove the pod on ERROR, and at the limit unless kept')
    w.add_argument('--name', required=True)
    w.add_argument('--timeout-min', type=finite, default=15)
    w.add_argument('--identity', default=DEFAULT_IDENTITY, help='private key path printed for rent_gpu.py')
    w.add_argument('--keep-on-timeout', action='store_true',
                   help='at the limit keep the pod instead of removing it, only while a watchdog polls for it')
    w.set_defaults(fn=cmd_wait)
    s = sub.add_parser('status', allow_abbrev=False, help='status, spend so far, minutes left, balance')
    s.add_argument('--name', required=True)
    s.set_defaults(fn=cmd_status)
    r = sub.add_parser('remove', allow_abbrev=False, help='remove a pod and prove it is gone')
    target = r.add_mutually_exclusive_group(required=True)
    target.add_argument('--name')
    target.add_argument('--id')
    r.set_defaults(fn=cmd_remove)
    d = sub.add_parser('watchdog', allow_abbrev=False, help='remove the pod at the deadline or above the ceiling')
    d.add_argument('--name', required=True)
    d.add_argument('--poll-seconds', type=int, default=60)
    d.set_defaults(fn=cmd_watchdog)
    m = sub.add_parser('deadman', allow_abbrev=False, help='print the in-pod line that removes it at the deadline')
    m.add_argument('--name', required=True)
    m.add_argument('--identity', default=DEFAULT_IDENTITY, help='private key path for the printed ssh command')
    m.set_defaults(fn=cmd_deadman)
    f = sub.add_parser('forget', allow_abbrev=False, help='free a record in doubt once no pod is alive')
    f.add_argument('--name', required=True)
    f.set_defaults(fn=cmd_forget)
    return ap


def check_checkout() -> None:
    """Only the main checkout's own file runs: a copy in a worktree, even one nested inside the main checkout, or in
    another clone would look for records and the lock in the right place yet run code that may differ."""
    main_file = MAIN_CHECKOUT / 'tools' / 'rent_pod.py'
    if HERE != main_file:
        raise SystemExit(f'refused: this is {HERE}; run {main_file}, the file of the main checkout, so that the '
                         f'records, the doubt block and the create lock in {RECORDS} are the same for every run')


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    check_checkout()
    try:
        return args.fn(args)
    except ApiError as exc:
        raise SystemExit(scrub(str(exc))) from None
    except SystemExit as exc:
        if isinstance(exc.code, str):
            raise SystemExit(scrub(exc.code)) from None
        raise
    except Exception as exc:  # noqa: BLE001 - an unexpected error may carry request text, so it is scrubbed too
        raise SystemExit(scrub(f'unexpected {type(exc).__name__}: {exc}')) from None


if __name__ == '__main__':
    sys.exit(main())
