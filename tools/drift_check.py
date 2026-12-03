"""Compare the competition wheelhouse with the harness installed in .venv.

Lists the wheel files of the Kaggle dataset (read-only `kaggle datasets files`),
reads the swegemma, adk-submission and adk-eval-core versions from the wheel
file names, and compares them with the installed versions. Prints one line per
package and exits 1 when any differ or a wheel is missing, and 2 when the kaggle
call fails, so a failed listing is not read as drift.

  python tools/drift_check.py
  python tools/drift_check.py --json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version

DATASET = 'metric/gemma-4-developer-agent-wheelhouse'
PACKAGES = ('swegemma', 'adk-submission', 'adk-eval-core')
PAGE_SIZE = 200
TOKEN_PREFIX = 'Next Page Token = '


def normalize(name: str) -> str:
    return re.sub(r'[-_.]+', '-', name).lower()


def parse_wheel_name(filename: str) -> tuple[str, str] | None:
    if not filename.endswith('.whl'):
        return None
    parts = filename[:-len('.whl')].split('-')
    if len(parts) < 5:
        return None
    return normalize(parts[0]), parts[1]


def wheelhouse_versions(filenames: list[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    for filename in filenames:
        parsed = parse_wheel_name(filename)
        if parsed and parsed[0] in PACKAGES:
            found[parsed[0]] = parsed[1]
    return found


def compare(wheelhouse: dict[str, str], installed: dict[str, str | None]) -> list[dict]:
    rows = []
    for package in PACKAGES:
        wheel, local = wheelhouse.get(package), installed.get(package)
        rows.append({
            'package': package,
            'wheelhouse': wheel,
            'installed': local,
            'match': wheel is not None and wheel == local,
        })
    return rows


def exit_code(rows: list[dict]) -> int:
    return 0 if all(row['match'] for row in rows) else 1


def format_lines(rows: list[dict]) -> list[str]:
    lines = []
    for row in rows:
        wheel = row['wheelhouse'] or 'missing'
        local = row['installed'] or 'missing'
        status = 'ok   ' if row['match'] else 'DRIFT'
        lines.append(f'{status} {row["package"]}: wheelhouse {wheel}, installed {local}')
    return lines


def parse_listing_page(text: str) -> tuple[list[str], str | None]:
    """Read file names and the next page token from the table output.

    Only the table format prints the token; the json and csv formats drop it.
    """
    token = None
    names = []
    rows = text.splitlines()
    for i, line in enumerate(rows):
        if line.startswith(TOKEN_PREFIX):
            token = line[len(TOKEN_PREFIX):].strip()
        elif line.startswith('name') and i + 1 < len(rows) and rows[i + 1].startswith('---'):
            names = [r.split()[0] for r in rows[i + 2:] if r.strip()]
            break
    return names, token


def list_wheel_files() -> list[str]:
    names: list[str] = []
    token = None
    seen: set[str] = set()
    while True:
        cmd = ['kaggle', 'datasets', 'files', DATASET, '--page-size', str(PAGE_SIZE)]
        if token:
            cmd += ['--page-token', token]
        res = subprocess.run(cmd, text=True, capture_output=True, check=True)
        page, token = parse_listing_page(res.stdout)
        names += page
        if not token or token in seen:
            return names
        seen.add(token)


def installed_versions() -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for package in PACKAGES:
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            found[package] = None
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--json', action='store_true', help='print the rows as JSON')
    args = ap.parse_args(argv)

    try:
        files = list_wheel_files()
    except FileNotFoundError:
        print('error: the kaggle CLI was not found, so the wheelhouse could not be listed', file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or '').strip().splitlines()
        print(f'error: kaggle datasets files exited {exc.returncode}' + (f': {detail[0]}' if detail else ''),
              file=sys.stderr)
        return 2
    rows = compare(wheelhouse_versions(files), installed_versions())
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print('\n'.join(format_lines(rows)))
    return exit_code(rows)


if __name__ == '__main__':
    sys.exit(main())
