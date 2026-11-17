#!/usr/bin/env python3
"""Hold the scorer's server command open for agent sessions that come from outside the machine.

  venv/bin/python serve_hold.py --work WORK --model-dir DIR --adapter-dir DIR --adapter-name NAME --token-file FILE
      [--base-name NAME] [--extra-adapter NAME=DIR ...]
  venv/bin/python serve_hold.py --work WORK --model-dir DIR --no-adapter --base-name NAME --token-file FILE

The command is serve_canary.server_command with one change: the server listens on every interface, because the
harness runs in a Kaggle kernel. The token of FILE reaches the server through VLLM_API_KEY, never the command line,
so it is in no process listing and no log. The server is replaced into this process: stop it by its pid.
--base-name lists the base model under a short id (--served-model-name) beside the adapter, so the same sessions
can run without the adapter as a control; the scorer lists the base model under its folder path.
--no-adapter starts the command of a scored entry without an adapter: the scorer's build_cmd adds the LoRA flags
only when an adapter is mounted. --base-name is then required, because the kernel accepts only a short served id.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serve_canary  # noqa: E402

LORA_FLAGS = ('--enable-lora', '--max-loras', '--max-lora-rank', '--lora-modules')


def hold_command(python: str, model_dir: str, port: int, adapter_name: str | None, adapter_dir: str | None,
                 base_name: str | None, extra: list[tuple[str, str]] | None = None) -> list[str]:
    """The server command; no adapter name and directory means a base entry's command. EXTRA adapters follow
    the first as the scorer lists several: one --lora-modules flag, --max-loras the count."""
    if extra and (adapter_name is None or adapter_dir is None):
        raise ValueError('an extra adapter needs a first adapter')
    if adapter_name is None or adapter_dir is None:
        if adapter_name is not None or adapter_dir is not None:
            raise ValueError('an adapter needs both its name and its directory')
        if not base_name:
            raise ValueError('a server without an adapter needs a base name')
        # Built from the adapter command so both stay the scorer's flags in the scorer's order.
        command = serve_canary.server_command(python, model_dir, port, 'unused', '/unused')
        at = command.index(LORA_FLAGS[0])
        if tuple(a for a in command[at:] if a.startswith('--')) != LORA_FLAGS:
            raise ValueError('serve_canary.server_command no longer ends with the LoRA flags')
        command = command[:at] + ['--served-model-name', base_name]
    else:
        command = serve_canary.server_command(python, model_dir, port, adapter_name, adapter_dir)
        for name, path in extra or []:
            command.append(f'{name}={path}')
        command[command.index('--max-loras') + 1] = str(1 + len(extra or []))
        if base_name:
            at = command.index('--enable-lora')
            command[at:at] = ['--served-model-name', base_name]
    command[command.index('--host') + 1] = '0.0.0.0'
    return command


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--adapter-dir')
    ap.add_argument('--adapter-name')
    ap.add_argument('--no-adapter', action='store_true')
    ap.add_argument('--token-file', required=True)
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--base-name')
    ap.add_argument('--extra-adapter', action='append', default=[], metavar='NAME=DIR',
                    help='one more adapter of the same rank beside the first; may repeat')
    args = ap.parse_args(argv)
    args.extra = []
    for item in args.extra_adapter:
        name, sep, path = item.partition('=')
        if not sep or not re.fullmatch(r'[a-zA-Z0-9_.-]+', name) or not path:
            ap.error(f'--extra-adapter {item!r}: NAME=DIR')
        args.extra.append((name, path))
    if args.no_adapter:
        if args.extra:
            ap.error('--no-adapter takes no --extra-adapter')
        if args.adapter_dir or args.adapter_name:
            ap.error('--no-adapter takes no --adapter-dir or --adapter-name')
        if not args.base_name:
            ap.error('--no-adapter needs --base-name')
    elif not (args.adapter_dir and args.adapter_name):
        ap.error('--adapter-dir and --adapter-name are required unless --no-adapter is given')
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    token = Path(args.token_file).read_text().strip()
    if len(token) < 16 or len(token.split()) != 1:
        print('hold: the token file must hold one line of 16 characters or more', flush=True)
        return 2
    command = hold_command(sys.executable, args.model_dir, args.port, args.adapter_name, args.adapter_dir,
                           args.base_name, args.extra)
    env = serve_canary.server_env(args.work)
    env['VLLM_API_KEY'] = token
    what = 'without an adapter' if args.no_adapter else f'with the adapter {args.adapter_name}'
    print(f'hold: starting the server {what} on 0.0.0.0:{args.port}, token of {len(token)} characters from the file',
          flush=True)
    os.chdir(args.work)
    os.execve(command[0], command, env)


if __name__ == '__main__':
    raise SystemExit(main())
