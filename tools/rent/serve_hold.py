#!/usr/bin/env python3
"""Hold the scorer's server command open for agent sessions that come from outside the machine.

  venv/bin/python serve_hold.py --work WORK --model-dir DIR --adapter-dir DIR --adapter-name NAME --token-file FILE
      [--base-name NAME]

The command is serve_canary.server_command with one change: the server listens on every interface, because the
harness runs in a Kaggle kernel. The token of FILE reaches the server through VLLM_API_KEY, never the command line,
so it is in no process listing and no log. The server is replaced into this process: stop it by its pid.
--base-name lists the base model under a short id (--served-model-name) beside the adapter, so the same sessions
can run without the adapter as a control; the scorer lists the base model under its folder path.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serve_canary  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--adapter-dir', required=True)
    ap.add_argument('--adapter-name', required=True)
    ap.add_argument('--token-file', required=True)
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--base-name')
    args = ap.parse_args()
    token = Path(args.token_file).read_text().strip()
    if len(token) < 16 or len(token.split()) != 1:
        print('hold: the token file must hold one line of 16 characters or more', flush=True)
        return 2
    command = serve_canary.server_command(sys.executable, args.model_dir, args.port, args.adapter_name,
                                          args.adapter_dir)
    command[command.index('--host') + 1] = '0.0.0.0'
    if args.base_name:
        at = command.index('--enable-lora')
        command[at:at] = ['--served-model-name', args.base_name]
    env = serve_canary.server_env(args.work)
    env['VLLM_API_KEY'] = token
    print(f'hold: starting the server on 0.0.0.0:{args.port}, token of {len(token)} characters from the file',
          flush=True)
    os.chdir(args.work)
    os.execve(command[0], command, env)


if __name__ == '__main__':
    raise SystemExit(main())
