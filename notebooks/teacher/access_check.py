"""Kaggle CPU kernel: does a pushed kernel reach the router, read the key secret and run commands without network?"""

import subprocess
import sys
import urllib.request

print(f'python {sys.version.split()[0]}', flush=True)
try:
    with urllib.request.urlopen('https://openrouter.ai/api/v1/models', timeout=60) as resp:
        print(f'router model list: HTTP {resp.status}', flush=True)
except Exception as e:
    print(f'router model list: {type(e).__name__}: {e}', flush=True)
try:
    from kaggle_secrets import UserSecretsClient

    print(f'secret TEACHER_API_KEY: length {len(UserSecretsClient().get_secret("TEACHER_API_KEY") or "")}', flush=True)
except Exception as e:
    print(f'secret TEACHER_API_KEY: {type(e).__name__}: {e}', flush=True)
try:
    print(f'unshare -rn true: exit {subprocess.run(["unshare", "-rn", "true"], timeout=60).returncode}', flush=True)
except Exception as e:
    print(f'unshare -rn true: {type(e).__name__}: {e}', flush=True)
