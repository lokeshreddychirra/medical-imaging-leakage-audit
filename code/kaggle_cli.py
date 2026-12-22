"""Run the Kaggle CLI with KAGGLE_API_TOKEN without printing it.

The token is taken from the environment, or from the Windows user environment
(HKCU\\Environment) when this process started before it was saved.
Usage: python -X utf8 code/kaggle_cli.py <kaggle arguments...>
"""
import os
import subprocess
import sys
from pathlib import Path


def token():
    t = os.environ.get("KAGGLE_API_TOKEN")
    if t:
        return t
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            return winreg.QueryValueEx(k, "KAGGLE_API_TOKEN")[0]
    except OSError:
        return None


def main():
    t = token()
    if not t:
        sys.exit("KAGGLE_API_TOKEN not found in the environment or HKCU\\Environment")
    env = dict(os.environ, KAGGLE_API_TOKEN=t)
    exe = Path(sys.executable).with_name("kaggle.exe")
    cmd = [str(exe) if exe.exists() else "kaggle", *sys.argv[1:]]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (r.stdout + r.stderr).replace(t, "***")
    print(out[-6000:])
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
