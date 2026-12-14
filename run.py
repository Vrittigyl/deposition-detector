"""One-command startup: install what is missing, open the desk, run uvicorn."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIREMENTS = ROOT / "requirements.txt"
MODULES = ("fastapi", "uvicorn", "groq", "pydantic", "dotenv")
URL = "http://127.0.0.1:8000/"


def main() -> None:
    os.chdir(ROOT)
    _ensure_modern_python()
    _ensure_dependencies()
    threading.Thread(target=_open_when_ready, daemon=True).start()
    import uvicorn

    print("Deposition Contradiction Detector")
    print(URL)
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=False)


def _ensure_modern_python() -> None:
    if sys.version_info >= (3, 10):
        return
    for name in ("python3.13", "python3.12", "python3.11", "python3.10"):
        path = shutil.which(name)
        if path:
            os.execv(path, [path, str(Path(__file__).resolve()), *sys.argv[1:]])
    sys.exit(
        "Python 3.10 or newer is required. Install it, then run: python3.12 run.py"
    )


def _ensure_dependencies() -> None:
    venv_python = _venv_python()
    
    # 1.Create .venv if missing and switch to it
    if Path(sys.executable).resolve() != venv_python.resolve():
        if not venv_python.exists():
            print("Creating a local .venv...")
            subprocess.check_call([sys.executable, "-m", "venv", str(ROOT / ".venv")])
        os.execv(str(venv_python), [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]])

    # Install any missing dependencies
    if not _missing():
        return
    print("Installing dependencies from requirements.txt into .venv...")
    if not _pip_install(sys.executable):
        sys.exit("Could not install dependencies. See the pip output above.")
    importlib.invalidate_caches()

def _pip_install(python: str) -> bool:
    completed = subprocess.run(
        [python, "-m", "pip", "install", "-r", str(REQUIREMENTS)],
        cwd=ROOT,
    )
    return completed.returncode == 0


def _venv_python() -> Path:
    return ROOT / ".venv" / "bin" / "python"


def _missing() -> list[str]:
    missing = [name for name in MODULES if importlib.util.find_spec(name) is None]
    return missing


def _open_when_ready() -> None:
    for _ in range(80):
        try:
            with urllib.request.urlopen(URL, timeout=0.4) as response:
                if response.status < 500:
                    webbrowser.open(URL)
                    return
        except Exception:
            time.sleep(0.25)


if __name__ == "__main__":
    main()
