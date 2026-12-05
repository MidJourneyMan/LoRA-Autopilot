"""Launch long jobs (training, rendering) so they outlive the command that started them."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from autopilot import config

RUNNER = Path(__file__).parent / "backends" / "job_runner.py"


def launch(job_dir: Path, cwd: Path, cmd: list[str]) -> bool:
    """Start cmd detached; job_dir gets job.log and status.json. True once the runner reports in."""
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "status.json").unlink(missing_ok=True)
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW  # hidden console: children never pop a window
    subprocess.Popen([sys.executable, str(RUNNER), str(job_dir), str(cwd), *map(str, cmd)],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                     creationflags=flags, close_fds=True, env=config.model_env())
    for _ in range(60):
        if (job_dir / "status.json").exists():
            return True
        time.sleep(0.5)
    return False


def status(job_dir: Path) -> dict:
    try:
        return json.loads((job_dir / "status.json").read_text(encoding="utf-8"))
    except Exception:
        return {"status": "unknown"}


def read_log(job_dir: Path) -> str:
    p = job_dir / "job.log"
    if not p.exists():
        return ""
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def log_age(job_dir: Path) -> float | None:
    try:
        return time.time() - (job_dir / "job.log").stat().st_mtime
    except FileNotFoundError:
        return None
