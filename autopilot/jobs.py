"""Launch long jobs (training, rendering) so they outlive the command that started them."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from autopilot import config

RUNNER = Path(__file__).parent / "backends" / "job_runner.py"
BREAKAWAY = 0x01000000  # CREATE_BREAKAWAY_FROM_JOB


def detached(args: list, **kw) -> subprocess.Popen:
    """Start a process that outlives whoever started it. Perplexity runs MCP servers in a Windows
    job object and kills the whole job when the server restarts; breaking away keeps training,
    the guardian and the vision model alive. Hidden console, so nothing pops up on screen."""
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        try:
            return subprocess.Popen(args, creationflags=flags | BREAKAWAY, **kw)
        except OSError:
            pass  # the job does not allow breakaway: start normally
    return subprocess.Popen(args, creationflags=flags, **kw)


def launch(job_dir: Path, cwd: Path, cmd: list[str]) -> bool:
    """Start cmd detached; job_dir gets job.log and status.json. True once the runner reports in."""
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "status.json").unlink(missing_ok=True)
    detached([sys.executable, str(RUNNER), str(job_dir), str(cwd), *map(str, cmd)],
             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
             close_fds=True, env=config.model_env())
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
