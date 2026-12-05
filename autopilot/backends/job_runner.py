"""Runs one long job (training or rendering) detached, and records how it ended.

    python job_runner.py <job_dir> <cwd> <command...>

Writes in <job_dir>:
  job.log       everything the command prints
  status.json   {"status": "running" | "done" | "failed", ...}
"""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path


def refresh_live_page(job_dir):
    """Rewrite the run's page (report.html), so it moves even when no agent is watching."""
    try:
        d = Path(job_dir).resolve()
        run_dir = next(p for p in d.parents if (p / "state.json").exists())
        # a fresh process each time: this runner lives for hours, the page code may change meanwhile
        env = {**os.environ, "AUTOPILOT_GUARD": "1"}  # not the agent: do not count as agent activity
        subprocess.run([sys.executable, "-m", "autopilot", "--run", run_dir.name, "page"],
                       capture_output=True, timeout=60, env=env, cwd=str(Path(__file__).resolve().parents[2]))
    except Exception:
        pass


def live_page_loop(job_dir, stop):
    while not stop.wait(15):
        refresh_live_page(job_dir)


def write_status(job_dir, **fields):
    path = os.path.join(job_dir, "status.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(fields, f)
    os.replace(tmp, path)


def main():
    job_dir, cwd, cmd = sys.argv[1], sys.argv[2], sys.argv[3:]
    started = time.time()
    write_status(job_dir, status="running", pid=os.getpid(), started=started)
    env = dict(os.environ)  # the launcher already set HF_HOME / HF_HUB_OFFLINE
    with open(os.path.join(job_dir, "job.log"), "w", encoding="utf-8", errors="replace") as log:
        try:
            proc = subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env=env)
        except Exception as e:
            log.write(f"Could not start: {e}\n")
            write_status(job_dir, status="failed", exit_code=-1, started=started, ended=time.time())
            return
        write_status(job_dir, status="running", pid=os.getpid(), child_pid=proc.pid, started=started)
        stop = threading.Event()
        threading.Thread(target=live_page_loop, args=(job_dir, stop), daemon=True).start()
        code = proc.wait()
        stop.set()
    write_status(job_dir, status="done" if code == 0 else "failed", exit_code=code,
                 started=started, ended=time.time())
    refresh_live_page(job_dir)


if __name__ == "__main__":
    main()
