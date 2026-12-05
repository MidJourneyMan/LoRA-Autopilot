"""The guardian: makes sure a run always finishes, even if the agent stops.

Started (detached) by `train`, `render`, `wait` and `status`; one per machine. It
does nothing while the agent is active. If the agent has been silent for GRACE
seconds while work remains, it carries the run to the end with the same commands
the agent would use: record the finished job, retry a failed training (same rules
as the skill), render, score, judge, pick the best-scoring checkpoint, build the
report. Every step it takes is logged as source "tool", so the report shows
plainly what the agent decided and what the guardian finished.

    python -m autopilot.guard <run_id>
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from autopilot import config, jobs, live, runs, train

GRACE = 15 * 60        # agent silent this long -> take over
POLL = 30
HEARTBEAT_STALE = 120  # a guardian whose heartbeat is older than this is dead
ENV_FLAG = "AUTOPILOT_GUARD"


# ---------------------------------------------------------------- shared with the CLI

def _seen_file() -> Path:
    return config.state_dir() / "agent_seen"


def _beat_file() -> Path:
    return config.state_dir() / "guard.json"


def touch_agent() -> None:
    """Called while any agent command runs: the agent is here."""
    if os.environ.get(ENV_FLAG):
        return
    try:
        f = _seen_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(str(time.time()), encoding="utf-8")
    except Exception:
        pass


def agent_quiet_for() -> float:
    try:
        return time.time() - _seen_file().stat().st_mtime
    except FileNotFoundError:
        return 1e9


def alive() -> dict | None:
    try:
        b = json.loads(_beat_file().read_text(encoding="utf-8"))
        return b if time.time() - b["time"] < HEARTBEAT_STALE else None
    except Exception:
        return None


def ensure(run_id: str) -> bool:
    """Start a guardian for this run unless one is already alive. Never raises."""
    try:
        b = alive()
        if b and b.get("run") == run_id:
            return False
        _beat_file().parent.mkdir(parents=True, exist_ok=True)
        _beat_file().write_text(json.dumps({"pid": None, "run": run_id, "time": time.time()}), encoding="utf-8")
        flags = 0
        if os.name == "nt":
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW  # hidden console: children never pop a window
        env = {**config.model_env(), ENV_FLAG: "1"}
        subprocess.Popen([sys.executable, "-m", "autopilot.guard", run_id],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                         creationflags=flags, close_fds=True, env=env, cwd=str(config.ROOT))
        return True
    except Exception:
        return False


# ---------------------------------------------------------------- the guardian itself

def _cli(*args: str, timeout: int = 3600) -> dict:
    env = {**os.environ, ENV_FLAG: "1"}
    try:
        r = subprocess.run([sys.executable, "-m", "autopilot", *args], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout, env=env, cwd=str(config.ROOT))
        return json.loads(r.stdout) if r.stdout.strip() else {"ok": False, "error": r.stderr[-800:]}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


class Guardian:
    def __init__(self, run_id: str):
        self.run = runs.Run(run_id)
        self.announced = False
        self.last_err = None

    def beat(self):
        _beat_file().write_text(json.dumps({"pid": os.getpid(), "run": self.run.id, "time": time.time()}),
                                encoding="utf-8")

    def note(self, decision: str, why: str):
        self.run.log(self.run.next_step() or "report", decision, why, source="tool")

    def take_over(self):
        if not self.announced:
            q = agent_quiet_for()
            since = f"for {q / 60:.0f} minutes" if q < 1e8 else "since the job started"
            self.note("Guardian took over",
                      f"The agent had been silent {since} with work left, so the run continues on "
                      "its own with the same rules. The agent can take back control at any time.")
            self.announced = True

    def step(self) -> bool:
        """One check. Returns False when the run is finished."""
        s = self.run.state()
        done = s.get("steps_done", [])
        if "report" in done or s.get("stopped_by_user"):
            return False
        j = s.get("active_job")
        if j and jobs.status(Path(j["dir"])).get("status") == "running":
            return True
        if "train" not in done and not j and not train.latest_attempt(self.run.dir):
            return True  # training not started yet: the agent is still preparing
        if agent_quiet_for() < GRACE:
            return True
        self.take_over()

        if j:  # a job ended and nobody collected it: let `wait` record it exactly as for the agent
            r = _cli("wait", "--timeout", "1")
            if r.get("event") in ("failed", "stalled"):
                self.retry_training(r)
            return True

        if "train" not in done:  # training ended badly earlier and the agent left
            self.retry_training(train.progress(train.attempt_dir(self.run.dir, train.latest_attempt(self.run.dir))))
            return True

        if "evaluate" not in done:
            from autopilot import evaluate
            if evaluate.render_progress(self.run.dir).get("status") != "done":
                _cli("render", "--why", "Guardian: render every checkpoint and the base model with the fixed prompts.")
                return True
            sc = _cli("score")
            if not sc.get("ok"):
                self.note("Scoring failed", sc.get("error", "")[:500])
            _cli("look", "-", "--grid")  # vision ratings for the report; not required
            _cli("vision", "stop")
            return True

        if "decide" not in done:
            self.pick()
            return True

        self.finish_report()
        return False

    def retry_training(self, p: dict):
        n = train.latest_attempt(self.run.dir)
        err = p.get("error_kind") or "unknown"
        flat = {k: v["value"] for k, v in self.run.state()["settings"]["settings"].items()}
        if n >= 3:
            ck = train.checkpoints(train.attempt_dir(self.run.dir, n))
            if ck:
                self.run.update(trained_attempt=n)
                self.run.mark_done("train")
                self.note("Testing the checkpoints that exist",
                          f"Three training attempts used; attempt {n} saved {len(ck)} checkpoints before '{err}'.")
            else:
                self.run.mark_done("train"); self.run.mark_done("evaluate"); self.run.mark_done("decide")
                self.run.update(summary=f"Training failed three times (last error: {err}) and saved no checkpoint. "
                                        "See the decision log for each attempt.")
                self.note("Training failed three times", f"Last error: {err}. Building the report to explain it.")
            return
        if err == "out_of_memory" and flat.get("batch_size", 1) > 1:
            _cli("tune", "batch_size", "1", "--why", "Guardian: the last attempt ran out of GPU memory.")
        elif err == "nan_loss":
            _cli("tune", "learning_rate", str(flat["learning_rate"] / 2),
                 "--why", "Guardian: the loss became NaN, so the learning rate is halved.")
        _cli("train", "--why", f"Guardian: attempt {n} ended with '{err}'; retrying (attempt {n + 1} of 3).")

    def pick(self):
        s = self.run.state()
        sc = (s.get("scores") or {}).get("1.00") or {}
        rows = {c["id"]: c for c in sc.get("checkpoints", [])}
        best = sc.get("suggested")
        if not best:
            ck = train.checkpoints(train.attempt_dir(self.run.dir, s.get("trained_attempt") or train.latest_attempt(self.run.dir)))
            best = ck[-1]["id"] if ck else None
            why = "No scores were available, so the last checkpoint was kept."
        else:
            c = rows.get(best, {})
            why = (f"The agent did not come back, so the guardian kept the checkpoint with the best balance score: "
                   f"likeness gain {c.get('likeness_gain', 0):+.3f} over the base model, prompt-following change "
                   f"{c.get('adherence_change', 0):+.3f}, leak without the trigger {c.get('leak_gain', 0):+.3f}.")
        if best:
            _cli("pick", best, "--strength", "1.0", "--why", why)
        else:
            self.run.mark_done("decide")

    def finish_report(self):
        s = self.run.state()
        lora, pk = s["lora"], s.get("pick") or {}
        summary = s.get("summary") or (
            f"{lora.get('name')} is a {lora.get('type')} LoRA for Krea 2, trained on "
            f"{len(list(self.run.dataset.glob('*.txt')))} images. "
            + (f"The guardian picked {pk['checkpoint'].replace('step_', 'step ')} because it had the best balance "
               f"of likeness and prompt-following in the tests. " if pk else "")
            + f"Use it with the trigger word '{lora.get('trigger')}' at strength {pk.get('strength', 1.0)}.")
        _cli("report", "--summary", summary)

    def loop(self):
        while True:
            self.beat()
            try:
                live.write(self.run)
                if not self.step():
                    live.write(self.run)
                    break
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
                if msg != self.last_err:  # log each new problem once, keep trying
                    self.last_err = msg
                    try:
                        self.note("Guardian hit a problem, retrying", msg)
                    except Exception:
                        pass
            time.sleep(POLL)
        _beat_file().unlink(missing_ok=True)


def main():
    run_id = sys.argv[1]
    b = alive()
    if b and b.get("pid") not in (None, os.getpid()):
        return  # another guardian is already watching
    Guardian(run_id).loop()


if __name__ == "__main__":
    main()
