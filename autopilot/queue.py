"""Training queue: several runs, one GPU.

Each folder is its own run with its own type, trigger and settings. Only one run uses the GPU
at a time: the run that has started training and is not finished yet (its "owner" turn lasts
through training, test renders and scoring, until its report). Other prepared runs wait in
the queue, in the order they were queued, and the guardian starts the next one when the GPU
is free.

    held      queued while the agent is still preparing more folders (no start yet)
    released  ready to start as soon as the GPU is free
"""

import time

from autopilot import config, runs, train


def _runs() -> list:
    out = []
    for d in sorted(config.runs_dir().iterdir()):
        if d.is_dir() and (d / "state.json").exists():
            try:
                out.append(runs.Run(d.name))
            except Exception:
                pass
    return out


def finished(s: dict) -> bool:
    return "report" in s.get("steps_done", []) or bool(s.get("stopped_by_user")) or bool(s.get("halted"))


def owner(exclude: str | None = None):
    """The run using the GPU: training started, not queued, not finished."""
    for r in _runs():
        if r.id == exclude:
            continue
        s = r.state()
        if not finished(s) and not s.get("queued") and train.latest_attempt(r.dir):
            return r
    return None


def waiting() -> list:
    """Queued runs, first in line first."""
    q = [(r.state()["queued"].get("time", 0), r) for r in _runs()
         if r.state().get("queued") and not finished(r.state())]
    return [r for _, r in sorted(q, key=lambda x: x[0])]


def released() -> list:
    return [r for r in waiting() if not r.state()["queued"].get("held")]


def enqueue(run, held: bool) -> int:
    """Put a run in line (or update whether it is held). Returns its position, 1 = next."""
    s = run.state()
    q = s.get("queued") or {"time": time.time()}
    q["held"] = held
    run.update(queued=q)
    return [r.id for r in waiting()].index(run.id) + 1


def release_all() -> None:
    for r in waiting():
        q = r.state()["queued"]
        if q.get("held"):
            r.update(queued={**q, "held": False})


def describe(exclude: str | None = None) -> list[str]:
    """One line per run that is training or waiting, for the user."""
    lines = []
    o = owner(exclude=exclude)
    if o:
        p = train.progress(train.attempt_dir(o.dir, train.latest_attempt(o.dir)))
        what = (f"training, step {p.get('step', 0)} of {p.get('total_steps')}"
                if p.get("status") == "running" else "testing its checkpoints")
        lines.append(f"{o.state()['lora'].get('name') or o.id}: {what}")
    for i, r in enumerate(waiting(), 1):
        if r.id == exclude:
            continue
        held = " (still being prepared)" if r.state()["queued"].get("held") else ""
        lines.append(f"{r.state()['lora'].get('name') or r.id}: waiting, number {i} in line{held}")
    return lines
