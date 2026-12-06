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
    """Queued runs, first in line first: in the order the runs were started, which is the order the user
    gave the folders (a run the agent queued late keeps its place)."""
    return [r for r in _runs() if r.state().get("queued") and not finished(r.state())]  # _runs() is by start time


def released() -> list:
    return [r for r in waiting() if not r.state()["queued"].get("held")]


def enqueue(run, held: bool) -> int:
    """Put a run in line (or update whether it is held). Returns its position, 1 = next."""
    s = run.state()
    q = s.get("queued") or {"time": time.time()}
    q["held"] = held
    run.update(queued=q)
    return [r.id for r in waiting()].index(run.id) + 1


def _captioned(r) -> bool:
    from autopilot import images
    imgs = images.list_images(r.dataset)
    return bool(imgs) and all(p.with_suffix(".txt").exists() for p in imgs)


def adopt_prepared(exclude: str | None = None) -> list:
    """Runs that were prepared (settings done) but never sent to training or the queue join the
    queue, oldest first, so a forgotten `train()` never leaves a folder out."""
    added = []
    for r in _runs():
        s = r.state()
        if r.id == exclude or finished(s) or s.get("queued") or train.latest_attempt(r.dir):
            continue
        if s.get("settings") and _captioned(r):  # prepared: settings chosen, every image captioned
            enqueue(r, held=False)
            r.log("train", "Joined the training queue", "It was prepared but never sent to training; the queue "
                  "picked it up so no folder of the request is left out.", source="tool")
            added.append(r.id)
    return added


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


# ---------------------------------------------------------------- a request with several folders
# `start` gets every folder of the user's request at once. The folders not started yet are
# "pending": while any is pending, `train` holds the prepared run instead of starting it, so the
# vision model is still free to prepare the next folder.

BATCH_MAX_AGE = 6 * 3600


def _batch_file():
    return config.runs_dir() / "batch.json"


def pending() -> list:
    import json
    try:
        b = json.loads(_batch_file().read_text(encoding="utf-8"))
    except Exception:
        return []
    if time.time() - b.get("time", 0) > BATCH_MAX_AGE:
        return []
    return b.get("pending", [])


def set_pending(items: list) -> None:
    import json
    f = _batch_file()
    if items:
        f.write_text(json.dumps({"time": time.time(), "pending": items}, indent=1), encoding="utf-8")
    else:
        f.unlink(missing_ok=True)


def _same(a: str, b: str) -> bool:
    from pathlib import Path
    try:
        return Path(a).expanduser().resolve() == Path(b).expanduser().resolve()
    except Exception:
        return a.strip().lower() == b.strip().lower()


def started_folder(folder: str, more: list | None) -> None:
    """Called by `start`: `more` = the other folders of this request (a new batch), or None."""
    if more is not None:
        set_pending([m for m in more if not _same(m["folder"], folder)])
        return
    left = [m for m in pending() if not _same(m["folder"], folder)]
    if len(left) == len(pending()):
        set_pending([])  # a folder outside the batch: a new request, the old batch is over
    else:
        set_pending(left)


def next_call(m: dict) -> str:
    args = [f'folder="{m["folder"]}"'] + [f'{k}="{m[k]}"' for k in ("type", "name", "trigger", "note") if m.get(k)]
    return "start(" + ", ".join(args) + ")"
