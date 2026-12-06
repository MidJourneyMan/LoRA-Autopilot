"""A run = one LoRA job. Everything about it lives in runs/<run_id>/.

runs/<run_id>/
  state.json      what is known and decided so far (survives crashes)
  log.jsonl       the decision log, one JSON object per line (the star of the report)
  dataset/        working copy of the images + captions (AI Toolkit trains on this)
  removed/        images the agent dropped, and pre-crop versions
  sheets/         contact sheets
"""

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

from autopilot import config

STEPS = ["understand", "curate", "caption", "settings", "train", "evaluate", "decide", "report"]

NEXT_HINT = {
    "understand": "Look at the whole set (contact-sheet, look) and decide type, trigger word and name (set).",
    "curate": "Drop or crop weak images (curate drop / curate crop), logging why.",
    "caption": "Caption the set (caption), read a sample, fix weak ones (set-caption).",
    "settings": "Get recommended settings (recommend) and adjust only with a logged reason.",
    "train": "Stop the vision model, check VRAM, start training (train), then wait.",
    "evaluate": "Render every checkpoint on Turbo (render) and score them (score).",
    "decide": "Pick the best checkpoint and strength, log why.",
    "report": "Build the report (report).",
}

CURRENT_FILE = "current.txt"


class RunError(Exception):
    pass


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def new_run_id(name: str | None = None, kind: str | None = None) -> str:
    return folder_id(datetime.now().strftime("%Y%m%d-%H%M%S"), name, kind)


def folder_id(stamp: str, name: str | None, kind: str | None) -> str:
    """20261205-074512 + Akane + character -> 20261205-074512_Akane_Character"""
    return "_".join(x for x in (stamp, slug(name or ""), slug(kind or "").capitalize()) if x)


def slug(name: str) -> str:
    """A LoRA name as a safe folder name: 'Neon Ronin!' -> 'Neon_Ronin'."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name or "").strip("_")[:40]


class Run:
    def __init__(self, run_id: str):
        self.id = run_id
        self.dir = config.runs_dir() / run_id
        if not self.dir.exists():
            raise RunError(f"No run named {run_id!r} in {config.runs_dir()}")

    # ---------- paths ----------
    @property
    def dataset(self) -> Path:
        return self.dir / "dataset"

    @property
    def removed(self) -> Path:
        return self.dir / "removed"

    @property
    def sheets(self) -> Path:
        return self.dir / "sheets"

    # ---------- state ----------
    def state(self) -> dict:
        for i in range(50):  # a writer may be replacing the file this very moment
            try:
                with open(self.dir / "state.json", "r", encoding="utf-8") as f:
                    return json.load(f)
            except (PermissionError, json.JSONDecodeError):
                if i == 49:
                    raise
                time.sleep(0.1)

    def save_state(self, state: dict) -> None:
        state["updated"] = _now()
        # a temp file of its own: two writers sharing one temp file once left a broken state.json
        tmp = self.dir / f"state.{os.getpid()}.{time.time_ns()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        for i in range(50):
            try:
                os.replace(tmp, self.dir / "state.json")
                return
            except PermissionError:  # Windows: a reader has the file open for a moment
                if i == 49:
                    tmp.unlink(missing_ok=True)
                    raise
                time.sleep(0.1)

    def _lock(self):
        """One read-change-write at a time across processes (the agent's tool calls can overlap)."""
        run = self

        class Lock:
            def __enter__(self):
                f = run.dir / "state.lock"
                for _ in range(300):
                    try:
                        self.fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                        return self
                    except FileExistsError:
                        try:
                            if time.time() - f.stat().st_mtime > 30:  # left by a crashed process
                                f.unlink(missing_ok=True)
                        except FileNotFoundError:
                            pass
                        time.sleep(0.05)
                raise TimeoutError("state.json stayed locked for 15 s")

            def __exit__(self, *exc):
                os.close(self.fd)
                (run.dir / "state.lock").unlink(missing_ok=True)

        return Lock()

    def update(self, **fields) -> dict:
        with self._lock():
            s = self.state()
            for k, v in fields.items():
                if isinstance(v, dict) and isinstance(s.get(k), dict):
                    s[k].update(v)
                else:
                    s[k] = v
            self.save_state(s)
        return s

    def mark_done(self, step: str) -> None:
        with self._lock():
            s = self.state()
            if step not in s["steps_done"]:
                s["steps_done"].append(step)
            self.save_state(s)

    # ---------- decision log ----------
    def log(self, step: str, decision: str, why: str = "", source: str = "agent", **extra) -> dict:
        if os.environ.get("AUTOPILOT_GUARD"):  # the guardian acted, not the agent
            source = "tool"
        entry = {"time": _now(), "step": step, "decision": decision, "why": why, "source": source}
        entry.update({k: v for k, v in extra.items() if v is not None})
        with open(self.dir / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        from autopilot import live  # every decision refreshes the live page
        live.safe_write(self)
        return entry

    def read_log(self) -> list:
        p = self.dir / "log.jsonl"
        if not p.exists():
            return []
        with open(p, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def rename_for_lora(self) -> "Run":
        """Put the LoRA name and type in the run folder: 20261205-074512_Akane_Character.
        Only while no job runs. Returns the run under its (possibly new) name; on any problem
        keeps the old one."""
        s = self.state()
        stamp = self.id.split("_", 1)[0]
        new_id = folder_id(stamp, s["lora"].get("name"), s["lora"].get("type"))
        if new_id == self.id or s.get("active_job"):
            return self
        new_dir = self.dir.parent / new_id
        if new_dir.exists():
            return self
        try:
            os.rename(self.dir, new_dir)
        except OSError:
            return self
        # fix absolute paths saved in the state
        text = json.dumps(s, ensure_ascii=False)
        for old, new in ((str(self.dir), str(new_dir)), (self.dir.as_posix(), new_dir.as_posix())):
            text = text.replace(json.dumps(old)[1:-1], json.dumps(new)[1:-1])
        s = json.loads(text)
        s["run_id"] = new_id
        run = Run(new_id)
        run.save_state(s)
        cur = config.runs_dir() / CURRENT_FILE
        if cur.exists() and cur.read_text(encoding="utf-8").strip() == self.id:
            set_current(new_id)
        return run

    def next_step(self) -> str | None:
        done = self.state()["steps_done"]
        for step in STEPS:
            if step not in done:
                return step
        return None


def create(source: Path, note: str = "", name: str | None = None, kind: str | None = None) -> Run:
    run_id = new_run_id(name, kind)
    d = config.runs_dir() / run_id
    for sub in ("dataset", "removed", "sheets"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    state = {
        "run_id": run_id,
        "created": _now(),
        "source": str(source),
        "note": note,
        "lora": {"type": None, "trigger": None, "name": None},
        "steps_done": [],
        "started_unix": time.time(),
    }
    with open(d / "state.json", "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    set_current(run_id)
    return Run(run_id)


def set_current(run_id: str) -> None:
    (config.runs_dir() / CURRENT_FILE).write_text(run_id, encoding="utf-8")


def current() -> Run:
    p = config.runs_dir() / CURRENT_FILE
    if not p.exists():
        raise RunError("No run yet. Start one with: autopilot start <image folder>")
    return Run(p.read_text(encoding="utf-8").strip())


def get(run_id: str | None) -> Run:
    return Run(run_id) if run_id else current()
