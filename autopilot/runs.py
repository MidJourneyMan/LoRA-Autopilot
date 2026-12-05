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


def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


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
        with open(self.dir / "state.json", "r", encoding="utf-8") as f:
            return json.load(f)

    def save_state(self, state: dict) -> None:
        state["updated"] = _now()
        tmp = self.dir / "state.json.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.dir / "state.json")

    def update(self, **fields) -> dict:
        s = self.state()
        for k, v in fields.items():
            if isinstance(v, dict) and isinstance(s.get(k), dict):
                s[k].update(v)
            else:
                s[k] = v
        self.save_state(s)
        return s

    def mark_done(self, step: str) -> None:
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

    def next_step(self) -> str | None:
        done = self.state()["steps_done"]
        for step in STEPS:
            if step not in done:
                return step
        return None


def create(source: Path, note: str = "") -> Run:
    run_id = new_run_id()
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
