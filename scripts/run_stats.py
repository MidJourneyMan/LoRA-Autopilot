"""Measured numbers for one finished run, read from its own files (nothing estimated).

  .venv\\Scripts\\python scripts\\run_stats.py workspace\\runs\\<run id> [--save examples\\akane\\run_stats.json]
"""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path


def stats(run: Path) -> dict:
    s = json.loads((run / "state.json").read_text(encoding="utf-8"))
    log = [json.loads(l) for l in (run / "log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    t0, t1 = datetime.fromisoformat(log[0]["time"]), datetime.fromisoformat(log[-1]["time"])
    attempt = run / "train" / f"attempt_{s.get('trained_attempt') or 1}"
    ckpts = sorted(attempt.rglob("*.safetensors"))
    renders = list((run / "renders").rglob("*.png"))
    free = re.search(r"(\d+) GB free", s["settings"]["settings"]["quantize"]["why"])
    return {
        "run": run.name,
        "start_to_finish_minutes": round((t1 - t0).total_seconds() / 60),
        "training_steps": s["settings"]["settings"]["steps"]["value"],
        "training_rounds": 1 + (s.get("extensions") or 0),
        "checkpoints_saved": len(ckpts),
        "test_images_drawn": len(renders),
        "trigger_test_images_drawn": len(list((run / "trigger_test").rglob("*.png"))),
        "captions_written_by_vision_model": len(list((run / "dataset").glob("*.txt"))),
        "checkpoints_rated_by_vision_model": len((s.get("vision_judgement") or {}).get("1.00", [])),
        "free_gpu_memory_gb_with_perplexity_model_loaded": int(free.group(1)) if free else None,
        "decisions_logged": len(log),
        "decided_by": {k: sum(1 for l in log if l["source"] == k) for k in sorted({l["source"] for l in log})},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--save")
    a = ap.parse_args()
    out = stats(Path(a.run))
    text = json.dumps(out, indent=1)
    print(text)
    if a.save:
        Path(a.save).write_text(text + "\n", encoding="utf-8")
