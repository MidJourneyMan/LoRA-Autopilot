"""Choosing a trigger word the base model has no meaning for (see backends/trigger_test.py)."""

import json
import random
from pathlib import Path

from autopilot import config, jobs

BACKENDS = Path(__file__).parent / "backends"
VOWELS = "aeiouy"
CONSONANTS = "bcdfghjklmnpqrstvwxz"
N_CANDIDATES = 6
REFERENCE = "a person"
PROMPTS = ["close-up portrait of {} smiling", "full body shot of {} standing in a park"]
SEEDS = [42]


def word(n: int = 5) -> str:
    return "".join(random.choice(CONSONANTS) for _ in range(n))


def test_dir(run_dir: Path) -> Path:
    return run_dir / "trigger_test"


def start(run_dir: Path, avoid: set[str]) -> dict:
    cands = []
    while len(cands) < N_CANDIDATES:
        w = word(random.choice((5, 6)))
        if w not in cands and w not in avoid:
            cands.append(w)
    d = test_dir(run_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.json").unlink(missing_ok=True)
    job = {"ai_toolkit": str(config.path(config.load()["ai_toolkit"]["dir"])), "out_dir": str(d),
           "candidates": cands, "reference": REFERENCE, "prompts": PROMPTS, "seeds": SEEDS}
    (d / "job.json").write_text(json.dumps(job, indent=1), encoding="utf-8")
    aitk = config.load()["ai_toolkit"]
    ok = jobs.launch(d, config.path(aitk["dir"]),
                     [config.path(aitk["python"]), BACKENDS / "trigger_test.py", "--job", d / "job.json"])
    return {"candidates": cands, "runner_started": ok}


def status(run_dir: Path) -> str:
    d = test_dir(run_dir)
    if (d / "result.json").exists():
        return "done"
    return jobs.status(d).get("status") or "none"


def result(run_dir: Path) -> dict | None:
    f = test_dir(run_dir) / "result.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
