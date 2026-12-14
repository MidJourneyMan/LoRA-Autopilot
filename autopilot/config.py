"""Settings from config.toml (plus optional config.local.toml overrides)."""

import tomllib
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


@lru_cache(maxsize=1)
def load() -> dict:
    cfg = {}
    for name in ("config.toml", "config.local.toml"):
        p = ROOT / name
        if p.exists():
            with open(p, "rb") as f:
                cfg = _merge(cfg, tomllib.load(f))
    return cfg


def path(value: str) -> Path:
    """Resolve a config path relative to the project root."""
    p = Path(value)
    return p if p.is_absolute() else (ROOT / p)


def workspace() -> Path:
    """The only folder the agent writes to. The code next to it stays read-only."""
    import os
    d = path(os.environ.get("AUTOPILOT_WORKSPACE") or load().get("workspace", "workspace"))  # override: self-test
    d.mkdir(parents=True, exist_ok=True)
    return d


def runs_dir() -> Path:
    d = workspace() / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def state_dir() -> Path:
    """Runtime state (vision server pid and log)."""
    d = workspace() / ".state"
    d.mkdir(exist_ok=True)
    return d


def model_env() -> dict:
    """Environment for every model process: project-local model files, never the network."""
    import os
    return {**os.environ,
            "HF_HOME": str(path(load().get("hf_home", "models/hf"))),
            "HF_HUB_OFFLINE": "1",
            "PYTHONUNBUFFERED": "1"}
