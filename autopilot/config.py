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


def runs_dir() -> Path:
    d = path(load().get("runs_dir", "runs"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def state_dir() -> Path:
    """Project-wide runtime state (vision server pid, etc.)."""
    d = ROOT / ".state"
    d.mkdir(exist_ok=True)
    return d
