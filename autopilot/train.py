"""Start, watch and read AI Toolkit training jobs for a run.

runs/<id>/train/attempt_<n>/
  config.json        the AI Toolkit job (generated from the agent's settings)
  job.log            AI Toolkit output
  status.json        running / done / failed (written by backends/job_runner.py)
  lora/              checkpoints: lora_000000400.safetensors ... lora.safetensors
"""

import json
import re
import time
from pathlib import Path

from autopilot import config, jobs

LORA_NAME = "lora"
PROGRESS_RE = re.compile(r"(\d+)/(\d+) \[[^\]]*?([\d.]+)(s/it|it/s)[^\]]*?loss: ([\d.e+-]+)")
ERROR_PATTERNS = [
    ("out_of_memory", re.compile(r"CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED", re.I)),
    ("nan_loss", re.compile(r"loss: nan|loss is nan|NaN detected", re.I)),
    ("missing_file", re.compile(r"FileNotFoundError|No such file or directory", re.I)),
    ("traceback", re.compile(r"Traceback \(most recent call last\)")),
]


def attempt_dir(run_dir: Path, n: int) -> Path:
    return run_dir / "train" / f"attempt_{n}"


def latest_attempt(run_dir: Path) -> int:
    d = run_dir / "train"
    if not d.exists():
        return 0
    nums = [int(p.name.split("_")[1]) for p in d.glob("attempt_*") if p.name.split("_")[1].isdigit()]
    return max(nums, default=0)


def job_name(name: str | None, trigger: str) -> str:
    """Checkpoint file prefix: name and trigger, so every file says how to use it (Akane_aknvra)."""
    from autopilot.runs import slug
    return "_".join(x for x in (slug(name or ""), slug(trigger)) if x) or LORA_NAME


def _name_of(d: Path) -> str:
    """The prefix an attempt was trained with (older attempts used 'lora')."""
    try:
        return json.loads((d / "config.json").read_text(encoding="utf-8"))["config"]["name"]
    except Exception:
        return LORA_NAME


from autopilot.recommend import MULTI_RES  # noqa: E402

def build_job(dataset: Path, out: Path, s: dict, trigger: str, name: str | None = None) -> dict:
    """AI Toolkit job config from flat settings."""
    jn = job_name(name, trigger)
    return {
        "job": "extension",
        "config": {
            "name": jn,
            "process": [{
                "type": "diffusion_trainer",
                "training_folder": str(out),
                "device": "cuda",
                "trigger_word": None,  # captions already lead with the trigger
                "network": {"type": "lora", "linear": s["rank"], "linear_alpha": s["rank"]},
                "save": {"dtype": "bf16", "save_every": s["save_every"], "max_step_saves_to_keep": 100,
                         "save_format": "diffusers"},
                "datasets": [{
                    "folder_path": str(dataset),
                    "caption_ext": "txt",
                    "caption_dropout_rate": s["caption_dropout"],
                    "cache_latents_to_disk": True,
                    "resolution": ([*MULTI_RES, s["resolution"]] if s.get("multi_res") else [s["resolution"]]),
                    "flip_x": bool(s.get("flip", False)),
                }],
                "train": {
                    "batch_size": s["batch_size"],
                    "steps": s["steps"],
                    "gradient_accumulation": 1,
                    "train_unet": True,
                    "train_text_encoder": False,
                    "gradient_checkpointing": True,
                    "noise_scheduler": "flowmatch",
                    "optimizer": s["optimizer"],
                    "timestep_type": "linear",
                    "lr": s["learning_rate"],
                    "optimizer_params": {"weight_decay": 0.0001},
                    "ema_config": {"use_ema": bool(s["ema"]), "ema_decay": s["ema"] or 0.99},
                    "dtype": "bf16",
                    "disable_sampling": True,  # checkpoints are tested on Turbo by `render`
                    "loss_type": "mse",
                },
                "logging": {"log_every": 1},
                "model": {
                    "name_or_path": "krea/Krea-2-Raw",
                    "arch": "krea2",
                    "quantize": bool(s["quantize"]),
                    "qtype": "qfloat8",
                    "quantize_te": bool(s["quantize"]),
                    "qtype_te": "qfloat8",
                },
                "sample": {"sampler": "flowmatch", "sample_every": 10 ** 9, "width": 1024, "height": 1024,
                           "samples": [{"prompt": trigger}], "seed": 42, "guidance_scale": 3.5,
                           "sample_steps": 30},
            }],
        },
        "meta": {"name": jn, "version": "1.0"},
    }


def start(run_dir: Path, dataset: Path, settings: dict, trigger: str, name: str | None = None) -> dict:
    n = latest_attempt(run_dir) + 1
    d = attempt_dir(run_dir, n)
    d.mkdir(parents=True, exist_ok=True)
    job = build_job(dataset, d, settings, trigger, name)
    cfg_path = d / "config.json"
    cfg_path.write_text(json.dumps(job, indent=2), encoding="utf-8")

    aitk = config.load()["ai_toolkit"]
    ok = jobs.launch(d, config.path(aitk["dir"]),
                     [config.path(aitk["python"]), config.path(aitk["dir"]) / "run.py", cfg_path])
    return {"attempt": n, "dir": str(d), "config": str(cfg_path), "runner_started": ok}


def extend(d: Path, new_total: int) -> dict:
    """Continue a finished attempt to `new_total` steps in the same folder. AI Toolkit resumes from the
    newest checkpoint and its optimizer state. The final file is renamed to its step first, so the
    longer run does not overwrite it."""
    jn = _name_of(d)
    folder = d / jn
    old_total = _total_steps(d)
    final = folder / f"{jn}.safetensors"
    if final.exists():
        final.rename(folder / f"{jn}_{old_total:09d}.safetensors")
    cfg_path = d / "config.json"
    job = json.loads(cfg_path.read_text(encoding="utf-8"))
    job["config"]["process"][0]["train"]["steps"] = int(new_total)
    cfg_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    n = 1
    while (d / f"job.{n}.log").exists():
        n += 1
    if (d / "job.log").exists():
        (d / "job.log").rename(d / f"job.{n}.log")  # losses() reads the earlier parts too
    aitk = config.load()["ai_toolkit"]
    ok = jobs.launch(d, config.path(aitk["dir"]),
                     [config.path(aitk["python"]), config.path(aitk["dir"]) / "run.py", cfg_path])
    return {"from_step": old_total, "to_step": int(new_total), "dir": str(d), "runner_started": ok}


def checkpoints(d: Path) -> list[dict]:
    """Saved checkpoints of one attempt, oldest first. The final file gets the last step."""
    jn = _name_of(d)
    folder = d / jn
    if not folder.exists():
        return []
    out, final = [], None
    for p in folder.glob("*.safetensors"):
        m = re.match(rf"{re.escape(jn)}_(\d+)\.safetensors$", p.name)
        if m:
            out.append({"step": int(m.group(1)), "path": str(p)})
        elif p.name == f"{jn}.safetensors":
            final = p
    out.sort(key=lambda c: c["step"])
    if final is not None:
        steps = _total_steps(d)
        if not out or out[-1]["step"] < steps:
            out.append({"step": steps, "path": str(final)})
    for c in out:
        c["id"] = f"step_{c['step']:05d}"
    return out


def _total_steps(d: Path) -> int:
    try:
        job = json.loads((d / "config.json").read_text(encoding="utf-8"))
        return int(job["config"]["process"][0]["train"]["steps"])
    except Exception:
        return 0


def losses(d: Path) -> list[tuple[int, float]]:
    """(step, loss) pairs parsed from the progress bar, one per step."""
    seen = {}
    earlier = "".join(f.read_text(encoding="utf-8", errors="replace") for f in sorted(d.glob("job.*.log")))
    for m in PROGRESS_RE.finditer(earlier + jobs.read_log(d)):  # job.0.log = before a resume
        step, loss = int(m.group(1)), float(m.group(5))
        seen[step] = loss
    return sorted(seen.items())


def progress(d: Path) -> dict:
    log = jobs.read_log(d)
    st = jobs.status(d)
    info = {"status": st.get("status"), "attempt_dir": str(d)}
    last = None
    for last in PROGRESS_RE.finditer(log):
        pass
    total = _total_steps(d)
    if last:
        step = int(last.group(1))
        rate, unit = float(last.group(3)), last.group(4)
        sec = rate if unit == "s/it" else (1 / rate if rate else 0)
        info.update(step=step, total_steps=total, sec_per_step=round(sec, 2),
                    loss=float(last.group(5)),
                    minutes_left=round((total - step) * sec / 60, 1))
        recent = [l for _, l in losses(d)[-50:]]
        if recent:
            info["avg_loss_last_50"] = round(sum(recent) / len(recent), 4)
    else:
        phase = "loading model" if "Loading" in log else "starting"
        if "Caching latents" in log:
            phase = "caching latents"
        info.update(step=0, total_steps=total, phase=phase)
    info["checkpoints"] = [c["id"] for c in checkpoints(d)]
    errors = []
    tail = log[-20000:]
    for name, rx in ERROR_PATTERNS:
        if rx.search(tail):
            errors.append(name)
    if errors and st.get("status") != "done":
        info["error_kind"] = errors[0]
        lines = [l for l in tail.splitlines() if l.strip()]
        info["error_tail"] = "\n".join(lines[-6:])[-1200:]
    age = jobs.log_age(d)
    if age is not None:
        info["log_age_seconds"] = round(age)
    return info


def wait(d: Path, timeout_s: int, on_checkpoint: bool = False, poll_s: int = 15,
         stall_s: int = 900, on_poll=None) -> dict:
    """Block until something worth waking the agent happens: finished, failed,
    stalled, the timeout, or (if asked) a new checkpoint."""
    t0 = time.time()
    start_ckpts = {c["id"] for c in checkpoints(d)}
    while True:
        if on_poll:
            on_poll()
        p = progress(d)
        new = [c for c in p["checkpoints"] if c not in start_ckpts]
        if p["status"] == "done":
            return {"event": "finished", **p}
        # an error in the log only counts once output has stopped (some tracebacks are harmless)
        if p["status"] == "failed" or (p.get("error_kind") and p.get("log_age_seconds", 0) > 90):
            # give the runner a moment to write its final status
            time.sleep(3)
            return {"event": "failed", **progress(d)}
        if new and on_checkpoint:
            return {"event": "checkpoint_saved", "new_checkpoints": new, **p}
        if p.get("log_age_seconds", 0) > stall_s:
            return {"event": "stalled", **p,
                    "note": f"No training output for {p['log_age_seconds'] // 60} minutes."}
        if time.time() - t0 > timeout_s:
            return {"event": "still_running", **p}
        time.sleep(poll_s)
