"""Render checkpoints on Krea 2 Turbo, score them, and build comparison grids."""

import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from autopilot import config, evalset, images, jobs, train

BACKENDS = Path(__file__).parent / "backends"


def render_dir(run_dir: Path) -> Path:
    return run_dir / "renders"


def prompts_for(state: dict) -> list[dict]:
    lora = state["lora"]
    return evalset.build(lora["type"], lora["trigger"], state.get("extra_prompts"))


def seeds_for(state: dict) -> list[int]:
    return evalset.SEEDS_QUICK if state.get("settings", {}).get("preset") == "quick" else evalset.SEEDS_FULL


def start_render(run_dir: Path, state: dict, attempt: int, only: list[str] | None,
                 strengths: list[float]) -> dict:
    d = train.attempt_dir(run_dir, attempt)
    ckpts = train.checkpoints(d)
    if only:
        ckpts = [c for c in ckpts if c["id"] in only]
    if not ckpts:
        raise ValueError("No checkpoints to render.")
    out = render_dir(run_dir)
    job = {
        "ai_toolkit": str(config.path(config.load()["ai_toolkit"]["dir"])),
        "out_dir": str(out),
        "width": 1024, "height": 1024, "steps": 8, "guidance_scale": 1.0,
        "prompts": [{"id": p["id"], "text": p["text"], "plain": p["plain"]} for p in prompts_for(state)],
        "seeds": seeds_for(state),
        "baseline": True,
        "loras": [{"id": c["id"], "path": c["path"], "strengths": strengths} for c in ckpts],
    }
    jd = run_dir / "render_job"
    jd.mkdir(parents=True, exist_ok=True)
    (jd / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
    aitk = config.load()["ai_toolkit"]
    ok = jobs.launch(jd, config.path(aitk["dir"]),
                     [config.path(aitk["python"]), BACKENDS / "render_turbo.py", "--job", jd / "job.json"])
    total = len(job["prompts"]) * len(job["seeds"]) * (1 + len(ckpts) * len(strengths))
    return {"job_dir": str(jd), "checkpoints": [c["id"] for c in ckpts], "strengths": strengths,
            "images_planned": total, "runner_started": ok,
            "estimate_minutes": round((40 + total * 6.5) / 60)}


def render_progress(run_dir: Path) -> dict:
    jd = run_dir / "render_job"
    st = jobs.status(jd)
    try:
        job = json.loads((jd / "job.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"status": "none"}
    out = Path(job["out_dir"])
    n_prompts, n_seeds = len(job["prompts"]), len(job["seeds"])
    total = n_prompts * n_seeds * (1 + sum(len(l["strengths"]) for l in job["loras"]))
    done = len(list(out.rglob("*.png"))) if out.exists() else 0
    info = {"status": st.get("status"), "images_done": min(done, total), "images_total": total}
    log = jobs.read_log(jd)
    if st.get("status") == "failed":
        lines = [l for l in log.splitlines() if l.strip()]
        info["error_tail"] = "\n".join(lines[-8:])[-1500:]
    age = jobs.log_age(jd)
    if age is not None:
        info["log_age_seconds"] = round(age)
    return info


def score(run_dir: Path, state: dict, strength: float) -> dict:
    out = render_dir(run_dir)
    ck = sorted(p.name for p in out.iterdir() if p.is_dir() and p.name.startswith("step_")) if out.exists() else []
    if not ck:
        raise ValueError("Nothing rendered yet. Run: render")
    job = {
        "lora_type": state["lora"]["type"],
        "dataset_dir": str(run_dir / "dataset"),
        "renders_dir": str(out),
        "prompts": [{"id": p["id"], "plain": p["plain"], "kind": p["kind"]} for p in prompts_for(state)],
        "seeds": seeds_for(state),
        "strength": strength,
        "checkpoints": ck,
    }
    jp = run_dir / "score_job.json"
    jp.write_text(json.dumps(job, indent=2), encoding="utf-8")
    aitk = config.load()["ai_toolkit"]
    r = subprocess.run([str(config.path(aitk["python"])), str(BACKENDS / "score.py"), "--job", str(jp)],
                       capture_output=True, text=True, cwd=str(config.path(aitk["dir"])),
                       env=config.model_env())
    last = [l for l in r.stdout.splitlines() if l.startswith("{")]
    if r.returncode != 0 or not last:
        raise RuntimeError("Scoring failed: " + (r.stderr or r.stdout).strip()[-800:])
    return json.loads(last[-1])


def grids(run_dir: Path, state: dict, strength: float = 1.0, cell: int = 256) -> list[Path]:
    """One grid per seed: rows = baseline + checkpoints, columns = prompts."""
    out = render_dir(run_dir)
    rows = ["baseline"] + sorted(p.name for p in out.iterdir() if p.is_dir() and p.name.startswith("step_"))
    prompts = prompts_for(state)
    font = images._font(15)
    label_w, head_h = 130, 28
    paths = []
    for seed in seeds_for(state):
        g = Image.new("RGB", (label_w + cell * len(prompts), head_h + cell * len(rows)), (18, 18, 18))
        dr = ImageDraw.Draw(g)
        for j, p in enumerate(prompts):
            dr.text((label_w + j * cell + 6, 6), p["id"], fill=(235, 235, 235), font=font)
        for i, row in enumerate(rows):
            s = 1.0 if row == "baseline" else strength
            dr.text((6, head_h + i * cell + cell // 2 - 8), row.replace("step_", "step "), fill=(235, 235, 235), font=font)
            for j, p in enumerate(prompts):
                f = out / row / f"s{s:.2f}_{p['id']}_{seed}.png"
                if f.exists():
                    im = Image.open(f).convert("RGB")
                    im.thumbnail((cell - 4, cell - 4))
                    g.paste(im, (label_w + j * cell + 2, head_h + i * cell + 2))
        path = out / f"grid_seed{seed}_s{strength:.2f}.jpg"
        g.save(path, quality=88)
        paths.append(path)
    return paths


RUBRIC = """Image 1 is the training set: the look the LoRA should learn.
Image 2 shows test renders in two rows. TOP row: the base model WITHOUT the LoRA. BOTTOM row: WITH the LoRA ({ckpt}).
Each column uses the same prompt and seed in both rows. Columns labelled NO TRIGGER must look the same in both rows.
Compare the two rows column by column, then answer in exactly this format:
match: <0-10, how much the BOTTOM row looks like the training set, 0 = no change from the top row>
prompts: <0-10, how well the BOTTOM row still shows each column's subject>
artifacts: <none | some | many>
no_trigger: <same | changed>
note: <one sentence on what changed>"""


def compare_strip(run_dir: Path, state: dict, ckpt: str, strength: float = 1.0, cell: int = 300) -> Path:
    """Two rows for one checkpoint: base model on top, LoRA below, one column per prompt."""
    out = render_dir(run_dir)
    prompts = prompts_for(state)
    seed = seeds_for(state)[0]
    font = images._font(16)
    head = 30
    g = Image.new("RGB", (cell * len(prompts), head + cell * 2 + 24), (18, 18, 18))
    dr = ImageDraw.Draw(g)
    for j, p in enumerate(prompts):
        label = p["id"].replace("-notrig", "") + (" (NO TRIGGER)" if p["kind"] == "leak" else "")
        dr.text((j * cell + 6, 6), label, fill=(235, 235, 235), font=font)
        for i, (row, s) in enumerate((("baseline", 1.0), (ckpt, strength))):
            f = out / row / f"s{s:.2f}_{p['id']}_{seed}.png"
            if f.exists():
                im = Image.open(f).convert("RGB")
                im.thumbnail((cell - 4, cell - 4))
                g.paste(im, (j * cell + 2, head + i * cell + 2))
    dr.text((6, head + cell * 2 + 2), f"top: WITHOUT LoRA    bottom: WITH LoRA {ckpt} at strength {strength}",
            fill=(160, 200, 255), font=font)
    path = out / f"compare_{ckpt}_s{strength:.2f}.jpg"
    g.save(path, quality=90)
    return path


def judge(run_dir: Path, state: dict, sheets: list[Path], strength: float = 1.0,
          extra_question: str = "", skip: set | None = None, deadline: float | None = None) -> list[dict]:
    """Ask the vision model to rate each checkpoint against the base model, one at a time.
    `skip` = checkpoints already rated; stops (after at least one) once `deadline` passes."""
    import time as _t
    from autopilot import vision
    out = render_dir(run_dir)
    ckpts = sorted(p.name for p in out.iterdir() if p.is_dir() and p.name.startswith("step_"))
    results = []
    for ck in ckpts:
        if skip and ck in skip:
            continue
        if deadline and results and _t.time() > deadline:
            break
        if not any((out / ck).glob(f"s{strength:.2f}_*.png")):
            continue
        strip = compare_strip(run_dir, state, ck, strength)
        q = RUBRIC.format(ckpt=ck) + (f"\nAlso answer briefly: {extra_question}" if extra_question else "")
        ans = vision.ask([sheets[0], strip], q, max_tokens=220, max_side=2400)
        row = {"checkpoint": ck, "raw": ans}
        for key in ("match", "prompts", "artifacts", "no_trigger", "note"):
            m = __import__("re").search(rf"{key}:\s*(.+)", ans, flags=__import__("re").I)
            if m:
                v = m.group(1).strip()
                if key in ("match", "prompts"):
                    num = __import__("re").match(r"\d+", v)
                    v = int(num.group()) if num else v
                row[key] = v
        results.append(row)
    return results
