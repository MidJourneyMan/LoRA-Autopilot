"""The run page (report.html) while a run is going.

One file and one layout for the whole run: report.build() makes the page, with the same
sections in the same order from start to finish. While the run is going it adds the
"Now" card from this module (what is running, progress, GPU) and reloads itself every
15 s; sections that have no data yet say when they will fill in. When the report step
is done, the same builder writes the final version and this module stops touching it.

Rewritten every time `wait` polls, by `status` / `train-status`, by the job runner and by
the guardian, so the user can watch an overnight run in a browser tab.
"""

import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

from autopilot import jobs, runs, theme, train

_e = theme._e

# reload every 15 s, but never while the user is zooming or has an image open full screen
RELOAD_JS = ("<script>setInterval(()=>{const b=document.body.dataset;"
             "if(!b.busy&&!b.hover&&!document.querySelector('#insp:hover'))location.reload()},15000)</script>")


def gpu() -> str:
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        u, used, tot, t = [x.strip() for x in q.stdout.strip().split(",")]
        return f"GPU {u}% · {int(used) / 1024:.0f} of {int(tot) / 1024:.0f} GB · {t}°C"
    except Exception:
        return ""


def page(run) -> Path:
    return run.dir / "report.html"


def now_card(run: runs.Run, s: dict) -> str:
    """What is happening right now: the only section that exists only while the run is going."""
    nxt = run.next_step()
    active = s.get("active_job")
    g = f"<div class='results-summary'>{_e(gpu())}</div>"
    H = ["<h2>Now</h2>"]
    js = jobs.status(Path(active["dir"])) if active else {}
    if s.get("queued") and not active:
        from autopilot import queue
        lines = queue.describe(exclude=run.id)
        held = s["queued"].get("held")
        H.append("<div class='card'><b>Waiting in the training queue.</b> "
                 + ("More folders are still being prepared; training starts once they are ready. " if held else
                    "Training starts on its own when the GPU is free. ")
                 + ("<br>" + "<br>".join(_e(x) for x in lines) if lines else "") + "</div>")
        return "".join(H) + g
    if active and js.get("status") in ("done", "failed"):
        ended = datetime.fromtimestamp(js.get("ended", time.time())).strftime("%H:%M")
        what = "Training" if active["kind"] == "train" else "Test renders"
        if js["status"] == "done":
            H.append(f"<div class='card'><b>{what} finished at {ended}.</b> Waiting for the agent to take the next step. "
                     "If the agent stays silent for 15 minutes, the guardian finishes the run on its own.</div>")
        else:
            H.append(f"<div class='card' style='border-left:2px solid var(--err)'><b>{what} failed at {ended}.</b> "
                     "The agent will read the error and retry. If the agent stays silent for 15 minutes, "
                     "the guardian retries on its own.</div>")
    elif active and active["kind"] == "train":
        p = train.progress(Path(active["dir"]))
        step, total = p.get("step", 0), p.get("total_steps", 0) or 1
        pct = 100 * step / total
        left = p.get("minutes_left")
        eta = (datetime.now() + timedelta(minutes=left)).strftime("%H:%M") if left else "…"
        ck = [c.replace("step_", "").lstrip("0") for c in p.get("checkpoints", [])]
        if step:
            H.append(theme.estimates([
                ("Training", f"{pct:.0f}%", f"step {step} of {total}"),
                ("Time left", f"{left:.0f} min" if left else "…", f"done around {eta}"),
                ("Speed", f"{p.get('sec_per_step')} s", "per step"),
                ("Checkpoints", str(len(ck)), _e(", ".join(ck[-4:])) or "none yet"),
            ]))
        else:
            H.append(f"<div class='card'>Training is getting ready: {_e(p.get('phase', 'loading the model'))}…</div>")
        H.append(f"<div class='bar'><div style='width:{pct:.1f}%'></div></div>")
        if p.get("error_kind"):
            H.append(f"<div class='card' style='border-left:2px solid var(--err)'>Problem seen: {_e(p['error_kind'])}</div>")
    elif active and active["kind"] == "render":
        from autopilot import evaluate
        p = evaluate.render_progress(run.dir)
        n, tot = p.get("images_done", 0), max(1, p.get("images_total", 1))
        H.append(theme.estimates([("Testing on Krea 2 Turbo", f"{100 * n / tot:.0f}%", f"{n} of {tot} test images")]))
        H.append(f"<div class='bar'><div style='width:{100 * n / tot:.1f}%'></div></div>")
    elif nxt is None:
        H.append("<div class='card'>Building the final report: this page turns into it in a moment.</div>")
    else:
        H.append(f"<div class='card'><b>{_e(theme.STEP_LABELS.get(nxt, nxt))}:</b> {_e(runs.NEXT_HINT.get(nxt, ''))}</div>")
    last = run.read_log()[-1:] or []
    if last:
        H.append("<div style='margin-top:.6rem'>" + theme.log(last) + "</div>")
    H.append(g)
    return "".join(H)


def write(run: runs.Run, job: dict | None = None) -> Path:
    if "report" in run.state().get("steps_done", []):
        return page(run)  # the final report lives in this file now; never overwrite it
    from autopilot import report
    return report.build(run, live=True)


def safe_write(run) -> None:
    """Never let the progress page break a real command."""
    try:
        write(run)
    except Exception:
        pass
