"""report.html while a run is going: live progress that refreshes itself.

One file for the whole run: this module writes report.html until the report step is done,
then report.build() turns the same file into the full report.

Rewritten every time `wait` polls (every ~15 s) and by `status` / `train-status`,
so the user can watch an overnight run in a browser tab.
"""

import html
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

from autopilot import inspector, jobs, report, runs, steps_view, theme, train

CSS = report.CSS


def _gpu() -> str:
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        u, used, tot, t = [x.strip() for x in q.stdout.strip().split(",")]
        return f"GPU {u}% · {int(used) / 1024:.0f} of {int(tot) / 1024:.0f} GB · {t}°C"
    except Exception:
        return ""


def page(run) -> Path:
    return run.dir / "report.html"


def write(run: runs.Run, job: dict | None = None) -> Path:
    s = run.state()
    if "report" in s.get("steps_done", []):
        return page(run)  # the final report lives in this file now; never overwrite it
    e = report._e
    done = s.get("steps_done", [])
    nxt = run.next_step()
    active = s.get("active_job")
    refresh = nxt is not None
    # reload every 15 s, but never while the user is zooming or has an image open full screen
    reload_js = ("<script>setInterval(()=>{const b=document.body.dataset;"
                 "if(!b.busy&&!b.hover&&!document.querySelector('#insp:hover'))location.reload()},15000)</script>"
                 if refresh else "")

    name = s["lora"].get("name") or "New LoRA"
    lora = s["lora"]
    sub = " · ".join(x for x in (f"{e(lora['type'])} LoRA" if lora.get("type") else "",
                                f"trigger <code>{e(lora['trigger'])}</code>" if lora.get("trigger") else "",
                                f"run {e(run.id)}") if x)
    H = [theme.head(f"LIVE · {name}"), f"<style>{CSS}</style>",
         theme.header(f"<span class='live'>●</span> Live · updated {datetime.now():%H:%M:%S}"
                      f"{' · refreshes every 15 s' if refresh else ''}"),
         "<main>", theme.title(name, sub), steps_view.badges(run, s), steps_view.panels(run, s)]
    loss_card = lambda d: ("<div class='card' style='margin-top:.75rem'>" + report._line_svg(
        [("loss (smoothed)", report._smooth(ls), theme.CHART["loss"])], ylabel="loss") + "</div>"
        if len(ls := train.losses(d)) > 5 else "")
    gpu = _gpu()

    # current job
    js = jobs.status(Path(active["dir"])) if active else {}
    if active and js.get("status") in ("done", "failed"):
        ended = datetime.fromtimestamp(js.get("ended", time.time())).strftime("%H:%M")
        what = "Training" if active["kind"] == "train" else "Test renders"
        if js["status"] == "done":
            H.append(f"<h2>{what} finished at {ended}</h2><div class='card'>Waiting for the agent to take the next step. "
                     "If the agent stays silent for 15 minutes, the guardian finishes the run on its own.</div>")
        else:
            H.append(f"<h2>{what} failed at {ended}</h2><div class='card' style='border-left:2px solid var(--err)'>"
                     "The agent will read the error and retry. If the agent stays silent for 15 minutes, "
                     "the guardian retries on its own.</div>")
        if active["kind"] == "train":
            H.append(loss_card(Path(active["dir"])))
    elif active and active["kind"] == "train":
        p = train.progress(Path(active["dir"]))
        step, total = p.get("step", 0), p.get("total_steps", 0) or 1
        pct = 100 * step / total
        left = p.get("minutes_left")
        eta = (datetime.now() + timedelta(minutes=left)).strftime("%H:%M") if left else "…"
        ck = [c.replace("step_", "").lstrip("0") for c in p.get("checkpoints", [])]
        H.append("<h2>Training</h2>")
        if step:
            H.append(theme.estimates([
                ("Progress", f"{pct:.0f}%", f"step {step} of {total}"),
                ("Time left", f"{left:.0f} min" if left else "…", f"done around {eta}"),
                ("Speed", f"{p.get('sec_per_step')} s", "per step"),
                ("Checkpoints", str(len(ck)), e(", ".join(ck[-4:])) or "none yet"),
            ]))
        else:
            H.append(f"<div class='card'>Getting ready: {e(p.get('phase', 'loading the model'))}…</div>")
        H.append(f"<div class='bar'><div style='width:{pct:.1f}%'></div></div>")
        H.append(f"<div class='results-summary'>{e(gpu)}</div>")
        if p.get("error_kind"):
            H.append(f"<div class='card' style='border-left:2px solid var(--err)'>Problem seen: {e(p['error_kind'])}</div>")
        H.append(loss_card(Path(active["dir"])))
    elif active and active["kind"] == "render":
        from autopilot import evaluate
        p = evaluate.render_progress(run.dir)
        n, tot = p.get("images_done", 0), max(1, p.get("images_total", 1))
        H.append("<h2>Testing checkpoints on Krea 2 Turbo</h2>")
        H.append(theme.estimates([("Progress", f"{100 * n / tot:.0f}%", f"{n} of {tot} test images")]))
        H.append(f"<div class='bar'><div style='width:{100 * n / tot:.1f}%'></div></div>")
        H.append(f"<div class='results-summary'>{e(gpu)}</div>")
    elif nxt is None:
        H.append("<h2>Finished</h2><div class='card'>Building the full report: this page turns into it in a moment.</div>")
    else:
        H.append(f"<h2>Now</h2><div class='card'>{e(runs.NEXT_HINT.get(nxt, ''))}</div>"
                 f"<div class='results-summary' style='margin-top:.5rem'>{e(gpu)}</div>")

    # test images so far: the full inspector
    if (run.dir / "renders").exists():
        H.append(inspector.section(run.dir, s, "Test images so far" if nxt in ("evaluate", "train") else "Inspect the results"))

    H.append("<h2>Latest decisions</h2>" + theme.log(list(reversed(run.read_log()[-8:]))))
    H.append("</main>" + theme.footer())
    H.append(f"<script>{inspector.LIGHTBOX_JS}</script><script>{steps_view.JS}</script>{reload_js}")

    out = page(run)
    tmp = run.dir / "report.html.tmp"
    tmp.write_text("\n".join(H), encoding="utf-8")
    tmp.replace(out)
    return out


def safe_write(run) -> None:
    """Never let the progress page break a real command."""
    try:
        write(run)
    except Exception:
        pass
