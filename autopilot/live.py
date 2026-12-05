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

CSS = report.CSS + """
.bar{height:14px;background:#262a31;border-radius:99px;overflow:hidden;margin:10px 0}
.bar>div{height:100%;background:linear-gradient(90deg,#7cc4ff,#7fd88f)}
.big{font-size:40px;font-weight:600;margin:4px 0}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}
.steps span{display:inline-block;padding:3px 10px;margin:3px;border-radius:99px;border:1px solid #262a31;font-size:13px;color:#9a9da6}
.steps span.done{color:#0e0f12;background:#7fd88f;border-color:#7fd88f}
.steps span.now{color:#0e0f12;background:#7cc4ff;border-color:#7cc4ff}
""" + steps_view.CSS + theme.CSS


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

    H = [f"<title>LIVE · {e(s['lora'].get('name') or run.id)}</title>{theme.favicon()}<style>{CSS}</style><main>",
         theme.header(f"<span style='color:var(--acc)'>●</span> live · updated {datetime.now():%H:%M:%S}"
                      f"{' · refreshes every 15 s' if refresh else ''}"),
         f"<h1>{e(s['lora'].get('name') or 'New LoRA')}</h1>"]
    H.append(steps_view.badges(run, s))
    H.append(steps_view.panels(run, s))

    # current job
    js = jobs.status(Path(active["dir"])) if active else {}
    if active and js.get("status") in ("done", "failed"):
        ended = datetime.fromtimestamp(js.get("ended", time.time())).strftime("%H:%M")
        what = "Training" if active["kind"] == "train" else "Test renders"
        if js["status"] == "done":
            H.append(f"<h2>{what} finished at {ended}</h2><div class='card'>Waiting for the agent to take the next step. "
                     "If the agent stays silent for 15 minutes, the guardian finishes the run on its own."
                     f"<div class='sub'>{e(_gpu())}</div></div>")
        else:
            H.append(f"<h2 style='color:var(--err)'>{what} failed at {ended}</h2><div class='card'>The agent will read the error "
                     "and retry. If the agent stays silent for 15 minutes, the guardian retries on its own.</div>")
        if active["kind"] == "train":
            ls = train.losses(Path(active["dir"]))
            if len(ls) > 5:
                H.append("<div class='card' style='margin-top:14px'>" +
                         report._line_svg([("loss (smoothed)", report._smooth(ls), theme.CHART["loss"])], ylabel="loss") + "</div>")
    elif active and active["kind"] == "train":
        p = train.progress(Path(active["dir"]))
        step, total = p.get("step", 0), p.get("total_steps", 0) or 1
        pct = 100 * step / total
        left = p.get("minutes_left")
        eta = (datetime.now() + timedelta(minutes=left)).strftime("%H:%M") if left else "…"
        phase = p.get("phase", "training")
        H.append("<h2>Training</h2><div class='card'>")
        H.append(f"<div class='big'>{pct:.0f}%</div><div class='bar'><div style='width:{pct:.1f}%'></div></div>")
        if step:
            H.append(f"<div>Step <b>{step}</b> of {total} · {p.get('sec_per_step')} s per step · "
                     f"about <b>{left:.0f} min</b> left · done around <b>{eta}</b></div>")
        else:
            H.append(f"<div>Getting ready: {e(phase)}…</div>")
        ck = p.get("checkpoints", [])
        H.append(f"<div class='sub'>Checkpoints saved: {e(', '.join(c.replace('step_', '') for c in ck) or 'none yet')}</div>")
        if p.get("error_kind"):
            H.append(f"<p style='color:var(--err)'>Problem seen: {e(p['error_kind'])}</p>")
        H.append(f"<div class='sub'>{e(_gpu())}</div></div>")
        ls = train.losses(Path(active["dir"]))
        if len(ls) > 5:
            H.append("<div class='card' style='margin-top:14px'>" +
                     report._line_svg([("loss (smoothed)", report._smooth(ls), theme.CHART["loss"])], ylabel="loss") + "</div>")
    elif active and active["kind"] == "render":
        from autopilot import evaluate
        p = evaluate.render_progress(run.dir)
        pct = 100 * p.get("images_done", 0) / max(1, p.get("images_total", 1))
        H.append("<h2>Testing checkpoints on Krea 2 Turbo</h2><div class='card'>")
        H.append(f"<div class='big'>{pct:.0f}%</div><div class='bar'><div style='width:{pct:.1f}%'></div></div>")
        H.append(f"<div>{p.get('images_done', 0)} of {p.get('images_total', 0)} test images rendered</div>")
        H.append(f"<div class='sub'>{e(_gpu())}</div></div>")
    elif nxt is None:
        H.append("<h2>Finished</h2><div class='card'>Building the full report: this page turns into it in a moment.</div>")
    else:
        H.append(f"<h2>Now</h2><div class='card'>{e(runs.NEXT_HINT.get(nxt, ''))}<div class='sub'>{e(_gpu())}</div></div>")

    # test images so far: the full inspector
    if (run.dir / "renders").exists():
        H.append(inspector.section(run.dir, s, "Test images so far" if nxt in ("evaluate", "train") else "Inspect the results"))

    # latest decisions
    log = run.read_log()[-8:]
    H.append("<h2>Latest decisions</h2><div class='log'>")
    for en in reversed(log):
        cls = "entry tool" if en.get("source") == "tool" else "entry"
        H.append(f"<div class='{cls}'><div class='t'><span class='tag'>{e(report.STEP_LABELS.get(en['step'], en['step']))}</span>"
                 f"{e(en['time'][11:16])}</div><div class='d'>{e(en['decision'])}</div><div class='w'>{e(en.get('why'))}</div></div>")
    H.append("</div></main>")
    H.append(f"<script>{inspector.LIGHTBOX_JS}</script><script>{steps_view.JS}</script>{reload_js}")

    out = page(run)
    tmp = run.dir / "report.html.tmp"
    tmp.write_text("<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                   + "\n".join(H), encoding="utf-8")
    tmp.replace(out)
    return out


def safe_write(run) -> None:
    """Never let the progress page break a real command."""
    try:
        write(run)
    except Exception:
        pass
