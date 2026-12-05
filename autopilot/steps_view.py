"""Clickable step badges for the run page (report.html, live and final): each finished (or current) step opens a panel that
shows what happened in it: the decisions with their reasons, plus the evidence (contact
sheets, dropped images, captions, settings, test images, the pick)."""

from pathlib import Path

from autopilot import images, inspector, report, runs, theme

CSS = "h2[id],h3[id]{scroll-margin-top:90px}h2.flash,h3.flash{color:var(--accent);border-bottom-color:var(--accent)}"


# each step jumps to the section of the page that shows it
TARGET = {"understand": "sec-dataset", "curate": "sec-curate", "caption": "sec-dataset", "settings": "sec-settings",
          "train": "sec-train", "evaluate": "sec-test", "decide": "sec-decide", "report": "sec-summary"}

JS = r"""
(()=>{
const T=%s;
document.querySelectorAll('.steps button[data-step]').forEach(b=>b.addEventListener('click',()=>{
  const el=document.getElementById(T[b.dataset.step])||document.getElementById('sec-dataset');if(!el)return;
  el.scrollIntoView({behavior:'smooth',block:'start'});
  document.querySelectorAll('.steps button').forEach(x=>x.classList.toggle('sel',x===b));
  el.classList.add('flash');setTimeout(()=>{el.classList.remove('flash');b.classList.remove('sel')},1400)}));
})();
""" % __import__("json").dumps(TARGET)



def _entries(log: list, steps: tuple) -> str:
    return theme.log([en for en in log if en["step"] in steps], show_step=False)


def _train_panel(run) -> str:
    """Every training attempt: status, steps, speed, checkpoints, and the loss curve."""
    from autopilot import train
    n = train.latest_attempt(run.dir)
    if not n:
        return "<p class='results-legend'>Training has not started yet.</p>"
    out = []
    for i in range(1, n + 1):
        d = train.attempt_dir(run.dir, i)
        p = train.progress(d)
        step, total = p.get("step", 0), p.get("total_steps", 0) or 0
        status = {"running": "running", "done": "finished", "failed": "failed"}.get(p.get("status"), p.get("status") or "?")
        ck = [c.replace("step_", "").lstrip("0") for c in p.get("checkpoints", [])]
        left = p.get("minutes_left")
        out.append(theme.estimates([
            (f"Attempt {i}", theme._e(status), theme._e(p.get("error_kind") or "")),
            ("Steps", f"{step} / {total}" if total else str(step), f"{100 * step / total:.0f}%" if total else ""),
            ("Speed", f"{p.get('sec_per_step')} s" if p.get("sec_per_step") else "–",
             f"about {left:.0f} min left" if left and status == "running" else "per step"),
            ("Checkpoints", str(len(ck)), theme._e(", ".join(ck)) or "none yet"),
        ]))
        ls = train.losses(d)
        if len(ls) > 5:
            out.append("<div class='card'>" + report._line_svg(
                [("loss (smoothed)", report._smooth(ls), theme.CHART["loss"])], ylabel="loss") + "</div>")
    return "".join(out)


def _rel(run, p: Path) -> str:
    return p.relative_to(run.dir).as_posix()


def panels(run: runs.Run, s: dict) -> str:
    e = report._e
    log = run.read_log()
    done = s.get("steps_done", [])
    nxt = run.next_step()
    P = {}

    # understand
    sheets = sorted(run.sheets.glob("sheet_*.jpg"))
    h = [_entries(log, ("start", "understand"))]
    if sheets:
        h.append("<h4>What the vision model looked at</h4>")
        h += [f"<img class='full' src='{_rel(run, p)}' data-zoom='{_rel(run, p)}' data-group='sheets' loading='lazy'>"
              for p in sheets]
    P["understand"] = "".join(h)

    # curate
    kept = images.list_images(run.dataset)
    drops = [en for en in log if en["step"] == "curate" and en.get("image")]
    h = [f"<p><b>{len(kept)}</b> images kept, <b>{sum(1 for d in drops if d['decision'].startswith('Dropped'))}</b> dropped, "
         f"<b>{sum(1 for d in drops if d['decision'].startswith('Cropped'))}</b> cropped.</p>"]
    if drops:
        h.append("<div class='removed'>")
        for en in drops:
            img = run.removed / (("precrop_" if en["decision"].startswith("Cropped") else "") + en["image"])
            pic = (f"<img src='{inspector.thumb_for(run.dir, img)}' data-zoom='{_rel(run, img)}' data-group='removed' "
                   f"data-cap='{e(en['why'])}' loading='lazy'>") if img.exists() else ""
            h.append(f"<div class='card'>{pic}<p><b>{e(en['decision'])}</b><br>{e(en['why'])}</p></div>")
        h.append("</div>")
    h.append(_entries([en for en in log if not en.get("image")], ("curate",)))
    P["curate"] = "".join(h)

    # caption
    h = ["<p class='sub'>Hover an image to read its caption; click to open it full size.</p>",
         inspector.gallery(run.dir, kept, group="captions"), "<h4 style='margin-top:16px'>Decisions</h4>",
         _entries(log, ("caption",))]
    P["caption"] = "".join(h)

    # settings
    rec = (s.get("settings") or {}).get("settings") or {}
    h = []
    if rec:
        h.append(theme.params(rec))
    h.append(_entries(log, ("settings",)))
    P["settings"] = "".join(h)

    # train
    P["train"] = _train_panel(run) + "<h4>Decisions</h4>" + _entries(log, ("train",))

    # test
    P["evaluate"] = _entries(log, ("evaluate",)) + (
        "<p class='sub'>The test images are in the inspector below.</p>" if (run.dir / "renders").exists() else "")

    # decide
    pk = s.get("pick")
    P["decide"] = ((f"<p><b>Picked {e(pk['checkpoint'].replace('step_', 'step '))} at strength {pk['strength']}.</b><br>"
                    f"{e(pk['why'])}</p><p class='sub'>File: <code>{e(pk['file'])}</code></p>") if pk else "") \
        + _entries(log, ("decide",))

    # report
    P["report"] = _entries(log, ("report",))

    out = []
    for st in runs.STEPS:
        if st in done or st == nxt:
            out.append(f"<div class='steppanel' data-step='{st}' hidden><span class='close'>close ✕</span>"
                       f"<h3>{report.STEP_LABELS[st]}</h3>{P.get(st, '')}</div>")
    return "".join(out)


def badges(run: runs.Run, s: dict) -> str:
    done = s.get("steps_done", [])
    nxt = run.next_step()
    out = []
    for st in runs.STEPS:
        cls = "done" if st in done else "now" if st == nxt else ""
        dis = "" if cls else " disabled"
        out.append(f"<button class='{cls}' data-step='{st}'{dis}>{report.STEP_LABELS[st]}</button>")
    return "<div class='steps'>" + "".join(out) + "<span class='hint'>click a step to jump to it</span></div>"
