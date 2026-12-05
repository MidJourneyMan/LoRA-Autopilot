"""Clickable step badges for the run page (report.html, live and final): each finished (or current) step opens a panel that
shows what happened in it: the decisions with their reasons, plus the evidence (contact
sheets, dropped images, captions, settings, test images, the pick)."""

from pathlib import Path

from autopilot import images, inspector, report, runs

CSS = """
.steps button{display:inline-block;padding:3px 10px;margin:3px;border-radius:99px;border:1px solid #262a31;
  font:13px system-ui;color:#9a9da6;background:transparent}
.steps button.done{color:#0e0f12;background:#7fd88f;border-color:#7fd88f;cursor:pointer}
.steps button.now{color:#0e0f12;background:#7cc4ff;border-color:#7cc4ff;cursor:pointer}
.steps button.done:hover,.steps button.now:hover{filter:brightness(1.12)}
.steps button.sel{outline:2px solid #e9e7e3;outline-offset:2px}
.steps button:disabled{cursor:default;opacity:.7}
.steppanel{margin-top:14px;border:1px solid #262a31;border-radius:10px;padding:14px 18px;background:#121418}
.steppanel h3{margin:0 0 10px;font-size:17px}
.steppanel .close{float:right;cursor:pointer;color:#9a9da6;font-size:13px}
.steps span.hint{font-size:12px;color:#9a9da6;margin-left:8px;border:0;padding:0;background:none}
"""

JS = r"""
(()=>{
const KEY='openStep:'+location.pathname;
const get=()=>{try{return sessionStorage.getItem(KEY)}catch(e){return null}};
const put=v=>{try{v?sessionStorage.setItem(KEY,v):sessionStorage.removeItem(KEY)}catch(e){}};
function show(k){
  let found=false;
  document.querySelectorAll('.steppanel').forEach(p=>{const on=p.dataset.step===k;p.hidden=!on;found=found||on});
  document.querySelectorAll('.steps button[data-step]').forEach(b=>b.classList.toggle('sel',found&&b.dataset.step===k));
  put(found?k:null);
}
document.querySelectorAll('.steps button[data-step]').forEach(b=>b.addEventListener('click',()=>show(get()===b.dataset.step?null:b.dataset.step)));
document.querySelectorAll('.steppanel .close').forEach(c=>c.addEventListener('click',()=>show(null)));
show(get());
})();
"""


def _entries(log: list, steps: tuple) -> str:
    e = report._e
    rows = [en for en in log if en["step"] in steps]
    if not rows:
        return "<p class='sub'>Nothing logged for this step yet.</p>"
    out = ["<div class='log'>"]
    for en in rows:
        who = {"tool": " · tool", "user": " · you"}.get(en.get("source"), "")
        cls = "entry tool" if en.get("source") == "tool" else "entry"
        out.append(f"<div class='{cls}'><div class='t'>{e(en['time'][11:16])}{who}</div>"
                   f"<div class='d'>{e(en['decision'])}</div><div class='w'>{e(en.get('why'))}</div></div>")
    out.append("</div>")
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
        h.append("<div class='scroll'><table><tr><th>Setting</th><th>Value</th><th>Why</th></tr>")
        h += [f"<tr><td>{e(k)}</td><td><code>{e(v['value'])}</code></td><td>{e(v['why'])}</td></tr>" for k, v in rec.items()]
        h.append("</table></div>")
    h.append(_entries(log, ("settings",)))
    P["settings"] = "".join(h)

    # train
    P["train"] = _entries(log, ("train",))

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
    return "<div class='steps'>" + "".join(out) + "<span class='hint'>click a step to see what happened</span></div>"
