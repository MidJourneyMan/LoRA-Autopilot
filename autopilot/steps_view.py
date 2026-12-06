"""The run page shows one view at a time: Overview, then one tab per step (Understand, Curate,
Caption, Settings, Train, Test, Decide, Report), each with its evidence and its decisions.
The open tab is remembered, so it stays open when the live page refreshes."""

from pathlib import Path

from autopilot import evaluate, images, inspector, runs, theme

CSS = """
.tab-view[hidden]{display:none}
.files code.path{display:block;user-select:all;cursor:text;padding:6px 8px;word-break:break-all}
.files a{color:inherit;text-decoration:underline}
table.trig td.strip img{height:96px;width:96px;object-fit:cover;margin-right:4px;cursor:zoom-in}
.tab-view>h2:first-child{margin-top:1.4rem}
.tab-view .state{font-family:var(--mono);font-size:10px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--mid)}
.tab-view .state.now{color:var(--accent)}
"""

JS = r"""
(()=>{
const KEY='tab:'+location.pathname;
const get=()=>{try{return sessionStorage.getItem(KEY)}catch(e){return null}};
const put=v=>{try{sessionStorage.setItem(KEY,v)}catch(e){}};
const btns=[...document.querySelectorAll('.steps button[data-tab]')];
const nav=document.querySelector('.steps');
const NOWKEY='now:'+location.pathname, now=nav&&nav.dataset.now;
let last=null;try{last=sessionStorage.getItem(NOWKEY)}catch(e){}
function show(k){
  if(!document.querySelector('.tab-view[data-tab="'+k+'"]'))k='overview';
  document.querySelectorAll('.tab-view').forEach(v=>v.hidden=v.dataset.tab!==k);
  btns.forEach(b=>b.classList.toggle('sel',b.dataset.tab===k));put(k);
}
btns.forEach(b=>b.addEventListener('click',()=>{show(b.dataset.tab);scrollTo({top:0})}));
// follow the run: when it reaches a new step, open that step's tab once; a tab the viewer
// picks stays open until the next step starts
if(now&&now!==last){show(now);try{sessionStorage.setItem(NOWKEY,now)}catch(e){}}
else show(get()||now||'overview');
})();
"""


def _e(x):
    return theme._e(x)


def _later(text: str) -> str:
    return f"<p class='results-legend'>{_e(text)}</p>"


def _decisions(log: list, steps: tuple) -> str:
    rows = [en for en in log if en["step"] in steps]
    return ("<h3>Decisions</h3>" + theme.log(rows, show_step=False)) if rows else ""


def _rel(run, p: Path) -> str:
    return p.relative_to(run.dir).as_posix()


def badges(run: runs.Run, s: dict, now: str | None = None) -> str:
    """The tab row: Overview, then the steps (ticked when done, dot on the one running).
    `now` = the tab the page should follow to (the current step while live, Overview at the end)."""
    done = s.get("steps_done", [])
    nxt = run.next_step()
    out = ["<button class='overview' data-tab='overview'>Overview</button>"]
    for st in runs.STEPS:
        cls = "done" if st in done else "now" if st == nxt else "later"
        out.append(f"<button class='{cls}' data-tab='{st}'>{theme.STEP_LABELS[st]}</button>")
    return (f"<nav class='steps' data-now='{now}'>" if now else "<nav class='steps'>") + "".join(out) + "</nav>"


# ------------------------------------------------------------------ evidence per step

def _understand(run, s, log):
    h = [f"<p class='sub'>From <code>{_e(s.get('source'))}</code> (left untouched; the agent worked on a copy).</p>",
         _trigger_test(run, s)]
    sheets = sorted(run.sheets.glob("sheet_*.jpg"))
    if sheets:
        h.append("<details><summary>Contact sheets (what the vision model looked at)</summary>")
        h += [f"<div class='scroll'><img class='full' src='{_rel(run, p)}' data-zoom='{_rel(run, p)}' "
              f"data-group='sheets' loading='lazy'></div>" for p in sheets]
        h.append("</details>")
    return "".join(h)


def _trigger_test(run, s):
    t = s.get("trigger_test")
    if not t:
        return ""
    def strip(paths, cap):
        return "".join(f"<img src='{inspector.thumb_for(run.dir, Path(p))}' data-zoom='{_rel(run, Path(p))}' "
                       f"data-group='trig' data-cap='{_e(cap)}' loading='lazy'>" for p in paths if Path(p).exists())
    rows = [f"<tr><td><b>{_e(t['reference'])}</b> (plain reference)</td><td>–</td><td class='strip'>"
            f"{strip(t['reference_images'], t['reference'])}</td></tr>"]
    for x in t["scores"]:
        mark = " ✓ chosen" if x["word"] == t["chosen"] else ""
        rows.append(f"<tr{' class=pick' if mark else ''}><td><code>{_e(x['word'])}</code>{mark}</td>"
                    f"<td>{x['similarity']:.2f}</td><td class='strip'>{strip(x['images'], x['word'])}</td></tr>")
    return ("<h3>Trigger word test</h3><p class='sub'>Made-up words still mean something to the model. Each candidate "
            "was drawn by the base model (no LoRA) in the same prompts as a plain reference; the word whose images "
            "look most like the reference carries the least meaning, so the LoRA starts from a clean word. "
            "Similarity: 1.00 = identical to the reference.</p><div class='scroll'><table class='trig'>"
            "<tr><th>Word</th><th>Similarity</th><th>What the base model draws</th></tr>" + "".join(rows)
            + "</table></div>")


def _curate(run, s, log):
    kept = images.list_images(run.dataset)
    drops = [en for en in log if en["step"] == "curate" and en.get("image")]
    nd = sum(1 for d in drops if d["decision"].startswith("Dropped"))
    nc = sum(1 for d in drops if d["decision"].startswith("Cropped"))
    h = [theme.estimates([("Kept", str(len(kept)), "images"), ("Dropped", str(nd), "moved aside, never deleted"),
                          ("Cropped", str(nc), "edges removed")])]
    if drops:
        h.append("<div class='removed'>")
        for en in drops:
            img = run.removed / (("precrop_" if en["decision"].startswith("Cropped") else "") + en["image"])
            pic = (f"<img src='{inspector.thumb_for(run.dir, img)}' data-zoom='{_rel(run, img)}' data-group='removed' "
                   f"data-cap='{_e(en['why'])}' loading='lazy'>") if img.exists() else ""
            h.append(f"<div class='card'>{pic}<p><b>{_e(en['decision'])}</b><br>{_e(en['why'])}</p></div>")
        h.append("</div>")
    return "".join(h)


def _caption(run, s, log):
    return ("<p class='sub'>The training images. Hover one to read its caption; click to open it full size.</p>"
            + inspector.gallery(run.dir, images.list_images(run.dataset), group="captions"))


def _settings(run, s, log):
    rec = (s.get("settings") or {}).get("settings") or {}
    return theme.params(rec) if rec else ""


def _train(run, s, log):
    from autopilot import report, train
    n = train.latest_attempt(run.dir)
    if not n:
        return ""
    out = []
    for i in range(1, n + 1):
        d = train.attempt_dir(run.dir, i)
        p = train.progress(d)
        step, total = p.get("step", 0), p.get("total_steps", 0) or 0
        status = {"running": "running", "done": "finished", "failed": "failed"}.get(p.get("status"), p.get("status") or "?")
        ck = [c.replace("step_", "").lstrip("0") for c in p.get("checkpoints", [])]
        left = p.get("minutes_left")
        out.append(theme.estimates([
            (f"Attempt {i}", _e(status), _e(p.get("error_kind") or "")),
            ("Steps", f"{step} / {total}" if total else str(step), f"{100 * step / total:.0f}%" if total else ""),
            ("Speed", f"{p.get('sec_per_step')} s" if p.get("sec_per_step") else "–",
             f"about {left:.0f} min left" if left and status == "running" else "per step"),
            ("Checkpoints", str(len(ck)), _e(", ".join(ck)) or "none yet"),
        ]))
        ls = train.losses(d)
        if len(ls) > 5:
            out.append("<div class='card'>" + report._line_svg(
                [("loss (smoothed)", report._smooth(ls), theme.CHART["loss"])], ylabel="loss") + "</div>")
    return "".join(out)


def _test(run, s, log):
    from autopilot import report
    pick = s.get("pick") or {}
    scores = (s.get("scores") or {}).get(f"{pick.get('strength', 1.0):.2f}") or \
        next(iter((s.get("scores") or {}).values()), None)
    h = []
    if scores and scores.get("checkpoints"):
        h.append("<h3>How every checkpoint scored</h3>")
        h.append(f"<p class='sub'>Measured with {_e(scores.get('metric'))} against the training images, relative to the "
                 "base model. Likeness up is the LoRA working; prompt-following down means it starts to override prompts; "
                 "leak up means the look appears even without the trigger word.</p>")
        rows = scores["checkpoints"]
        chart = report._line_svg([
            ("likeness", [(int(r["id"][5:]), r.get("likeness_gain", 0)) for r in rows], theme.CHART["likeness"]),
            ("prompt-following", [(int(r["id"][5:]), r.get("adherence_change", 0)) for r in rows], theme.CHART["prompts"]),
            ("leak", [(int(r["id"][5:]), r.get("leak_gain", 0)) for r in rows], theme.CHART["leak"]),
        ], ylabel="change vs base model")
        h.append(f"<div class='card'>{chart}</div><div class='scroll'><table><tr><th>Checkpoint</th><th>Likeness gain</th>"
                 "<th>Prompt-following</th><th>Leak</th><th>Balance score</th></tr>")
        for r in rows:
            cls = " class='pick'" if r["id"] == pick.get("checkpoint") else ""
            h.append(f"<tr{cls}><td>step {int(r['id'][5:])}{' ✓' if cls else ''}</td>"
                     f"<td>{r.get('likeness_gain', 0):+.3f}</td><td>{r.get('adherence_change', 0):+.3f}</td>"
                     f"<td>{r.get('leak_gain', 0):+.3f}</td><td>{r.get('score', 0):+.3f}</td></tr>")
        h.append("</table></div>")
    insp = inspector.section(run.dir, s, "Inspect the test images")
    if insp:
        h.append(insp)
    return "".join(h)


def _decide(run, s, log, group='ba'):
    pick = s.get("pick")
    rd = evaluate.render_dir(run.dir)
    if not pick:
        return ""
    h = ([] if group != "ba" else [theme.estimates([("Picked", f"step {int(pick['checkpoint'][5:])}", f"strength {pick['strength']}")])])         + [f"<p><b>Why step {int(pick['checkpoint'][5:])}:</b> {_e(pick.get('why'))}</p>"]
    if rd.exists():
        h.append("<h3>Before and after</h3><p class='sub'>Left: Krea 2 Turbo without the LoRA. Right: with the picked "
                 "checkpoint. Same prompt, same seed. Prompts marked “no trigger” should look the same on both sides.</p>"
                 "<div class='cmp'>")
        seed = evaluate.seeds_for(s)[0]
        for p in evaluate.prompts_for(s):
            b = rd / "baseline" / f"s1.00_{p['id']}_{seed}.png"
            a = rd / pick["checkpoint"] / f"s{pick['strength']:.2f}_{p['id']}_{seed}.png"
            if b.exists() and a.exists():
                label = p["text"] + (" (no trigger)" if p["kind"] == "leak" else "")
                cb, ca = _e(f"Base model — {label}"), _e(f"{pick['checkpoint']} — {label}")
                h.append(f"<figure><div class='pair'><img src='{inspector.thumb_for(run.dir, b)}' data-zoom='{_rel(run, b)}' "
                         f"data-group='{group}' data-cap='{cb}' loading='lazy'><img src='{inspector.thumb_for(run.dir, a)}' "
                         f"data-zoom='{_rel(run, a)}' data-group='{group}' data-cap='{ca}' loading='lazy'></div>"
                         f"<figcaption>{_e(label)}</figcaption></figure>")
        h.append("</div>")
    return "".join(h)


def _report(run, s, log):
    """The last tab, where a finished page opens: the result itself, then where the files are."""
    pick = s.get("pick")
    if not pick:
        return ""
    summary = f"<div class='card summary'>{_e(s['summary'])}</div>" if s.get("summary") else ""
    return summary + _files(run, s, pick) + _decide(run, s, log, group="ba-report")


def _files(run, s, pick) -> str:
    """Where the LoRA is: links that work from the page (it sits in the run folder) and the full path."""
    f = Path(pick["file"])
    if not f.exists():
        return ""
    rel, folder = _rel(run, f), _rel(run, f.parent) + "/"
    card = f.parent / "MODEL_CARD.md"
    mb = f.stat().st_size / 1e6
    trig, strength = s["lora"].get("trigger", ""), pick.get("strength", 1.0)
    return (f"<div class='card files'><h3>Your LoRA</h3>"
            f"<p><a href='{_e(rel)}' download><b>{_e(f.name)}</b></a> <span class='sub'>({mb:.0f} MB, "
            f"{_e(pick['checkpoint'])})</span> · <a href='{_e(folder)}'>open the folder</a>"
            + (f" · <a href='{_e(_rel(run, card))}'>model card</a>" if card.exists() else "") + "</p>"
            f"<p class='sub'>Full path (click to select):</p><code class='path'>{_e(str(f))}</code>"
            f"<p>Use it on <b>Krea 2 Turbo</b> at strength <b>{strength:g}</b> and start the prompt with "
            f"<code>{_e(trig)}</code>.</p></div>")


EVIDENCE = {"understand": (_understand, ("start", "understand")), "curate": (_curate, ("curate",)),
            "caption": (_caption, ("caption",)), "settings": (_settings, ("settings",)),
            "train": (_train, ("train",)), "evaluate": (_test, ("evaluate",)),
            "decide": (_decide, ("decide",)), "report": (_report, ("report",))}

LATER = {"understand": "The agent looks at the whole set and decides the type, trigger word and name.",
         "curate": "The agent drops or crops images that would hurt training, with a reason for each.",
         "caption": "Every image gets a caption from the local vision model; the agent checks and fixes them.",
         "settings": "Training settings, each with the reason it was chosen.",
         "train": "Training progress, every checkpoint and the loss curve.",
         "evaluate": "Every checkpoint rendered on Krea 2 Turbo next to the base model, measured and rated, with zoom.",
         "decide": "The checkpoint the agent picks, why, and before/after images.",
         "report": "The finished LoRA file and its model card."}


def views(run: runs.Run, s: dict, overview_html: str) -> str:
    """Every tab's content; the JS shows one at a time."""
    log = run.read_log()
    done = s.get("steps_done", [])
    nxt = run.next_step()
    out = [f"<section class='tab-view' data-tab='overview'>{overview_html}</section>"]
    for i, st in enumerate(runs.STEPS, 1):
        state = "done" if st in done else "now" if st == nxt else "later"
        label = {"done": "✓ done", "now": "● in progress", "later": "not started yet"}[state]
        fn, steps = EVIDENCE[st]
        body = fn(run, s, log) + _decisions(log, steps) if state != "later" else ""
        if not body.strip():
            body = _later(LATER[st])
        if st == "report":
            body += ("<h3>Every decision, in order</h3>" + theme.log(log)) if log else ""
        out.append(f"<section class='tab-view' data-tab='{st}' hidden><h2>{i:02d} · {theme.STEP_LABELS[st]} "
                   f"<span class='state {state}'>· {label}</span></h2>{body}</section>")
    return "".join(out)
