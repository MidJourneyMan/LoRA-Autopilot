"""The run page is the steps in order: Understand, Curate, Caption, Settings, Train, Test,
Decide, Report. Each step is one section with its evidence and its decisions. The step
buttons at the top jump to their section, and light up for the section in view."""

from pathlib import Path

from autopilot import evaluate, images, inspector, runs, theme

CSS = """
.step-sec{scroll-margin-top:90px}
.step-sec>h2{display:flex;align-items:baseline;gap:.6rem}
.step-sec>h2 .num{color:var(--mid)}
.step-sec>h2 .state{margin-left:auto;font-size:10px;letter-spacing:.1em}
.step-sec>h2 .state.now{color:var(--accent)}
.step-sec.flash>h2{color:var(--accent);border-bottom-color:var(--accent)}
"""

JS = r"""
(()=>{
const btns=[...document.querySelectorAll('.steps button[data-step]')];
const secs=btns.map(b=>document.getElementById('step-'+b.dataset.step)).filter(Boolean);
function mark(k){btns.forEach(b=>b.classList.toggle('sel',b.dataset.step===k))}
btns.forEach(b=>b.addEventListener('click',()=>{const s=document.getElementById('step-'+b.dataset.step);if(!s)return;
  s.scrollIntoView({behavior:'smooth',block:'start'});mark(b.dataset.step);
  s.classList.add('flash');setTimeout(()=>s.classList.remove('flash'),1200)}));
if('IntersectionObserver' in window){const seen=new Map();
  const io=new IntersectionObserver(es=>{es.forEach(e=>seen.set(e.target.id,e.isIntersecting?e.boundingClientRect.top:null));
    if(window.scrollY<150){mark(null);return}
    const vis=[...seen].filter(([,t])=>t!==null).sort((a,b)=>Math.abs(a[1])-Math.abs(b[1]));
    if(vis.length)mark(vis[0][0].slice(5));else if(window.scrollY<200)mark(null)},{rootMargin:'-80px 0px -55% 0px'});
  secs.forEach(s=>io.observe(s))}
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


def badges(run: runs.Run, s: dict) -> str:
    done = s.get("steps_done", [])
    nxt = run.next_step()
    out = []
    for st in runs.STEPS:
        cls = "done" if st in done else "now" if st == nxt else "later"
        out.append(f"<button class='{cls}' data-step='{st}'>{theme.STEP_LABELS[st]}</button>")
    return "<nav class='steps'>" + "".join(out) + "<span class='hint'>click a step to jump to it</span></nav>"


# ------------------------------------------------------------------ evidence per step

def _understand(run, s, log):
    h = [f"<p class='sub'>From <code>{_e(s.get('source'))}</code> (left untouched; the agent worked on a copy).</p>"]
    sheets = sorted(run.sheets.glob("sheet_*.jpg"))
    if sheets:
        h.append("<details><summary>Contact sheets (what the vision model looked at)</summary>")
        h += [f"<div class='scroll'><img class='full' src='{_rel(run, p)}' data-zoom='{_rel(run, p)}' "
              f"data-group='sheets' loading='lazy'></div>" for p in sheets]
        h.append("</details>")
    return "".join(h)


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


def _decide(run, s, log):
    pick = s.get("pick")
    rd = evaluate.render_dir(run.dir)
    if not pick:
        return ""
    h = [theme.estimates([("Picked", f"step {int(pick['checkpoint'][5:])}", f"strength {pick['strength']}")]),
         f"<p><b>Why:</b> {_e(pick.get('why'))}</p>"]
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
                         f"data-group='ba' data-cap='{cb}' loading='lazy'><img src='{inspector.thumb_for(run.dir, a)}' "
                         f"data-zoom='{_rel(run, a)}' data-group='ba' data-cap='{ca}' loading='lazy'></div>"
                         f"<figcaption>{_e(label)}</figcaption></figure>")
        h.append("</div>")
    return "".join(h)


def _report(run, s, log):
    pick = s.get("pick")
    if not pick:
        return ""
    return (f"<p>LoRA: <code>{_e(_rel(run, Path(pick['file'])))}</code><br>"
            "Model card: <code>final/MODEL_CARD.md</code></p>")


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


def sections(run: runs.Run, s: dict) -> str:
    log = run.read_log()
    done = s.get("steps_done", [])
    nxt = run.next_step()
    out = []
    for i, st in enumerate(runs.STEPS, 1):
        state = "done" if st in done else "now" if st == nxt else "later"
        label = {"done": "✓ done", "now": "● now", "later": "not yet"}[state]
        fn, steps = EVIDENCE[st]
        body = fn(run, s, log) + _decisions(log, steps) if state != "later" else ""
        if not body.strip():
            body = _later(LATER[st] + (" Not started yet." if state == "later" else " In progress."))
        out.append(f"<section class='step-sec' id='step-{st}'><h2><span class='num'>{i:02d}</span>"
                   f"{theme.STEP_LABELS[st]}<span class='state {state}'>{label}</span></h2>{body}</section>")
    return "".join(out)
