"""The morning report (report.html) and the model card (final/MODEL_CARD.md)."""

import html
import json
import os
from datetime import datetime
from pathlib import Path

from autopilot import evaluate, images, inspector, steps_view, theme, train

STEP_LABELS = theme.STEP_LABELS

CSS = inspector.CSS + steps_view.CSS + theme.CSS  # theme last: it is the look



def _e(x) -> str:
    return html.escape(str(x if x is not None else ""))


def _rel(run_dir: Path, p) -> str:
    return Path(os.path.relpath(Path(p), run_dir)).as_posix()


def _line_svg(series: list[tuple[str, list[tuple[float, float]], str]], w=560, h=200, ylabel="") -> str:
    pts = [p for _, s, _ in series for p in s]
    if len(pts) < 2:
        return ""
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    if y1 == y0:
        y1 = y0 + 1e-6
    pad = 36

    def X(x):
        return pad + (x - x0) / ((x1 - x0) or 1) * (w - pad - 10)

    def Y(y):
        return h - 24 - (y - y0) / (y1 - y0) * (h - 40)

    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px">',
           f'<line x1="{pad}" y1="{h-24}" x2="{w-10}" y2="{h-24}" stroke="#262a31"/>',
           f'<text x="{pad}" y="{h-6}">{x0:g}</text><text x="{w-10}" y="{h-6}" text-anchor="end">{x1:g}</text>',
           f'<text x="4" y="14">{_e(ylabel)}</text>']
    for name, s, color in series:
        if len(s) < 2:
            continue
        d = " ".join(f"{'M' if i == 0 else 'L'}{X(x):.1f},{Y(y):.1f}" for i, (x, y) in enumerate(s))
        out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2"/>')
        out.append(f'<text x="{X(s[-1][0]) - 4:.1f}" y="{Y(s[-1][1]) - 6:.1f}" text-anchor="end" style="fill:{color}">{_e(name)}</text>')
    out.append("</svg>")
    return "".join(out)


def _smooth(points: list[tuple[int, float]], n=80) -> list[tuple[float, float]]:
    """Rolling mean (window = 1/12 of the run), sampled to about n points."""
    if not points:
        return []
    w = max(5, len(points) // 12)
    vals = [v for _, v in points]
    out = []
    step = max(1, len(points) // n)
    for i in range(0, len(points), step):
        lo = max(0, i - w + 1)
        out.append((points[i][0], sum(vals[lo:i + 1]) / (i + 1 - lo)))
    return out


def _later(text: str) -> str:
    return f"<p class='results-legend'>{_e(text)}</p>"


def build(run, live: bool = False) -> Path:
    """The run page. Same sections in the same order during the run (live=True: adds the Now card,
    reloads itself) and at the end (the final report). Empty sections say when they fill in."""
    s = run.state()
    d = run.dir
    lora, pick = s["lora"], s.get("pick") or {}
    log = run.read_log()
    attempt = s.get("trained_attempt") or train.latest_attempt(d)
    adir = train.attempt_dir(d, attempt) if attempt else None
    rec = s.get("settings") or {}
    scores = (s.get("scores") or {}).get(f"{pick.get('strength', 1.0):.2f}") or \
        next(iter((s.get("scores") or {}).values()), None)
    started = datetime.fromtimestamp(s.get("started_unix", 0)) if s.get("started_unix") else None
    hours = (datetime.now() - started).total_seconds() / 3600 if started else None

    name = lora.get("name") or "LoRA"
    mine = s.get("user_choices") or {}
    from autopilot import live as live_mod
    tagline = (f"<span class='live'>●</span> Live · run {_e(run.id)} · updated {datetime.now():%H:%M:%S} · refreshes every 15 s"
               if live else f"Report · run {_e(run.id)}")
    sub = " · ".join(x for x in (f"{_e(lora['type'])} LoRA" if lora.get("type") else "type not decided yet",
                                f"trigger <code>{_e(lora['trigger'])}</code>" if lora.get("trigger") else "",
                                "trained on Krea 2 Raw · tested on Krea 2 Turbo") if x)
    H = [theme.head(("LIVE · " if live else "") + f"{name} · LoRA Autopilot"), f"<style>{CSS}</style>",
         theme.header(tagline), "<main>", theme.title(name, sub)]
    s_now = s if live else dict(s, steps_done=list(dict.fromkeys([*s.get("steps_done", []), "report"])))
    H.append(steps_view.badges(run, s_now))
    H.append(steps_view.panels(run, s_now))
    dash = "<span style='color:var(--mid)'>–</span>"
    facts = [("Trigger word", f"<code>{_e(lora['trigger'])}</code>" if lora.get("trigger") else dash,
              "your choice" if "trigger" in mine else "start every prompt with it" if lora.get("trigger") else "after Understand"),
             ("Type", _e(lora.get("type")) if lora.get("type") else dash,
              "your choice" if "type" in mine else "decided by the agent" if lora.get("type") else "after Understand"),
             ("Picked", _e("step " + str(int(pick["checkpoint"][5:]))) if pick else dash,
              f"strength {pick['strength']}" if pick else "after Decide"),
             ("Training images", str(len(images.list_images(run.dataset))), "after curating" if "curate" in s.get("steps_done", []) else "so far"),
             ("Start to finish" if not live else "Running for", f"{hours:.1f} h" if hours else dash, "all on this PC")]
    H.append(theme.estimates(facts))
    if live:
        H.append(live_mod.now_card(run, s))

    H.append("<h2>Summary</h2>")
    H.append(f"<div class='card summary'>{_e(s['summary'])}</div>" if s.get("summary")
             else _later("The agent writes a short summary at the end of the run."))

    # --- the pick, side by side with the base model
    rd = evaluate.render_dir(d)
    H.append("<h2>Before and after</h2>")
    if not (pick and rd.exists()):
        H.append(_later("Appears once the agent picks the best checkpoint (Decide step)."))
    else:
        H.append(f"<p class='sub'>Left: Krea 2 Turbo without the LoRA. Right: with <b>{_e(pick['checkpoint'])}</b> "
                 f"at strength {pick['strength']}. Same prompt, same seed. Prompts marked “no trigger” should look the same on both sides.</p>")
        H.append(f"<p><b>Why this checkpoint:</b> {_e(pick.get('why'))}</p><div class='cmp'>")
        seed = evaluate.seeds_for(s)[0]
        for p in evaluate.prompts_for(s):
            b = rd / "baseline" / f"s1.00_{p['id']}_{seed}.png"
            a = rd / pick["checkpoint"] / f"s{pick['strength']:.2f}_{p['id']}_{seed}.png"
            if b.exists() and a.exists():
                label = p["text"] + (" (no trigger)" if p["kind"] == "leak" else "")
                cb, ca = _e(f"Base model — {label}"), _e(f"{pick['checkpoint']} — {label}")
                H.append(f"<figure><div class='pair'><img src='{inspector.thumb_for(d, b)}' data-zoom='{_rel(d, b)}' data-group='ba' data-cap='{cb}' loading='lazy'>"
                         f"<img src='{inspector.thumb_for(d, a)}' data-zoom='{_rel(d, a)}' data-group='ba' data-cap='{ca}' loading='lazy'></div>"
                         f"<figcaption>{_e(label)}</figcaption></figure>")
        H.append("</div>")

    # --- scores
    H.append("<h2>How every checkpoint scored</h2>")
    if not (scores and scores.get("checkpoints")):
        H.append(_later("Appears after the Test step: every checkpoint is rendered and measured against the base model."))
    else:
        H.append(f"<p class='sub'>Measured with {_e(scores.get('metric'))} against the training images, relative to the base model. "
                 "Likeness up is the LoRA working; prompt-following down means it starts to override prompts; "
                 "leak up means the look appears even without the trigger word.</p>")
        rows = scores["checkpoints"]
        chart = _line_svg([
            ("likeness", [(int(r["id"][5:]), r.get("likeness_gain", 0)) for r in rows], theme.CHART["likeness"]),
            ("prompt-following", [(int(r["id"][5:]), r.get("adherence_change", 0)) for r in rows], theme.CHART["prompts"]),
            ("leak", [(int(r["id"][5:]), r.get("leak_gain", 0)) for r in rows], theme.CHART["leak"]),
        ], ylabel="change vs base model")
        H.append(f"<div class='card'>{chart}</div><div class='scroll'><table><tr><th>Checkpoint</th><th>Likeness gain</th>"
                 "<th>Prompt-following</th><th>Leak</th><th>Balance score</th></tr>")
        for r in rows:
            cls = " class='pick'" if r["id"] == pick.get("checkpoint") else ""
            H.append(f"<tr{cls}><td>{_e(r['id'].replace('step_', 'step '))}{' ✓' if cls else ''}</td>"
                     f"<td>{r.get('likeness_gain', 0):+.3f}</td><td>{r.get('adherence_change', 0):+.3f}</td>"
                     f"<td>{r.get('leak_gain', 0):+.3f}</td><td>{r.get('score', 0):+.3f}</td></tr>")
        H.append("</table></div>")

    insp = inspector.section(d, s)
    H.append(insp or "<h2>Inspect the results</h2>" + _later(
        "Test images appear here while the Test step runs: base model and every checkpoint, side by side, with zoom."))

    # --- training curve
    H.append("<h2>Training</h2>")
    ls = train.losses(adir) if adir and adir.exists() else []
    H.append(f"<div class='card'>{_line_svg([('loss (smoothed)', _smooth(ls), theme.CHART['loss'])], ylabel='loss')}</div>"
             if len(ls) > 5 else _later("The loss curve appears here once training is under way."))

    # --- settings
    H.append("<h2>Settings and why</h2>")
    H.append(theme.params(rec["settings"]) if rec.get("settings") else _later("Appears after the Settings step."))

    # --- dataset
    H.append("<h2>The dataset</h2>")
    src = s.get("source")
    H.append(f"<p class='sub'>From <code>{_e(src)}</code> (left untouched). The agent worked on a copy.</p>")
    H.append("<p class='sub'>Hover an image to read its caption; click to open it full size.</p>")
    H.append(inspector.gallery(d, images.list_images(run.dataset)))
    if not live:  # the final report shows the sheets of the final dataset
        for old in run.sheets.glob("sheet_*.jpg"):
            old.unlink()
        images.contact_sheets(images.list_images(run.dataset), run.sheets)
    H.append("<details><summary>Contact sheets (what the vision model saw)</summary>")
    for sh in sorted(run.sheets.glob("sheet_*.jpg")):
        H.append(f"<div class='scroll'><img class='full' src='{_rel(d, sh)}' data-zoom='{_rel(d, sh)}' data-group='sheets' loading='lazy'></div>")
    H.append("</details>")
    drops = [e for e in log if e["step"] == "curate" and e.get("image")]
    if drops:
        H.append("<h3>Removed or cropped</h3><div class='removed'>")
        for e in drops:
            img = run.removed / (("precrop_" if e["decision"].startswith("Cropped") else "") + e["image"])
            pic = f"<img src='{_rel(d, img)}' data-zoom='{_rel(d, img)}' data-group='removed' data-cap='{_e(e['why'])}' loading='lazy'>" if img.exists() else ""
            H.append(f"<div class='card'>{pic}<p><b>{_e(e['decision'])}</b><br>{_e(e['why'])}</p></div>")
        H.append("</div>")

    # --- decision log
    H.append("<h2>Every decision, in order</h2>" + theme.log(log))

    H.append("<h2>Files</h2>")
    H.append(f"<p>LoRA: <code>{_e(_rel(d, pick['file']))}</code><br>Model card: <code>final/MODEL_CARD.md</code></p>"
             if pick else _later("The finished LoRA and its model card appear here after the Decide step."))
    H.append("</main>" + theme.footer())
    H.append(f"<script>{inspector.LIGHTBOX_JS}</script><script>{steps_view.JS}</script>")
    if live:
        H.append(live_mod.RELOAD_JS)

    out = d / "report.html"
    tmp = d / "report.html.tmp"
    tmp.write_text("\n".join(H), encoding="utf-8")
    tmp.replace(out)
    if pick and not live:
        _model_card(run, s, rec, pick, scores)
    return out


def _model_card(run, s, rec, pick, scores):
    lora = s["lora"]
    flat = {k: v["value"] for k, v in (rec.get("settings") or {}).items()}
    lines = [
        f"# {lora['name']}",
        "",
        f"A {lora['type']} LoRA for **Krea 2**, trained on Krea 2 Raw and meant to be used on **Krea 2 Turbo** (8 steps).",
        "",
        f"- **Trigger word:** `{lora['trigger']}`",
        f"- **Recommended strength:** {pick['strength']}",
        f"- **Checkpoint:** {pick['checkpoint']}",
        f"- **Training images:** {len(images.list_images(run.dataset))}",
        f"- **Settings:** rank {flat.get('rank')}, learning rate {flat.get('learning_rate')}, "
        f"{flat.get('steps')} steps, batch {flat.get('batch_size')}, {flat.get('resolution')} px",
        "",
        "## Usage",
        "",
        f"Start the prompt with `{lora['trigger']}`" + (", then describe the subject." if lora["type"] == "style"
                                                         else " where the subject goes."),
        "",
        "## Why this checkpoint",
        "",
        pick["why"],
        "",
        "## License",
        "",
        "The base model is under the Krea 2 Community License: https://huggingface.co/krea/Krea-2-Raw",
        "",
        f"_Made with LoRA Autopilot, run {run.id}._",
    ]
    (run.dir / "final" / "MODEL_CARD.md").write_text("\n".join(lines), encoding="utf-8")
