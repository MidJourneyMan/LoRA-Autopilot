"""The morning report (report.html) and the model card (final/MODEL_CARD.md)."""

import html
import json
import os
from datetime import datetime
from pathlib import Path

from autopilot import evaluate, images, inspector, steps_view, theme, train

STEP_LABELS = {
    "start": "Start", "understand": "Understand", "curate": "Curate", "caption": "Caption",
    "settings": "Settings", "train": "Train", "evaluate": "Test", "decide": "Decide", "report": "Report",
}

CSS = """
:root{--bg:#0e0f12;--panel:#16181d;--line:#262a31;--ink:#e9e7e3;--mid:#9a9da6;--acc:#7cc4ff;--good:#7fd88f;--warn:#ffb86b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,Segoe UI,sans-serif}
main{max-width:1180px;margin:0 auto;padding:32px 20px 80px}
h1{font-size:30px;margin:0 0 4px}h2{font-size:19px;margin:42px 0 12px;padding-bottom:6px;border-bottom:1px solid var(--line)}
.sub{color:var(--mid)}.pill{display:inline-block;padding:2px 10px;border:1px solid var(--line);border-radius:99px;margin:6px 6px 0 0;font-size:13px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px 18px}
.summary{font-size:17px;line-height:1.6}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--mid);font-weight:500}tr.pick td{background:#1c2a1f}
.scroll{overflow-x:auto}
.cmp{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:12px}
.cmp figure{margin:0}.cmp img{width:100%;border-radius:6px;display:block}.cmp figcaption{font-size:12px;color:var(--mid);margin-top:4px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:4px}
img.full{max-width:100%;border-radius:8px;border:1px solid var(--line)}
.log{border-left:2px solid var(--line);padding-left:16px}
.entry{margin:0 0 14px}.entry .t{font-size:12px;color:var(--mid)}.entry .d{font-weight:600}.entry .w{color:#c9c6c0}
.tag{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--acc);margin-right:6px}
.tool .d{font-weight:500;color:#c9c6c0}
.removed{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px}
.removed img{width:100%;border-radius:6px}.removed p{font-size:13px;margin:6px 0 0}
code{background:#20232a;padding:1px 6px;border-radius:4px}
svg text{fill:var(--mid);font-size:11px}
details summary{cursor:pointer;color:var(--mid);margin:10px 0}
""" + inspector.CSS + steps_view.CSS + theme.CSS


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


def build(run) -> Path:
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

    H = [f"<title>{_e(lora.get('name') or 'LoRA')} · LoRA Autopilot report</title>{theme.favicon()}",
         f"<style>{CSS}</style><main>"]
    H.append(theme.header(f"report · run {_e(run.id)}"))
    H.append(f"<h1>{_e(lora.get('name'))}</h1>")
    s_now = dict(s, steps_done=list(dict.fromkeys([*s.get("steps_done", []), "report"])))
    H.append(steps_view.badges(run, s_now))
    H.append(steps_view.panels(run, s_now))
    mine = s.get("user_choices") or {}
    you = lambda k: " <span class='sub'>(your choice)</span>" if k in mine else ""
    pills = [f"{_e(lora.get('type'))} LoRA{you('type')}", f"trigger <code>{_e(lora.get('trigger'))}</code>{you('trigger')}",
             "trained on Krea 2 Raw", "tested on Krea 2 Turbo",
             f"{len(images.list_images(run.dataset))} training images"]
    if pick:
        pills.append(f"picked <b>{_e(pick['checkpoint'].replace('step_', 'step '))}</b> at strength {pick['strength']}")
    if hours:
        pills.append(f"{hours:.1f} h start to finish")
    H.append("<div>" + "".join(f"<span class='pill'>{p}</span>" for p in pills) + "</div>")

    if s.get("summary"):
        H.append(f"<h2>Summary</h2><div class='card summary'>{_e(s['summary'])}</div>")

    # --- the pick, side by side with the base model
    rd = evaluate.render_dir(d)
    if pick and rd.exists():
        H.append("<h2>Before and after</h2>")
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
    if scores and scores.get("checkpoints"):
        H.append("<h2>How every checkpoint scored</h2>")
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

    H.append(inspector.section(d, s))

    # --- training curve
    if adir and adir.exists():
        ls = train.losses(adir)
        if ls:
            H.append("<h2>Training</h2>")
            H.append(f"<div class='card'>{_line_svg([('loss (smoothed)', _smooth(ls), theme.CHART['loss'])], ylabel='loss')}</div>")

    # --- settings
    if rec.get("settings"):
        H.append("<h2>Settings and why</h2><div class='scroll'><table><tr><th>Setting</th><th>Value</th><th>Why</th></tr>")
        for k, v in rec["settings"].items():
            H.append(f"<tr><td>{_e(k)}</td><td><code>{_e(v['value'])}</code></td><td>{_e(v['why'])}</td></tr>")
        H.append("</table></div>")

    # --- dataset
    H.append("<h2>The dataset</h2>")
    src = s.get("source")
    H.append(f"<p class='sub'>From <code>{_e(src)}</code> (left untouched). The agent worked on a copy.</p>")
    H.append("<p class='sub'>Hover an image to read its caption; click to open it full size.</p>")
    H.append(inspector.gallery(d, images.list_images(run.dataset)))
    for old in run.sheets.glob("sheet_*.jpg"):
        old.unlink()
    H.append("<details><summary>Contact sheets (what the vision model saw)</summary>")
    for sh in images.contact_sheets(images.list_images(run.dataset), run.sheets):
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
    caps = [p for p in images.list_images(run.dataset)][:3]
    if caps:
        H.append("<h3>Caption samples</h3>")
        for p in caps:
            t = p.with_suffix(".txt")
            if t.exists():
                H.append(f"<p><code>{_e(p.name)}</code> {_e(t.read_text(encoding='utf-8'))}</p>")

    # --- decision log
    H.append("<h2>Every decision, in order</h2><div class='log'>")
    for e in log:
        cls = "entry tool" if e.get("source") == "tool" else "entry"
        H.append(f"<div class='{cls}'><div class='t'><span class='tag'>{_e(STEP_LABELS.get(e['step'], e['step']))}</span>"
                 f"{_e(e['time'][11:16])}{' · tool' if e.get('source') == 'tool' else ' · you' if e.get('source') == 'user' else ''}</div>"
                 f"<div class='d'>{_e(e['decision'])}</div><div class='w'>{_e(e.get('why'))}</div></div>")
    H.append("</div>")

    if pick:
        H.append(f"<h2>Files</h2><p>LoRA: <code>{_e(_rel(d, pick['file']))}</code><br>Model card: <code>final/MODEL_CARD.md</code></p>")
    H.append(f"<footer class='brand'>{theme.logo_svg(22)}<span>Made by LoRA Autopilot · decisions by Perplexity Portable Computer "
             "(PPLX 27B, local) · vision by Qwen 4 (local) · training with AI Toolkit · everything ran on this PC</span></footer></main>")
    H.append(f"<script>{inspector.LIGHTBOX_JS}</script><script>{steps_view.JS}</script>")

    out = d / "report.html"
    out.write_text("<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                   + "\n".join(H), encoding="utf-8")
    if pick:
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
