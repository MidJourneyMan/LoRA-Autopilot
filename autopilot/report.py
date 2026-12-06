"""The morning report (report.html) and the model card (final/MODEL_CARD.md)."""

import html
import json
import os
from datetime import datetime
from pathlib import Path

from autopilot import captions, evaluate, images, inspector, steps_view, theme, train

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

    top = 28  # the legend row sits above the plot, so a label never covers a line

    def Y(y):
        return h - 24 - (y - y0) / (y1 - y0) * (h - 24 - top)

    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px">',
           f'<line x1="{pad}" y1="{h-24}" x2="{w-10}" y2="{h-24}" stroke="#262a31"/>',
           f'<text x="{pad}" y="{h-6}">{x0:g}</text><text x="{w-10}" y="{h-6}" text-anchor="end">{x1:g}</text>',
           f'<text x="4" y="14">{_e(ylabel)}</text>']
    lx = 4 + 7 * len(ylabel) + 24  # legend: after the axis name, left to right
    for name, s, color in series:
        if len(s) < 2:
            continue
        d = " ".join(f"{'M' if i == 0 else 'L'}{X(x):.1f},{Y(y):.1f}" for i, (x, y) in enumerate(s))
        out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2"/>')
        out.append(f'<line x1="{lx}" y1="10" x2="{lx + 16}" y2="10" stroke="{color}" stroke-width="3"/>'
                   f'<text x="{lx + 22}" y="14" style="fill:{color}">{_e(name)}</text>')
        lx += 22 + 7 * len(name) + 24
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
    """The run page: the steps in order, each with its evidence and decisions. The same page during
    the run (live=True: adds the Now card and reloads itself) and at the end (the final report)."""
    from autopilot import live as live_mod
    s = run.state()
    d = run.dir
    lora, pick = s["lora"], s.get("pick") or {}
    log = run.read_log()
    rec = s.get("settings") or {}
    scores = (s.get("scores") or {}).get(f"{pick.get('strength', 1.0):.2f}") or \
        next(iter((s.get("scores") or {}).values()), None)
    started = datetime.fromtimestamp(s.get("started_unix", 0)) if s.get("started_unix") else None
    ended = datetime.now()
    if not live and log:  # a finished run ends at its last logged step, even if the page is rebuilt later
        try:
            ended = datetime.fromisoformat(log[-1]["time"])
        except (KeyError, ValueError):
            pass
    hours = (ended - started).total_seconds() / 3600 if started else None
    name = lora.get("name") or "New LoRA"
    mine = s.get("user_choices") or {}
    s_now = s if live else dict(s, steps_done=list(dict.fromkeys([*s.get("steps_done", []), "report"])))

    tagline = (f"<span class='live'>●</span> Live · run {_e(run.id)} · updated {datetime.now():%H:%M:%S} · refreshes every 15 s"
               if live else f"Report · run {_e(run.id)}")
    sub = " · ".join(x for x in (f"{_e(captions.label(lora['type']))} LoRA" if lora.get("type") else "type not decided yet",
                                f"trigger <code>{_e(lora['trigger'])}</code>" if lora.get("trigger") else "",
                                "trained on Krea 2 Raw · tested on Krea 2 Turbo") if x)
    H = [theme.head(("LIVE · " if live else "") + f"{name} · LoRA Autopilot"), f"<style>{CSS}</style>",
         theme.header(tagline, theme.title(name, sub) + steps_view.badges(run, s_now, now=(run.next_step() or "report") if live else "report")), "<main>"]

    dash = "<span style='color:var(--mid)'>–</span>"
    H.append(theme.estimates([
        ("Trigger word", f"<code>{_e(lora['trigger'])}</code>" if lora.get("trigger") else dash,
         "your choice" if "trigger" in mine else "start every prompt with it" if lora.get("trigger") else "after Understand"),
        ("Type", _e(captions.label(lora.get("type"))) if lora.get("type") else dash,
         "your choice" if "type" in mine else "decided by the agent" if lora.get("type") else "after Understand"),
        ("Picked", f"step {int(pick['checkpoint'][5:])}" if pick else dash, f"strength {pick['strength']}" if pick else "after Decide"),
        ("Training images", str(len(images.list_images(run.dataset))), "after curating" if "curate" in s.get("steps_done", []) else "so far"),
        ("Running for" if live else "Start to finish", f"{hours:.1f} h" if hours else dash, "all on this PC"),
    ]))
    if not live:  # leftover from blocking an old page writer during a run
        stray = d / "report.html.tmp"
        if stray.is_dir():
            try:
                stray.rmdir()
            except OSError:
                pass
    if not live:  # the final report shows the contact sheets of the final dataset
        for old in run.sheets.glob("sheet_*.jpg"):
            old.unlink()
        images.contact_sheets(images.list_images(run.dataset), run.sheets)

    # Overview tab: what is happening, the summary, the result
    ov = [live_mod.now_card(run, s) if live and not s.get("halted") else ""]
    if s.get("halted"):
        h = s["halted"]
        pics = []
        for name in h.get("images") or []:
            for folder in (run.dataset, run.removed):
                f = next((x for x in images.list_images(folder) if x.name == name or x.stem == name), None)
                if f:
                    pics.append(f"<img src='{inspector.thumb_for(d, f)}' data-zoom='{f.relative_to(d).as_posix()}' "
                                f"data-group='halt' data-cap='{_e(f.name)}' loading='lazy'>")
                    break
        ov.append("<h2>Stopped before training</h2>"
                  "<div class='card' style='border-left:2px solid var(--err)'>"
                  f"<p><b>Why:</b> {_e(h['why'])}</p><p><b>To fix:</b> {_e(h['fix'])}</p>"
                  "<p class='sub'>Nothing was trained, so no GPU time was spent on images that could not work. "
                  "Fix the folder and start a new run.</p>"
                  + (f"<div class='removed'>{''.join(pics)}</div>" if pics else "") + "</div>")
    if not s.get("halted"):  # a stopped run says it all in its card
        ov.append("<h2>Summary</h2>")
        ov.append(f"<div class='card summary'>{_e(s['summary'])}</div>" if s.get("summary")
                  else _later("The agent writes a short summary at the end of the run."))
    if pick:
        ov.append("<h2>Result</h2>" + steps_view._decide(run, s, log, group="ba-overview"))
    elif not live and not s.get("halted"):
        ov.append(_later("No checkpoint was picked."))
    H.append(steps_view.views(run, s_now, "".join(ov)))
    H.append("</main>" + theme.footer())
    H.append(f"<script>{inspector.LIGHTBOX_JS}</script><script>{steps_view.JS}</script>")
    if live:
        H.append(live_mod.RELOAD_JS)

    out = d / "report.html"
    tmp = d / f"report.{os.getpid()}.part"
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
        f"A {captions.label(lora['type'])} LoRA for **Krea 2**, trained on Krea 2 Raw and meant to be used on **Krea 2 Turbo** (8 steps).",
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
