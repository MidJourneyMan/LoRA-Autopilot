"""The look of every LoRA Autopilot page, in the house language of julienai.art.

Black ground, white ink, hot magenta as punctuation, sharp corners, mono for numbers.
Self-contained: nothing is loaded from any website, every page works offline. The
components follow the AI Toolkit Helper's visual language: masthead with the gradient
wordmark and mono tagline, mono 11px section titles over a hairline, field cards, estimate
cards for key numbers, param cards for settings (the one semantic highlight: a magenta left
border on a value the agent changed), filter-style buttons, coloured left borders for who
decided, mono footer with underlined ink links.

Every page builds its shared pieces here, so pages cannot drift apart.
"""

import html
from urllib.parse import quote

ACCENT, ACCENT_DEEP = "#f526c9", "#af1954"
CHART = {"likeness": ACCENT, "prompts": "#6a9bbf", "leak": "#c9a15a", "loss": ACCENT}
HOME = "https://julienai.art"

_e = lambda x: html.escape(str(x if x is not None else ""))


# ------------------------------------------------------------------ mark (favicon, README)

def logo_svg(size: int = 40) -> str:
    """The mark: an 'A' drawn as a flight path climbing to a beacon, dashed trail, on the house tile."""
    return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64' width='{size}' height='{size}' "
            "role='img' aria-label='LoRA Autopilot'><rect width='64' height='64' rx='14' fill='#050305'/>"
            f"<g stroke='{ACCENT}' stroke-linecap='round' stroke-linejoin='round' fill='none'>"
            "<path d='M14 48 L32 18 L50 48' stroke-width='5'/>"
            "<path d='M23 38 H41' stroke-width='4' stroke-dasharray='1 7'/></g>"
            f"<circle cx='32' cy='16' r='6' fill='{ACCENT}'/></svg>")


def favicon() -> str:
    return f"<link rel='icon' href=\"data:image/svg+xml,{quote(logo_svg(64))}\">"


# ------------------------------------------------------------------ page frame

def head(title: str) -> str:
    return ("<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{_e(title)}</title>{favicon()}")


def header(tagline: str, below: str = "") -> str:
    """Masthead: gradient wordmark, ink link right, mono tagline below. Shrinks on scroll.
    `below` = a row that stays pinned with the header (the run's name and its tabs)."""
    return ("<header><div class='header-content'><div class='logo'>LoRA Autopilot</div>"
            f"<nav class='home-links'><a href='{HOME}'>julienai.art</a></nav>"
            f"<div class='tagline'>{tagline}</div></div>"
            + (f"<div class='header-row'>{below}</div>" if below else "") + "</header>"
            "<button class='totop' type='button' title='Back to top' hidden>↑ Top</button>"
            "<script>(()=>{const b=document.querySelector('.totop');"
            "addEventListener('scroll',()=>{b.hidden=scrollY<500},{passive:true});"
            "b.addEventListener('click',()=>scrollTo({top:0,behavior:'smooth'}))})()</script>")


def footer() -> str:
    return ("<footer><div class='footer-runs'>Everything ran on this PC · decisions by Perplexity Portable Computer "
            "(PPLX 27B, local) · vision by Qwen 4 (local) · training with AI Toolkit · tested on Krea 2 Turbo</div>"
            f"<div class='footer-links'><a href='{HOME}'>julienai.art</a></div></footer>")


def title(name: str, sub: str = "") -> str:
    return f"<div class='run-title'><h1>{_e(name)}</h1>" + (f"<div class='results-summary'>{sub}</div>" if sub else "") + "</div>"


def section(name: str) -> str:
    return f"<h2 class='section-title'>{_e(name)}</h2>"


# ------------------------------------------------------------------ components

def estimates(items: list) -> str:
    """Key numbers as estimate cards: [(label, value_html, note_html), ...]."""
    cards = "".join(f"<div class='estimate-card'><div class='estimate-label'>{_e(l)}</div>"
                    f"<div class='estimate-value'>{v}</div>" + (f"<div class='estimate-note'>{n}</div>" if n else "") + "</div>"
                    for l, v, n in items)
    return f"<div class='estimates-bar'>{cards}</div>"


def params(settings: dict) -> str:
    """Settings as param cards. A value the agent changed gets the magenta left border."""
    out = ["<div class='param-grid'>"]
    for k, v in settings.items():
        changed = str(v.get("why", "")).startswith("Changed by the agent")
        out.append(f"<div class='param-card{' non-default' if changed else ''}'>"
                   f"<div class='param-header'><span class='param-name'>{_e(k.replace('_', ' '))}</span></div>"
                   f"<div class='param-value'>{_e(v['value'])}</div><div class='param-reason'>{_e(v.get('why'))}</div>"
                   + ("<div class='param-default-note'>changed by the agent</div>" if changed else "") + "</div>")
    out.append("</div>")
    return "".join(out)


STEP_LABELS = {
    "start": "Start", "understand": "Understand", "curate": "Curate", "caption": "Caption",
    "settings": "Settings", "train": "Train", "evaluate": "Test", "decide": "Decide", "report": "Report",
}


def log_entry(en: dict, show_step: bool = True) -> str:
    """One decision. The left border says who decided: agent (ink), tool (grey), you (blue)."""
    src = en.get("source", "agent")
    who = {"tool": "tool", "user": "you"}.get(src, "agent")
    step = f"{STEP_LABELS.get(en['step'], en['step'])} · " if show_step else ""
    return (f"<div class='entry {_e(src)}'><div class='t'>{_e(step)}{_e(en['time'][11:16])} · {who}</div>"
            f"<div class='d'>{_e(en['decision'])}</div><div class='w'>{_e(en.get('why'))}</div></div>")


def log(entries: list, show_step: bool = True) -> str:
    if not entries:
        return "<p class='results-legend'>Nothing logged for this step yet.</p>"
    return "<div class='log'>" + "".join(log_entry(en, show_step) for en in entries) + "</div>"


# ------------------------------------------------------------------ styles

CSS = """
*,*::before,*::after{box-sizing:border-box}
:root{--paper:#050305;--ink:#efece7;--accent:#f526c9;--accent-deep:#af1954;--mid:#8d8a92;--hairline:#2a2127;--field:#161014;
  --on-accent:#0a0208;--ok:#5faf7a;--warn:#c9a15a;--err:#cf5f5f;--note:#6a9bbf;
  --font-sans:system-ui,"Segoe UI","Helvetica Neue",Arial,sans-serif;--mono:ui-monospace,"Cascadia Mono","Consolas",monospace;
  --transition-fast:.15s ease;--transition-med:.25s ease;
  --bg:var(--paper);--panel:var(--field);--line:var(--hairline);--acc:var(--accent)}
html{background:var(--paper);color-scheme:dark;font-size:16px}
body{margin:0;font-family:var(--font-sans);background:var(--paper);color:var(--ink);line-height:1.5;min-height:100vh;-webkit-font-smoothing:antialiased}
::selection{background:var(--accent);color:var(--on-accent)}
button:focus-visible,a:focus-visible,summary:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
p{margin:.4rem 0 .8rem}
a{color:var(--ink);text-decoration:underline;text-underline-offset:3px;transition:color var(--transition-fast)}
a:hover{color:var(--accent);text-decoration-color:var(--accent)}

header{background:var(--paper);border-bottom:1px solid var(--hairline)}
.header-content{max-width:1280px;margin:0 auto;padding:20px 20px 14px;display:flex;align-items:baseline;justify-content:space-between;gap:12px;flex-wrap:wrap}
.logo{font-size:clamp(24px,3.2vw,36px);font-weight:900;text-transform:uppercase;letter-spacing:-.035em;line-height:.85;
  background:linear-gradient(100deg,#f526c9 0%,#e0338c 55%,#af1954 100%);-webkit-background-clip:text;background-clip:text;color:transparent;width:fit-content}
.home-links{display:flex;gap:16px;font-family:var(--mono);font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.12em;white-space:nowrap}
.home-links a{color:var(--ink)}
.tagline{flex-basis:100%;font-family:var(--mono);font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.12em;color:var(--mid)}
.tagline .live{color:var(--accent)}
@media (prefers-reduced-motion:no-preference){@supports (animation-timeline:scroll()){
  header{position:sticky;top:0;z-index:100}
  .logo{animation:logo-shrink linear both;animation-timeline:scroll();animation-range:0 120px}
  .header-content{animation:header-shrink linear both;animation-timeline:scroll();animation-range:0 120px}
  .tagline{animation:tagline-shrink linear both;animation-timeline:scroll();animation-range:0 120px}}}
@keyframes logo-shrink{to{font-size:17px}}
@keyframes header-shrink{to{padding-top:10px;padding-bottom:10px}}
@keyframes tagline-shrink{to{opacity:0;height:0;overflow:hidden}}

main{max-width:1280px;margin:0 auto;padding:24px 20px 48px}
header{position:sticky;top:0;z-index:100}
.header-row{max-width:1280px;margin:0 auto;padding:0 20px 12px}
.header-row .run-title h1{font-size:1.3rem;margin:0}
.header-row .run-title .results-summary{margin-bottom:.6rem}
.header-row .steps{margin:0}
.totop{position:fixed;right:max(16px,env(safe-area-inset-right,0px));bottom:calc(16px + env(safe-area-inset-bottom,0px));z-index:90;
  background:var(--field);border:1px solid var(--hairline);color:var(--mid);font-family:var(--mono);font-size:11px;font-weight:700;
  text-transform:uppercase;letter-spacing:.08em;padding:.5rem .8rem;cursor:pointer;transition:border-color var(--transition-fast),color var(--transition-fast)}
.totop:hover{border-color:var(--accent);color:var(--accent)}
.run-title h1{font-size:1.6rem;font-weight:800;margin:0 0 .2rem;color:var(--ink);line-height:1.2}
.results-summary{font-family:var(--mono);font-size:12px;color:var(--mid);margin-bottom:1rem}
.results-legend,.sub{font-size:.8rem;color:var(--mid)}
main h2{font-family:var(--mono);font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.14em;color:var(--mid);
  margin:2.4rem 0 .75rem;padding-bottom:.4rem;border-bottom:1px solid var(--hairline)}
main h3,main h4{font-family:var(--mono);font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.14em;color:var(--mid);margin:1.4rem 0 .6rem}

.card,.steppanel{background:var(--field);border:1px solid var(--hairline);padding:20px 24px;border-radius:0}
.summary{font-size:1rem;line-height:1.6}
.estimates-bar{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.75rem;margin:1rem 0 .5rem}
.estimate-card{background:var(--field);border:1px solid var(--hairline);padding:.85rem 1rem;text-align:center}
.estimate-label{font-family:var(--mono);font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.1em;color:var(--mid);margin-bottom:.25rem}
.estimate-value{font-size:1.1rem;font-weight:700;color:var(--ink);font-family:var(--mono);word-break:break-word}
.estimate-value code{font-size:1.05rem}
.estimate-note{font-size:.7rem;color:var(--mid);margin-top:.2rem}
.param-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:.75rem}
.param-card{position:relative;background:var(--field);border:1px solid var(--hairline);padding:.85rem 1rem}
.param-header{display:flex;align-items:center;justify-content:space-between;margin-bottom:.3rem}
.param-name{font-family:var(--mono);font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.08em;color:var(--mid)}
.param-value{font-size:1.05rem;font-weight:600;color:var(--ink);margin-bottom:.25rem;font-family:var(--mono);word-break:break-all}
.param-reason{font-size:.78rem;color:var(--mid);line-height:1.4}
.param-card.non-default{border-left:2px solid var(--accent)}
.param-default-note{font-size:.7rem;color:var(--accent);margin-top:.35rem}

.log{display:flex;flex-direction:column;gap:.5rem;border:0;padding:0}
.entry{padding:.6rem .85rem;font-size:.82rem;background:var(--field);border:1px solid var(--hairline);border-left:2px solid var(--ink);margin:0}
.entry.tool{border-left-color:var(--mid)}.entry.user{border-left-color:var(--note)}
.entry .t{font-family:var(--mono);font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.1em;color:var(--mid);margin-bottom:.15rem}
.entry .d{font-weight:600;color:var(--ink)}.entry.tool .d{font-weight:500}
.entry .w{color:var(--mid);line-height:1.45}

table{border-collapse:collapse;width:100%;font-size:.85rem}
th,td{text-align:left;padding:.55rem .75rem;border-bottom:1px solid var(--hairline);vertical-align:top}
th{font-family:var(--mono);font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.1em;color:var(--mid)}
td{font-family:var(--mono)}
tr.pick td:first-child{border-left:2px solid var(--accent);color:var(--accent)}
code{font-family:var(--mono);font-size:.78rem;background:var(--paper);padding:.1rem .35rem;color:var(--accent);border-radius:0}
.scroll{overflow-x:auto}
svg text{fill:var(--mid);font-size:11px;font-family:var(--mono)}

.bar{height:6px;background:var(--hairline);margin:.9rem 0 .4rem;border-radius:0;overflow:hidden}
.bar>div{height:100%;background:var(--accent)}

img{max-width:100%}
.cmp{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:.75rem}
.cmp figure{margin:0}.cmp img{width:100%;display:block}.cmp figcaption{font-size:.75rem;color:var(--mid);margin-top:.3rem}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:2px}
img.full{max-width:100%;border:1px solid var(--hairline)}
.removed{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:.75rem}
.removed .card{padding:.85rem 1rem;border-left:2px solid var(--warn)}
.removed img{width:100%;display:block}.removed p{font-size:.8rem;margin:.5rem 0 0;color:var(--mid)}.removed p b{color:var(--ink)}
img,.pane,.gal img,.film img,.mx img{border-radius:0!important}

.steps{display:flex;flex-wrap:wrap;gap:.4rem;align-items:center;margin:.4rem 0 .2rem}
.steps button,.insp .chip{flex-shrink:0;padding:.5rem .8rem;margin:0;background:var(--field);border:1px solid var(--hairline);border-radius:0;color:var(--mid);
  font-family:var(--mono);font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.08em;cursor:pointer;white-space:nowrap;
  transition:border-color var(--transition-fast),color var(--transition-fast)}
.insp .chip{text-transform:none;letter-spacing:.02em;font-weight:500;padding:.4rem .7rem}
.steps button:hover:not(:disabled),.insp .chip:hover{border-color:var(--accent);color:var(--accent)}
.steps button.done{color:var(--ink)}
.steps button.done::before{content:"✓ ";color:var(--mid)}
.steps button.now{color:var(--ink)}
.steps button.now::before{content:"● ";color:var(--accent)}
.steps button.sel,.insp .chip.on{background:var(--accent);border-color:var(--accent);color:var(--on-accent)}
.steps button.sel::before{color:var(--on-accent)}
.steps button.sel:hover:not(:disabled),.insp .chip.on:hover{background:var(--accent);border-color:var(--accent);color:var(--on-accent)}
.steps button.sel:hover::before{color:var(--on-accent)}
.steps button.later{opacity:.45}
.steps button.later.sel{opacity:1}
.steps span.hint{font-family:var(--mono);font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.1em;color:var(--mid);margin-left:.4rem;border:0;padding:0;background:none}
.steppanel{margin-top:.75rem;border-left:2px solid var(--accent)}
.steppanel h3{margin-top:0;color:var(--ink)}
.steppanel .close{float:right;cursor:pointer;font-family:var(--mono);font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.08em;color:var(--mid)}
.steppanel .close:hover{color:var(--accent)}

.insp .lab{font-family:var(--mono);font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.1em;color:var(--mid)}
.insp .pane{border:1px solid var(--hairline);background:var(--paper)}
.insp .pane .lbl,.insp .pane .zr{background:rgba(5,3,5,.8);font-family:var(--mono);font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.08em;border-radius:0}
.insp .fact{background:var(--field);border:1px solid var(--hairline);border-radius:0;text-align:center;padding:.85rem 1rem}
.insp .fact span{font-family:var(--mono);font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.1em}
.insp .fact span:last-child{font-family:var(--font-sans);font-size:.7rem;font-weight:400;text-transform:none;letter-spacing:0}
.insp .fact b{font-family:var(--mono);font-size:1.1rem;font-weight:700;margin:.2rem 0}
.insp .film div.on img,.mx img.on{border-color:var(--accent)!important}
.insp .film .star{color:var(--accent)}
.mx td.pk img{outline:none}
.insp input[type=range]{accent-color:var(--accent)}
.insp .note{font-size:.82rem;color:var(--mid)}.insp .note b{color:var(--ink)}
.mx th{font-family:var(--mono);font-size:10px;letter-spacing:.06em;text-transform:none}
kbd{border:1px solid var(--hairline);border-radius:0;font-family:var(--mono);font-size:10px;padding:0 .3rem;background:var(--field)}
.insp .keys{font-family:var(--mono);font-size:10px;text-transform:uppercase;letter-spacing:.08em}
.gal figcaption{background:rgba(5,3,5,.9);font-size:.72rem}
.gal .n{background:rgba(5,3,5,.8);border-radius:0;font-family:var(--mono);font-size:10px}
#lb{background:rgba(5,3,5,.96)}#lb .cap{background:rgba(5,3,5,.85);font-family:var(--mono);font-size:11px;letter-spacing:.04em;color:var(--mid)}
details summary{cursor:pointer;font-family:var(--mono);font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.1em;color:var(--mid);margin:.8rem 0}
details summary:hover{color:var(--accent)}

footer{max-width:1280px;margin:0 auto;padding:24px 20px;border-top:1px solid var(--hairline);font-family:var(--mono);font-size:11px;color:var(--mid);line-height:2}
.footer-runs{text-transform:uppercase;letter-spacing:.1em}
.footer-links{display:flex;gap:16px;font-weight:700;text-transform:uppercase;letter-spacing:.12em}
footer a{color:var(--ink)}
.home-links a:hover,.home-links a:focus-visible,footer a:hover,footer a:focus-visible,main a:hover{color:var(--accent);text-decoration-color:var(--accent)}

::-webkit-scrollbar{width:6px;height:6px}::-webkit-scrollbar-track{background:var(--paper)}
::-webkit-scrollbar-thumb{background:var(--hairline)}::-webkit-scrollbar-thumb:hover{background:var(--mid)}
@media (max-width:640px){.header-content{padding:12px 16px}main{padding:16px 16px 40px}.card{padding:16px 18px}.param-grid{grid-template-columns:1fr}}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{transition:none!important;animation:none!important}}
"""
