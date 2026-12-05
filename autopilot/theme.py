"""The look of every LoRA Autopilot page, matched to julienai.art: near-black paper, hot
magenta accent, heavy gradient titles, small spaced monospace labels, square corners."""

from urllib.parse import quote

ACCENT, ACCENT_DEEP = "#f526c9", "#af1954"
CHART = {"likeness": ACCENT, "prompts": "#6a9bbf", "leak": "#c9a15a", "loss": ACCENT}


def logo_svg(size: int = 40, tile: bool = True) -> str:
    """The mark: an 'A' drawn as a flight path climbing to a beacon, with a dashed trail."""
    bg = "<rect width='64' height='64' rx='14' fill='#050305'/>" if tile else ""
    return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64' width='{size}' height='{size}' "
            "role='img' aria-label='LoRA Autopilot'>"
            "<defs><linearGradient id='lag' x1='0' y1='1' x2='1' y2='0'>"
            f"<stop offset='0' stop-color='{ACCENT_DEEP}'/><stop offset='1' stop-color='{ACCENT}'/></linearGradient></defs>"
            f"{bg}<path d='M13 49 L32 17 L51 49' fill='none' stroke='url(#lag)' stroke-width='6' "
            "stroke-linecap='round' stroke-linejoin='round'/>"
            "<path d='M22 38 H42' stroke='url(#lag)' stroke-width='4' stroke-linecap='round' stroke-dasharray='2 6'/>"
            f"<circle cx='32' cy='14' r='6' fill='{ACCENT}'/></svg>")


def favicon() -> str:
    return f"<link rel='icon' href=\"data:image/svg+xml,{quote(logo_svg(64))}\">"


def header(right: str = "") -> str:
    """Brand bar at the top of every page."""
    return ("<header class='brand'>"
            f"<div class='mark'>{logo_svg(38)}<div><div class='word'>LoRA Autopilot</div>"
            "<div class='tag'>Images in · tested Krea 2 LoRA out · all local</div></div></div>"
            f"<div class='right'>{right}</div></header>")


CSS = """
:root{--bg:#050305;--panel:#161014;--line:#2a2127;--ink:#efece7;--mid:#8d8a92;--acc:#f526c9;--acc-deep:#af1954;
  --good:#5faf7a;--warn:#c9a15a;--err:#cf5f5f;--note:#6a9bbf;--mono:ui-monospace,"Cascadia Mono",Consolas,monospace;color-scheme:dark}
body{background:var(--bg);color:var(--ink);font-family:system-ui,"Segoe UI","Helvetica Neue",Arial,sans-serif}
header.brand{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;
  padding:14px 0 16px;margin-bottom:22px;border-bottom:1px solid var(--line)}
header.brand .mark{display:flex;align-items:center;gap:12px}
header.brand .word{font-weight:900;text-transform:uppercase;letter-spacing:-.03em;font-size:20px;line-height:1;
  background:linear-gradient(100deg,#f526c9 0%,#e0338c 55%,#af1954 100%);-webkit-background-clip:text;background-clip:text;color:transparent}
header.brand .tag,header.brand .right,.sub:first-child{font-family:var(--mono);font-size:11px;text-transform:uppercase;letter-spacing:.12em;color:var(--mid)}
header.brand .tag{margin-top:5px}
h1{font-weight:900;text-transform:uppercase;letter-spacing:-.035em;line-height:.9;font-size:clamp(30px,5vw,52px);margin:6px 0 10px;
  background:linear-gradient(100deg,#f526c9 0%,#e0338c 55%,#af1954 100%);-webkit-background-clip:text;background-clip:text;color:transparent}
h2{font-family:var(--mono);font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:.14em;color:var(--ink);
  border-bottom:1px solid var(--line);padding-bottom:8px;margin:44px 0 14px}
h3,h4{font-family:var(--mono);font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.14em;color:var(--mid)}
a{color:var(--acc)}
.card,.steppanel,.fact,.log .entry,.removed .card{border-radius:0!important}
.card,.steppanel{background:var(--panel);border:1px solid var(--line)}
.pill{border-radius:0;border-color:var(--line);font-family:var(--mono);font-size:11px;text-transform:uppercase;letter-spacing:.08em;padding:4px 10px}
.pill code{text-transform:none;letter-spacing:0}
code{background:#1e161b;border-radius:0;font-family:var(--mono)}
th{font-family:var(--mono);font-size:11px;text-transform:uppercase;letter-spacing:.1em}
th,td{border-bottom-color:var(--line)}tr.pick td{background:#2a0f22}
img,.cmp img,.gal img,.film img,.mx img,img.full,.removed img,.pane{border-radius:0!important}
.tag{color:var(--mid);font-family:var(--mono)}
.log{border-left-color:var(--line)}
.bar{border-radius:0!important;background:var(--line)!important}.bar>div{background:linear-gradient(90deg,var(--acc-deep),var(--acc))!important}
.big{font-weight:900;letter-spacing:-.03em;color:var(--ink)}
/* step buttons: like the site's filter buttons */
.steps button{border-radius:0;font-family:var(--mono);font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.08em;
  padding:6px 11px;background:var(--panel);border:1px solid var(--line);color:var(--mid)}
.steps button.done{background:var(--panel);border-color:var(--line);color:var(--ink)}
.steps button.done:hover{border-color:var(--mid)}
.steps button.done::before{content:"✓ ";color:var(--acc)}
.steps button.now{background:var(--acc);border-color:var(--acc);color:#0a0208}
.steps button.sel{outline:none;border-color:var(--acc);color:var(--acc);box-shadow:inset 0 -2px 0 var(--acc)}
.steps button.now.sel{color:#0a0208;box-shadow:0 0 0 2px var(--bg),0 0 0 3px var(--acc)}
.steppanel:not([hidden]){border-top:2px solid var(--acc)}
.steppanel h3{color:var(--acc)}
.steps button:disabled{opacity:.45}
.steps span.hint{font-family:var(--mono);text-transform:uppercase;letter-spacing:.1em;font-size:10px}
/* inspector */
.insp .chip{border-radius:0;font-family:var(--mono);font-size:11px;letter-spacing:.04em;background:var(--panel);border-color:var(--line)}
.insp .chip:hover{border-color:var(--mid)}
.insp .chip.on{background:transparent;border-color:var(--acc);color:var(--ink)}
.insp .lab{font-family:var(--mono);text-transform:uppercase;letter-spacing:.12em;font-size:10px}
.insp .fact b{font-weight:900}
.insp .film div.on img,.mx img.on{border-color:var(--ink)!important}
.insp .film .star,.mx td.pk img{color:var(--acc);outline-color:var(--acc)}
.insp .pane .lbl,.insp .pane .zr{border-radius:0;font-family:var(--mono);font-size:10px;text-transform:uppercase;letter-spacing:.08em}
.insp input[type=range]{accent-color:var(--mid)}
kbd{border-radius:0;font-family:var(--mono)}
#lb .cap{font-family:var(--mono);font-size:12px}
footer.brand{margin-top:50px;padding-top:14px;border-top:1px solid var(--line);font-family:var(--mono);font-size:11px;
  text-transform:uppercase;letter-spacing:.1em;color:var(--mid);display:flex;gap:10px;align-items:center}
"""
