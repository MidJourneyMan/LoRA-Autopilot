"""Make the README pictures from the real example run, so they can never disagree with it.

  docs/img/banner.png  name, pitch, one training image next to two results, and numbers read
                       from examples/akane (its model card and its rendered checkpoints).
  docs/img/report.png  the top of the example's real report, as a browser shows it.

Run from the project folder:  .venv\\Scripts\\python scripts\\make_readme_images.py
Needs Pillow, the Segoe UI fonts (Windows) and Microsoft Edge (for report.png).
"""

import re
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples" / "akane"
OUT = ROOT / "docs" / "img"
FONTS = Path("C:/Windows/Fonts")
EDGE = Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")

PAPER, INK, MID = (5, 3, 5), (239, 236, 231), (141, 138, 146)
ACCENT, ACCENT_DEEP = (245, 38, 201), (175, 25, 84)  # the project's own colors (autopilot/theme.py)
PITCH = "Drop in one folder of images, or several. Go to bed. Wake up to trained, tested Krea 2 LoRAs."


def facts() -> dict:
    """Numbers for the banner, read from the example run's own files."""
    card = (EX / "final" / "MODEL_CARD.md").read_text(encoding="utf-8")
    images = int(re.search(r"\*\*Training images:\*\* (\d+)", card).group(1))
    step = int(re.search(r"\*\*Checkpoint:\*\* step_0*(\d+)", card).group(1))
    gain = float(re.search(r"likeness gain ([+-][\d.]+)", card).group(1))
    tested = sum(1 for d in (EX / "renders").iterdir() if d.is_dir() and d.name.startswith("step_"))
    return {"images": images, "step": step, "gain": gain, "tested": tested}


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / name), size)


def card(path: Path, h: int) -> Image.Image:
    im = Image.open(path).convert("RGB")
    return im.resize((round(im.width * h / im.height), h), Image.LANCZOS)


def banner() -> Path:
    f = facts()
    W, H = 1600, 640
    im = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(im)

    # pictures on the right: one training image, an arrow, two results made with the finished LoRA
    ph = 360
    train = card(sorted((EX / "dataset").glob("*.webp"))[0], ph)
    res1 = card(ROOT / "examples" / "gallery" / "akane" / "portrait.jpg", ph)
    res2 = card(ROOT / "examples" / "gallery" / "akane_style" / "cliff.jpg", ph)
    gap, arrow = 18, 70
    x = W - 60 - (train.width + arrow + res1.width + gap + res2.width)
    y = 170
    small, label = font("segoeui.ttf", 22), font("segoeuib.ttf", 22)
    im.paste(train, (x, y))
    d.text((x, y + ph + 12), f"1 of the {f['images']} training images", font=small, fill=MID)
    ax = x + train.width + 14
    d.line((ax, y + ph // 2, ax + arrow - 28, y + ph // 2), fill=ACCENT, width=5)
    d.polygon([(ax + arrow - 28, y + ph // 2 - 13), (ax + arrow - 10, y + ph // 2),
               (ax + arrow - 28, y + ph // 2 + 13)], fill=ACCENT)
    rx = x + train.width + arrow
    im.paste(res1, (rx, y))
    im.paste(res2, (rx + res1.width + gap, y))
    d.text((rx, y + ph + 12), "New pictures made with the finished LoRA", font=small, fill=MID)
    for (px, pim) in ((rx, res1), (rx + res1.width + gap, res2)):
        d.rectangle((px - 3, y - 3, px + pim.width + 2, y + ph + 2), outline=ACCENT, width=3)

    # text on the left
    tx, tw = 60, x - 100
    title = font("segoeuib.ttf", 76)
    tb = d.textbbox((0, 0), "LoRA Autopilot", font=title)
    grad = Image.new("RGB", (tb[2], tb[3]))
    gd = ImageDraw.Draw(grad)
    for i in range(tb[2]):
        t = i / max(1, tb[2] - 1)
        gd.line((i, 0, i, tb[3]), fill=tuple(round(a + (b - a) * t) for a, b in zip(ACCENT, ACCENT_DEEP)))
    mask = Image.new("L", grad.size, 0)
    ImageDraw.Draw(mask).text((0, 0), "LoRA Autopilot", font=title, fill=255)
    im.paste(grad, (tx, 70), mask)

    body = font("segoeui.ttf", 34)
    words, lines, cur = PITCH.split(), [], ""
    for w in words:
        test = (cur + " " + w).strip()
        if d.textlength(test, font=body) > tw:
            lines.append(cur)
            cur = w
        else:
            cur = test
    lines.append(cur)
    ty = 190
    for ln in lines:
        d.text((tx, ty), ln, font=body, fill=INK)
        ty += 48

    stats = [f"{f['tested']} checkpoints tested", f"step {f['step']} picked",
             f"likeness {f['gain']:+.2f} vs. the base model", "nobody at the PC"]
    ty += 28
    for s in stats:
        d.ellipse((tx, ty + 12, tx + 12, ty + 24), fill=ACCENT)
        d.text((tx + 26, ty), s, font=label, fill=INK)
        ty += 40
    d.text((tx, H - 56), "Perplexity Portable Computer · PPLX 27B · everything on one PC",
           font=small, fill=MID)

    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "banner.png"
    im.save(p, optimize=True)
    return p


def report_shot() -> Path:
    p = OUT / "report.png"
    url = (EX / "report.html").resolve().as_uri()
    subprocess.run([str(EDGE), "--headless=new", "--disable-gpu", "--hide-scrollbars",
                    "--window-size=1400,1000", f"--screenshot={p}", url], check=True, capture_output=True)
    Image.open(p).convert("RGB").save(p, optimize=True)
    return p


if __name__ == "__main__":
    print(facts())
    print(banner())
    print(report_shot())
