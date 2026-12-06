"""Make a light, shareable copy of a finished run: its report with every image it shows.

The run folder holds gigabytes (every checkpoint, full-size PNG renders). The copy keeps the report
working offline, with the same tabs and tools, but:
  - images become WebP (long side at most 1024 px), so the copy is tens of MB, not GB;
  - LoRA files are left out (a note says so); the model card is kept;
  - this PC's folder paths are replaced by the project name.
"""

import json
import re
import shutil
from pathlib import Path

from autopilot import config, runs

MAX_SIDE = 1024
QUALITY = 78
ATTR_RE = re.compile(r"""(?:src|href|data-zoom)=(['"])([^'"#?]+)\1""")


def _refs(html: str) -> set[str]:
    """Relative files the page points to: plain attributes plus the paths the inspector JS builds."""
    out = {m.group(2) for m in ATTR_RE.finditer(html)
           if not m.group(2).startswith(("http:", "https:", "data:", "mailto:", "${")) and not m.group(2).endswith("/")}
    m = re.search(r"id='insp-data'>(.*?)</script>", html, re.S)
    if m:
        d = json.loads(m.group(1))
        for h in d.get("have", []):
            col, st, pid, seed = h.split("|")
            name = f"s{st}_{pid}_{seed}"
            out.add(f"{d['root']}/{col}/{name}.png")
            out.add(f"{d['thumbs']}/{col}/{name}.jpg")
    return out


def _copy_image(src: Path, dst: Path) -> None:
    from PIL import Image
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = im.convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        im.save(dst, "WEBP", quality=QUALITY, method=6)


def export(run: runs.Run, out: Path) -> dict:
    s = run.state()
    if "report" not in s.get("steps_done", []):
        raise ValueError("Only a finished run (with its report) can be exported.")
    out = out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"The folder is not empty: {out}")
    html = (run.dir / "report.html").read_text(encoding="utf-8")

    renamed, copied, skipped = {}, 0, []
    for rel in sorted(_refs(html)):
        src = run.dir / rel
        if not src.is_file():
            skipped.append(rel)
            continue
        ext = src.suffix.lower()
        if ext == ".safetensors":
            continue
        if ext in (".png", ".jpg", ".jpeg", ".webp"):
            new = rel[: -len(src.suffix)] + ".webp"
            _copy_image(src, out / new)
            if new != rel:
                renamed[rel] = new
        else:
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out / rel)
        copied += 1

    # the training captions and the model card are small and useful next to the report
    for f in list(run.dataset.glob("*.txt")) + [run.dir / "final" / "MODEL_CARD.md"]:
        if f.is_file():
            dst = out / f.relative_to(run.dir)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)

    for old, new in renamed.items():
        html = html.replace(f"'{old}'", f"'{new}'").replace(f'"{old}"', f'"{new}"')
    js = ".${th?'jpg':'png'}"
    assert js in html, "the inspector's image path changed: update export.py"
    html = html.replace(js, ".webp")  # inspector: full images and thumbnails are WebP here
    html = re.sub(r"<a href='[^']+\.safetensors' download>(.*?)</a>",
                  r"\1 <span class='sub'>(the LoRA file is not included in this example)</span>", html)
    root = str(config.ROOT)
    for form in (root, root.replace("\\", "/"), json.dumps(root)[1:-1]):
        html = html.replace(form, config.ROOT.name)
    (out / "report.html").write_text(html, encoding="utf-8")

    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    return {"ok": True, "out": str(out), "files": copied, "converted_to_webp": len(renamed),
            "size_mb": round(size / 1e6, 1), "missing": skipped[:20]}
