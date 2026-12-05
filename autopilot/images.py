"""Image checks that need no AI: size, shape, sharpness, duplicates, contact sheets."""

import hashlib
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MIN_SIDE_FOR_1024 = 768  # smaller than this gets upscaled a lot at 1024 training


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _open_rgb(p: Path) -> Image.Image:
    im = Image.open(p)
    im = ImageOps.exif_transpose(im)
    return im.convert("RGB")


def sharpness(im: Image.Image) -> float:
    """Variance of the Laplacian on a 512px grayscale copy. Higher = sharper."""
    g = im.convert("L")
    g.thumbnail((512, 512))
    a = np.asarray(g, dtype=np.float32)
    lap = (-4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:])
    return float(lap.var())


def dhash(im: Image.Image, size: int = 8) -> int:
    g = im.convert("L").resize((size + 1, size), Image.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def _aspect_label(w: int, h: int) -> str:
    r = w / h
    for label, val in (("1:1", 1.0), ("4:5", 0.8), ("5:4", 1.25), ("3:4", 0.75), ("4:3", 1.333),
                       ("2:3", 0.667), ("3:2", 1.5), ("9:16", 0.5625), ("16:9", 1.778)):
        if abs(r - val) / val < 0.04:
            return label
    return "portrait" if r < 1 else "landscape"


def scan(folder: Path, dup_threshold: int = 6) -> dict:
    files = list_images(folder)
    rows, hashes = [], []
    for i, p in enumerate(files, 1):
        try:
            im = _open_rgb(p)
        except Exception as e:  # unreadable file
            rows.append({"n": i, "file": p.name, "error": f"cannot open: {e}"})
            hashes.append(None)
            continue
        w, h = im.size
        md5 = hashlib.md5(p.read_bytes()).hexdigest()
        rows.append({
            "n": i, "file": p.name, "width": w, "height": h,
            "aspect": _aspect_label(w, h), "sharpness": round(sharpness(im), 1),
            "small": min(w, h) < MIN_SIDE_FOR_1024,
        })
        hashes.append((md5, dhash(im)))

    # duplicate groups: exact (same bytes) or near (dHash Hamming distance)
    groups, seen = [], set()
    for i in range(len(files)):
        if hashes[i] is None or i in seen:
            continue
        g = [i]
        for j in range(i + 1, len(files)):
            if hashes[j] is None or j in seen:
                continue
            exact = hashes[i][0] == hashes[j][0]
            near = bin(hashes[i][1] ^ hashes[j][1]).count("1") <= dup_threshold
            if exact or near:
                g.append(j)
        if len(g) > 1:
            seen.update(g)
            groups.append([files[k].name for k in g])

    ok = [r for r in rows if "error" not in r]
    sharp = sorted(r["sharpness"] for r in ok)
    median = sharp[len(sharp) // 2] if sharp else 0
    soft = [r["file"] for r in ok if median and r["sharpness"] < 0.25 * median]
    for r in ok:
        r["sharpness_vs_median"] = round(r["sharpness"] / median, 2) if median else None

    aspects: dict[str, int] = {}
    for r in ok:
        aspects[r["aspect"]] = aspects.get(r["aspect"], 0) + 1

    return {
        "folder": str(folder),
        "count": len(files),
        "readable": len(ok),
        "unreadable": [r["file"] for r in rows if "error" in r],
        "min_side": min((min(r["width"], r["height"]) for r in ok), default=0),
        "median_size": _median_size(ok),
        "aspects": aspects,
        "small_images": [r["file"] for r in ok if r["small"]],
        "much_softer_than_set": soft,
        "duplicate_groups": groups,
        "images": rows,
    }


def _median_size(rows: list) -> str:
    if not rows:
        return ""
    ws = sorted(r["width"] for r in rows)
    hs = sorted(r["height"] for r in rows)
    return f"{ws[len(ws) // 2]}x{hs[len(hs) // 2]}"


def _font(size: int):
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def contact_sheets(files: list[Path], out_dir: Path, cell: int = 320, cols: int = 6,
                   per_sheet: int = 36, prefix: str = "sheet") -> list[Path]:
    """Grids of thumbnails, each labelled with its number and file name."""
    out_dir.mkdir(parents=True, exist_ok=True)
    font = _font(max(14, cell // 14))
    # cell shape follows the set's typical aspect ratio (no wasted space on wide sets)
    ratios = []
    for p in files[:60]:
        try:
            w, h = Image.open(p).size
            ratios.append(w / h)
        except Exception:
            pass
    ratio = min(2.0, max(0.5, sorted(ratios)[len(ratios) // 2])) if ratios else 1.0
    cw, ch = (cell, int(cell / ratio)) if ratio >= 1 else (int(cell * ratio), cell)
    paths = []
    for s in range(0, len(files), per_sheet):
        chunk = files[s:s + per_sheet]
        rows = math.ceil(len(chunk) / cols)
        label_h = max(22, cell // 11)
        sheet = Image.new("RGB", (cols * cw, rows * (ch + label_h)), (18, 18, 18))
        draw = ImageDraw.Draw(sheet)
        for k, p in enumerate(chunk):
            n = s + k + 1
            x, y = (k % cols) * cw, (k // cols) * (ch + label_h)
            try:
                im = _open_rgb(p)
                im.thumbnail((cw - 6, ch - 6))
                sheet.paste(im, (x + (cw - im.width) // 2, y + (ch - im.height) // 2))
            except Exception:
                draw.text((x + 10, y + ch // 2), "unreadable", fill=(255, 80, 80), font=font)
            label = f"{n}. {p.stem}"
            while len(label) > 4 and draw.textlength(label, font=font) > cw - 10:
                label = label[:-2]
            draw.text((x + 6, y + ch), label, fill=(235, 235, 235), font=font)
        path = out_dir / f"{prefix}_{s // per_sheet + 1:02d}.jpg"
        sheet.save(path, quality=88)
        paths.append(path)
    return paths


def crop(path: Path, box: tuple[float, float, float, float]) -> tuple[int, int]:
    """Crop in place. box = (left, top, right, bottom) in pixels, or 0..1 fractions."""
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    w, h = im.size
    l, t, r, b = box
    if max(box) <= 1.0:
        l, t, r, b = l * w, t * h, r * w, b * h
    l, t, r, b = (int(round(v)) for v in (l, t, r, b))
    if not (0 <= l < r <= w and 0 <= t < b <= h):
        raise ValueError(f"crop box {box} is outside the {w}x{h} image")
    out = im.crop((l, t, r, b))
    if path.suffix.lower() in (".jpg", ".jpeg", ".webp"):
        out.save(path, quality=95)
    else:
        out.save(path)
    return out.size


def to_jpeg_b64(path: Path, max_side: int = 768) -> str:
    import base64
    import io
    im = _open_rgb(path)
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()
