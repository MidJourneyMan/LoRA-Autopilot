"""Captioning with the local vision model, one rule set per LoRA type."""

import re
import time
from pathlib import Path

from autopilot import images, vision

PROMPTS = Path(__file__).parent / "prompts"
TYPES = ("style", "character", "hybrid", "object")
# hybrid = character + style: the LoRA learns the character AND the look of the set
ALIASES = {"character+style": "hybrid", "character + style": "hybrid", "style+character": "hybrid",
           "character and style": "hybrid", "characterstyle": "hybrid"}


# Character-like types learn the face, hair and body from the images: captions must not name them.
IDENTITY_TYPES = ("character", "hybrid")
_COLORS = (r"black|blonde?|brown|brunette|red|ginger|auburn|white|silver|gr[ae]y|blue|green|pink|purple|"
           r"violet|golden|gold|amber|hazel|dark|light|long|short|shoulder-length|straight|wavy|curly")
TRAITS = re.compile(rf"\b(?:(?:{_COLORS})[- ](?:hair(?:ed)?|eyes?|bangs|ponytail|braids?)|"
                    rf"(?:pale|fair|tan(?:ned)?|dark|light|olive) skin|freckles|eye colou?r|hair colou?r)\b", re.I)
NOTE_TRAITS = re.compile(r"\b(?:hair|hairstyle|eyes?|eye colou?r|skin|face shape|body type|ethnicity|freckles)\b", re.I)


def find_traits(text: str, lora_type) -> str | None:
    if lora_type not in IDENTITY_TYPES:
        return None
    m = TRAITS.search(text or "")
    return m.group(0) if m else None


def trait_problems(folder: Path, lora_type) -> list[dict]:
    out = []
    for it in read_all(folder):
        hit = find_traits(it["caption"], lora_type)
        if hit:
            out.append({"file": it["file"], "found": hit})
    return out


def label(t) -> str:
    """How a type reads to people: 'hybrid' -> 'character + style'."""
    return "character + style" if t == "hybrid" else (t or "")


def norm_type(t: str) -> str:
    t = (t or "").strip().lower()
    return ALIASES.get(t, t)


def _banned(lora_type: str) -> list[str]:
    p = PROMPTS / f"banned_{lora_type}.txt"
    if not p.exists():
        return []
    lines = [l.strip() for l in p.read_text(encoding="utf-8").splitlines()]
    # longest first so "in anime style" goes before "anime style"
    return sorted((l for l in lines if l and not l.startswith("#")), key=len, reverse=True)


def prompt_for(lora_type: str, trigger: str, note: str = "") -> str:
    tmpl = (PROMPTS / f"caption_{lora_type}.txt").read_text(encoding="utf-8")
    note_line = f"Extra guidance from the agent: {note}\n" if note else ""
    return tmpl.replace("{trigger}", trigger).replace("{note}", note_line)


def clean(text: str, lora_type: str, trigger: str) -> str:
    t = text.strip().strip('"').strip()
    t = re.sub(r"\s+", " ", t)
    for phrase in _banned(lora_type):
        t = re.sub(re.escape(phrase), "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s+([,.;:])", r"\1", t)
    t = re.sub(r"\s{2,}", " ", t).strip(" ,;")
    # the trigger word always leads, spelled exactly as chosen (never "Mjmvctr")
    if t.lower().startswith(trigger.lower()):
        t = t[len(trigger):].lstrip(" ,")
        joiner = ", " if lora_type == "style" else " "
    else:
        joiner = ", "
    if t and lora_type == "style" and not (len(t) > 1 and t[1].isupper()):
        t = t[0].lower() + t[1:]  # "zqx, a woman ..." reads as one prompt
    return f"{trigger}{joiner}{t}" if t else trigger


def caption_folder(folder: Path, lora_type: str, trigger: str, note: str = "",
                   overwrite: bool = False, fresh_after: float | None = None,
                   deadline: float | None = None) -> dict:
    """Caption every image. With `overwrite`, captions written after `fresh_after` count as done
    (one pass can span several calls). Stops (after at least one) once `deadline` passes."""
    if lora_type not in TYPES:
        raise ValueError(f"type must be one of {TYPES}")
    prompt = prompt_for(lora_type, trigger, note)
    done, skipped, failed = [], [], []
    t0 = time.time()
    todo = []
    for p in images.list_images(folder):
        txt = p.with_suffix(".txt")
        fresh = txt.exists() and (not overwrite or (fresh_after and txt.stat().st_mtime >= fresh_after))
        (skipped if fresh else todo).append(p.name if fresh else p)
    for p in todo:
        if deadline and (done or failed) and time.time() > deadline:
            break
        txt = p.with_suffix(".txt")
        try:
            raw = vision.ask([p], prompt, max_tokens=300, max_side=1024)
            cap = clean(raw, lora_type, trigger)
            txt.write_text(cap, encoding="utf-8")
            done.append({"file": p.name, "caption": cap})
        except Exception as e:
            failed.append({"file": p.name, "error": str(e)[:200]})
    return {
        "captioned": len(done),
        "left": len(todo) - len(done) - len(failed),
        "skipped_existing": len(skipped),
        "failed": failed,
        "seconds": round(time.time() - t0, 1),
        "samples": done[:3],
    }


def read_all(folder: Path) -> list[dict]:
    out = []
    for p in images.list_images(folder):
        txt = p.with_suffix(".txt")
        out.append({"file": p.name, "caption": txt.read_text(encoding="utf-8") if txt.exists() else None})
    return out
