"""Score rendered checkpoints against the training set. Runs in AI Toolkit's Python.

    python score.py --job job.json

job.json:
{
  "lora_type": "style",
  "dataset_dir": "...", "renders_dir": "...",
  "prompts": [{"id": "p1", "plain": "a lighthouse on a cliff", "kind": "trigger" | "leak"}],
  "seeds": [42], "strength": 1.0,
  "checkpoints": ["step_00400", ...]
}

For every checkpoint (and the no-LoRA baseline):
  likeness   how close the trigger renders are to the training images
             (SigLIP for styles, DINOv2 for characters and objects)
  adherence  how well the trigger renders still follow the prompt text (SigLIP)
  leak       how close the renders WITHOUT the trigger are to the training images
Gains are measured against the baseline, so the base model's own look doesn't count.
"""

import argparse
import json
import os

import torch
from PIL import Image

SIGLIP = "google/siglip2-so400m-patch14-384"
DINO = "facebook/dinov2-base"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _vec(out):
    """transformers 5 returns an output object here; older versions a tensor."""
    return out.pooler_output if hasattr(out, "pooler_output") else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    job = json.load(open(ap.parse_args().job, encoding="utf-8"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoImageProcessor, AutoModel, AutoProcessor

    dev = "cuda"
    sig = AutoModel.from_pretrained(SIGLIP, torch_dtype=torch.float16).to(dev).eval()
    sig_proc = AutoProcessor.from_pretrained(SIGLIP)
    dino = AutoModel.from_pretrained(DINO, torch_dtype=torch.float16).to(dev).eval()
    dino_proc = AutoImageProcessor.from_pretrained(DINO)

    @torch.no_grad()
    def img_emb(paths):
        sig_out, dino_out = [], []
        for i in range(0, len(paths), 16):
            ims = [Image.open(p).convert("RGB") for p in paths[i:i + 16]]
            x = sig_proc(images=ims, return_tensors="pt").to(dev)
            e = _vec(sig.get_image_features(pixel_values=x["pixel_values"].half()))
            sig_out.append(torch.nn.functional.normalize(e.float(), dim=-1))
            x = dino_proc(images=ims, return_tensors="pt").to(dev)
            e = dino(pixel_values=x["pixel_values"].half()).last_hidden_state[:, 0]
            dino_out.append(torch.nn.functional.normalize(e.float(), dim=-1))
        return torch.cat(sig_out), torch.cat(dino_out)

    @torch.no_grad()
    def text_emb(texts):
        x = sig_proc(text=texts, padding="max_length", max_length=64, truncation=True,
                     return_tensors="pt").to(dev)
        e = _vec(sig.get_text_features(input_ids=x["input_ids"]))
        return torch.nn.functional.normalize(e.float(), dim=-1)

    ds = [os.path.join(job["dataset_dir"], f) for f in sorted(os.listdir(job["dataset_dir"]))
          if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
    ds_sig, ds_dino = img_emb(ds)
    cen_sig = torch.nn.functional.normalize(ds_sig.mean(0), dim=-1)
    cen_dino = torch.nn.functional.normalize(ds_dino.mean(0), dim=-1)
    use_dino = job["lora_type"] in ("character", "hybrid", "object")

    prompts = job["prompts"]
    trig = [p for p in prompts if p["kind"] == "trigger"]
    leak = [p for p in prompts if p["kind"] == "leak"]
    t_emb = text_emb([p["plain"] for p in trig]) if trig else None
    s = float(job.get("strength", 1.0))

    def files(folder, plist, strength):
        out = []
        for p in plist:
            for seed in job["seeds"]:
                f = os.path.join(job["renders_dir"], folder, f"s{strength:.2f}_{p['id']}_{seed}.png")
                if os.path.exists(f):
                    out.append((p, f))
        return out

    def measure(folder, strength):
        r = {}
        tf = files(folder, trig, strength)
        if tf:
            e_sig, e_dino = img_emb([f for _, f in tf])
            like = (e_dino @ cen_dino) if use_dino else (e_sig @ cen_sig)
            r["likeness"] = like.mean().item()
            r["likeness_style"] = (e_sig @ cen_sig).mean().item()
            r["likeness_subject"] = (e_dino @ cen_dino).mean().item()
            idx = [trig.index(p) for p, _ in tf]
            r["adherence"] = (e_sig * t_emb[idx]).sum(-1).mean().item()
            r["per_prompt_likeness"] = {}
            for (p, _), v in zip(tf, like.tolist()):
                r["per_prompt_likeness"].setdefault(p["id"], []).append(round(v, 4))
        lf = files(folder, leak, strength)
        if lf:
            e_sig, e_dino = img_emb([f for _, f in lf])
            r["leak"] = ((e_dino @ cen_dino) if use_dino else (e_sig @ cen_sig)).mean().item()
        r["images"] = len(tf) + len(lf)
        return r

    base = measure("baseline", 1.0)
    rows = []
    for ck in job["checkpoints"]:
        m = measure(ck, s)
        if not m.get("images"):
            continue
        m["id"] = ck
        if "likeness" in m and "likeness" in base:
            m["likeness_gain"] = m["likeness"] - base["likeness"]
            m["adherence_change"] = m["adherence"] - base["adherence"]
        if "leak" in m and "leak" in base:
            m["leak_gain"] = m["leak"] - base["leak"]
        # suggested balance: strong likeness, small loss of prompt-following, little leak
        m["score"] = (m.get("likeness_gain", 0)
                      - 2.0 * max(0.0, -m.get("adherence_change", 0))
                      - 0.5 * max(0.0, m.get("leak_gain", 0)))
        rows.append(m)

    def rnd(d):
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}

    best = max(rows, key=lambda r: r["score"]) if rows else None
    print(json.dumps({
        "ok": True,
        "metric": "DINOv2 (subject)" if use_dino else "SigLIP 2 (style)",
        "strength": s,
        "dataset_images": len(ds),
        "baseline": rnd({k: v for k, v in base.items() if k != "per_prompt_likeness"}),
        "checkpoints": [rnd(r) for r in rows],
        "suggested": best["id"] if best else None,
    }))


if __name__ == "__main__":
    main()
