"""Trigger word test: which made-up word means nothing to the base model?

Even made-up words carry meaning: the model reads them as pieces, and the pieces can pull it
toward a look (in tests, 'zkrvt' drew one green-haired anime girl, 'knchrtr' one young man,
'mrkvn' ordinary people). A LoRA trained on such a word has to fight that meaning. So each
candidate is drawn with the base model (Krea 2 Turbo, no LoRA) in the same prompts as a plain
reference word, and measured with SigLIP: the closer its images are to the reference images
(same prompt, same seed), the less the word means. Runs in AI Toolkit's Python.

    python trigger_test.py --job <job.json>

job.json: {"ai_toolkit": ..., "out_dir": ..., "candidates": [...], "reference": "a person",
           "prompts": ["close-up portrait of {} smiling", ...], "seeds": [42]}
Writes <out_dir>/result.json: {"ok", "scores": [{"word", "similarity", "images"}], ...}
"""

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SIGLIP = "google/siglip2-so400m-patch14-384"


def _vec(out):
    return out.pooler_output if hasattr(out, "pooler_output") else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    job_path = ap.parse_args().job
    job = json.load(open(job_path, encoding="utf-8"))
    out = job["out_dir"]
    words = [job["reference"], *job["candidates"]]

    def pid(w, i):
        return f"{w.replace(' ', '_')}-{i}"

    # 1) draw every word with the base model, same prompts and seeds
    render = {"ai_toolkit": job["ai_toolkit"], "out_dir": out, "width": 1024, "height": 1024, "steps": 8,
              "guidance_scale": 1.0, "seeds": job["seeds"], "baseline": True, "loras": [],
              "prompts": [{"id": pid(w, i), "text": p.format(w), "plain": p.format(w)}
                          for w in words for i, p in enumerate(job["prompts"])]}
    rj = os.path.join(out, "render.json")
    json.dump(render, open(rj, "w", encoding="utf-8"), indent=1)
    r = subprocess.run([sys.executable, os.path.join(HERE, "render_turbo.py"), "--job", rj])
    if r.returncode != 0:
        json.dump({"ok": False, "error": "render failed"}, open(os.path.join(out, "result.json"), "w"))
        sys.exit(1)

    # 2) how close is each word's image to the reference image with the same prompt and seed?
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor
    sig = AutoModel.from_pretrained(SIGLIP, dtype=torch.float16).to("cuda").eval()
    proc = AutoProcessor.from_pretrained(SIGLIP)

    def files(w):
        return [os.path.join(out, "baseline", f"s1.00_{pid(w, i)}_{s}.png")
                for i in range(len(job["prompts"])) for s in job["seeds"]]

    @torch.no_grad()
    def emb(paths):
        ims = [Image.open(p).convert("RGB") for p in paths]
        x = proc(images=ims, return_tensors="pt").to("cuda")
        e = _vec(sig.get_image_features(pixel_values=x["pixel_values"].half()))
        return torch.nn.functional.normalize(e.float(), dim=-1)

    ref = emb(files(job["reference"]))
    scores = []
    for w in job["candidates"]:
        sim = float((emb(files(w)) * ref).sum(-1).mean())
        scores.append({"word": w, "similarity": round(sim, 3), "images": files(w)})
    scores.sort(key=lambda x: -x["similarity"])
    json.dump({"ok": True, "reference": job["reference"], "reference_images": files(job["reference"]),
               "prompts": job["prompts"], "scores": scores},
              open(os.path.join(out, "result.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps({"ok": True, "best": scores[0]["word"] if scores else None}))


if __name__ == "__main__":
    main()
