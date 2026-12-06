"""Render eval images on Krea 2 Turbo, without a LoRA (baseline) and with each checkpoint.

Runs inside AI Toolkit's Python environment (it reuses AI Toolkit's Krea 2
model code), so call it with that interpreter:

    D:\\ai-toolkit\\venv\\Scripts\\python.exe render_turbo.py --job job.json

job.json:
{
  "ai_toolkit": "<project>/vendor/ai-toolkit",
  "out_dir": ".../renders",
  "width": 1024, "height": 1024, "steps": 8,
  "prompts": [{"id": "p1", "text": "..."}],
  "seeds": [42],
  "baseline": true,
  "loras": [{"id": "step_00400", "path": "....safetensors", "strengths": [1.0]}]
}
or, instead of "loras", several LoRAs used together:
  "mixes": [{"id": "akane_style", "parts": [{"path": "a.safetensors", "strength": 0.8},
                                            {"path": "b.safetensors", "strength": 1.0}]}]

Writes <out_dir>/<id>/s<strength>_<prompt_id>_<seed>.png (baseline goes in
<out_dir>/baseline/), skips images that already exist, and prints one JSON
line at the end.
"""

import argparse
import json
import os
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    args = ap.parse_args()
    with open(args.job, "r", encoding="utf-8") as f:
        job = json.load(f)

    aitk = job["ai_toolkit"]
    sys.path.insert(0, aitk)
    os.chdir(aitk)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    import torch
    from safetensors.torch import load_file
    from toolkit.config_modules import GenerateImageConfig, ModelConfig, NetworkConfig
    from toolkit.lora_special import LoRASpecialNetwork
    from toolkit.util.get_model import get_model_class

    out_dir = os.path.abspath(job["out_dir"])
    W, H, steps = job.get("width", 1024), job.get("height", 1024), job.get("steps", 8)
    cfg_scale = job.get("guidance_scale", 1.0)

    def configs(folder, strength):
        os.makedirs(folder, exist_ok=True)
        todo = []
        for p in job["prompts"]:
            for seed in job["seeds"]:
                path = os.path.join(folder, f"s{strength:.2f}_{p['id']}_{seed}.png")
                if os.path.exists(path):
                    continue
                # the base model never saw the trigger word (it would just print it as
                # text), so the baseline renders the plain prompt
                text = p.get("plain", p["text"]) if folder.endswith("baseline") else p["text"]
                todo.append(GenerateImageConfig(
                    prompt=text, width=W, height=H, num_inference_steps=steps,
                    guidance_scale=cfg_scale, seed=seed, network_multiplier=strength,
                    output_folder=folder, output_ext="png", output_path=path))
        return todo

    # nothing to do? don't load a 12B model for it
    pending = len(configs(os.path.join(out_dir, "baseline"), 1.0)) if job.get("baseline", True) else 0
    for lora in job.get("loras", []):
        for s in lora.get("strengths", [1.0]):
            pending += len(configs(os.path.join(out_dir, lora["id"]), float(s)))
    for mix in job.get("mixes", []):
        pending += len(configs(os.path.join(out_dir, mix["id"]), 1.0))
    if pending == 0:
        print(json.dumps({"ok": True, "images": 0, "note": "all renders already exist", "out_dir": out_dir}))
        return

    t0 = time.time()
    mc = ModelConfig(arch="krea2", dtype="bf16", name_or_path=job.get("model", "krea/Krea-2-Turbo"),
                     quantize=job.get("quantize", True), quantize_te=job.get("quantize", True),
                     qtype="qfloat8", qtype_te="qfloat8")
    Model = get_model_class(mc)
    sd = Model(device="cuda", model_config=mc, dtype="bf16", noise_scheduler=Model.get_train_scheduler())
    sd.load_model()
    load_s = time.time() - t0

    written = 0
    t1 = time.time()
    # 1) baseline, before any LoRA is attached to the model
    if job.get("baseline", True):
        sd.network = None
        cfgs = configs(os.path.join(out_dir, "baseline"), 1.0)
        if cfgs:
            sd.generate_images(cfgs)
            written += len(cfgs)

    # 2) one LoRA network, weights swapped per checkpoint (all checkpoints share a rank)
    net = None
    for lora in job.get("loras", []):
        state = load_file(lora["path"])
        state = {k.replace("diffusion_model.", "transformer."): v for k, v in state.items()}
        dim = int(next(v for k, v in state.items() if k.endswith("lora_A.weight")).shape[0])
        if net is None:
            cfg = NetworkConfig(type="lora", linear=dim, linear_alpha=dim, transformer_only=True)
            LoRASpecialNetwork.LORA_PREFIX_UNET = "lora_transformer"
            net = LoRASpecialNetwork(
                text_encoder=None, unet=sd.model, lora_dim=dim, multiplier=1.0, alpha=dim,
                train_unet=True, train_text_encoder=False, network_config=cfg, network_type="lora",
                transformer_only=True, is_transformer=True, target_lin_modules=sd.target_lora_modules)
            net.apply_to(None, sd.model, apply_text_encoder=False, apply_unet=True)
            net.force_to(sd.device_torch, dtype=sd.torch_dtype)
            net._update_torch_multiplier()
            net.can_merge_in = False
            sd.network = net
        net.load_weights(state)
        for s in lora.get("strengths", [1.0]):
            cfgs = configs(os.path.join(out_dir, lora["id"]), float(s))
            if cfgs:
                sd.generate_images(cfgs)
                written += len(cfgs)
        del state
        torch.cuda.empty_cache()

    # 3) several LoRAs at once ("mixes"): stacked into one network by joining their ranks,
    #    each part's strength baked into its A matrices. B1·(s1·A1) + B2·(s2·A2) is exactly
    #    what loading both LoRAs side by side gives. Needs alpha == rank in every part.
    if job.get("mixes"):
        if job.get("loras"):
            raise SystemExit("A job renders either 'loras' or 'mixes', not both.")
        for mix in job["mixes"]:
            parts = [(load_file(p["path"]), float(p.get("strength", 1.0))) for p in mix["parts"]]
            mods = sorted({k[:-len(".lora_A.weight")] for st, _ in parts for k in st if k.endswith(".lora_A.weight")})
            state = {}
            for m in mods:
                A, B = [], []
                for st, s in parts:
                    if m + ".lora_A.weight" in st:
                        A.append(st[m + ".lora_A.weight"].float() * s)
                        B.append(st[m + ".lora_B.weight"].float())
                key = m.replace("diffusion_model.", "transformer.")
                state[key + ".lora_A.weight"] = torch.cat(A, 0).to(torch.bfloat16)
                state[key + ".lora_B.weight"] = torch.cat(B, 1).to(torch.bfloat16)
            dim = sum(int(next(v for k, v in st.items() if k.endswith("lora_A.weight")).shape[0]) for st, _ in parts)
            cfg = NetworkConfig(type="lora", linear=dim, linear_alpha=dim, transformer_only=True)
            LoRASpecialNetwork.LORA_PREFIX_UNET = "lora_transformer"
            net = LoRASpecialNetwork(
                text_encoder=None, unet=sd.model, lora_dim=dim, multiplier=1.0, alpha=dim,
                train_unet=True, train_text_encoder=False, network_config=cfg, network_type="lora",
                transformer_only=True, is_transformer=True, target_lin_modules=sd.target_lora_modules)
            net.apply_to(None, sd.model, apply_text_encoder=False, apply_unet=True)
            net.force_to(sd.device_torch, dtype=sd.torch_dtype)
            net._update_torch_multiplier()
            net.can_merge_in = False
            sd.network = net
            net.load_weights(state)
            cfgs = configs(os.path.join(out_dir, mix["id"]), 1.0)
            if cfgs:
                sd.generate_images(cfgs)
                written += len(cfgs)
            del parts, state
            torch.cuda.empty_cache()

    print(json.dumps({
        "ok": True,
        "load_seconds": round(load_s, 1),
        "render_seconds": round(time.time() - t1, 1),
        "images": written,
        "out_dir": out_dir,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
    }))


if __name__ == "__main__":
    main()
