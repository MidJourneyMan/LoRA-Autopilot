"""Render eval images on Krea 2 Turbo, with and without LoRA checkpoints.

Runs inside AI Toolkit's Python environment (it reuses AI Toolkit's Krea 2
model code), so call it with that interpreter:

    D:\\ai-toolkit\\venv\\Scripts\\python.exe render_turbo.py --job job.json

job.json:
{
  "ai_toolkit": "D:/ai-toolkit",
  "out_dir": "runs/x/renders",
  "width": 1024, "height": 1024, "steps": 8,
  "prompts": [{"id": "p1", "text": "..."}],
  "seeds": [42, 7],
  "baseline": true,
  "loras": [{"id": "step_0030", "path": "....safetensors", "strengths": [1.0]}]
}

Writes <out_dir>/<lora_id>/s<strength>_<prompt_id>_<seed>.png (baseline goes
in <out_dir>/baseline/) and prints one JSON summary line at the end.
"""

import argparse
import json
import os
import sys
import time


def build_network(sd, lora_path, NetworkConfig, LoRASpecialNetwork, load_file):
    state = load_file(lora_path)
    dim_key = next(k for k in state if k.endswith("lora_A.weight"))
    dim = int(state[dim_key].shape[0])
    state = {k.replace("diffusion_model.", "transformer."): v for k, v in state.items()}

    cfg = NetworkConfig(type="lora", linear=dim, linear_alpha=dim, transformer_only=True)
    LoRASpecialNetwork.LORA_PREFIX_UNET = "lora_transformer"
    net = LoRASpecialNetwork(
        text_encoder=None,
        unet=sd.model,
        lora_dim=cfg.linear,
        multiplier=1.0,
        alpha=cfg.linear_alpha,
        train_unet=True,
        train_text_encoder=False,
        network_config=cfg,
        network_type=cfg.type,
        transformer_only=True,
        is_transformer=True,
        target_lin_modules=sd.target_lora_modules,
    )
    net.apply_to(None, sd.model, apply_text_encoder=False, apply_unet=True)
    net.force_to(sd.device_torch, dtype=sd.torch_dtype)
    net._update_torch_multiplier()
    net.load_weights(state)
    net.can_merge_in = False  # keep weights separate so we can switch LoRAs
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    args = ap.parse_args()
    with open(args.job, "r", encoding="utf-8") as f:
        job = json.load(f)

    aitk = job.get("ai_toolkit", "D:/ai-toolkit")
    sys.path.insert(0, aitk)
    os.chdir(aitk)

    import torch
    from safetensors.torch import load_file
    from toolkit.config_modules import GenerateImageConfig, ModelConfig, NetworkConfig
    from toolkit.lora_special import LoRASpecialNetwork
    from toolkit.util.get_model import get_model_class

    t0 = time.time()
    mc = ModelConfig(
        arch="krea2",
        dtype="bf16",
        name_or_path=job.get("model", "krea/Krea-2-Turbo"),
        quantize=job.get("quantize", True),
        quantize_te=job.get("quantize", True),
        qtype="qfloat8",
        qtype_te="qfloat8",
    )
    Model = get_model_class(mc)
    sd = Model(device="cuda", model_config=mc, dtype="bf16",
               noise_scheduler=Model.get_train_scheduler())
    sd.load_model()
    load_s = time.time() - t0

    out_dir = os.path.abspath(job["out_dir"])
    W, H, steps = job.get("width", 1024), job.get("height", 1024), job.get("steps", 8)
    cfg_scale = job.get("guidance_scale", 1.0)

    def configs(folder, strength):
        os.makedirs(folder, exist_ok=True)
        out = []
        for p in job["prompts"]:
            for seed in job["seeds"]:
                out.append(GenerateImageConfig(
                    prompt=p["text"], width=W, height=H,
                    num_inference_steps=steps, guidance_scale=cfg_scale,
                    seed=seed, network_multiplier=strength,
                    output_folder=folder, output_ext="png",
                    output_path=os.path.join(folder, f"s{strength:.2f}_{p['id']}_{seed}.png"),
                ))
        return out

    written = []
    t1 = time.time()
    if job.get("baseline", True):
        sd.network = None
        cfgs = configs(os.path.join(out_dir, "baseline"), 1.0)
        sd.generate_images(cfgs)
        written += [c.output_path for c in cfgs]

    for lora in job.get("loras", []):
        net = build_network(sd, lora["path"], NetworkConfig, LoRASpecialNetwork, load_file)
        sd.network = net
        for s in lora.get("strengths", [1.0]):
            cfgs = configs(os.path.join(out_dir, lora["id"]), float(s))
            sd.generate_images(cfgs)
            written += [c.output_path for c in cfgs]
        # detach this LoRA before the next one
        net.is_active = False
        for m in getattr(net, "unet_loras", []):
            if hasattr(m, "org_module") and hasattr(m, "org_forward"):
                m.org_module[0].forward = m.org_forward
        sd.network = None
        del net
        torch.cuda.empty_cache()

    print(json.dumps({
        "ok": True,
        "load_seconds": round(load_s, 1),
        "render_seconds": round(time.time() - t1, 1),
        "images": len(written),
        "out_dir": out_dir,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
    }))


if __name__ == "__main__":
    main()
