"""Training settings for a Krea 2 Raw LoRA, each with a plain reason.

Written for this project. The numbers come from measurements on this PC
(RTX PRO 6000, 96 GB, with PPLX 27B loaded next to training) and from
common LoRA practice for 12B flow-matching DiTs. The agent may override any
value with `tune`, which logs why.
"""

import math

# Measured on the RTX PRO 6000 with Krea 2 Raw in 8-bit (qfloat8), 1024px,
# gradient checkpointing, rank 32, adamw8bit, EMA on. Peak VRAM of training
# alone (PPLX 27B's ~45 GB not included) and seconds per step.
MEASURED = {
    # batch: (peak_gb, sec_per_step)   measured Dec 4, 2026
    1: (25.0, 2.8),
    2: (31.5, 6.0),
    4: (43.7, 11.3),
}
# Time per IMAGE is the same at every batch size on this GPU (~2.8 to 3.0 s), so a
# bigger batch buys nothing but risk. Batch 2 is the default: smoother updates
# than 1, and 15+ GB of headroom next to the agent's model.
PREFERRED_BATCH = 2
VRAM_MARGIN_GB = 5.0

TYPE_DEFAULTS = {
    #            rank, lr,     views per image, why rank, why lr
    "style":     (32, 2e-4, 80,
                  "A whole visual style (palette, lighting, rendering) needs more capacity than one subject.",
                  "Styles are spread across many details and learn slowly at low rates; 2e-4 forms the look within a normal run."),
    "character": (32, 1e-4, 100,
                  "Enough capacity for a face and outfit details without memorising backgrounds.",
                  "Identity overfits fast; 1e-4 learns the face steadily and keeps the model flexible."),
    "hybrid":    (32, 1e-4, 110,
                  "Room for a character and a whole look at once.",
                  "Identity overfits fast; 1e-4 keeps it steady while the look forms over a few more views."),
    "object":    (16, 1.5e-4, 90,
                  "One object's design is a narrow concept; a small rank avoids learning the backgrounds too.",
                  "A middle rate: objects need precise details but overfit to their usual setting if pushed."),
}


# Below this many images, each one is seen more often. Measured: the Akane character + style run
# (10 images) scored best at step 1600 of 2000 at batch 1, about 160 views per image.
SMALL_SET = 20
SMALL_SET_BOOST = 1.6
MULTI_RES = [512, 768]  # extra sizes added below the main resolution for small sets


def _round(x: int, step: int = 50) -> int:
    return max(step, int(round(x / step)) * step)


def recommend(n_images: int, lora_type: str, min_side: int, free_vram_gb: float,
              preset: str = "full") -> dict:
    if lora_type not in TYPE_DEFAULTS:
        raise ValueError(f"unknown LoRA type {lora_type!r}")
    rank, lr, views, why_rank, why_lr = TYPE_DEFAULTS[lora_type]
    s = {}

    def put(key, value, why):
        s[key] = {"value": value, "why": why}

    # resolution
    if min_side >= 768:
        put("resolution", 1024, f"Smallest image side is {min_side}px, enough for Krea 2's native 1024px.")
    else:
        put("resolution", 768, f"Smallest image side is only {min_side}px; training at 1024 would upscale and blur them.")

    # memory: 8-bit base model when the agent's model shares the GPU
    quant = free_vram_gb < 70
    put("quantize", quant,
        f"{free_vram_gb:.0f} GB free with the agent's model loaded, so Krea 2 is held in 8-bit to fit."
        if quant else f"{free_vram_gb:.0f} GB free, enough to train Krea 2 in full precision.")

    # batch: the preferred size if it fits with a margin, else smaller
    batch = 1
    for b in sorted(MEASURED):
        if b <= PREFERRED_BATCH and MEASURED[b][0] + VRAM_MARGIN_GB <= free_vram_gb and b <= max(1, n_images // 4):
            batch = b
    peak, sec = MEASURED[batch]
    put("batch_size", batch,
        f"Batch {batch} peaks near {peak:.0f} GB, leaving {free_vram_gb - peak:.0f} GB spare of {free_vram_gb:.0f} GB free. "
        "Bigger batches are no faster per image on this GPU, so the safer size wins.")

    put("rank", rank, why_rank)
    put("learning_rate", lr, why_lr)

    # steps from "how many times the model sees each image"
    small = n_images < SMALL_SET
    if small and preset != "quick":
        views = round(views * SMALL_SET_BOOST)
    if preset == "quick":
        steps, save_every = 300, 100
        put("steps", steps, "Quick demo preset: a short run that shows the whole loop, not a finished LoRA.")
    else:
        raw = math.ceil(n_images * views / batch)
        steps = min(4000, max(600, _round(raw)))
        clamp = "" if steps == _round(raw) else f" (clamped from {_round(raw)} to stay between 600 and 4000)"
        put("steps", steps,
            f"{n_images} images x {views} views each / batch {batch} = {raw} steps{clamp}. "
            + (f"A small set: each image is seen more often (a 10-image test peaked near 160 views per image). "
               "Going long is safe because the best checkpoint is picked from the tests, not the last one."
               if small else f"{captions_label(lora_type).capitalize()} LoRAs usually settle around {views} views per image."))
        save_every = _round(steps / 10)
    put("save_every", save_every,
        f"A checkpoint every {save_every} steps gives about {steps // save_every} to compare, "
        "so the best point can be picked instead of guessed.")

    # more variety from the same images
    if lora_type == "style":
        put("flip", True, "Mirrored copies double the variety, and a style looks the same mirrored.")
    else:
        put("flip", False, "Off until checked: mirroring also flips one-sided details (hair parted on one side, a scar, "
                           "a logo, text). Look at the images and turn it on if nothing is one-sided.")
    multi = small and s["resolution"]["value"] == 1024
    put("multi_res", multi,
        "A small set: every image is also trained at 512 and 768 px, which adds variety and teaches the subject at "
        "different sizes." if multi else
        "Enough images for variety, or images too small for extra sizes: one size only." )

    put("caption_dropout", 0.05,
        "5% of steps train with an empty caption, so the LoRA also learns the concept itself, not only the words.")
    put("ema", 0.99, "EMA smooths the weights across steps; checkpoints are steadier and less noisy.")
    put("optimizer", "adamw8bit", "Standard LoRA optimizer, 8-bit to save memory.")

    est_min = steps * sec / 60
    return {
        "preset": preset,
        "settings": s,
        "estimate": {
            "sec_per_step": sec,
            "train_minutes": round(est_min),
            "checkpoints": steps // save_every,
        },
    }


def captions_label(t: str) -> str:
    from autopilot import captions
    return captions.label(t)


def flat(rec: dict) -> dict:
    """{key: value} without the reasons."""
    return {k: v["value"] for k, v in rec["settings"].items()}
