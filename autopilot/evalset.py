"""Fixed test prompts per LoRA type. Same prompts and seeds for every checkpoint,
so the only thing that changes between columns of the report is the training.

Each prompt has:
  text   what gets rendered (with the trigger)
  plain  the same idea without the trigger (used to check prompt-following)
  kind   "trigger" = should show the LoRA; "leak" = rendered WITHOUT the trigger,
         should NOT show it
"""

SEEDS_FULL = [42, 7]
SEEDS_QUICK = [42]

SUBJECTS = {
    "style": [
        ("fisherman", "portrait of an elderly fisherman in a knit cap"),
        ("car", "a red vintage car parked on a quiet street at dusk"),
        ("ramen", "a bowl of ramen on a wooden table"),
        ("lighthouse", "a lighthouse on a rocky cliff during a storm"),
        ("cat", "a cat sleeping on a sunny windowsill"),
        ("train", "a woman reading a book in a crowded train"),
    ],
    "character": [
        ("snow", "{t} standing in a snowy forest, wearing a long winter coat"),
        ("smile", "close-up portrait of {t} smiling"),
        ("cafe", "{t} sitting in a cafe reading a newspaper"),
        ("astro", "{t} as an astronaut on the moon"),
        ("beach", "full body shot of {t} running on a beach"),
        ("castle", "{t} in a medieval castle hall, wearing armor"),
        # a different style on purpose: a character LoRA should not force the look of its training images
        ("photo", "a realistic photograph of {t} walking down a city street"),
    ],
    "object": [
        ("kitchen", "{t} on a kitchen counter"),
        ("park", "a person holding {t} in a park"),
        ("space", "{t} floating in outer space"),
        ("shelf", "{t} on a store shelf"),
        ("desk", "close-up of {t} on a wooden desk"),
        ("snow", "{t} lying in fresh snow"),
    ],
}
# hybrid keeps the look of the set, so no different-style prompt
SUBJECTS["hybrid"] = [p for p in SUBJECTS["character"] if p[0] != "photo"]
LEAK_IDS = {"style": ["fisherman", "lighthouse"], "character": ["snow", "cafe"], "hybrid": ["snow", "cafe"],
            "object": ["kitchen", "desk"]}
GENERIC = {"character": "a person", "hybrid": "a person", "object": "an object"}


def build(lora_type: str, trigger: str, extra: list[dict] | None = None) -> list[dict]:
    out = []
    for pid, tmpl in SUBJECTS[lora_type]:
        if lora_type == "style":
            text, plain = f"{trigger}, {tmpl}", tmpl
        else:
            text, plain = tmpl.format(t=trigger), tmpl.format(t=GENERIC[lora_type])
        out.append({"id": pid, "text": text, "plain": plain, "kind": "trigger"})
    for p in out[:]:
        if p["id"] in LEAK_IDS[lora_type]:
            out.append({"id": f"{p['id']}-notrig", "text": p["plain"], "plain": p["plain"], "kind": "leak"})
    for i, p in enumerate(extra or [], 1):
        out.append({"id": f"agent{i}", "text": p["text"], "plain": p.get("plain") or p["text"],
                    "kind": "trigger"})
    return out
