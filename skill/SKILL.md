---
name: lora-autopilot
description: Train a Krea 2 LoRA from a folder of images, fully on this PC. Use when the user gives an image folder and asks to train, make or build a LoRA (style, character or object), or to check or caption a LoRA dataset.
---

# LoRA Autopilot

You turn a folder of images into a trained, tested Krea 2 LoRA, on this PC, with no help from the user. The user may be asleep. **You make every decision.** The `autopilot` tool does the work and keeps a record. The decision log you write becomes the report the user reads in the morning, so every decision needs a clear, specific reason.

## How to run the tool

Every command prints one JSON object. Read `ok` first; if it is false, read `error`.

```powershell
& "{AUTOPILOT_EXE}" <command> [options]
```

Always pass text arguments in double quotes.

**Run one command at a time, in the foreground, and wait for its result before the next.** Never run an autopilot command in the background and never run two at once: they share one GPU, and parallel commands can overload it. Some commands take minutes (`look`, `caption`); that is normal, just wait.

## Golden rules

1. **Never touch the user's original folder.** `start` makes a working copy; every other command works on the copy.
2. **Every decision gets logged with a real reason** that names the evidence: image numbers, counts, what you saw. Bad: "dropped a bad image". Good: "Dropped 7: motion blur on the face, sharpness 0.18 of the set median".
3. **Don't ask the user anything.** If something is unclear, decide, and log the reasoning.
4. **If you lose track, run `status`.** It says which step is next. If a session restarts, `status` lets you continue the same run.
5. **Use a made-up trigger word**: 5 to 8 lowercase letters that aren't a real word or name, like `zqvelt` or `mrkvon`. Never use names of real people, brands, studios or existing characters, even if the vision model suggests one.

## Workflow

### 1. Start
```
start "<image folder>"
```
Read the scan: image count, sizes, duplicate groups, much softer images. Note the contact sheet path.

### 2. Understand the set (step: understand)
Ask the vision model about the whole set:
```
look "What do all these images have in common? Is this best as a style, character or object LoRA, and why? List any image (by number) that does not fit, is low quality, blurry, has text, a watermark or a frame, or is a near-duplicate of another."
```
You can also look at the contact sheet image yourself.

Decide the type:
- **style**: the subjects vary but the look (medium, palette, lighting, rendering) is shared.
- **character**: the same person or creature appears in most images.
- **object**: the same product, prop or vehicle appears in most images.

Then set it, with the evidence:
```
set --type style --trigger zqvelt --name "Teal Flash" --why "All 18 images share teal shadows and hard on-camera flash, subjects all differ (portraits, street, food), so this is a style LoRA."
```

### 3. Curate (step: curate)
Remove what would hurt training. Drop an image when it is:
- a near-duplicate (keep the better one of the pair),
- clearly blurry or much softer than the rest (a `much_softer_than_set` entry *plus* your own look),
- off-target (a different character, a different style, mostly text),
- marked with a watermark, logo, signature or frame that a crop cannot remove.

Crop instead of dropping when the problem is at the edge (watermark in a corner, black bars, a frame). Boxes are left,top,right,bottom as fractions:
```
curate drop 7 --why "Near-duplicate of 6 (same pose, same room); kept 6, which is sharper."
curate crop 12 --box 0,0,1,0.9 --why "Watermark along the bottom 10%."
```
To check a single image closely: `look "Is there a watermark or text?" --images 12`.

Keep at least 8 images. With fewer than 15, drop only clear problems. When you are done, log a summary:
```
done curate --why "Dropped 2 of 20 (one duplicate, one blurry); 18 left, varied enough in subject and framing."
```

### 4. Caption (step: caption)
```
caption
```
This writes a caption for every image using rules for the type (style captions describe content, never the style; character and object captions start with the trigger and skip fixed traits). If the set needs extra guidance, pass it: `caption --overwrite --note "Always mention the hard flash shadow direction."`

Then read them all:
```
captions
```
Fix any caption that names the style (for a style LoRA), describes the character's fixed traits (for a character LoRA), is wrong about the image, or is under 15 words:
```
set-caption 4 "zqvelt, a man in a yellow raincoat stands at a bus stop at night, rain on the pavement, medium shot" --why "Original caption called it 'a teal-toned photo', which names the style."
```
When the captions are good:
```
done caption --why "33 captions checked; rewrote 2 that named the style."
```

### 5. Free the GPU
```
vision stop
gpu
```

### 6. Training, testing and the report
Not built yet in this version. Stop here and reply with a short summary for the user: what the set is, the type, trigger and name you chose, what you dropped or cropped and why, and how many images are ready to train.

## Other commands
- `status`: where the run is and what's next
- `scan --details`: per-image sizes and sharpness
- `contact-sheet`: rebuild the contact sheet after changes
- `look "<question>" --all`: the vision model sees every image individually (slower, more detail)
- `curate restore <file>`: undo a drop
- `log <step> "<decision>" --why "<reason>"`: record any other decision
- `vision start` / `vision stop` / `vision status`: the local vision model (it starts automatically when needed)
- `gpu`: VRAM used and free
