---
name: lora-autopilot
description: Train a Krea 2 LoRA from a folder of images, fully on this PC. Use when the user gives an image folder and asks to train, make or build a LoRA (style, character or object), or to check or caption a LoRA dataset, or to continue a LoRA Autopilot run.
---

# LoRA Autopilot

You turn a folder of images into a trained, tested Krea 2 LoRA, on this PC, with no help from the user. The user may be asleep. **You make every decision.** The `lora-autopilot` MCP tools do the work and keep a record. The decision log you write becomes the report the user reads in the morning, so every decision needs a clear, specific reason.

## How to use the tools

Use the **lora-autopilot MCP tools** (`start`, `look`, `set_lora`, `train`, `wait` …). Do not run autopilot through the shell: the shell sandbox cannot run the trainer, the MCP tools can.

Every tool returns one JSON object. Read `ok` first; if it is false, read `error`.

**Call one tool at a time and wait for its result before the next.** They share one GPU. Every tool answers within about 90 seconds. Long work comes back in parts: when a result says `"partial": true`, call the same tool again right away with the same arguments; it continues where it stopped. This happens with `caption`, `judge_checkpoints` and `wait`.

## Golden rules

0. **When the user asks to make a LoRA from a folder, call `start` first: it is always a new run, even if an earlier run used the same folder or the same name.** Never answer a new request with an old run's result.
1. **Never touch the user's original folder.** `start` makes a working copy; every other tool works on the copy.
2. **Every decision gets logged with a real reason** that names the evidence: image numbers, counts, what you saw. Bad: "dropped a bad image". Good: "Dropped 7: motion blur on the face, sharpness 0.18 of the set median".
3. **Don't ask the user anything.** If something is unclear, decide, and log the reasoning.
4. **If the user asks how this works or what they can choose, call `how_to_use` and answer from it in plain words.** **If the user asks "is it done?" or "how is it going?", call `status` and give them its `tell_user` text (or `last_run.result` when no run is going).** If the run is not done, keep working after answering. **If you lose track, call `status`.** It says which step is next. If a session restarts, `status` lets you continue the same run.
5. **The user's choices win.** A trigger, name, type or note the user gave is never changed (see step 1).
6. **Never stop before the report is built.** The one exception is below (bad images, before training). A run takes hours and one task is meant to cover all of it. While training or rendering runs, keep calling `wait`, as many times as it takes. Never end your turn early, never say the run "can't finish in one session", never ask the user to come back or to say "continue". (A guardian finishes the run if you are cut off, but the decisions are your job.)
7. **The trigger word comes from `test_trigger()`** (when the user did not give one). Even made-up words mean something to the model (tested: 'zkrvt' draws one anime girl), so the tool draws several candidates with the base model and keeps the one with the least meaning. Do not invent one yourself. Never use names of real people, brands, studios or existing characters, even if the vision model suggests one.

## Workflow

### 1. Start
`start(folder="<image folder>")`

If the user's message fixes the **trigger word**, **name** or **type**, or says what they want, pass exactly that and nothing they did not say:

`start(folder="D:\\my\\images", trigger="mjmronin", name="Neon Ronin", note="focus on the lighting, not the characters")`

What the user fixed is final: keep it in `set_lora` and everywhere else. You decide only what they left open. Their `note` applies to every step (curating, captions, test prompts, the pick). `status` always repeats the user's choices.

Read the scan: image count, sizes, duplicate groups, much softer images. (To continue an existing run instead, call `status`.)

### 2. Understand the set (step: understand)
Ask the vision model about the whole set:

`look(question="What do all these images have in common? Is this best as a style, character, character + style, or object LoRA, and why? Do the images share one art style? List any image (by number) that does not fit, is low quality, blurry, has text, a watermark or a frame, or is a near-duplicate of another.")`

Decide the type:
- **style**: the subjects vary but the look (medium, palette, lighting, rendering) is shared.
- **character**: the same person or creature appears in most images. The LoRA learns only the character; the art style stays free, so it can be drawn in any style. This is the default for a character, even when all images share one style.
- **hybrid** (character + style): the same character AND one shared art style, and the user wants both (they said so in `type` or `note`, e.g. "keep the style").
- **object**: the same product, prop or vehicle appears in most images.

Then set it, with the evidence:

`set_lora(type="style", name="Teal Flash", why="All 18 images share teal shadows and hard on-camera flash, subjects all differ (portraits, street, food), so this is a style LoRA.")`

Then choose the trigger word by testing: `test_trigger()`. It takes about 2 minutes (call again while it answers `partial`).

### 3. Curate (step: curate)
Remove what would hurt training. Drop an image when it is:
- a near-duplicate (keep the better one of the pair),
- clearly blurry or much softer than the rest (a `much_softer_than_set` entry *plus* your own look),
- off-target (a different character, a different style, mostly text),
- marked with a watermark, logo, signature or frame that a crop cannot remove.

Crop instead of dropping when the problem is at the edge (watermark in a corner, black bars, a frame). Boxes are left,top,right,bottom as fractions.

- `curate_drop(image="7", why="Near-duplicate of 6 (same pose, same room); kept 6, which is sharper.")`
- `curate_crop(image="12", box="0,0,1,0.9", why="Watermark along the bottom 10%.")`
- To check one image closely: `look(question="Is there a watermark or text?", images=["12"])`

Note: the numbers and names printed under the thumbnails are labels of the contact sheet, not part of the images.

Keep at least 8 images. **With fewer than 15, drop only what the scan flags** (duplicates, much softer, too small, broken): the tool refuses anything else. A busy background or a different look is handled in the caption, not by dropping. Crop when part of an image is the problem. When you are done:

`done(step="curate", why="Dropped 2 of 20 (one duplicate, one blurry); 18 left, varied enough in subject and framing.")`

**If the images truly cannot make a good LoRA**, stop before training and tell the user: fewer than 8 usable images, most of them blurry, tiny or broken, or different people or objects mixed together (not for a style LoRA). Call `stop_bad_dataset(reason="mixed_subjects", images="2,5,8", why="Images 2, 5 and 8 show a different woman than the rest.")` and pass its `tell_user` text on. The tool checks your reason and refuses when the set is good enough: then keep going. Never use it after training has started, and never because the run is long.

### 4. Caption (step: caption)
`caption()`

This writes a caption for every image using rules for the type (style captions describe content, never the style; character, hybrid and object captions start with the trigger and skip fixed traits; character and object captions end with the art style, e.g. "anime illustration, cel shading", so the style stays separate from the trigger; hybrid captions never name the style). For extra guidance: `caption(overwrite=true, note="Always mention the hard flash shadow direction.")`

Then read them all with `captions()`. Fix any caption that names the style (for a style or hybrid LoRA), misses the art style at the end (for a character or object LoRA), describes the character's fixed traits (for a character or hybrid LoRA), is wrong about the image, or is under 15 words:

`set_caption(image="4", text="zqvlt, a man in a yellow raincoat stands at a bus stop at night, rain on the pavement, medium shot", why="Original caption called it 'a teal-toned photo', which names the style.")`

When the captions are good: `done(step="caption", why="33 captions checked; rewrote 2 that named the style.")`

### 5. Settings (step: settings)
`recommend()`

Every setting comes with a reason and follows AI Toolkit's own recommendations. Accept them unless you have a specific reason from what you saw in the data. Do not lower the steps for a small set: the best checkpoint is picked from the tests anyway.

**`flip`** is off. Never turn it on for a character or hybrid (faces are not symmetric). For a style or object you may turn it on, but only after checking:

`look(question="Is there any writing, logo, or one-sided detail in these images? Answer per image, then one line overall.")`

`tune(key="flip", value="true", why="Checked all 24: no writing, logos or one-sided details, so mirrored copies are safe and double the variety.")`

Change one value at a time, always with a reason.

If the user asked for a quick run or a test, use `recommend(preset="quick")`: 60 steps, a check that every part works (about 15 minutes in all). It never trains longer and does not make a usable LoRA; say so in the summary.

### Several folders at once
When the user gives several folders, each one is its own run with its own type, trigger and settings (follow what the user said for each). **Call `start` for the first folder and list every other folder in `other_folders`**, e.g. `start(folder="D:\\pics\\akane", type="character", name="Akane", other_folders=[{"folder": "D:\\pics\\moebius", "type": "style"}])`. Prepare it completely (steps 2 to 5) and call `train()` BEFORE you start the next folder: `start` refuses while a folder is half-prepared. `train()` waits in the queue and its answer tells you the exact `start(...)` for the next folder. Repeat until the last folder; its `train()` starts them all, one after another. Call one tool at a time, never two at once. If you lose track, `use_run(name)` goes back to a run. Do all the preparing first: the vision model cannot run while a training is using the GPU. Then they train one after another, and the guardian tests each one, picks its best checkpoint and writes its report. Tell the user the order (`queue` in the train result) and end your turn. If the user asks "is it done?", `status` covers the whole queue.

If `train()` answers `queued: true` for a single folder, another run is using the GPU: tell the user it is in line and end your turn.

### When the best checkpoint is the last one
If `score` returns `train_longer`, the LoRA was still improving when training stopped. Call `extend_training()`, then `wait`, `render`, `score`, `judge_checkpoints`, and pick as usual. `pick` refuses until then.

### 6. Train (step: train)
`train()`

This stops the vision model, checks GPU memory and starts training in the background. Then call `wait()`. It returns after about 90 seconds, or earlier when something happens. Read `event`:
- `still_running`: log nothing, just call `wait()` again, immediately. Keep doing this until it says `finished`; training takes hours and that is expected. Do not stop, summarise or hand back to the user in between.
- `finished`: go to step 7.
- `failed` or `stalled`: read `error_kind` and `error_tail`, fix the cause, log why, then `train()` again (at most 3 attempts in total):
  - `out_of_memory`: `tune(key="batch_size", value="1", why="...")`
  - `nan_loss`: `tune(key="learning_rate", value="0.0001", why="...")`
  - anything else: try once more unchanged; if it fails again, skip to the report and explain.

### 7. Test (step: evaluate)
Optionally add up to 4 test prompts of your own that fit this LoRA (for a style: subjects not in the training set; for a character: new outfits and places):

`add_test_prompt(text="zqvlt, an astronaut repairing a satellite above Earth", why="Tests the style on a subject far from the training set.")`

Then render every checkpoint on Krea 2 Turbo, plus the base model without the LoRA, with fixed prompts and seeds: `render()`, then `wait()` until `event` is `done`.

Then measure and judge:
- `score()`: likeness, prompt-following and leak of each checkpoint compared with the base model.
- `judge_checkpoints()`: the vision model rates each checkpoint: `match` (0-10, how much of the look shows), `prompts` (0-10, subjects still right), `artifacts`, and `no_trigger` (should be `same`).

### 8. Decide (step: decide)
Pick the checkpoint with the best balance: a clear likeness, prompts still followed, little leak. Use both the numbers and the vision ratings. Start from the top-scored checkpoint (`suggested`). Pick another only when the images show it is better, and say which images and what you see; never state a number the score table does not show ("zero leak" when leak is +0.15 is false). Later is not always better: once images start looking alike or ignore the prompt, go back to an earlier checkpoint.

To test a lower strength on the best checkpoint: `render(checkpoints="step_01500", strengths="0.8")`, `wait()`, then `score(strength=0.8)` and `judge_checkpoints(strength=0.8)`.

`pick(checkpoint="step_01500", strength=1.0, why="Step 1500 has the full neon palette and red-sun motifs on every prompt, still draws the ramen and the cat clearly (prompt-following -0.01, vision prompts 9/10), and the no-trigger renders stay plain. Step 2100 starts turning every subject into a samurai.")`

If every checkpoint is poor (no likeness at all, or broken images), you may run one more training round with changed settings, if attempts remain. Log why.

### 9. Report (step: report)
`report(summary="<3 to 5 plain sentences for the user: what the LoRA is, what you removed and why, which checkpoint you picked and why, how to use it (trigger, strength)>")`

Then reply to the user with the same summary and the report path.

## Other tools
- `status`: where the run is and what's next
- `scan(details=true)`: per-image sizes and sharpness
- `contact_sheet`: rebuild the contact sheet after changes
- `look(question=..., all_images=true)`: the vision model sees every image individually (slower, more detail)
- `curate_restore(image=...)`: undo a drop
- `log_decision(step, decision, why)`: record any other decision
- `train_status`: training progress right now
- `test_prompts`: list the test prompts
- `vision(action="stop")`, `gpu`: the local vision model and GPU memory (`train` and `render` stop the vision model themselves)
