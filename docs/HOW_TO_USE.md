# How to use LoRA Autopilot

Give Perplexity a folder of images and ask for a LoRA. The agent does the rest overnight: it
looks at the images, removes bad ones, writes captions, picks the settings, trains, tests every
checkpoint and picks the best one. Your original folder is never changed.

## Start a run

Say something like:

> Make a LoRA from C:\Users\me\Pictures\Akane

That is enough. Everything else is optional.

## What you can choose (all, some or none)

| You say | What it does |
|---|---|
| **type** | What the LoRA learns (see below). |
| **name** | The LoRA's name, e.g. "Akane". It goes in the folder and file names. |
| **trigger** | The word that switches the LoRA on in a prompt. Leave it open and the agent tests it for you: it draws 6 made-up words with the base model and keeps the one that means the least, so the LoRA starts from a clean word. Even made-up words can mean something to the model. |
| **note** | Anything else, in your own words, e.g. "keep the red outfit", "this is a test, use the quick preset". |

Whatever you choose is kept. The agent decides only what you leave open.

Example:

> Make a character LoRA named Akane from C:\Users\me\Pictures\Akane. Note: this is a test, use the quick preset.

## The four types

| Type | Learns | Use it when |
|---|---|---|
| **style** | Only the look (colors, lighting, drawing style). | The images share a look but show different things. |
| **character** | Only the person or creature. The art style stays free, so you can draw them in any style. | The same character is in every image. This is the default for a character. |
| **character + style** (hybrid) | The character AND the look of the images. | You want the character exactly as drawn in your images. Say "character + style" or "keep the style". |
| **object** | One product, prop or vehicle. | The same object is in every image. |

## Several folders at once

> Make LoRAs from C:\Pictures\Akane (character) and C:\Pictures\Desert (style).

Each folder becomes its own LoRA, with its own type, name and trigger. The agent prepares them
one at a time (a few minutes each), then they train one after another overnight, in the order
you gave them. Every one gets its own report. Asking "is it done?" lists them all.

If you start a new folder while another one is training, it waits in line and starts on its own.

## Speed

- **Full** (default): the best result, takes a few hours.
- **Quick**: a short test run (300 steps, about 30 minutes of training) that shows the whole loop. It never trains longer, so the LoRA is usually not learned yet. Say "use the quick preset".

## If the images are not good enough

Before training starts, the agent checks the images. If there are too few usable ones (under 8),
most are blurry, tiny or broken, or the folder mixes different people, it stops right away and
tells you what to fix. The report shows the problem images. No GPU time is wasted.

With fewer than 15 images, every image counts: the agent only removes images the scan proves bad
(duplicates, much softer than the rest, too small, unreadable). A busy background or a different
look is described in the captions instead.

## While it runs

- A page opens in your browser and updates every 15 seconds. Click the tabs to see each step.
- Ask Perplexity **"is it done?"** at any time.
- If Perplexity stops talking, the run still finishes on its own (the guardian takes over after 15 minutes).
- If the best checkpoint is the last one, the LoRA was still improving, so it trains longer
  (+50%, at most 2 times) and tests again. A run can take longer than planned; it always ends.

## When it is done

Everything is in `workspace\runs\<date>_<name>_<type>\`:

- `final\<name>_<trigger>.safetensors`: your LoRA
- `final\MODEL_CARD.md`: how to use it
- `report.html`: every decision and every test image

Use the LoRA on **Krea 2 Turbo** and start your prompt with the trigger word.
