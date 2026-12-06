# LoRA Autopilot — one-page brief

**Drop in a folder of images. Go to bed. Wake up to a trained, tested Krea 2 LoRA, and a report
that shows every decision the agent made and why.**

## The problem

Training a good LoRA is a night of small judgment calls: which images to drop, how to caption
them, which settings fit this dataset, when training went wrong, and which of twenty checkpoints
is actually best. Most people skip the hard parts. They keep every image, use default settings
and ship the last checkpoint, which is often overcooked. The tools exist; the judgment is
what's missing.

**Who it's for:** artists, studios and creators who want a model of their own character or
style, made from their own images, without learning to train one, and without uploading their
work anywhere.

## The idea

Give that judgment to the **Perplexity Portable Computer** agent, running locally with PPLX 27B,
and give it the right tools: eyes (a local vision model), hands (training and rendering) and
measurements (likeness, prompt-following, leak). The agent works through eight steps,
**Understand → Curate → Caption → Settings → Train → Test → Decide → Report**, and writes down
a reason for every decision. Nothing leaves the PC.

## What makes it work

- **The agent decides; the tools measure.** The agent chooses the LoRA type, trigger word,
  which images to drop, how to fix captions, settings, retries and the final pick. The tools
  give it facts: duplicate groups, sharpness, VRAM, loss, and scores for every checkpoint
  against the base model.
- **It tests like a person would.** Every checkpoint is rendered on Krea 2 Turbo next to the base
  model with the same prompts and seeds, scored, and looked at. The pick is the best balance
  of likeness and flexibility, not the last step. If the best one is the last one, the LoRA
  was still improving: it trains longer and tests again (at most twice).
- **It tests the trigger word too.** Even made-up words mean something to the model. Before
  captioning, it draws 6 candidates with the base model and keeps the one that means the least.
- **Several folders, one night.** Each folder gets its own type and settings; they are prepared
  one at a time and train one after another.
- **It always finishes.** A chat agent's turn is minutes long; a run is hours long. Tools answer
  within 90 seconds and continue in parts. Jobs run in the background and survive restarts. If
  the agent goes quiet, a guardian finishes the run with the same rules and says so in the
  report.
- **You stay in charge.** Fix the type, name, trigger or add a note in your own words; the agent
  keeps what you chose and decides the rest. Ask "is it done?" at any time. Your original
  folder is never touched.
- **You can check its work.** One HTML page is live during the run and becomes the final
  report: every decision with its reason, the loss curve, scores per checkpoint, and every test
  image with synced zoom, wipe and flicker tools.

## Results so far

| Run | Type | Images | Checkpoints tested | Picked | vs. base model |
|---|---|---|---|---|---|
| Akane | character | 10 | 22 | step 2100 | likeness +0.292, prompt-following −0.045 |
| Style set | style | 31 | 15 | step 7000 | style likeness +0.135, prompt-following −0.021 |

Akane and a 31-image style set were given in one request. Perplexity prepared both, then its
turn ended during training. The guardian took over: it tested Akane, saw the LoRA was still
improving, trained longer twice (1400 → 2100 → 3150 steps), found 2100 best, wrote the report,
and started the style run on its own. The style run also kept improving, trained longer once
(5000 → 7500 steps) and picked 7000. Both LoRAs were finished by morning with no one at the PC.

## How it runs

- **System:** Dell Pro Max T2 with one NVIDIA RTX PRO 6000 (96 GB), Windows 11. Perplexity's model
  (about 45 GB) and the training (about 32 GB) share the one GPU.
- **The agent:** Perplexity Portable Computer in Local mode, with the local model **PPLX 27B**. It
  reaches the tools through a skill and a local MCP server (33 tools).
- **The tools, all local:** Qwen 4 via llama.cpp (vision: looks, captions, judges) · AI Toolkit on
  Krea 2 Raw (training) · Krea 2 Turbo (test renders) · SigLIP 2 + DINOv2 (scores).
- **Off-device:** nothing. The models are downloaded once at install; after that every step,
  including the agent's own thinking, runs on the PC. No image, caption or LoRA leaves it.

Code: Apache 2.0. Krea 2 weights: Krea 2 Community License, not included.
