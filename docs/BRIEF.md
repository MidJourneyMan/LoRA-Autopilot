# LoRA Autopilot — one-page brief

**Drop in a folder of images. Go to bed. Wake up to a trained, tested Krea 2 LoRA, and a report
that shows every decision the agent made and why.**

## The problem

Training a good LoRA is a night of small judgment calls: which images to drop, how to caption
them, which settings fit this dataset, when training went wrong, and which of twenty checkpoints
is actually best. Most people skip the hard parts. They keep every image, use default settings
and ship the last checkpoint, which is often overcooked. The tools exist; the judgment is
what's missing.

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
  of likeness and flexibility, not the last step.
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
| Neon Ronin | style | 57 | 8 | step 1500 | likeness +0.13, prompt-following −0.02 |
| Akane | character + style | 10 | 20 | step 1600 | likeness +0.31, prompt-following −0.06 |

In the Akane run, Perplexity's turn ended during training; the guardian took over and finished
testing, the pick and the report on its own.

## Built with

Perplexity Portable Computer (Local mode, PPLX 27B) through a skill and a local MCP server ·
Qwen 4 via llama.cpp (vision) · AI Toolkit on Krea 2 Raw (training) · Krea 2 Turbo (testing) ·
SigLIP 2 + DINOv2 (scores) · Python, Windows, one RTX PRO 6000.

Code: Apache 2.0. Krea 2 weights: Krea 2 Community License, not included.
