# LoRA Autopilot: Build Spec

Hackathon entry for "Build with Perplexity" (Dell, NVIDIA, Perplexity). Entries due Fri Jan 15, 2027, 5 PM CST.

## One-line pitch

Drop in a folder of images. That's it, no description needed. Go to bed. Wake up to a trained, tested LoRA, the best checkpoint picked, and a report showing why.

**Zero-input rule:** the only required input is the image folder. The agent works out everything else on its own (what the images have in common, style vs character vs object, trigger word, LoRA name). An optional note from me is allowed but never required.

## Who I am and what I have

- I'm an AI artist and ComfyUI workflow builder. I'm not a full-time developer, so explain setup steps clearly.
- Machine: Dell workstation with an NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM). OS: [Windows 11 or Ubuntu, I will confirm].
- I already have Perplexity Enterprise Pro with Portable Computer.
- Every time you run a command that creates or installs files, tell me exactly what was created and where, so I can clean up later.

## Hard contest rules (do not break these)

1. Perplexity Portable Computer, running locally, must be the harness. It is the agent that runs the demo and makes the decisions. You (Claude Code) build the tools; you are not the runtime agent.
2. Maximize local inference. That is 20% of the score. No cloud APIs in the default path. If anything calls the cloud, make it optional and document it.
3. The public GitHub repo must contain all code, a README with install and run steps that actually work, and an Apache 2.0 license.
4. No proprietary or client data in the repo. The sample dataset must be my own images or openly licensed ones.
5. One-page brief (PDF) covering: what it does, the problem and who it's for, technical overview (how Portable Computer is used locally, which local model, anything off-device), and the Dell system.

Judging (20% each): creativity, technical execution, use of local inference, real-world usefulness, quality of brief.

## Step 0: verify the platform before building (report back to me first)

Do this first and summarize findings before writing the main code:

1. Read the Portable Computer setup docs: perplexity.ai/hub/products/portable-computer#setup and perplexity.ai/hub/products/computer-for-windows.
2. Confirm how Portable Computer accepts custom capabilities. Perplexity Computer supports local MCP servers and Skills (SKILL.md files). Confirm both work in Portable Computer in local mode, and how to register them.
3. Check whether the local model (PPLX 27B) can see images. If not, we need a local vision model as a tool (see below).
4. Measure VRAM used by PPLX 27B while loaded, so we know how much is left for training.
5. Find my AI Toolkit install and confirm a small Krea 2 Raw test job runs from a script.
6. Confirm a LoRA from that test job loads and renders on Krea 2 Turbo.
7. (Dropped: the settings site is inspiration only, not part of this project.)
8. (Dropped: the captioner is inspiration only. Captioning is built fresh with the local vision model.)

If MCP or Skills do not work locally, stop and propose the closest alternative before continuing.

## Architecture

- **Local MCP server (Python)** exposing the tools listed below. This is the "hands."
- **SKILL.md** describing the full workflow and the decision rules. This is how Portable Computer knows what to do. The decisions live with the agent, not hardcoded in a script.
- **Training backend: AI Toolkit (ostris/ai-toolkit), already installed on my machine.** Find my install, then drive it by generating its YAML job configs and running jobs through its CLI (`run.py`) or its job system. Don't install a second trainer. The README must include AI Toolkit install steps for judges.
- **Model: Krea 2.** Follow Krea's official guidance: train the LoRA on **Krea 2 Raw** (krea/Krea-2-Raw), and run and evaluate it on **Krea 2 Turbo** (krea/Krea-2-Turbo, 8 steps). The weights are under the Krea AI Community License, not Apache 2.0, so the README must say that and link the license. Don't commit model weights to the repo.
- **Settings: built fresh for this project.** My AI Toolkit settings website (D:\Claude Code Projects\AI Toolkit Helper) is inspiration only. Its code is NOT part of this project and is not copied, called or ported. `recommend_settings` is new, written for Krea 2 Raw in this repo. Must run offline.
- **All in one.** Everything is built inside this project. No reuse of my other tools (settings site, captioner): they are inspiration only.
- **Vision model (one model for all the "eyes" work):** a local VLM loaded on demand for looking at the dataset, captioning, and judging renders, then unloaded before training starts. Candidate: Qwen4-35B-A3B (Apache 2.0, image input, released 2026-12-04), fallback Qwen3-VL 8B. Captioning is written fresh in this repo.
- **Sample renderer:** evaluate every checkpoint on **Krea 2 Turbo**, since that's where the LoRA will be used. AI Toolkit's built-in sampling runs on Raw during training, so keep it light (for monitoring only) and add a separate Turbo renderer for the real eval: diffusers or the ComfyUI API, whichever is simpler and more reliable.
- **Scoring:** CLIP or SigLIP similarity to the dataset, plus VLM judgment.

## MCP tools (suggested, adjust if needed)

- `scan_dataset(folder)`: list images with resolution, aspect ratio, blur score, duplicate groups.
- `view_images(paths)`: return images or VLM descriptions so the agent can judge them.
- `curate(actions)`: drop, crop or flag images, writing to a working copy. Never modify my originals.
- `caption_images(folder, mode, trigger_word)`: draft captions with my local captioner. `mode` is `style` or `character`.
- `write_caption(path, text)`: let the agent rewrite a caption.
- `recommend_settings(dataset_stats, lora_type)`: new logic written for this project, returning recommended AI Toolkit settings for Krea 2 Raw with a short reason for each.
- `make_config(params)`: build an AI Toolkit YAML config from agent-chosen settings and presets, including the eval sample prompts and seeds.
- `start_training(config)`: start an async job, return job id.
- `training_status(job_id)`: progress, loss, checkpoints saved, errors.
- `gpu_status()`: VRAM in use and free (nvidia-smi).
- `render_samples(checkpoint, prompts, seeds)`: load the checkpoint on Krea 2 Turbo and render fixed eval prompts with fixed seeds.
- `score_samples(samples, dataset)`: similarity scores plus an overfit check (does the style leak into prompts without the trigger word?).
- `build_report(run_id)`: HTML contact sheet (checkpoints x prompts), chosen checkpoint, reasoning, model card.

## The agent workflow (put this in SKILL.md)

1. **Figure out the goal from the images alone.** Look at the whole set and decide what they share: a style, a character, or an object. Pick a unique trigger word and a name for the LoRA. Explain the reasoning in the log ("all 18 images share teal shadows and hard flash, different subjects, so this is a style LoRA").
2. **Audit the dataset.** Drop blurry images, duplicates and off-target images. Crop where needed. Explain each decision in the run log.
3. **Caption.** Use the right strategy for style vs character. Review and fix weak captions.
4. **Choose settings.** Call `recommend_settings` with the curated dataset stats and type. Adjust only if there's a clear reason, and log why.
5. **Check memory.** Unload the VLM if needed and confirm there's enough VRAM to train.
6. **Train.** Monitor it. If it crashes (out of memory, NaN loss), adjust and restart, up to 2 retries.
7. **Evaluate.** Render the same eval prompts from every checkpoint and score them.
8. **Decide.** Pick the best checkpoint by balancing likeness against flexibility. If every checkpoint is poor, change settings and run one more training round.
9. **Report.** Write the HTML report, the model card, and a short summary in plain words: what it did, what it dropped, why it picked this checkpoint.

The run log of the agent's decisions is the star of the demo. Make it readable.

## Repo structure (suggested)

```
lora-autopilot/
  README.md          install, run, demo walkthrough
  LICENSE            Apache 2.0
  BRIEF.md           source for the one-page PDF brief
  skill/SKILL.md
  mcp_server/        tool implementations
  presets/           training presets per model and type
  eval/              fixed eval prompts and seeds
  sample_dataset/    my own small test set
  runs/              output (gitignored, except one example run)
  docs/              screenshots, example report
```

## Milestones

1. Step 0 findings (day 1 to 2).
2. MCP server with scan, curate and caption working inside Portable Computer (week 1).
3. End-to-end training run on the sample set, triggered by Portable Computer (by Dec 18).
4. Eval, scoring, auto-pick and report (by Dec 23).
5. README tested on a clean setup, BRIEF.md, one example run committed. Submit v1 (by Jan 5).
6. Polish and submit V2 if there's time (before Jan 15).

## Definition of done

- A fresh install from the README works.
- One command or prompt in Portable Computer runs the whole thing unattended.
- The example report in the repo shows real decisions and a real trained LoRA.
- Everything in the default path runs locally on the RTX PRO 6000.
