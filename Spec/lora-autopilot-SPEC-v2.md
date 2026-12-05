# LoRA Autopilot: Spec v2

Replaces v1 (kept next to this file for reference). v2 adds what we tested on Dec 4 and the decisions made since.

Contest: "Build with Perplexity" (Dell, NVIDIA, Perplexity). Entries due **Fri Jan 15, 2027, 5 PM CST**.

## 1. What it is

Drop in a folder of images. Go to bed. Wake up to a trained Krea 2 LoRA, the best checkpoint picked, and a report that shows every decision the agent made and why.

- **The only input is the image folder.** The agent works out the rest: style, character or object, trigger word, name, settings.
- **Everything is built inside this one project.** No reuse of my other tools (settings site, captioner); they're inspiration only.
- **Everything runs on this PC.** No cloud in the default path.

## 2. What we tested on Dec 4

| Check | Result |
|---|---|
| Perplexity app installed, PPLX 27B downloaded | ✅ Works, runs as "Local agent, PPLX 27B" |
| Agent can run commands on this PC | ✅ Ran `nvidia-smi`, sees the GPU |
| Agent can see images | ✅ Described a test image in detail, locally |
| VRAM with PPLX 27B loaded | About 45 GB used, **about 52 GB free** |
| Local MCP servers in Windows plugins | ❌ Not supported (plugin uploads skip local servers) |
| Skills (SKILL.md) | ✅ Supported, "Skills" tab under Plugins |
| AI Toolkit install | Found at `D:\ai-toolkit` |
| Qwen3.5-9B weights | Already on this PC (from the captioner folder) |
| Qwen 4 35B-A3B (llama.cpp b13002, Q4_K_M) | ✅ Runs locally, about 23 GB VRAM. Caption: 2.7 s per image. Looked at 8 images at once and correctly said "style LoRA, retro OVA anime" in 11 s |
| Krea 2 Raw test training (AI Toolkit, from a script) | ✅ 30 steps in 3 min, peak 70 GB VRAM with PPLX 27B also loaded |
| Krea 2 Turbo render with a LoRA (our script, AI Toolkit model code, no ComfyUI) | ✅ 22 s load, about 6 s per image, 26 GB VRAM. Real LoRA effect confirmed |

## 3. How it works

```
You: "Train a LoRA from D:\datasets\my_style"
        │
        ▼
Perplexity Portable Computer (PPLX 27B, local)   ← the agent: makes every decision
        │  reads SKILL.md (the workflow + decision rules)
        │  runs commands
        ▼
autopilot  (our Python command-line tool)        ← the hands: does the work
        ├── Qwen 4 35B-A3B (local): captions, image checks, judging renders
        ├── AI Toolkit: trains on Krea 2 Raw
        ├── Krea 2 Turbo: renders test images from each checkpoint
        └── SigLIP / DINOv2: scores the renders
        ▼
runs/<name>/report.html  ← what you see in the morning
```

**Why a command-line tool and not an MCP server:** the Windows app doesn't load local MCP servers, but the agent runs commands without trouble. Every command prints a short, clean JSON result the agent can read.

## 4. The commands (the agent's tools)

| Command | What it does |
|---|---|
| `autopilot scan <folder>` | Lists images: size, shape, blur, duplicates, watermarks |
| `autopilot contact-sheet <folder>` | Makes one grid image of the whole set, so the agent sees everything at once |
| `autopilot curate` | Drops, crops or flags images, **in a working copy**. Your originals are never touched |
| `autopilot caption` | Captions every image with Qwen 4, using style or character rules |
| `autopilot set-caption <image> "<text>"` | Lets the agent fix a caption |
| `autopilot recommend` | Settings for Krea 2 Raw based on the dataset, with a reason for each (new logic, written for this project) |
| `autopilot train` | Writes the AI Toolkit config and starts training in the background |
| `autopilot wait` | **Waits** until something happens (checkpoint saved, error, done), then reports. The agent doesn't poll all night |
| `autopilot gpu` | VRAM used and free |
| `autopilot render` | Renders the test prompts from each checkpoint on Krea 2 Turbo, plus a **no-LoRA baseline** |
| `autopilot score` | Likeness, prompt-following, and "leak" (does the style show up without the trigger word?) |
| `autopilot log "<decision>" "<why>"` | Writes a decision to the run log, which becomes the report |
| `autopilot status` | Where the run is and what's next. A crashed or new session picks up from here |
| `autopilot report` | Builds the HTML report and the model card |

Safety rules live **inside the commands**, so the agent can't break them: originals are read-only, at most 2 training retries, a VRAM check before training, and a time budget ("done by 7 AM").

## 5. The agent's workflow (goes in SKILL.md)

1. **Look at the whole set** (contact sheet). Decide style, character or object. Pick a trigger word and a name. Log why.
2. **Clean the dataset.** Drop blurry, duplicate and off-target images. Log each one with the reason.
3. **Caption** with the right rules for the type. Read a sample and fix weak captions.
4. **Pick settings** with `recommend`. Change them only for a clear reason, and log it.
5. **Check memory.** Qwen is unloaded and there's enough VRAM to train.
6. **Train and wait.** If it crashes (out of memory, bad loss), adjust and restart, up to 2 times.
7. **Test.** Render the same prompts and seeds from every checkpoint and the baseline, and score them.
8. **Choose** the best checkpoint (likeness vs flexibility) and the best LoRA strength (0.8 or 1.0). If everything is poor, run one more round with new settings.
9. **Report:** contact sheet (checkpoints × prompts), the pick and why, the full decision log, and a short plain summary.

**The decision log is the star of the demo.**

## 6. Models

| Role | Model | When it's loaded |
|---|---|---|
| Agent | PPLX 27B (in Perplexity) | All the time |
| Captions + image checks | **Qwen 4 35B-A3B** (released Dec 4, 2026, Apache 2.0). Backup: Qwen3.5-9B if Qwen 4 does not run well | Dataset steps only, unloaded before training |
| Training | Krea 2 Raw (krea/Krea-2-Raw) | Training only |
| Testing | Krea 2 Turbo (krea/Krea-2-Turbo, 8 steps) | Testing only |
| Scoring | SigLIP (style), DINOv2 (character/object) | Testing only |

Only one big model is loaded at a time, next to the agent. Krea weights are under the Krea AI Community License: the README says so and links it, and no weights go in the repo.

## 7. For the judges

- **Quick demo preset:** about 300 steps and 2 checkpoints, so a judge sees the whole loop in about 30 minutes. The overnight preset stays the default.
- **One real example run committed:** report, decision log, sample images.
- **Screenshots** of Perplexity running it, in the README and the brief.
- **Repo:** all code, README with install steps that work, Apache 2.0, own or openly licensed sample images.
- **Brief (1 page, PDF):** what it does, who it's for, how it uses Portable Computer locally, the models, nothing off-device, Dell Pro Max T2 with RTX PRO 6000.

## 8. Milestones

| When | What's done |
|---|---|
| **Dec 7** | Test: a small Krea 2 Raw training runs from a script, and the result renders on Turbo |
| **Dec 11** | `scan`, `contact-sheet`, `curate`, `caption` work, called by Perplexity through the Skill |
| **Dec 18** | First full overnight run started by Perplexity, start to finish |
| **Dec 23** | Testing, scoring, auto-pick and report working |
| **Jan 5** | README tested on a clean setup, brief done, example run committed. **Submit v1** |
| **Jan 15** | Polish, submit V2 if better |

**Before Dec 14:** reply to the program email (Yes / Dell Pro Max T2 / seat email).

## 9. Done means

- A fresh install from the README works.
- One prompt in Perplexity runs the whole thing unattended.
- The example report shows real decisions and a real trained LoRA.
- Everything in the default path runs on this PC.
