<p align="center">
  <img src="docs/img/banner.png" width="100%" alt="LoRA Autopilot: drop in one folder of images, or several. Go to bed. Wake up to trained, tested Krea 2 LoRAs. Left: 1 of the 10 training images of the character Akane. Right: two new pictures made with the finished LoRA, a portrait and Akane on a cliff. From the real example run: 22 checkpoints tested, step 2100 picked, likeness +0.29 vs. the base model, nobody at the PC.">
</p>

<p align="center">
  <a href="docs/LoRA_Autopilot_brief.pdf"><b>One-page brief (PDF)</b></a> ·
  <a href="#install"><b>Install</b></a> ·
  <a href="#how-it-fits-together"><b>How it works</b></a> ·
  <a href="#example-one-real-run"><b>Results</b></a>
</p>

<p align="center">
  <a href="https://github.com/MidJourneyMan/LoRA-Autopilot/actions/workflows/selftest.yml"><img alt="Self-test: 17 checks on every push" src="https://github.com/MidJourneyMan/LoRA-Autopilot/actions/workflows/selftest.yml/badge.svg"></a>
</p>

LoRA Autopilot lets the **Perplexity Portable Computer** agent (PPLX 27B, running locally) run a
LoRA training from start to finish (style, character, character + style, or object), or a whole
batch of them overnight. The agent makes the calls a
person normally makes and writes each one down with its reason; a local vision model does the
looking (captions, judging test images). Everything runs on your own PC. No cloud, no uploads.

<p align="center">
  <img src="docs/img/report.png" width="90%" alt="What you get: the top of the real report for the example run Akane. A row of tabs for the eight steps, then cards: trigger word pzqxsz, type character, picked step 2100, 10 training images, 4.2 hours start to finish, all on this PC. Below: why step 2100 was picked (likeness +0.292, prompt-following -0.045) and before-and-after test images, Krea 2 Turbo without and with the LoRA, same prompt and seed.">
  <br><sub>What you get: one report per run (the real one for the example below). All pictures in this README are the author's own: the training images and the LoRA results.</sub>
</p>

## Who it's for

Artists, studios and creators who want a model of their own character or style, made from their
own images, without learning to train one and without uploading their work anywhere.

The problem: training a good LoRA is a night of small judgment calls (which images to drop, how to
caption them, which settings fit, what to do when training fails, which of twenty checkpoints is
really best). Most people skip them: they keep every image, use default settings and ship the last
checkpoint. LoRA Autopilot makes those calls, and shows why.

| Step | What the agent decides |
|---|---|
| 1 · Understand | Looks at the whole set: style, character, character + style, or object? Picks a name. **Tests the trigger word**: draws 6 made-up words with the base model and keeps the one that means the least to it. |
| 2 · Curate | Drops duplicates, blurry and off-target images, crops watermarks. Moves them aside, never deletes. In small sets (under 15 images) it only drops what the scan proves bad. |
| 3 · Caption | Captions every image with a local vision model, then reads and fixes them. |
| 4 · Settings | Rank, learning rate, steps and batch size for this dataset and this GPU, each with a reason. |
| 5 · Train | Trains on **Krea 2 Raw** with AI Toolkit. Reads the errors and retries if something fails. |
| 6 · Test | Renders every checkpoint on **Krea 2 Turbo** next to the base model with the same prompts and seeds, measures likeness, prompt-following and leak, and looks at the images. If the best checkpoint is the last one, the LoRA was still improving: it **trains longer** (+50%, at most 2 times) and tests again. |
| 7 · Decide | Picks the best checkpoint, not the last one. Choosing another than the top-scored one needs a reason taken from the images. |
| 8 · Report | One HTML page with every decision, every test image (with zoom, wipe and flicker tools) and a model card. |

The same page is live while the run goes (it refreshes every 15 seconds) and becomes the final
report at the end.

## Built to finish

A run takes hours and a chat agent's turn does not. Three things make sure a run always ends with
a LoRA and a report:

- **Short tools.** Every tool answers within about 90 seconds. Long work (captioning, judging,
  waiting for training) comes back in parts, and the agent calls again.
- **Background jobs.** Training and rendering run as their own processes. They keep going if
  the agent's turn ends or the MCP server restarts, and training resumes from its last
  checkpoint if it stops.
- **The guardian.** If the agent is silent for 15 minutes with work left, a small watcher
  finishes the run with the same rules: it retries a failed training (smaller batch on
  out-of-memory, lower learning rate on NaN), renders, scores, trains longer when needed, picks
  and writes the report. The report says which decisions it made. The agent can take back
  control at any time.

You can ask Perplexity **"is it done?"** at any time.

## Several folders, one night

Give it several folders in one request, each with its own type. The agent prepares them one at a
time (understand, curate, caption, settings), then they train one after another, in the order you
gave them. When one finishes, the next starts on its own. Every folder gets its own LoRA and
report.

## Local inference, measured

From the example run's own files ([`examples/akane/run_stats.json`](examples/akane/run_stats.json),
made by `scripts/run_stats.py`):

| | Example run (Akane, 10 images) |
|---|---|
| Start to finish | 251 min (4 h 11 min), nobody at the PC |
| Training, on the GPU (AI Toolkit, Krea 2 Raw) | 3,150 steps in 3 rounds, 22 checkpoints |
| Test images drawn, on the GPU (Krea 2 Turbo) | 414 for the checkpoints, 14 for the trigger word |
| Vision model, on the GPU (Qwen 4, llama.cpp) | 10 captions written, 22 checkpoints rated |
| Agent (Perplexity Portable Computer, PPLX 27B) | local model, on the same GPU |
| GPU memory free when the run started, with Perplexity's model loaded | 53 GB of 96 GB |
| Decisions written down with a reason | 24 (5 by the agent, 18 by the tools and the guardian, 1 from the request) |

What leaves the PC, by design (in the code, not measured): the model processes run with
`HF_HUB_OFFLINE=1`, and the only network calls in the code go to the local vision server at
`127.0.0.1`.

## How it fits together

```
Perplexity Portable Computer (Local mode, PPLX 27B)
  └─ skill: lora-autopilot (SKILL.md: the steps, the rules, when to call what)
  └─ MCP server: autopilot-mcp (33 tools, runs outside the sandbox)
       └─ autopilot CLI (the same tools from a terminal)
            ├─ Qwen 4 vision model via llama.cpp: looks, captions, judges test images
            ├─ AI Toolkit: trains on Krea 2 Raw
            ├─ Krea 2 Turbo: renders test images per checkpoint
            ├─ SigLIP 2 + DINOv2: likeness, prompt-following, leak scores
            └─ guardian: finishes the run if the agent stops
```

Only one big model is on the GPU at a time next to the agent's own model. The vision model is
stopped before training starts.

## Requirements

- Windows 11 with an NVIDIA GPU. Developed and tested on an **RTX PRO 6000 (96 GB)**, with
  Perplexity's local model loaded at the same time (about 45 GB). Training Krea 2 Raw needs about
  32 GB on top of that at batch 2.
- [Perplexity Portable Computer](https://www.perplexity.ai/) in Local mode with PPLX 27B downloaded.
- Python 3.12, Git, and about 150 GB of disk for the models.

## Install

Everything installs inside the project folder: models, tools and runs. Nothing goes elsewhere.
Run these lines in a **Command Prompt** (cmd). If `py` is not found, Python 3.12 was installed
without its launcher: use its full path instead of `py -3.12`, for example
`"C:\Program Files\Python312\python.exe"`.

```bat
git clone https://github.com/MidJourneyMan/LoRA-Autopilot "LoRA Autopilot"
cd "LoRA Autopilot"

# 1. LoRA Autopilot itself
py -3.12 -m venv .venv
.venv\Scripts\pip install -e .

# 2. AI Toolkit, our own copy, with its own Python environment
git clone https://github.com/ostris/ai-toolkit vendor/ai-toolkit
git -C vendor/ai-toolkit checkout 126ac4d
py -3.12 -m venv vendor/ai-toolkit/venv
vendor\ai-toolkit\venv\Scripts\pip install torch==2.13.0 torchvision==0.28.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130
vendor\ai-toolkit\venv\Scripts\pip install -r vendor/ai-toolkit/requirements.txt -c install/aitk-constraints.txt
vendor\ai-toolkit\venv\Scripts\pip install "git+https://github.com/huggingface/diffusers.git@c943837899b16cbae2f619b8dd4f7bb6f07dd81a"

# 3. llama.cpp (Windows CUDA build, b13002 or newer): unzip so that this file exists
#    vendor/llama.cpp/llama-server.exe
#    https://github.com/ggml-org/llama.cpp/releases

# 4. Models, into models/ (accept the Krea 2 license on Hugging Face first)
.venv\Scripts\pip install -U huggingface_hub
set HF_HOME=models\hf
.venv\Scripts\hf download krea/Krea-2-Raw
.venv\Scripts\hf download krea/Krea-2-Turbo
.venv\Scripts\hf download Qwen/Qwen3-VL-4B-Instruct
.venv\Scripts\hf download Qwen/Qwen-Image --include "vae/*"
.venv\Scripts\hf download google/siglip2-so400m-patch14-384
.venv\Scripts\hf download facebook/dinov2-base
.venv\Scripts\hf download ggml-org/Qwen4-35B-A3B-GGUF --local-dir models/qwen4
```

After that the tools run fully offline. Paths are in [config.toml](config.toml); put
machine-specific changes in `config.local.toml`.

### Check it in a minute

No GPU or models needed:

```bat
.venv\Scripts\python tests\selftest.py
```

17 checks: a run starts and scans its images, the settings for every type, the quick preset,
trigger words, the 33 MCP tools, the Perplexity skill, and the example report. GitHub runs the
same test on every push (the badge at the top).

## Connect it to Perplexity

1. **MCP server.** In Perplexity: Settings → MCP servers → Add server. Command:
   `<project>\.venv\Scripts\autopilot-mcp.exe`
2. **Skill.** Build it with `.venv\Scripts\autopilot skill`, then in Perplexity: Plugins → Add
   custom → Upload plugin or skill, and pick `dist\lora-autopilot-skill.zip`.
3. Use **Local mode** (PPLX 27B). The skill never asks for a cloud model.

## Use it

In Perplexity:

> Make a LoRA from C:\Users\me\Pictures\Akane

That is all it needs. You can also fix the type, name, trigger word or add a note in your own
words; the agent keeps what you choose and decides the rest. See
[docs/HOW_TO_USE.md](docs/HOW_TO_USE.md), or ask Perplexity "how does this work?".

Your original folder is never changed: the agent works on a copy.

## Example: one real run

[`examples/akane/`](examples/akane/) is a real overnight run, exported with `autopilot export`:
a character LoRA from 10 images. Nobody was at the PC: the agent prepared it, the guardian
tested 22 checkpoints, trained longer twice, and picked step 2100.

Download the repository and open **`examples/akane/report.html`** in a browser: every
decision with its reason, every test image with the zoom, wipe and flicker tools. (GitHub
shows HTML files as code, so open it from disk.) The LoRA file itself is not included.

Made with the finished LoRAs on Krea 2 Turbo (best of 4 seeds per prompt; prompts and
settings in each folder's `settings.txt`):

| Akane alone | Akane + a style LoRA from a second overnight run |
|---|---|
| <img src="examples/gallery/akane/portrait.jpg" width="240"> <img src="examples/gallery/akane/rooftop.jpg" width="240"> | <img src="examples/gallery/akane_style/cliff.jpg" width="240"> <img src="examples/gallery/akane_style/stonegiant.jpg" width="240"> |

More in [`examples/gallery/`](examples/gallery/).

Perplexity running it, on the local model (screenshots from a short test run on Dec 6; since then
test-mode runs no longer train longer, full runs still do):

| One sentence starts it | 29 minutes later it reads its test results and trains longer |
|---|---|
| <img src="docs/brief/start.png" width="420" alt="Perplexity Portable Computer, local agent on PPLX 27B, running the lora-autopilot test trigger tool after the request to make a character LoRA named Akane"> | <img src="docs/brief/train_longer.png" width="420" alt="Perplexity says the judge confirms the LoRA barely applied and the last checkpoint is still improving, so it extends training from step 300 to 450"> |

## What you get

Each run gets one folder: `workspace/runs/<date>_<name>_<type>/`

| File | What it is |
|---|---|
| `final/<name>_<trigger>.safetensors` | The picked LoRA. The trigger word is in the file name. |
| `final/MODEL_CARD.md` | Trigger word, strength, settings, and why this checkpoint. |
| `report.html` | Every decision with its reason, every test image, scores and the loss curve. Works offline. |
| `dataset/` | The images and captions it trained on. |
| `train/attempt_N/` | Every checkpoint of every training attempt. |

Use the LoRA on **Krea 2 Turbo** and start the prompt with the trigger word.

## Without Perplexity

Every tool is also a command: `.venv\Scripts\autopilot --help`.

To share a finished run, `autopilot --run <run id> export <folder>` makes a light copy of its
report (images as WebP, no LoRA file, no local paths).

## Troubleshooting

| What you see | What to do |
|---|---|
| `py` is not recognized | Python 3.12 was installed without its launcher: use its full path instead of `py -3.12` (see Install). |
| `No module named 'torchaudio'` | Run the torch line of Install step 2 again: it installs torch, torchvision and torchaudio together. |
| "A server answers on the vision port but we have no record of starting it" | Another program uses port 8291. Close it, or set another `port` under `[vision]` in `config.local.toml`. |
| The trigger test failed | Ask again: it starts over. If it fails twice, the agent picks a made-up trigger word itself. |
| Training runs out of GPU memory | Nothing to do: the run retries with a smaller batch on its own. Closing other GPU programs helps. |
| `report.html` shows as code on GitHub | Download the repository and open the file from disk in a browser. |
| Is it done? | Ask Perplexity "is it done?", or open the run's `report.html` (it refreshes while the run goes). |

## License

The code in this repository is under the [Apache License 2.0](LICENSE).

The Krea 2 model weights are **not** included and are under the **Krea 2 Community License**.
Read and accept it on the model pages before downloading:
[krea/Krea-2-Raw](https://huggingface.co/krea/Krea-2-Raw),
[krea/Krea-2-Turbo](https://huggingface.co/krea/Krea-2-Turbo). LoRAs you train on Krea 2 fall
under its terms too.

AI Toolkit, llama.cpp, Qwen, SigLIP 2 and DINOv2 are separate projects under their own licenses.

LoRA Autopilot is a community project made for the Dell Pro Precision Ambassador Hackathon "Build
with Perplexity". It is not an official Dell, NVIDIA or Perplexity product, and it is not endorsed
by them.
