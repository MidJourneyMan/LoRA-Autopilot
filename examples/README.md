# Examples

Real output of LoRA Autopilot, nothing staged.

- [`akane/`](akane/): one full overnight run (a character LoRA from 10 images), exported with
  `autopilot export`. Download the repository and open `akane/report.html` in a browser: every
  decision with its reason, the scores, and every test image. Images are WebP copies; the LoRA
  file itself is not included. `akane/final/MODEL_CARD.md` has the trigger word and settings.
- [`gallery/`](gallery/): 17 pictures made with the finished LoRAs on Krea 2 Turbo, the best of
  4 seeds per prompt. Prompts and settings are in each folder's `settings.txt`.
  - `akane/`: the character LoRA alone.
  - `akane_style/`: the character LoRA mixed with a style LoRA from a second overnight run.
  - `style/`: the style LoRA alone.

All images are the author's own: the training images and the LoRA results.
