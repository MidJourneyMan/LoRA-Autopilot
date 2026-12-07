"""LoRA Autopilot as a local MCP server for Perplexity Portable Computer (Local mode).

Why MCP and not shell commands: Perplexity's sandbox blocks heavy programs like
AI Toolkit from loading, while local MCP servers run outside the sandbox with
the user's normal permissions. Each tool runs the same `autopilot` command the
CLI exposes and returns its JSON, so the CLI and MCP behave identically.

Register in Perplexity: Settings > MCP servers > Add server
    command:  <project>\\.venv\\Scripts\\autopilot-mcp.exe
"""

import json
import subprocess
import sys

from mcp.server.mcpserver import MCPServer

INSTRUCTIONS = (
    "Tools to turn a folder of images into a trained, tested Krea 2 LoRA on this PC. "
    "Follow the lora-autopilot skill. Call one tool at a time and read its JSON result "
    "(check 'ok' first) before the next call. Long jobs (training, rendering) run in the "
    "background: start them, then call `wait` repeatedly."
)

server = MCPServer(name="lora-autopilot", instructions=INSTRUCTIONS, version="0.3.0")


def _run(*args: str, timeout: int = 115) -> str:
    # Perplexity drops a tool call after about 2 minutes; long tools work in chunks under that,
    # and nothing is left running after the call is gone.
    """Run one autopilot command and return its JSON text."""
    cmd = [sys.executable, "-m", "autopilot", *[str(a) for a in args if a is not None]]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return json.dumps({"ok": False, "error": f"Timed out after {timeout // 60} minutes."})
    out = r.stdout.strip()
    if out:
        return out
    return json.dumps({"ok": False, "error": (r.stderr or "no output").strip()[-1500:]})


def _opt(flag: str, value) -> list[str]:
    if value is None or value == "" or value is False:
        return []
    if value is True:
        return [flag]
    return [flag, str(value)]


# ------------------------------------------------------------------ run + dataset

@server.tool()
def how_to_use() -> str:
    """The user guide: how to start a run, what the user can choose (type, name, trigger, note),
    the four types, speed presets, and where the results go. Call it when the user asks how this
    works or what they can do, and answer from it in plain words."""
    from pathlib import Path
    p = Path(__file__).resolve().parent.parent / "docs" / "HOW_TO_USE.md"
    return json.dumps({"ok": True, "guide": p.read_text(encoding="utf-8")})


@server.tool()
def start(folder: str, trigger: str = "", name: str = "", type: str = "", note: str = "",
          other_folders: list[dict] | None = None, replace_unfinished: bool = False) -> str:
    """Start a new run from a folder of images. Makes a working copy (the original folder is never
    changed), scans it and builds contact sheets. Returns the run id and a scan summary.
    Pass only what the USER asked for: `trigger`, `name`, `type` (style | character | hybrid | object; hybrid = character + style) and
    `note` (their wishes in their own words). Whatever the user fixes is kept; you decide the rest.
    SEVERAL FOLDERS in one request: start the first one and list ALL the others in `other_folders`,
    each as {"folder": ..., and only what the user said for it: "type", "name", "trigger", "note"}.
    Then trainings wait until every folder is prepared, and `train` tells you which folder is next."""
    return _run("start", folder, *_opt("--trigger", trigger), *_opt("--name", name), *_opt("--type", type),
                *_opt("--note", note), *_opt("--more", json.dumps(other_folders) if other_folders else ""),
                *_opt("--replace-unfinished", replace_unfinished))


@server.tool()
def use_run(which: str) -> str:
    """Go back to an existing run (its id or LoRA name), e.g. one that is still being prepared. Every other
    tool then works on it."""
    return _run("use", which)


@server.tool()
def stop_bad_dataset(reason: str, why: str, images: str = "") -> str:
    """The ONLY way to end a run without a LoRA, and only BEFORE training: when the images cannot make a
    good LoRA. reason = 'too_few' (under 8 usable), 'low_quality' (most images blurry, tiny or broken) or
    'mixed_subjects' (different people or objects; name them in `images`, e.g. "3,7,9"). The tool checks
    the reason against the images and refuses if the set is good enough: then keep going.
    `why` is for the user, in plain words."""
    return _run("halt", "--reason", reason, "--why", why, *_opt("--images", images))


@server.tool()
def status() -> str:
    """Where the run already going is: LoRA type/trigger/name, steps done, next step and what to do.
    Not for a new request: when the user asks to make a LoRA from a folder, call `start` (a new run).
    Also answers "is it done?": `tell_user` is a plain answer to give the user as is."""
    return _run("status")


@server.tool()
def scan(details: bool = False) -> str:
    """Image sizes, aspect ratios, sharpness and duplicate groups of the working dataset."""
    return _run("scan", *_opt("--details", details))


@server.tool()
def contact_sheet() -> str:
    """Rebuild the numbered contact sheets of the working dataset; returns their paths."""
    return _run("contact-sheet")


@server.tool()
def look(question: str, images: list[str] | None = None, all_images: bool = False) -> str:
    """Ask the local vision model (Qwen 4) a question. By default it sees the contact sheets of the
    whole set. `images` = file names or contact-sheet numbers to look at closely (max 16).
    `all_images` = every image individually (slower)."""
    args = ["look", question]
    if images:
        args += ["--images", *images]
    args += _opt("--all", all_images)
    return _run(*args)


@server.tool()
def test_trigger() -> str:
    """Choose the trigger word by testing: draws 6 made-up words with the base model next to a plain
    'a person' and keeps the one that looks most like it (the word with the least meaning of its own).
    Call after set_lora (type and name). Takes about 2 minutes: when it answers partial, call again."""
    return _run("trigger-test")


@server.tool()
def set_lora(why: str, type: str = "", trigger: str = "", name: str = "") -> str:
    """Set the LoRA type (style, character, hybrid = character + style, or object), a made-up trigger word and a name, with the
    reason (it goes in the report)."""
    return _run("set", *_opt("--type", type), *_opt("--trigger", trigger), *_opt("--name", name),
                "--why", why)


@server.tool()
def curate_drop(image: str, why: str) -> str:
    """Remove one image from the working dataset (moved to removed/, never deleted). Give the reason."""
    return _run("curate", "drop", image, "--why", why)


@server.tool()
def curate_crop(image: str, box: str, why: str) -> str:
    """Crop one image in place. box = 'left,top,right,bottom' as 0-1 fractions or pixels."""
    return _run("curate", "crop", image, "--box", box, "--why", why)


@server.tool()
def curate_restore(image: str, why: str = "") -> str:
    """Put a removed image back into the working dataset."""
    return _run("curate", "restore", image, *_opt("--why", why))


@server.tool()
def caption(note: str = "", overwrite: bool = False) -> str:
    """Caption every image with the local vision model, using the rules for the LoRA type.
    `note` = extra guidance; `overwrite` = redo existing captions. Works in chunks: if the result
    says partial, call it again with the same arguments; it keeps what is done."""
    return _run("caption", *_opt("--note", note), *_opt("--overwrite", overwrite))


@server.tool()
def captions() -> str:
    """All captions of the working dataset."""
    return _run("captions")


@server.tool()
def set_caption(image: str, text: str, why: str = "") -> str:
    """Rewrite one caption."""
    return _run("set-caption", image, text, *_opt("--why", why))


@server.tool()
def log_decision(step: str, decision: str, why: str) -> str:
    """Write a decision and its reason to the run log (the report shows every entry)."""
    return _run("log", step, decision, "--why", why)


@server.tool()
def done(step: str, why: str = "") -> str:
    """Mark a workflow step finished (understand, curate, caption, settings, train, evaluate,
    decide, report), with a one-line summary."""
    return _run("done", step, *_opt("--why", why))


# ------------------------------------------------------------------ settings + training

@server.tool()
def recommend(preset: str = "full") -> str:
    """Training settings for Krea 2 Raw with a reason for each. preset = 'full' (overnight) or
    'quick' (a check that every part works, about 15 minutes; it does not make a usable LoRA)."""
    return _run("recommend", "--preset", preset)


@server.tool()
def tune(key: str, value: str, why: str) -> str:
    """Change one training setting (e.g. steps, learning_rate, batch_size, rank), with the reason."""
    return _run("tune", key, value, "--why", why)


@server.tool()
def train(why: str = "", later: bool = False) -> str:
    """Start training in the background (stops the vision model and checks GPU memory first).
    Then call `wait`. If another run is using the GPU, this run joins the training queue instead.
    Several folders: prepare each one up to settings and call train(later=true), then call train()
    for the LAST one: they all train one after another."""
    return _run("train", *_opt("--why", why), *_opt("--later", later))


@server.tool()
def wait(minutes: int = 10) -> str:
    """Wait for the running job (training or rendering). Returns when it finishes or fails, or after
    about 90 seconds with event 'still_running': then call wait again right away, as many times as
    it takes. (Returns within 90 s because tool calls time out at about 2 minutes.)"""
    seconds = max(30, min(int(minutes) * 60, 90))
    return _run("wait", "--seconds", str(seconds), timeout=seconds + 25)


@server.tool()
def train_status() -> str:
    """Training progress right now (step, loss, minutes left, checkpoints)."""
    return _run("train-status")


# ------------------------------------------------------------------ testing + decision

@server.tool()
def add_test_prompt(text: str, why: str, plain: str = "") -> str:
    """Add one extra test prompt (max 4). `text` includes the trigger word; `plain` is the same
    prompt without it."""
    return _run("prompts", "add", text, *_opt("--plain", plain), "--why", why)


@server.tool()
def test_prompts() -> str:
    """List the fixed test prompts and seeds used for every checkpoint."""
    return _run("prompts")


@server.tool()
def render(checkpoints: str = "", strengths: str = "1.0", why: str = "") -> str:
    """Render the test prompts on Krea 2 Turbo for every checkpoint (or a comma list), plus the base
    model without the LoRA. Runs in the background: call `wait` next."""
    return _run("render", *_opt("--checkpoints", checkpoints), "--strengths", strengths, *_opt("--why", why))


@server.tool()
def score(strength: float = 1.0) -> str:
    """Measure every rendered checkpoint against the training set and the base model: likeness,
    prompt-following and leak. Returns a suggested checkpoint (a hint, not the decision)."""
    return _run("score", "--strength", str(strength))


@server.tool()
def judge_checkpoints(strength: float = 1.0) -> str:
    """The vision model rates each rendered checkpoint against the base model: match (0-10),
    prompts (0-10), artifacts, and whether no-trigger renders stayed the same. Works in chunks:
    if the result says partial, call it again; it keeps the ratings already done."""
    return _run("look", "-", "--grid", "--strength", str(strength))


@server.tool()
def pick(checkpoint: str, why: str, strength: float = 1.0, confirm: bool = False) -> str:
    """Choose the final checkpoint and strength. The reason is the headline of the report.
    Picking anything but the top-scored checkpoint is refused once, with both rows of numbers: look at
    the images, then call again with confirm=true and a why that names what you see."""
    return _run("pick", checkpoint, "--strength", str(strength), "--why", why, *_opt("--confirm", confirm))


@server.tool()
def extend_training(why: str = "") -> str:
    """Continue training from where it stopped, when the tests rate the LAST checkpoint best (the LoRA
    was still improving). `score` says when (train_longer). Then wait, render, score, look, pick."""
    return _run("extend", *_opt("--why", why))


@server.tool()
def report(summary: str) -> str:
    """Build the HTML report and model card. `summary` = 3 to 5 plain sentences for the user."""
    return _run("report", "--summary", summary)


# ------------------------------------------------------------------ machine

@server.tool()
def vision(action: str = "status") -> str:
    """Start, stop or check the local vision model (action = start | stop | status)."""
    return _run("vision", action)


@server.tool()
def gpu() -> str:
    """GPU memory used and free."""
    return _run("gpu")


def main():
    server.run("stdio")


if __name__ == "__main__":
    main()
