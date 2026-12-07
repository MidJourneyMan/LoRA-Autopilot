"""Command line for the agent. Every command prints exactly one JSON object.

    autopilot start <folder> [--note "..."]
    autopilot status
    autopilot scan [--details]
    autopilot contact-sheet
    autopilot look "<question>" [--images a.png b.png | --all]
    autopilot set --type style --trigger zqxstyle --name "Teal Flash" --why "..."
    autopilot curate drop <image> --why "..."
    autopilot curate crop <image> --box l,t,r,b --why "..."
    autopilot curate restore <image>
    autopilot caption [--note "..."] [--overwrite]
    autopilot captions
    autopilot set-caption <image> "<text>" [--why "..."]
    autopilot log <step> "<decision>" --why "..."
    autopilot done <step> [--why "..."]
    autopilot vision start|stop|status
    autopilot gpu
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from autopilot import jobs, captions, images, runs, vision


def out(obj: dict, code: int = 0):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")
    sys.stdout.flush()
    sys.exit(code)


def fail(msg: str, **extra):
    out({"ok": False, "error": msg, **extra}, 1)


def _resolve_image(run: runs.Run, ref: str) -> Path:
    """Accept a file name, or the number shown on the contact sheet."""
    files = images.list_images(run.dataset)
    if ref.isdigit():
        n = int(ref)
        if 1 <= n <= len(files):
            return files[n - 1]
        fail(f"No image number {n}; the dataset has {len(files)} images.")
    p = run.dataset / Path(ref).name
    if p.exists():
        return p
    fail(f"No image named {ref!r} in the working dataset. look only sees the training images; "
         "to rate the test renders use judge_checkpoints.")


def _sheets(run: runs.Run) -> list[Path]:
    for old in run.sheets.glob("sheet_*.jpg"):
        old.unlink()
    return images.contact_sheets(images.list_images(run.dataset), run.sheets)


def _scan_summary(scan: dict, details: bool) -> dict:
    s = {k: v for k, v in scan.items() if k != "images"}
    if details:
        s["images"] = scan["images"]
    return s


# ---------------------------------------------------------------- commands

UNFINISHED_PREP_HOURS = 2


def _unfinished_prep():
    """The current run, if it is still being prepared (not yet sent to training) and was worked on recently.
    Folders are prepared one at a time: the tools act on the current run and the vision model is needed."""
    from autopilot import queue, train
    try:
        run = runs.current()
        s = run.state()
    except Exception:
        return None
    if queue.finished(s) or s.get("queued") or train.latest_attempt(run.dir):
        return None
    try:
        age = _time.time() - (run.dir / "log.jsonl").stat().st_mtime
    except FileNotFoundError:
        return None
    return run if age < UNFINISHED_PREP_HOURS * 3600 else None


def cmd_start(a):
    src = Path(a.folder).expanduser().resolve()
    if not src.is_dir():
        fail(f"Folder not found: {src}")
    busy = _unfinished_prep()
    if busy and not a.replace_unfinished:
        nm = busy.state()["lora"].get("name") or busy.id
        fail(f"Finish preparing {nm} first: its next step is {busy.next_step()}. Prepare one folder at a time, up to "
             f"and including train(); then start the next folder. (Only if the user asked to drop {nm}: "
             "start again with replace_unfinished=true.)", unfinished_run=busy.id, next_step=busy.next_step())
    if busy and a.replace_unfinished:
        busy.update(stopped_by_user=True)
        busy.log(busy.next_step() or "start", "Dropped before training", "A new folder was started in its place.",
                 source="agent")
    files = images.list_images(src)
    if not files:
        fail(f"No images found in {src}")
    user = {k: v.strip() for k, v in (("type", a.type), ("trigger", a.trigger), ("name", a.name)) if v and v.strip()}
    if "type" in user:
        user["type"] = captions.norm_type(user["type"])
        if user["type"] not in captions.TYPES:
            fail(f"type must be one of {captions.TYPES}")
    if "trigger" in user:
        user["trigger"] = user["trigger"].lower()
    more = None
    if a.more:
        try:
            more = [m if isinstance(m, dict) else {"folder": str(m)} for m in json.loads(a.more)]
            assert all(m.get("folder") for m in more)
        except Exception:
            fail('--more must be a JSON list like [{"folder": "D:\\pics\\b", "type": "style"}]')
    run = runs.create(src, note=a.note or "", name=user.get("name"), kind=user.get("type"))
    from autopilot import queue as _q
    _q.started_folder(str(src), more)
    for p in files:
        shutil.copy2(p, run.dataset / p.name)  # originals are never touched
    scan = images.scan(run.dataset)
    sheets = _sheets(run)
    run.update(scan=_scan_summary(scan, False))
    run.log("start", f"Started run on {len(files)} images from {src}",
            "Working copy made; the original folder is read-only for the rest of the run.", source="tool")
    if user or a.note:
        run.update(user_choices=user, lora={**run.state()["lora"], **user})
        said = ", ".join(f"{k} = {v}" for k, v in user.items())
        run.log("start", "The user chose " + (said or "no fixed values"),
                (f"User note: {a.note}" if a.note else "") or "Fixed by the user; the agent decides everything else.",
                source="user")
    from autopilot import live
    live.safe_write(run)
    # the folder is renamed once the name and type are known: open the page only when its path is final
    opened = open_in_browser(live.page(run)) if (user.get("name") and user.get("type")) else False
    run.update(page_opened=opened)  # that tab turns into the final report by itself: no second tab at the end
    _left = _q.pending()
    out({"ok": True, "run_id": run.id, **_user_part(run.state()),
         **({"other_folders_after_this": [m["folder"] for m in _left],
             "batch_note": "Prepare this folder up to settings, then train(): it waits in the queue while the other "
                           "folders are prepared; train() names the next one."} if _left else {}),
         "page": str(live.page(run)), "page_opened": opened,
         "page_note": "One page for the whole run: live progress now, the full report at the end.", "run_dir": str(run.dir), "images": len(files),
         "contact_sheets": [str(p) for p in sheets], "scan": _scan_summary(scan, False),
         "next": runs.NEXT_HINT["understand"]})


def open_in_browser(path: Path) -> bool:
    """Show a page to the user (Perplexity does not link local files). Never for the guardian."""
    if os.environ.get("AUTOPILOT_GUARD") or os.environ.get("AUTOPILOT_NO_BROWSER"):
        return False
    try:
        os.startfile(str(path))  # Windows: default browser
        return True
    except Exception:
        return False


def _user_part(s: dict) -> dict:
    """What the user fixed when starting, so the agent never loses it."""
    user, note = s.get("user_choices") or {}, s.get("note")
    if not user and not note:
        return {}
    left = [k for k in ("type", "trigger", "name") if k not in user]
    return {"user_choices": user, "user_note": note or None,
            "user_rule": ("The user fixed " + (", ".join(user) or "nothing") + ": keep these exactly. "
                          + (f"You decide: {', '.join(left)}. " if left else "")
                          + ("Follow the user's note in every step it applies to." if note else ""))}


def cmd_export(a):
    from autopilot import export
    try:
        out(export.export(runs.get(a.run), Path(a.out)))
    except ValueError as e:
        fail(str(e))


def cmd_page(a):
    from autopilot import live
    run = runs.get(a.run)
    out({"ok": True, "page": str(live.write(run))})


def _plain_status(run, s, nxt) -> str:
    """One or two sentences that answer "is it done?" for the user."""
    from pathlib import Path
    from autopilot import train
    name = s["lora"].get("name") or "The LoRA"
    page = run.dir / "report.html"
    if s.get("stopped_by_user"):
        return f"{name}: this run was stopped by the user."
    if s.get("halted"):
        h = s["halted"]
        return f"{name} was stopped before training: {h['why']} To fix: {h['fix']} Report: {page}"
    if nxt is None:
        pick = s.get("pick") or {}
        who = " (the guardian finished it while the agent was away)" if "guardian" in (pick.get("why") or "") else ""
        return (f"Yes, {name} is done{who}. Best checkpoint: step {int(pick['checkpoint'][5:])} at strength "
                f"{pick.get('strength')}. LoRA file: {pick.get('file')}. Report: {page}") if pick else             f"Yes, {name} is done. Report: {page}"
    if s.get("queued"):
        from autopilot import queue
        ids = [r.id for r in queue.waiting()]
        pos = ids.index(run.id) + 1 if run.id in ids else "?"
        o = queue.owner()
        return (f"Not yet. {name} is waiting in the training queue (number {pos})"
                + (f"; it starts when {o.state()['lora'].get('name')} is finished." if o else ".")
                + f" Page: {page}")
    j = s.get("active_job")
    if j and j.get("kind") == "train":
        p = train.progress(Path(j["dir"]))
        if p.get("status") == "running" and p.get("step"):
            left = p.get("minutes_left")
            return (f"Not yet. {name} is training: step {p['step']} of {p.get('total_steps')}"
                    + (f", about {left:.0f} min left" if left else "") + f". After that, testing takes about 40 min. "
                    f"Live page: {page}")
        if p.get("status") == "running":
            return f"Not yet. {name}: training is starting. Live page: {page}"
    if j and j.get("kind") == "render":
        return f"Not yet. {name}: training is done; every checkpoint is being tested on Krea 2 Turbo. Live page: {page}"
    return f"Not yet. {name}: next step is {nxt}. Live page: {page}"


def cmd_use(a):
    """Go back to an existing run, e.g. one left half-prepared."""
    from autopilot import queue
    want = a.which.strip().lower()
    hits = [r for r in queue._runs() if want in (r.id.lower(), (r.state()["lora"].get("name") or "").lower())
            or want == r.id.lower().split("_", 1)[-1]]
    hits = [r for r in hits if not queue.finished(r.state())] or hits
    if not hits:
        fail(f"No run matches {a.which!r}.", runs=[r.id for r in queue._runs()])
    r = hits[-1]
    runs.set_current(r.id)
    out({"ok": True, "run_id": r.id, "lora": r.state()["lora"], "next_step": r.next_step()})


def cmd_status(a):
    run = runs.get(a.run)
    if run.state().get("active_job") or "train" in run.state().get("steps_done", []):
        from autopilot import guard
        guard.ensure(run.id)
    s = run.state()
    nxt = run.next_step()
    from autopilot import live
    live.safe_write(run)
    from autopilot import queue as _queue
    others = _queue.describe(exclude=run.id)
    if nxt is None or s.get("halted") or s.get("stopped_by_user"):
        # nothing is going: a short answer, so a new request goes straight to start
        out({"ok": True, "run_going": bool(others), **({"queue": others} if others else {}),
             "next": "No run is going. If the user asked to make a LoRA, call start with their folder now. "
                     "Do not ask the user first and do not report an old run instead.",
             "last_run": {"id": run.id, "result": _plain_status(run, s, nxt), "page": str(live.page(run))}})
    out({"ok": True, "run_going": True, "done": False,
         "tell_user": _plain_status(run, s, nxt) + ("" if not others else " Also: " + "; ".join(others) + "."),
         "run_id": run.id, "page": str(live.page(run)), "run_dir": str(run.dir), "source": s["source"],
         "lora": s["lora"], "steps_done": s["steps_done"], "next_step": nxt,
         "next_hint": runs.NEXT_HINT.get(nxt, "Run complete."),
         "images_in_dataset": len(images.list_images(run.dataset)),
         "vision": vision.status(), "log_entries": len(run.read_log()), **_user_part(s)})


def cmd_scan(a):
    run = runs.get(a.run)
    scan = images.scan(run.dataset)
    run.update(scan=_scan_summary(scan, False))
    out({"ok": True, **_scan_summary(scan, a.details)})


def cmd_contact_sheet(a):
    run = runs.get(a.run)
    sheets = _sheets(run)
    out({"ok": True, "contact_sheets": [str(p) for p in sheets],
         "images": len(images.list_images(run.dataset))})


import time as _time

T0 = _time.time()
BUDGET_S = 80  # Perplexity drops a tool call after about 2 minutes: long tools work in chunks


def cmd_look(a):
    run = runs.get(a.run)
    if a.grid:
        from autopilot import evaluate
        if not evaluate.render_dir(run.dir).exists():
            fail("Nothing rendered yet. Run: render, then wait.")
        key = f"{a.strength:.2f}"
        have = {r["checkpoint"]: r for r in (run.state().get("vision_judgement") or {}).get(key, [])}
        sheets = sorted(run.sheets.glob("sheet_*.jpg")) or _sheets(run)
        new = evaluate.judge(run.dir, run.state(), sheets, a.strength,
                             "" if a.question.startswith("-") else a.question,
                             skip=set(have), deadline=T0 + BUDGET_S)
        have.update({r["checkpoint"]: r for r in new})
        rows = [have[k] for k in sorted(have)]
        allj = run.state().get("vision_judgement") or {}
        allj[key] = rows
        run.update(vision_judgement=allj)
        rendered = sorted(p.name for p in evaluate.render_dir(run.dir).iterdir()
                          if p.is_dir() and p.name.startswith("step_") and any(p.glob(f"s{key}_*.png")))
        left = [c for c in rendered if c not in have]
        res = {"ok": True, "strength": a.strength,
               "checkpoints": [{k: v for k, v in r.items() if k != "raw"} for r in rows],
               "how_to_read": "match = how much the LoRA's look shows (vs no LoRA); prompts = subjects still right; "
                              "no_trigger should be 'same'. Compare with score before you pick."}
        if left:
            res.update(partial=True, left=left,
                       next=f"{len(left)} checkpoints still to rate. Call judge_checkpoints again right away; "
                            "it keeps the ratings already done.")
        out(res)
    elif a.images:
        paths = [_resolve_image(run, r) for r in a.images][:16]
        answer = vision.ask(paths, a.question, max_tokens=a.max_tokens, max_side=768)
        shown = [p.name for p in paths]
    elif a.all:
        paths = images.list_images(run.dataset)[:40]
        answer = vision.ask(paths, a.question, max_tokens=a.max_tokens, max_side=448)
        shown = [p.name for p in paths]
    else:
        paths = _sheets(run)
        q = ("These are contact sheets of a LoRA training set; each thumbnail is labelled "
             "with its number and file name.\n" + a.question)
        answer = vision.ask(paths, q, max_tokens=a.max_tokens, max_side=1600)
        shown = [p.name for p in paths]
    out({"ok": True, "looked_at": shown, "answer": answer})


VOWELS = "aeiouy"


def _consonant_word(n: int = 6) -> str:
    """A made-up trigger with no vowels, e.g. 'zkrvtm'."""
    import random
    letters = "bcdfghjklmnpqrstvwxz"
    return "".join(random.choice(letters) for _ in range(n))


def cmd_trigger_test(a):
    """Draw made-up candidate words with the base model and keep the one that means the least."""
    from autopilot import trigger
    run = runs.get(a.run)
    s = run.state()
    if "trigger" in (s.get("user_choices") or {}):
        out({"ok": True, "skipped": True, "trigger": s["lora"]["trigger"],
             "why": "The user chose the trigger word; it is kept as given."})
    st = trigger.status(run.dir)
    if st not in ("running", "done"):
        if vision.status()["state"] != "down":
            vision.stop()  # the test draws with Krea 2 Turbo, which needs the memory; captioning restarts it
            _time.sleep(3)
        res = trigger.start(run.dir, avoid={s["lora"].get("trigger") or ""})
        if not res["runner_started"]:
            fail("The trigger test did not start.", **res)
        run.log("understand", "Testing trigger words", "Drawing " + ", ".join(res["candidates"]) + " with the base "
                "model (no LoRA) next to a plain 'a person', to find the word that means the least.", source="tool")
    while trigger.status(run.dir) == "running" and _time.time() - T0 < BUDGET_S:
        _time.sleep(3)
    st = trigger.status(run.dir)
    if st == "running":
        out({"ok": True, "partial": True, "next": "Still drawing the test images. Call test_trigger again right away."})
    r = trigger.result(run.dir)
    if not r or not r.get("ok"):
        tail = jobs.read_log(trigger.test_dir(run.dir))[-800:]
        (trigger.test_dir(run.dir) / "status.json").unlink(missing_ok=True)
        (trigger.test_dir(run.dir) / "result.json").unlink(missing_ok=True)  # so the next call really tries again
        fail("The trigger test failed. Call test_trigger again; if it fails twice, set a no-vowel trigger with "
             "set_lora yourself.", log_tail=tail)
    best = r["scores"][0]
    table = ", ".join(f"{x['word']} {x['similarity']:.2f}" for x in r["scores"])
    lora = dict(s["lora"], trigger=best["word"])
    run.update(lora=lora, trigger_test={"chosen": best["word"], "scores": r["scores"], "reference": r["reference"],
                                        "reference_images": r["reference_images"], "prompts": r["prompts"]})
    run.log("understand", f"Set trigger = {best['word']}",
            f"Of {len(r['scores'])} made-up words drawn with the base model, {best['word']} looked most like a plain "
            f"'{r['reference']}' (similarity {best['similarity']:.2f}; 1.00 = identical), so it carries the least "
            f"meaning of its own. All: {table}.", source="tool")
    if all(lora.values()):
        run.mark_done("understand")
    out({"ok": True, "trigger": best["word"], "scores": [{k: x[k] for k in ("word", "similarity")} for x in r["scores"]],
         "next": "Trigger set. Continue with curate."})


def cmd_set(a):
    run = runs.get(a.run)
    s = run.state()
    lora = dict(s["lora"])
    changes = {}
    if a.type:
        a.type = captions.norm_type(a.type)
        if a.type not in captions.TYPES:
            fail(f"--type must be one of {captions.TYPES}")
        changes["type"] = a.type
    if a.trigger:
        changes["trigger"] = a.trigger.strip()
    if a.name:
        changes["name"] = a.name.strip()
    user = s.get("user_choices") or {}
    clash = {k: v for k, v in changes.items() if k in user and v.lower() != user[k].lower()}
    if clash:
        fail("The user chose " + ", ".join(f"{k} = {user[k]!r}" for k in clash)
             + " when starting this run. Keep it; set only what the user left open.", user_choices=user)
    changes = {k: v for k, v in changes.items() if k not in user}
    if "trigger" in changes:  # the agent's own trigger must be a made-up word, not the LoRA name
        t = changes["trigger"].lower()
        name_words = [w.lower() for w in re.split(r"[^A-Za-z0-9]+", changes.get("name") or lora.get("name") or "") if w]
        if t in name_words or t == "".join(name_words):
            fail(f"Trigger {t!r} is the LoRA name. Use a made-up word of 5 to 8 consonants, no vowels "
                 f"(e.g. {_consonant_word()!r}), so the base model has no meaning for it yet.")
        bad = sorted(set(t) & set(VOWELS))
        if bad or not t.isalpha() or not 4 <= len(t) <= 8:
            fail(f"Trigger {t!r} must be 4 to 8 letters with no vowels ({', '.join(VOWELS)}). A word with vowels "
                 "sounds like a language (e.g. Japanese), and the base model already draws something for it: "
                 "a tested 'kzura' alone produced anime girls. Consonants only carry no meaning. "
                 f"For example: {_consonant_word()!r} or {_consonant_word()!r}.")
        changes["trigger"] = t
    if not changes and all(lora.values()):
        run.mark_done("understand")
        out({"ok": True, "lora": lora, "note": "Everything was already set by the user.", "next_step": run.next_step()})
    if not changes:
        fail("Nothing to set. Use --type, --trigger and/or --name.")
    lora.update(changes)
    run.update(lora=lora)
    run.log("understand", "Set " + ", ".join(f"{k} = {v}" for k, v in changes.items()), a.why or "")
    if "name" in changes or "type" in changes:
        run = run.rename_for_lora()  # the folder carries the LoRA name and type
    if lora.get("name") and lora.get("type") and not run.state().get("page_opened"):
        from autopilot import live
        live.safe_write(run)
        run.update(page_opened=open_in_browser(live.page(run)))
    if all(lora.values()):
        run.mark_done("understand")
    out({"ok": True, "lora": lora, "run_id": run.id, "run_dir": str(run.dir), "next_step": run.next_step()})


SMALL_SET = 15   # below this, every image counts: drop only clear problems
MIN_KEEP = 8


def _flagged(scan: dict) -> set:
    """Images the scan itself found a problem with."""
    return set(scan.get("much_softer_than_set", [])) | set(scan.get("small_images", [])) | \
        set(scan.get("unreadable", [])) | {f for g in scan.get("duplicate_groups", []) for f in g}


HALT_FIX = {
    "too_few": "Add more images of the same subject: at least 8 good ones, 15 to 30 is better.",
    "low_quality": "Replace the blurry, tiny or broken images with sharp ones, at least 1024 px on the short side.",
    "mixed_subjects": "Put only one character (or one object) in the folder. If what the images share is the look, "
                      "start it as a style LoRA instead.",
}


def cmd_halt(a):
    """The one way a run may end without a LoRA: before training, when the images cannot make a good one.
    The tool checks the reason; it is not a way out of a long run."""
    from autopilot import train
    run = runs.get(a.run)
    s = run.state()
    if "train" in s.get("steps_done", []) or s.get("active_job") or train.latest_attempt(run.dir):
        fail("Refused: training has started. From here the run always finishes: keep going.")
    if not a.why:
        fail("Say why, in words the user understands: --why \"...\"")
    scan = images.scan(run.dataset)
    n = len(images.list_images(run.dataset))
    bad = _flagged(scan)
    named = [_resolve_image(run, x.strip()).name for x in (a.images or "").split(",") if x.strip()]
    if a.reason == "too_few":
        usable = n - len(bad)
        if usable >= MIN_KEEP:
            fail(f"Refused: {usable} usable images, enough to train (the minimum is {MIN_KEEP}). Keep going.")
    elif a.reason == "low_quality":
        if len(bad) * 2 < n:
            fail(f"Refused: the scan flags only {len(bad)} of {n} images. Drop or crop those and keep going.")
        named = named or sorted(bad)
    elif a.reason == "mixed_subjects":
        if (s["lora"].get("type") or "") == "style":
            fail("Refused: a style LoRA is meant to have different subjects. Keep going.")
        if len(named) < 2:
            fail("Name the images that show different subjects: --images 3,7,9")
    run.update(halted={"reason": a.reason, "why": a.why, "fix": HALT_FIX[a.reason], "images": named,
                       "time": _time.strftime("%Y-%m-%dT%H:%M:%S")},
               summary=f"Stopped before training: {a.why} To fix: {HALT_FIX[a.reason]}")
    run.log(run.next_step() or "curate", "Stopped before training: the images cannot make a good LoRA",
            f"{a.why} To fix: {HALT_FIX[a.reason]}", reason=a.reason, images=named or None)
    run.mark_done("report")
    from autopilot import report
    path = report.build(run)
    out({"ok": True, "stopped": True, "report": str(path), "report_opened": open_in_browser(path),
         "tell_user": f"I stopped before training: {a.why} To fix: {HALT_FIX[a.reason]} The report shows the images: {path}",
         "next": "Tell the user the tell_user text and end your turn. Do not train."})


def _drop_allowed(run, name: str) -> str | None:
    """None when the drop is fine, else why it is refused. Enforced here, not left to the agent."""
    left = len(images.list_images(run.dataset))
    drops = [en for en in run.read_log() if en["step"] == "curate" and en["decision"].startswith("Dropped")]
    start = left + len(drops)
    if left - 1 < MIN_KEEP:
        return (f"Refused: only {left} images left and a LoRA needs at least {MIN_KEEP}. Keep this one "
                "(crop it if part of it is a problem).")
    flagged = _flagged(run.state().get("scan") or {})
    if name in flagged or start >= SMALL_SET:
        return None
    # a small set keeps every image the scan did not prove bad: the same images always give the same set
    return (f"Refused: this set has only {start} images, so only what the scan proves bad can go (duplicates, much "
            "softer, too small, broken), and the scan did not flag this one. A busy background, a different look or "
            "a small face is handled by the caption (describe it, and the LoRA does not learn it as part of the "
            "subject). Keep it, or crop it if part of it is the problem.")


def cmd_curate(a):
    run = runs.get(a.run)
    if a.action == "restore":
        name = Path(a.image).name
        src = run.removed / name
        if not src.exists():
            fail(f"{name} is not in removed/.")
        shutil.move(src, run.dataset / name)
        run.log("curate", f"Restored {name}", a.why or "", source="agent")
        out({"ok": True, "restored": name, "images_in_dataset": len(images.list_images(run.dataset))})

    p = _resolve_image(run, a.image)
    if a.action == "drop":
        if not a.why:
            fail("Say why: --why \"...\" (it goes in the report).")
        refused = _drop_allowed(run, p.name)
        if refused:
            fail(refused)
        shutil.move(p, run.removed / p.name)
        txt = p.with_suffix(".txt")
        if txt.exists():
            shutil.move(txt, run.removed / txt.name)
        run.log("curate", f"Dropped {p.name}", a.why, image=p.name)
        out({"ok": True, "dropped": p.name, "images_in_dataset": len(images.list_images(run.dataset))})

    if a.action == "crop":
        if not a.box or not a.why:
            fail("crop needs --box l,t,r,b (pixels or 0-1 fractions) and --why.")
        try:
            box = tuple(float(v) for v in a.box.split(","))
            assert len(box) == 4
        except Exception:
            fail("--box must be four numbers: left,top,right,bottom")
        backup = run.removed / f"precrop_{p.name}"
        if not backup.exists():
            shutil.copy2(p, backup)
        try:
            size = images.crop(p, box)
        except ValueError as e:
            fail(str(e))
        run.log("curate", f"Cropped {p.name} to {size[0]}x{size[1]}", a.why, image=p.name, box=a.box)
        out({"ok": True, "cropped": p.name, "new_size": list(size)})


def cmd_caption(a):
    run = runs.get(a.run)
    lora = run.state()["lora"]
    if not lora.get("type") or not lora.get("trigger"):
        fail("Set the LoRA type first (set_lora), then the trigger word (test_trigger).")
    if "trigger" not in (run.state().get("user_choices") or {}) and not run.state().get("trigger_test"):
        fail("Test the trigger word first: test_trigger. It picks a made-up word the base model has no meaning for.")
    if a.note and lora["type"] in captions.IDENTITY_TYPES and captions.NOTE_TRAITS.search(a.note):
        fail(f"Refused: the note asks to describe '{captions.NOTE_TRAITS.search(a.note).group(0)}'. For a "
             f"{captions.label(lora['type'])} LoRA, captions never describe fixed traits (hair, eyes, skin, face, "
             "body, age): the LoRA learns them from the images. Drop that part of the note.")
    if "curate" not in run.state()["steps_done"]:
        run.mark_done("curate")
    since = run.state().get("caption_pass_since")
    if a.overwrite and not since:
        since = _time.time()
        run.update(caption_pass_since=since)  # one overwrite pass may span several calls
    res = captions.caption_folder(run.dataset, lora["type"], lora["trigger"],
                                  note="; ".join(x for x in (run.state().get("note"), a.note) if x),
                                  overwrite=bool(since), fresh_after=since, deadline=T0 + BUDGET_S)
    if not res["left"]:
        run.update(caption_pass_since=None)
    run.log("caption", f"Captioned {res['captioned']} images with {vision.status()['model']}",
            f"Rules: {lora['type']} captions" + (f"; note: {a.note}" if a.note else ""), source="tool",
            failed=len(res["failed"]) or None, first_errors=[f["error"] for f in res["failed"][:3]] or None)
    bad = captions.trait_problems(run.dataset, lora["type"])
    if bad:
        res["fixed_traits_found"] = bad
    if res["left"]:
        res.update(partial=True, next=f"{res['left']} images still to caption. Call caption again right away "
                                      "(same note); it keeps the captions already written.")
    elif bad:
        res["next"] = (f"{len(bad)} captions describe fixed traits (see fixed_traits_found). Rewrite each one "
                       "without them (set_caption), then read the rest (captions) and: done caption")
    else:
        res["next"] = "Read the captions (captions), fix weak ones (set_caption), then: done caption"
    out({"ok": not res["failed"], **res})


def cmd_captions(a):
    run = runs.get(a.run)
    items = captions.read_all(run.dataset)
    missing = [i["file"] for i in items if not i["caption"]]
    out({"ok": True, "count": len(items), "missing": missing, "captions": items})


def cmd_set_caption(a):
    run = runs.get(a.run)
    p = _resolve_image(run, a.image)
    lora = run.state()["lora"]
    hit = captions.find_traits(a.text, lora.get("type"))
    if hit:
        fail(f"Refused: the caption describes a fixed trait ('{hit}'). For a {captions.label(lora['type'])} LoRA "
             "the LoRA learns those from the images; leave them out.")
    txt = p.with_suffix(".txt")
    old = txt.read_text(encoding="utf-8") if txt.exists() else None
    txt.write_text(a.text.strip(), encoding="utf-8")
    run.log("caption", f"Rewrote caption for {p.name}", a.why or "", image=p.name, before=old, after=a.text.strip())
    out({"ok": True, "file": p.name, "caption": a.text.strip()})


def cmd_log(a):
    run = runs.get(a.run)
    entry = run.log(a.step, a.decision, a.why or "")
    out({"ok": True, "logged": entry})


def cmd_done(a):
    run = runs.get(a.run)
    if a.step not in runs.STEPS:
        fail(f"step must be one of {runs.STEPS}")
    run.mark_done(a.step)
    if a.why:
        run.log(a.step, f"Finished {a.step}", a.why)
    nxt = run.next_step()
    out({"ok": True, "steps_done": run.state()["steps_done"], "next_step": nxt,
         "next_hint": runs.NEXT_HINT.get(nxt, "Run complete.")})


def cmd_vision(a):
    if a.action == "start":
        out({"ok": True, **vision.start()})
    if a.action == "stop":
        out({"ok": True, **vision.stop()})
    out({"ok": True, **vision.status()})


def gpu_info() -> dict:
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    if q.returncode != 0:
        return {"error": "nvidia-smi not available"}
    name, used, total, util = [x.strip() for x in q.stdout.strip().splitlines()[0].split(",")]
    used, total = int(used), int(total)
    return {"gpu": name, "used_gb": round(used / 1024, 1), "total_gb": round(total / 1024, 1),
            "free_gb": round((total - used) / 1024, 1), "utilization_pct": int(util)}


def cmd_gpu(a):
    out({"ok": True, **gpu_info(), "vision_model_loaded": vision.status()["running"]})


def cmd_skill(a):
    """Build the Perplexity skill (.zip) with this machine's path to the tool filled in."""
    import zipfile
    from autopilot import config
    exe = Path(sys.executable).parent / ("autopilot.exe" if sys.platform == "win32" else "autopilot")
    text = (config.ROOT / "skill" / "SKILL.md").read_text(encoding="utf-8").replace("{AUTOPILOT_EXE}", str(exe))
    dist = config.ROOT / "dist"
    dist.mkdir(exist_ok=True)
    zpath = dist / "lora-autopilot-skill.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("lora-autopilot/SKILL.md", text)
    (dist / "SKILL.md").write_text(text, encoding="utf-8")
    out({"ok": True, "skill_zip": str(zpath), "skill_md": str(dist / "SKILL.md"), "tool_path": str(exe),
         "next": "In Perplexity: Plugins > Add custom > Upload plugin or skill, choose this zip."})


# ---------------------------------------------------------------- parser

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="autopilot", description="LoRA Autopilot tools for the agent.")
    ap.add_argument("--run", help="Run id (default: the current run)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("start", help="Start a run from an image folder")
    p.add_argument("folder"); p.add_argument("--note", help="the user's wishes, in their words")
    p.add_argument("--trigger"); p.add_argument("--name"); p.add_argument("--type")
    p.add_argument("--more", help="JSON list of the request's other folders: [{folder, type, name, trigger, note}]")
    p.add_argument("--replace-unfinished", action="store_true", help="drop the run still being prepared")
    p.set_defaults(fn=cmd_start)

    p = sub.add_parser("use", help="Make an existing run the current one (by id or name)")
    p.add_argument("which"); p.set_defaults(fn=cmd_use)

    sub.add_parser("status", help="Where the run is and what's next").set_defaults(fn=cmd_status)
    sub.add_parser("page", help="Rewrite the run page (report.html)").set_defaults(fn=cmd_page)

    p = sub.add_parser("export", help="Light, shareable copy of a finished run's report (no LoRA file)")
    p.add_argument("out", help="empty or new folder"); p.set_defaults(fn=cmd_export)
    sub.add_parser("trigger-test", help="Pick a trigger word the base model has no meaning for").set_defaults(fn=cmd_trigger_test)
    p = sub.add_parser("halt", help="Stop before training when the images cannot make a good LoRA (checked)")
    p.add_argument("--reason", required=True, choices=sorted(HALT_FIX)); p.add_argument("--why")
    p.add_argument("--images", help="comma-separated image names or numbers"); p.set_defaults(fn=cmd_halt)

    p = sub.add_parser("scan", help="Size, shape, sharpness, duplicates")
    p.add_argument("--details", action="store_true"); p.set_defaults(fn=cmd_scan)

    sub.add_parser("contact-sheet", help="Grid images of the whole dataset").set_defaults(fn=cmd_contact_sheet)

    p = sub.add_parser("look", help="Ask the vision model about the images")
    p.add_argument("question"); p.add_argument("--images", nargs="+"); p.add_argument("--all", action="store_true")
    p.add_argument("--grid", action="store_true", help="rate every rendered checkpoint against the base model")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=600); p.set_defaults(fn=cmd_look)

    p = sub.add_parser("set", help="Set LoRA type, trigger word, name")
    p.add_argument("--type"); p.add_argument("--trigger"); p.add_argument("--name"); p.add_argument("--why")
    p.set_defaults(fn=cmd_set)

    p = sub.add_parser("curate", help="Drop, crop or restore an image in the working copy")
    p.add_argument("action", choices=["drop", "crop", "restore"]); p.add_argument("image")
    p.add_argument("--box"); p.add_argument("--why"); p.set_defaults(fn=cmd_curate)

    p = sub.add_parser("caption", help="Caption every image with the vision model")
    p.add_argument("--note"); p.add_argument("--overwrite", action="store_true"); p.set_defaults(fn=cmd_caption)

    sub.add_parser("captions", help="Show all captions").set_defaults(fn=cmd_captions)

    p = sub.add_parser("set-caption", help="Rewrite one caption")
    p.add_argument("image"); p.add_argument("text"); p.add_argument("--why"); p.set_defaults(fn=cmd_set_caption)

    p = sub.add_parser("log", help="Write a decision to the run log")
    p.add_argument("step"); p.add_argument("decision"); p.add_argument("--why"); p.set_defaults(fn=cmd_log)

    p = sub.add_parser("done", help="Mark a workflow step finished")
    p.add_argument("step"); p.add_argument("--why"); p.set_defaults(fn=cmd_done)

    p = sub.add_parser("vision", help="Start/stop the local vision model")
    p.add_argument("action", choices=["start", "stop", "status"]); p.set_defaults(fn=cmd_vision)

    sub.add_parser("gpu", help="VRAM used and free").set_defaults(fn=cmd_gpu)
    from autopilot import cli_train
    cli_train.register(sub)
    sub.add_parser("skill", help="Build the Perplexity skill zip for this machine").set_defaults(fn=cmd_skill)
    return ap


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a = build_parser().parse_args(argv)
    from autopilot import guard
    import threading

    def _heartbeat():
        while True:
            guard.touch_agent()
            threading.Event().wait(30)
    threading.Thread(target=_heartbeat, daemon=True).start()
    try:
        a.fn(a)
    except SystemExit:
        raise
    except (runs.RunError, vision.VisionError, ValueError) as e:
        fail(str(e))
    except Exception as e:  # never dump a traceback on the agent
        fail(f"{type(e).__name__}: {e}")
