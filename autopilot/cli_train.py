"""Commands for the second half of a run: settings, training, testing, picking, report."""

import sys
import subprocess
import argparse
import re
import shutil
import time
from pathlib import Path

from autopilot import config, evaluate, guard, images, live, recommend, report, runs, train, vision

MAX_ATTEMPTS = 3  # first try + 2 retries


def _cli():
    from autopilot import cli
    return cli


def _out(obj, code=0):
    _cli().out(obj, code)


def _fail(msg, **extra):
    _cli().fail(msg, **extra)


def _free_gb() -> float:
    info = _cli().gpu_info()
    return info.get("free_gb", 0.0)


# ---------------------------------------------------------------- settings

def cmd_recommend(a):
    run = runs.get(a.run)
    s = run.state()
    lora = s["lora"]
    if not lora.get("type"):
        _fail("Set the LoRA type first (set --type ...).")
    vis = vision.status()["running"]
    free = _free_gb() + (23.0 if vis else 0.0)  # the vision model is stopped before training
    scan = images.scan(run.dataset)
    rec = recommend.recommend(scan["readable"], lora["type"], scan["min_side"], free, a.preset)
    run.update(settings=rec)
    run.log("settings", f"Recommended settings ({a.preset} preset)",
            "; ".join(f"{k} = {v['value']}" for k, v in rec["settings"].items()), source="tool")
    _out({"ok": True, **rec,
          "next": "Accept, or change a value with: tune <key> <value> --why \"...\". Then: done settings"})


def cmd_tune(a):
    run = runs.get(a.run)
    s = run.state()
    rec = s.get("settings")
    if not rec:
        _fail("No settings yet. Run: recommend")
    if a.key not in rec["settings"]:
        _fail(f"Unknown setting {a.key!r}. Known: {sorted(rec['settings'])}")
    if not a.why:
        _fail("Say why: --why \"...\"")
    if a.key == "flip" and a.value.lower() in ("1", "true", "yes", "on") and \
            (s["lora"].get("type") in ("character", "hybrid")):
        _fail("Refused: flipping a face confuses the model (a person's left and right sides differ; AI Toolkit's "
              "docs warn about this). Flip stays off for a character or hybrid LoRA.")
    old = rec["settings"][a.key]["value"]
    raw = a.value
    if isinstance(old, bool):
        val = raw.lower() in ("1", "true", "yes", "on")
    elif isinstance(old, int):
        val = int(float(raw))
    elif isinstance(old, float):
        val = float(raw)
    else:
        val = raw
    rec["settings"][a.key] = {"value": val, "why": f"Changed by the agent from {old}: {a.why}"}
    run.update(settings=rec)
    run.log("settings", f"Changed {a.key} from {old} to {val}", a.why)
    _out({"ok": True, "key": a.key, "old": old, "new": val})


def cmd_prompts(a):
    run = runs.get(a.run)
    s = run.state()
    if a.action == "add":
        if not a.text:
            _fail("prompts add \"<prompt with the trigger word>\" [--plain \"<same without trigger>\"] --why ...")
        extra = s.get("extra_prompts", [])
        if len(extra) >= 4:
            _fail("At most 4 extra prompts.")
        extra.append({"text": a.text, "plain": a.plain or a.text.replace(s["lora"]["trigger"], "").strip(" ,")})
        run.update(extra_prompts=extra)
        run.log("evaluate", f"Added test prompt: {a.text}", a.why or "")
    if not s["lora"].get("type"):
        _fail("Set the LoRA type and trigger first.")
    _out({"ok": True, "prompts": evaluate.prompts_for(run.state()), "seeds": evaluate.seeds_for(run.state())})


# ---------------------------------------------------------------- training

def _refuse_if_stopped(s: dict):
    if s.get("stopped_by_user"):
        _fail("The user stopped this run. Do not restart or continue it. End your turn and tell the user "
              "it is stopped.")
    if s.get("halted"):
        _fail("This run was stopped before training because the images cannot make a good LoRA. Do not continue "
              "it. Tell the user why (status gives tell_user) and end your turn.")


def cmd_train(a):
    run = runs.get(a.run)
    s = run.state()
    _refuse_if_stopped(s)
    lora = s["lora"]
    if not all(lora.values()):
        _fail("Set type, trigger and name first.")
    rec = s.get("settings")
    if not rec:
        _fail("No settings yet. Run: recommend")
    if s.get("active_job") and not a.force:
        j = s["active_job"]
        if j["kind"] == "train" and train.progress(Path(j["dir"]))["status"] == "running":
            _fail("Training is already running. Use: wait")
    attempts = train.latest_attempt(run.dir)
    if attempts >= MAX_ATTEMPTS:
        _fail(f"Already tried {attempts} times. Stop retrying: pick from what exists, or report the failure.")
    caps = [p for p in images.list_images(run.dataset) if not p.with_suffix(".txt").exists()]
    if caps:
        _fail(f"{len(caps)} images have no caption. Run: caption")

    # the queue: one run on the GPU at a time (a retry of this run's own training skips it)
    from autopilot import queue
    name = lora["name"]
    if not a.from_queue and not attempts:
        left = queue.pending()
        if left and not a.later:
            a.later = True  # folders of this request are not prepared yet: hold, do not start
        if a.later:
            pos = queue.enqueue(run, held=True)
            run.mark_done("settings")
            run.log("train", f"In the training queue (number {pos})",
                    "More folders are being prepared; training starts when the last one is ready.", source="tool")
            left = queue.pending()
            _out({"ok": True, "queued": True, "position": pos, "training_starts": "after the last folder is prepared",
                  **({"folders_left": [m["folder"] for m in left]} if left else {}),
                  "next": (f"Now prepare the next folder of this request: {queue.next_call(left[0])}, then the "
                           "same steps up to train()." if left else
                           "Prepare the next folder: start(folder=...) and its steps up to settings. For the LAST "
                           "folder call train() without later: then every queued run trains, one after another.")})
        queue.adopt_prepared(exclude=run.id)
        o = queue.owner(exclude=run.id)
        ahead = [r for r in queue.waiting() if r.id != run.id]
        if o or ahead:
            pos = queue.enqueue(run, held=False)
            queue.release_all()
            run.mark_done("settings")
            run.log("train", f"In the training queue (number {pos})",
                    f"Another run is using the GPU ({o.state()['lora'].get('name')})." if o else
                    "Runs queued earlier train first.", source="tool")
            started = None
            if not o:  # the GPU is free: start the first in line now
                head = queue.released()[0]
                r = subprocess.run([sys.executable, "-m", "autopilot", "--run", head.id, "train", "--from-queue",
                                    "--why", "The GPU is free and this run is first in the training queue."],
                                   capture_output=True, text=True, encoding="utf-8", errors="replace",
                                   cwd=str(config.ROOT), timeout=110)
                started = head.state()["lora"].get("name") if '"ok": true' in r.stdout else None
            guard.ensure(run.id)
            _out({"ok": True, "queued": True, "position": pos, "now_training": started,
                  "queue": queue.describe(),
                  "next": "Every queued run trains one after another; the guardian tests each, picks the best "
                          "checkpoint and writes its report. Tell the user the queue (the `queue` list) and that "
                          "they can ask 'is it done?' any time. You can end your turn now."})
    if a.from_queue:
        o = queue.owner(exclude=run.id)
        if o:
            _fail(f"The GPU is in use by {o.id}; this run stays in the queue.")
    if s.get("queued"):
        run.update(queued=None)  # it trains now: no longer waiting in line

    # guardrail 1: the vision model must not share the GPU with training
    stopped = None
    if vision.status()["state"] != "down":
        stopped = vision.stop()
        run.log("train", "Stopped the vision model before training", "Training needs the GPU memory.", source="tool")
        time.sleep(3)
    flat = recommend.flat(rec)
    # guardrail 2: enough free memory for the chosen batch
    need = recommend.MEASURED.get(flat["batch_size"], (45, 0))[0] + 2
    free = _free_gb()
    if free < need:
        _fail(f"Only {free:.0f} GB GPU memory free; batch {flat['batch_size']} needs about {need:.0f} GB. "
              "Lower batch_size with tune, or free the GPU.", free_gb=free)
    res = train.start(run.dir, run.dataset, flat, lora["trigger"], lora["name"])
    if not res["runner_started"]:
        _fail("Training did not start (runner did not report in).", **res)
    run.update(active_job={"kind": "train", "dir": res["dir"], "attempt": res["attempt"],
                           "started": time.time()})
    guard.ensure(run.id)
    run.mark_done("settings")
    run.log("train", f"Started training attempt {res['attempt']}",
            a.why or f"{flat['steps']} steps, batch {flat['batch_size']}, lr {flat['learning_rate']}, rank {flat['rank']}",
            source="agent" if a.why else "tool")
    est = rec["estimate"]
    _out({"ok": True, **res, "vision_stopped": bool(stopped), "free_gb_before": free,
          "estimate_minutes": est["train_minutes"] + 3,
          "next": "Run: wait   (it returns when training finishes, fails, or after the timeout)"})


def cmd_wait(a):
    run = runs.get(a.run)
    _refuse_if_stopped(run.state())
    j = run.state().get("active_job")
    if not j and run.state().get("queued"):
        from autopilot import queue
        return _out({"ok": True, "event": "queued", "queue": queue.describe(),
                     "next": "This run waits in the training queue and starts on its own. Nothing to wait for: tell "
                             "the user the queue and end your turn."})
    if not j:
        _fail("Nothing is running. Start with: train   or   render")
    d = Path(j["dir"])
    timeout = a.seconds if a.seconds else a.timeout * 60
    guard.ensure(run.id)
    if j["kind"] == "train":
        r = train.wait(d, timeout, on_checkpoint=a.every_checkpoint, on_poll=lambda: live.safe_write(run))
        r.pop("attempt_dir", None)
        if r["event"] in ("still_running", "checkpoint_saved"):
            r["next"] = "Still running. Call wait again right now. Do not end your turn and do not ask the user to come back: you stay until the report is built, however many hours that takes."
        if r["event"] in ("finished", "failed", "stalled"):
            run.update(active_job=None)
            if r["event"] == "finished":
                run.mark_done("train")
                run.update(trained_attempt=j["attempt"])
                r["next"] = "Run: render"
            else:
                r["next"] = ("Decide: fix the cause with tune (e.g. lower batch_size for out_of_memory, "
                             "lower learning_rate for nan_loss) and run train again, at most "
                             f"{MAX_ATTEMPTS} attempts in total. Log why.")
        return _out({"ok": True, **r})
    # render job
    t0 = time.time()
    while True:
        live.safe_write(run)
        p = evaluate.render_progress(run.dir)
        if p["status"] in ("done", "failed"):
            run.update(active_job=None)
            if p["status"] == "done":
                st = run.state()
                g = evaluate.grids(run.dir, st, strength=j.get("strength", 1.0))
                p["grids"] = [str(x) for x in g]
                p["next"] = "Run: score   then look at the grids (look --grid)"
            return _out({"ok": p["status"] == "done", "event": p["status"], **p})
        if time.time() - t0 > timeout:
            return _out({"ok": True, "event": "still_running", **p, "next": "Still running. Call wait again right now. Do not end your turn and do not ask the user to come back: you stay until the report is built, however many hours that takes."})
        time.sleep(10)


def cmd_train_status(a):
    run = runs.get(a.run)
    n = train.latest_attempt(run.dir)
    if not n:
        _fail("No training yet.")
    p = train.progress(train.attempt_dir(run.dir, n))
    p.pop("attempt_dir", None)
    live.safe_write(run)
    _out({"ok": True, "attempt": n, **p})


# ---------------------------------------------------------------- testing

def cmd_render(a):
    run = runs.get(a.run)
    s = run.state()
    _refuse_if_stopped(s)
    attempt = s.get("trained_attempt") or train.latest_attempt(run.dir)
    if not attempt:
        _fail("Nothing trained yet.")
    if s.get("active_job"):
        _fail("A job is still running. Use: wait")
    if vision.status()["state"] != "down":
        vision.stop()
    strengths = [float(x) for x in a.strengths.split(",")]
    only = a.checkpoints.split(",") if a.checkpoints else None
    res = evaluate.start_render(run.dir, s, attempt, only, strengths)
    vj = s.get("vision_judgement") or {}
    for st_ in strengths:
        vj.pop(f"{st_:.2f}", None)  # new images: old ratings no longer apply
    run.update(vision_judgement=vj)
    run.update(active_job={"kind": "render", "dir": res["job_dir"], "strength": strengths[0],
                           "started": time.time()})
    guard.ensure(run.id)
    run.log("evaluate", f"Rendering {len(res['checkpoints'])} checkpoints at strength {a.strengths} on Krea 2 Turbo",
            a.why or "Same prompts and seeds for every checkpoint, plus a no-LoRA baseline.",
            source="agent" if a.why else "tool")
    _out({"ok": True, **res, "next": "Run: wait"})


def cmd_score(a):
    run = runs.get(a.run)
    s = run.state()
    res = evaluate.score(run.dir, s, a.strength)
    scores = s.get("scores", {})
    scores[f"{a.strength:.2f}"] = res
    run.update(scores=scores)
    run.mark_done("evaluate")
    best = res.get("suggested")
    run.log("evaluate", f"Scored {len(res['checkpoints'])} checkpoints at strength {a.strength}; "
            f"highest balance score: {best}", f"Metric: {res['metric']}", source="tool")
    res["how_to_read"] = ("likeness_gain: closer to the training set than the base model (higher = stronger LoRA). "
                          "adherence_change: prompt-following vs base (below about -0.02 = the LoRA is overriding prompts). "
                          "leak_gain: the look shows up WITHOUT the trigger (higher = leaking). "
                          "score combines them; it is a hint, not the decision.")
    res["grids"] = [str(p) for p in sorted(evaluate.render_dir(run.dir).glob("grid_*.jpg"))]
    plan = _extend_plan(run)
    if plan:
        res["train_longer"] = plan
        res["next"] = plan["why"] + " Call extend_training now (no need to look first)."
    short = dict(res)
    short["checkpoints"] = [{k: v for k, v in c.items() if k not in ("per_prompt_likeness", "likeness_style",
                                                                      "likeness_subject", "images")}
                            for c in res["checkpoints"]]
    _out({"ok": True, **short})


MAX_EXTENSIONS = 2


def _extend_plan(run) -> dict | None:
    """{'to': steps, 'why': ...} when the tests say training should continue, else None.
    It should when the best-scoring checkpoint is the LAST one: the LoRA was still improving.
    Never in the quick preset: it only checks that every part works, so it stays short."""
    s = run.state()
    if (s.get("settings") or {}).get("preset") == "quick":
        return None
    sc = (s.get("scores") or {}).get("1.00") or {}
    rows = sc.get("checkpoints") or []
    if not rows or sc.get("suggested") != rows[-1]["id"]:
        return None
    if (s.get("extensions") or 0) >= MAX_EXTENSIONS:
        return None
    attempt = s.get("trained_attempt") or train.latest_attempt(run.dir)
    total = train._total_steps(train.attempt_dir(run.dir, attempt))
    cap = recommend.MAX_STEPS.get(s["lora"]["type"], 4000)
    to = min(cap, int(round(total * 1.5 / 50)) * 50)
    if to <= total:
        return None
    return {"to": to, "from": total,
            "why": f"The best-scoring checkpoint is the last one ({rows[-1]['id']}): the LoRA was still improving "
                   f"when training stopped. Continue from step {total} to {to}, then test the new checkpoints."}


def cmd_extend(a):
    run = runs.get(a.run)
    s = run.state()
    _refuse_if_stopped(s)
    if s.get("active_job"):
        _fail("A job is still running. Use: wait")
    plan = _extend_plan(run)
    if not plan:
        _fail("No reason to train longer: the best checkpoint is not the last one, the limit is reached, "
              "or this is a quick (test) run, which never trains longer. Pick from the tested checkpoints.")
    if vision.status()["state"] != "down":
        vision.stop()
        time.sleep(3)
    attempt = s.get("trained_attempt") or train.latest_attempt(run.dir)
    d = train.attempt_dir(run.dir, attempt)
    res = train.extend(d, plan["to"])
    if not res["runner_started"]:
        _fail("Training did not start again (runner did not report in).", **res)
    # the run goes back to training; the tests run again on the new checkpoints
    (run.dir / "render_job" / "status.json").unlink(missing_ok=True)
    st = run.state()
    st["steps_done"] = [x for x in st["steps_done"] if x not in ("train", "evaluate", "decide", "report")]
    run.save_state(st)
    run.update(active_job={"kind": "train", "dir": str(d), "attempt": attempt, "started": time.time()},
               extensions=(s.get("extensions") or 0) + 1, pick=None)
    rec = s.get("settings")
    if rec and "steps" in rec["settings"]:
        rec["settings"]["steps"] = {"value": plan["to"], "why": plan["why"]}
        run.update(settings=rec)
    guard.ensure(run.id)
    run.log("train", f"Training longer: step {plan['from']} to {plan['to']}", a.why or plan["why"],
            source="agent" if a.why else "tool")
    # a finished report no longer refreshes itself: open the live page again
    from autopilot import live
    live.safe_write(run)
    res["page_opened"] = _cli().open_in_browser(live.page(run))
    _out({"ok": True, **res, "next": "Run: wait. When it finishes: render (only the new checkpoints are drawn), "
                                     "score, judge_checkpoints, pick."})


def cmd_pick(a):
    run = runs.get(a.run)
    s = run.state()
    if not a.why:
        _fail("Say why: --why \"...\" (this is the headline of the report)")
    attempt = s.get("trained_attempt") or train.latest_attempt(run.dir)
    ck = {c["id"]: c for c in train.checkpoints(train.attempt_dir(run.dir, attempt))}
    if a.checkpoint not in ck:
        _fail(f"No checkpoint {a.checkpoint!r}. Have: {sorted(ck)}")
    plan = _extend_plan(run)
    if plan:
        _fail("Not yet: " + plan["why"] + " Call extend first (extend_training).", extend_to=plan["to"])
    sc = (s.get("scores") or {}).get(f"{a.strength:.2f}") or {}
    rows = {c["id"]: c for c in sc.get("checkpoints", [])}
    best = sc.get("suggested")
    if best and a.checkpoint != best and not a.confirm:
        def row(i):
            c = rows.get(i, {})
            return {"checkpoint": i, "likeness_gain": c.get("likeness_gain"), "prompt_following": c.get("adherence_change"),
                    "leak": c.get("leak_gain"), "score": c.get("score")}
        _fail(f"The tests rate {best} best, not {a.checkpoint}. Compare the numbers, then look at both columns "
              "(look --grid). If you still prefer yours, call pick again with confirm=true and a why that names "
              "what you SEE in the images (which prompts, what is better). Do not claim numbers the table "
              "does not show.", yours=row(a.checkpoint), top=row(best))
    slug = re.sub(r"[^A-Za-z0-9]+", "_", s["lora"]["name"]).strip("_") or "lora"
    final = run.dir / "final"
    final.mkdir(exist_ok=True)
    dest = final / f"{slug}_{s['lora']['trigger']}.safetensors"
    shutil.copy2(ck[a.checkpoint]["path"], dest)
    pick = {"checkpoint": a.checkpoint, "strength": a.strength, "why": a.why, "file": str(dest)}
    run.update(pick=pick)
    run.mark_done("decide")
    if best and a.checkpoint != best:
        run.log("decide", f"Chose {a.checkpoint} over the top-scored {best}", a.why)
    run.log("decide", f"Picked {a.checkpoint} at strength {a.strength}", a.why)
    _out({"ok": True, **pick, "next": "Run: report --summary \"<3 to 5 plain sentences for the user>\""})


def cmd_report(a):
    run = runs.get(a.run)
    if a.summary:
        run.update(summary=a.summary)
        run.log("report", "Wrote the summary", a.summary)
    path = report.build(run)
    run.mark_done("report")
    from autopilot import live
    live.safe_write(run)
    # the page opened at the start reloads into this report on its own; open it only if it never was
    opened = False if run.state().get("page_opened") else _cli().open_in_browser(path)
    _out({"ok": True, "report": str(path), "report_opened": opened, "already_open": bool(run.state().get("page_opened")),
          "model_card": str(run.dir / "final" / "MODEL_CARD.md")})


def register(sub):
    p = sub.add_parser("recommend", help="Training settings with a reason for each")
    p.add_argument("--preset", choices=["full", "quick"], default="full"); p.set_defaults(fn=cmd_recommend)

    p = sub.add_parser("tune", help="Change one setting (logged)")
    p.add_argument("key"); p.add_argument("value"); p.add_argument("--why"); p.set_defaults(fn=cmd_tune)

    p = sub.add_parser("prompts", help="Show or add test prompts")
    p.add_argument("action", nargs="?", choices=["list", "add"], default="list")
    p.add_argument("text", nargs="?"); p.add_argument("--plain"); p.add_argument("--why")
    p.set_defaults(fn=cmd_prompts)

    p = sub.add_parser("extend", help="Continue training when the best checkpoint is the last one")
    p.add_argument("--why"); p.set_defaults(fn=cmd_extend)

    p = sub.add_parser("train", help="Start training in the background")
    p.add_argument("--why"); p.add_argument("--force", action="store_true")
    p.add_argument("--later", action="store_true", help="queue it, but wait until the last folder is prepared")
    p.add_argument("--from-queue", action="store_true", help=argparse.SUPPRESS); p.set_defaults(fn=cmd_train)

    p = sub.add_parser("wait", help="Wait for training or rendering")
    p.add_argument("--timeout", type=int, default=20, help="minutes (default 20)")
    p.add_argument("--seconds", type=int, help="return after this many seconds instead (MCP uses 90)")
    p.add_argument("--every-checkpoint", action="store_true"); p.set_defaults(fn=cmd_wait)

    sub.add_parser("train-status", help="Training progress right now").set_defaults(fn=cmd_train_status)

    p = sub.add_parser("render", help="Render test images from each checkpoint on Krea 2 Turbo")
    p.add_argument("--checkpoints", help="comma list, default all"); p.add_argument("--strengths", default="1.0")
    p.add_argument("--why"); p.set_defaults(fn=cmd_render)

    p = sub.add_parser("score", help="Score the rendered checkpoints")
    p.add_argument("--strength", type=float, default=1.0); p.set_defaults(fn=cmd_score)

    p = sub.add_parser("pick", help="Choose the final checkpoint")
    p.add_argument("checkpoint"); p.add_argument("--strength", type=float, default=1.0); p.add_argument("--why")
    p.add_argument("--confirm", action="store_true"); p.set_defaults(fn=cmd_pick)

    p = sub.add_parser("report", help="Build the HTML report and model card")
    p.add_argument("--summary"); p.set_defaults(fn=cmd_report)
