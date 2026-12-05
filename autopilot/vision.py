"""The local vision model (Qwen 4 via llama.cpp's llama-server).

Started on demand, stopped before training. We only ever stop the process we
started ourselves (its PID is kept in .state/vision.json), never other
llama-server processes such as the one inside the Perplexity app.
"""

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from autopilot import config, images

PID_FILE = "vision.json"


class VisionError(Exception):
    pass


def _cfg() -> dict:
    return config.load()["vision"]


def _url(path: str) -> str:
    return f"http://127.0.0.1:{_cfg()['port']}{path}"


def _probe() -> str:
    """'ok' = ready, 'loading' = a server answers but is still loading, 'down' = nothing there.

    The port is the source of truth: it is ours (config vision.port). Process
    lookups can be blocked inside the agent's sandbox, so they are not relied on.
    """
    try:
        with urllib.request.urlopen(_url("/health"), timeout=10) as r:
            return "ok" if r.status == 200 else "loading"
    except urllib.error.HTTPError:
        return "loading"  # e.g. 503 while the model loads
    except Exception:
        return "down"


def _healthy() -> bool:
    return _probe() == "ok"


def _pid_info() -> dict | None:
    p = config.state_dir() / PID_FILE
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _pid_alive(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                         capture_output=True, text=True).stdout
    return "llama-server" in out.lower()


def status() -> dict:
    info = _pid_info()
    state = _probe()
    return {"running": state == "ok", "state": state, "pid": info["pid"] if info else None,
            "port": _cfg()["port"], "model": Path(_cfg()["model"]).name}


def _free_vram_gb() -> float | None:
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    if q.returncode != 0:
        return None
    used, total = (int(x) for x in q.stdout.strip().splitlines()[0].split(","))
    return (total - used) / 1024


def _wait_ready(timeout: float, max_down: float = 30) -> bool:
    """Wait until the server on our port is ready. False if nothing answers for max_down s."""
    t0 = last_up = time.time()
    while time.time() - t0 < timeout:
        state = _probe()
        if state == "ok":
            return True
        if state == "loading":
            last_up = time.time()
        elif time.time() - last_up > max_down:
            return False
        time.sleep(1)
    return False


def start() -> dict:
    """Start the vision model, at most ONE copy, and only if the GPU has room.

    Two guards (a frozen PC on Dec 4 came from skipping them):
      - a lock file, so two commands started at once can't each load a copy;
      - a free-VRAM check, so the model never spills into system RAM
        (on Windows that makes the whole PC crawl or freeze).
    """
    cfg = _cfg()
    timeout = cfg.get("startup_timeout", 300)

    # already running, or still loading: never start a second copy
    state = _probe()
    if state == "ok":
        return {**status(), "started": False, "note": "already running"}
    if state == "loading":
        if _wait_ready(timeout):
            return {**status(), "started": False, "note": "was loading, now ready"}
        raise VisionError("The vision model is not answering. Run: vision stop")

    lock = config.state_dir() / "vision.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except FileExistsError:
        if time.time() - lock.stat().st_mtime < timeout:
            # someone else is starting it; wait for their pid file then for health
            if _wait_ready(timeout, max_down=timeout):
                return {**status(), "started": False, "note": "started by another command"}
            raise VisionError("Timed out waiting for another command to start the vision model.")
        lock.unlink(missing_ok=True)  # stale lock from a crash
        return start()

    try:
        server, model, mmproj = (config.path(cfg[k]) for k in ("server", "model", "mmproj"))
        for f in (server, model, mmproj):
            if not f.exists():
                raise VisionError(f"Missing file: {f}. See README, 'Install'.")
        need = float(cfg.get("vram_gb", 26))
        free = _free_vram_gb()
        if free is not None and free < need:
            raise VisionError(
                f"Not enough free GPU memory for the vision model: {free:.1f} GB free, needs {need:.0f} GB. "
                "Something else is using the GPU (a training job, a render, or another model). "
                "Check with: gpu")
        log = open(config.state_dir() / "vision.log", "w", encoding="utf-8")
        flags = 0
        if os.name == "nt":
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW  # hidden console: children never pop a window
        proc = subprocess.Popen(
            [str(server), "-m", str(model), "--mmproj", str(mmproj), "-ngl", "999",
             "-c", str(cfg.get("context", 32768)), "-np", "1",
             "--host", "127.0.0.1", "--port", str(cfg["port"])],
            stdout=log, stderr=subprocess.STDOUT, creationflags=flags,
        )
        (config.state_dir() / PID_FILE).write_text(json.dumps({"pid": proc.pid, "started": time.time()}))
    finally:
        lock.unlink(missing_ok=True)

    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise VisionError(f"Vision model exited during startup. See {config.state_dir() / 'vision.log'}")
        if _healthy():
            return {**status(), "started": True, "load_seconds": round(time.time() - t0, 1)}
        time.sleep(1)
    raise VisionError("Vision model did not become ready in time.")


def stop() -> dict:
    """Stop OUR vision server (by the PID we saved), and confirm the port went quiet."""
    info = _pid_info()
    if _probe() == "down":
        (config.state_dir() / PID_FILE).unlink(missing_ok=True)
        return {"stopped": False, "note": "was not running"}
    if not info:
        raise VisionError("A server answers on the vision port but we have no record of starting it; "
                          "not stopping it. Close it by hand or change vision.port.")
    r = subprocess.run(["taskkill", "/PID", str(info["pid"]), "/F"], capture_output=True, text=True)
    for _ in range(40):
        if _probe() == "down":
            (config.state_dir() / PID_FILE).unlink(missing_ok=True)
            return {"stopped": True, "pid": info["pid"]}
        time.sleep(0.5)
    raise VisionError(f"Could not stop the vision model (pid {info['pid']}): {(r.stderr or r.stdout).strip()[:200]}")


def _post(body: dict) -> dict:
    req = urllib.request.Request(_url("/v1/chat/completions"), json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def ask(image_paths: list[Path], question: str, max_tokens: int = 600,
        max_side: int = 768, temperature: float = 0.2) -> str:
    """Ask the vision model a question about one or more images (starts it if needed)."""
    content = [{"type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64," + images.to_jpeg_b64(p, max_side)}}
               for p in image_paths]
    content.append({"type": "text", "text": question})
    body = {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if _probe() != "ok":
        start()
    try:
        data = _post(body)
    except urllib.error.HTTPError as e:
        raise VisionError(f"Vision model error {e.code}: {e.read().decode(errors='replace')[:300]}")
    except urllib.error.URLError:
        # server went away between calls: start it (or wait for it) once, then retry
        start()
        data = _post(body)
    return data["choices"][0]["message"]["content"].strip()
