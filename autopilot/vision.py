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


def _healthy() -> bool:
    try:
        with urllib.request.urlopen(_url("/health"), timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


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
    alive = bool(info and _pid_alive(info["pid"]))
    return {"running": alive and _healthy(), "pid": info["pid"] if alive else None,
            "port": _cfg()["port"], "model": Path(_cfg()["model"]).name}


def start() -> dict:
    st = status()
    if st["running"]:
        return {**st, "started": False, "note": "already running"}
    cfg = _cfg()
    server, model, mmproj = (config.path(cfg[k]) for k in ("server", "model", "mmproj"))
    for f in (server, model, mmproj):
        if not f.exists():
            raise VisionError(f"Missing file: {f}. See README, 'Install'.")
    log = open(config.state_dir() / "vision.log", "w", encoding="utf-8")
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    proc = subprocess.Popen(
        [str(server), "-m", str(model), "--mmproj", str(mmproj), "-ngl", "999",
         "-c", str(cfg.get("context", 65536)), "--host", "127.0.0.1", "--port", str(cfg["port"])],
        stdout=log, stderr=subprocess.STDOUT, creationflags=flags,
    )
    (config.state_dir() / PID_FILE).write_text(json.dumps({"pid": proc.pid, "started": time.time()}))
    t0 = time.time()
    while time.time() - t0 < cfg.get("startup_timeout", 300):
        if proc.poll() is not None:
            raise VisionError(f"Vision model exited during startup. See {config.state_dir() / 'vision.log'}")
        if _healthy():
            return {**status(), "started": True, "load_seconds": round(time.time() - t0, 1)}
        time.sleep(1)
    raise VisionError("Vision model did not become ready in time.")


def stop() -> dict:
    info = _pid_info()
    if not info or not _pid_alive(info["pid"]):
        (config.state_dir() / PID_FILE).unlink(missing_ok=True)
        return {"stopped": False, "note": "was not running"}
    subprocess.run(["taskkill", "/PID", str(info["pid"]), "/F"], capture_output=True)
    for _ in range(30):
        if not _pid_alive(info["pid"]):
            break
        time.sleep(0.5)
    (config.state_dir() / PID_FILE).unlink(missing_ok=True)
    return {"stopped": True, "pid": info["pid"]}


def ask(image_paths: list[Path], question: str, max_tokens: int = 600,
        max_side: int = 768, temperature: float = 0.2) -> str:
    """Ask the vision model a question about one or more images."""
    if not status()["running"]:
        start()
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
    req = urllib.request.Request(_url("/v1/chat/completions"), json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        raise VisionError(f"Vision model error {e.code}: {e.read().decode(errors='replace')[:300]}")
    return data["choices"][0]["message"]["content"].strip()
