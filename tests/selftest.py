"""Self-test: checks the parts that need no GPU and no models, in about a minute.

It works in a temporary workspace, on a copy of the example's training images, and never touches
real runs. It checks: the commands start, a run starts and scans, contact sheets are drawn, the
settings for every type and preset, the quick preset never trains longer, trigger words, the MCP
server's tools, the skill zip, and that the example report is complete.

Run:  .venv\\Scripts\\python tests\\selftest.py
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="autopilot_selftest_"))
ENV = {**os.environ, "AUTOPILOT_WORKSPACE": str(TMP / "workspace"), "AUTOPILOT_NO_BROWSER": "1",
       "PYTHONIOENCODING": "utf-8"}
os.environ.update(ENV)
sys.path.insert(0, str(ROOT))
passed = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global passed
    if not ok:
        print(f"FAIL  {name}  {detail}")
        sys.exit(1)
    passed += 1
    print(f"ok    {name}")


def cli(*args) -> dict:
    r = subprocess.run([sys.executable, "-m", "autopilot", *args], cwd=ROOT, env=ENV,
                       capture_output=True, text=True, encoding="utf-8")
    try:
        return json.loads(r.stdout)
    except json.JSONDecodeError:
        return {"ok": False, "stdout": r.stdout[-500:], "stderr": r.stderr[-800:]}


def main() -> None:
    # 1. a run starts from a folder and the scan reads every image
    data = TMP / "images"
    data.mkdir()
    for f in sorted((ROOT / "examples" / "akane" / "dataset").glob("*.webp")):
        shutil.copy2(f, data / f.name)
    n = len(list(data.iterdir()))
    res = cli("start", str(data), "--type", "character", "--name", "Selftest", "--note", "self-test")
    check("start a run", res.get("ok") is True, str(res)[:300])
    check("scan reads every image", res.get("scan", {}).get("readable") == n, str(res.get("scan"))[:200])
    check("contact sheet drawn", all(Path(p).is_file() for p in res.get("contact_sheets", [])) and res["contact_sheets"])
    check("the original folder is not changed", len(list(data.iterdir())) == n)
    check("status answers", cli("status").get("ok") is True)

    # 2. settings for every type and preset
    from autopilot import recommend
    for t in ("character", "style", "hybrid", "object"):
        r = recommend.recommend(20, t, 1024, 50, "full")["settings"]
        check(f"full settings for {t}", 0 < r["steps"]["value"] <= recommend.MAX_STEPS[t], str(r["steps"]))
    q = recommend.recommend(10, "character", 1024, 50, "quick")["settings"]
    check("quick preset is 60 steps, a checkpoint every 20",
          (q["steps"]["value"], q["save_every"]["value"]) == (60, 20))

    # 3. the quick preset never trains longer, even when the last checkpoint scores best
    from autopilot import cli_train, runs
    run = runs.get(res["run_id"])
    s = run.state()
    s["settings"] = {"preset": "quick", "settings": {}}
    s["scores"] = {"1.00": {"suggested": "step_00060", "checkpoints": [{"id": "step_00020"}, {"id": "step_00060"}]}}
    run.save_state(s)
    check("quick run never trains longer", cli_train._extend_plan(run) is None)

    # 4. trigger words: made-up, lowercase letters, different each time
    from autopilot import trigger
    words = {trigger.word(5) for _ in range(50)}
    check("trigger words look right", all(w.isalpha() and w.islower() and len(w) == 5 for w in words)
          and len(words) > 40)

    # 5. the MCP server lists its tools, each with a description
    import asyncio
    from autopilot import mcp_server
    tools = asyncio.run(mcp_server.server.list_tools())
    check("MCP server has 33 tools", len(tools) == 33, str(len(tools)))
    check("every tool is described", all((t.description or "").strip() for t in tools))

    # 6. the Perplexity skill builds
    res = cli("skill")
    z = ROOT / "dist" / "lora-autopilot-skill.zip"
    check("skill zip builds", res.get("ok") is True and z.is_file(), str(res)[:300])
    with zipfile.ZipFile(z) as zf:
        check("skill zip has SKILL.md", any(n.endswith("SKILL.md") for n in zf.namelist()))

    # 7. the example report in the repo points only to files that exist
    from autopilot import export
    html = (ROOT / "examples" / "akane" / "report.html").read_text(encoding="utf-8")
    refs = [r for r in export._refs(html) if not r.endswith(".safetensors")]
    js = [r.replace(".png", ".webp").replace(".jpg", ".webp") for r in refs]
    missing = [r for r in js if not (ROOT / "examples" / "akane" / r).exists()]
    check(f"example report: all {len(refs)} files it shows are there", not missing, str(missing[:5]))

    print(f"\nAll {passed} checks passed.")


if __name__ == "__main__":
    try:
        main()
    finally:
        if TMP.name.startswith("autopilot_selftest_") and TMP.parent == Path(tempfile.gettempdir()):
            shutil.rmtree(TMP, ignore_errors=True)  # only the folder mkdtemp made above
