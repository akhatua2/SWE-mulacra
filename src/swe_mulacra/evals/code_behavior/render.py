"""Generic render harness: clone repo, apply patch, run app, screenshot.

Task-specific knowledge lives entirely in the task directory:
  render_config.json  — how to install deps, start the app, which ports
  screenshot.js       — Playwright navigation + screenshot logic for this app
  seed.sql            — optional SQL to seed the app's DB before starting

This module contains no app-specific logic and works for any frontend task.
"""
from __future__ import annotations

import json
import logging
import os
import re
import socket
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path

logger = logging.getLogger("swe_mulacra.eval.render")

_PLAYWRIGHT_CORE = os.environ.get(
    "PLAYWRIGHT_CORE",
    "/opt/homebrew/lib/node_modules/@playwright/mcp/node_modules/playwright-core",
)
_CHROME_EXE = os.environ.get(
    "CHROME_EXE",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
)


def _wait_for_port(port: int, timeout: float = 45.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return True
        except OSError:
            time.sleep(0.5)
    return False


def _run_screenshot(screenshot_js: Path, port: int, out_png: Path) -> None:
    """Render screenshot_js with port/output injected, run via node."""
    script = screenshot_js.read_text()
    script = script.replace("__PLAYWRIGHT_CORE__", json.dumps(_PLAYWRIGHT_CORE))
    script = script.replace("__CHROME_EXE__", json.dumps(_CHROME_EXE))
    script = script.replace("__PORT__", str(port))
    script = script.replace("__OUT_PNG__", json.dumps(str(out_png.resolve())))

    with tempfile.NamedTemporaryFile(mode="w", suffix=".cjs", delete=False) as f:
        f.write(script)
        tmp = f.name
    try:
        res = subprocess.run(["node", tmp], capture_output=True, text=True, timeout=60)
        if res.returncode != 0:
            raise RuntimeError(f"screenshot.js failed:\n{res.stderr[:600]}")
        logger.info(res.stdout.strip())
    finally:
        os.unlink(tmp)


def render_condition(
    condition: str,
    task_id: str,
    patch: str,
    output_dir: Path,
    *,
    task_dir: Path,
    repo_url: str,
    base_sha: str,
) -> Path:
    """Clone repo at base_sha, apply patch, start app, screenshot, return PNG path.

    Args:
        condition: Label for this run (e.g. "ground_truth", "without_user", "with_user").
        task_id:   Used to name the cloned repo directory.
        patch:     Unified diff to apply after checkout. Empty = no patch (screenshot BEFORE state).
        output_dir: Root output dir; PNG saved to output_dir/<condition>/render_<condition>.png.
        task_dir:  Task dataset dir; must contain render_config.json and screenshot.js.
        repo_url:  GitHub repo to clone.
        base_sha:  Git commit to check out as the starting state.

    Returns:
        Path to the saved PNG.
    """
    task_dir = Path(task_dir)
    out_dir = Path(output_dir) / condition
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"render_{condition}.png"

    cfg = json.loads((task_dir / "render_config.json").read_text())
    screenshot_js = task_dir / "screenshot.js"
    if not screenshot_js.exists():
        raise FileNotFoundError(f"screenshot.js not found in {task_dir}")

    # ── Clone / reuse repo ────────────────────────────────────────────────────
    repo_dir = out_dir / f"_repo_{task_id}"
    if not (repo_dir / ".git").exists():
        logger.info("Cloning %s ...", repo_url)
        subprocess.run(
            ["git", "clone", "--filter=blob:none", repo_url, str(repo_dir)],
            check=True,
        )

    subprocess.run(["git", "fetch", "--all", "--tags", "-q"], cwd=repo_dir, check=False)
    subprocess.run(["git", "reset", "--hard", "HEAD"], cwd=repo_dir, check=False)
    subprocess.run(["git", "clean", "-fdx", "-q"], cwd=repo_dir, check=False)
    subprocess.run(["git", "checkout", base_sha], cwd=repo_dir, check=True)

    # ── Apply patch ───────────────────────────────────────────────────────────
    if patch.strip():
        patch_clean = re.sub(r"^commit [0-9a-f]+.*?(?=diff --git)", "", patch, flags=re.DOTALL)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".diff", delete=False) as f:
            f.write(patch_clean)
            tmp = f.name
        try:
            subprocess.run(
                ["git", "apply", "--whitespace=nowarn", tmp],
                cwd=repo_dir, check=True,
            )
        finally:
            os.unlink(tmp)

    # ── Install + setup ───────────────────────────────────────────────────────
    install_dirs = cfg.get("install_dirs", ["."])
    for cmd, d in zip(cfg.get("install", []), install_dirs):
        subprocess.run(cmd, cwd=repo_dir / d, check=True, capture_output=True)

    setup_dirs = cfg.get("setup_dirs", ["."] * len(cfg.get("setup", [])))
    for cmd, d in zip(cfg.get("setup", []), setup_dirs):
        subprocess.run(cmd, cwd=repo_dir / d, check=False, capture_output=True)

    # ── Seed DB if task requests it ───────────────────────────────────────────
    seed_sql_path = task_dir / "seed.sql"
    if "seed_db" in cfg and seed_sql_path.exists():
        db_path = repo_dir / cfg["seed_db"]
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path)
        conn.executescript(seed_sql_path.read_text())
        conn.commit()
        conn.close()
        logger.info("Seeded DB at %s", db_path)

    # ── Start API + frontend ──────────────────────────────────────────────────
    api_cfg = cfg["api"]
    fe_cfg = cfg["frontend"]
    api_proc = subprocess.Popen(
        api_cfg["cmd"], cwd=repo_dir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    fe_proc = subprocess.Popen(
        fe_cfg["cmd"], cwd=repo_dir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    try:
        if not _wait_for_port(api_cfg["port"], 45):
            logger.warning("API port %d not ready in time", api_cfg["port"])
        if not _wait_for_port(fe_cfg["port"], 45):
            raise RuntimeError(f"Frontend port {fe_cfg['port']} did not become ready")

        _run_screenshot(screenshot_js, fe_cfg["port"], png_path)
    finally:
        for proc in (api_proc, fe_proc):
            if proc.poll() is None:
                proc.terminate()
        time.sleep(0.5)

    logger.info("Screenshot saved: %s", png_path)
    return png_path
