#!/usr/bin/env python3
"""Record short gameplay clips for the game-bench showcase reel."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
SHOWCASE = HERE / "showcase"


def act(page, task: str) -> None:
    if task == "brawler-1shot":
        page.keyboard.down("ArrowRight"); page.wait_for_timeout(800); page.keyboard.up("ArrowRight")
        for _ in range(3):
            page.keyboard.down("j"); page.wait_for_timeout(160); page.keyboard.up("j"); page.wait_for_timeout(140)
        for _ in range(2):
            page.keyboard.down("k"); page.wait_for_timeout(180); page.keyboard.up("k"); page.wait_for_timeout(160)
        page.keyboard.down("ArrowLeft"); page.wait_for_timeout(500); page.keyboard.up("ArrowLeft")
        page.wait_for_timeout(900)
    elif task == "fighter-zero":
        page.keyboard.down("d"); page.wait_for_timeout(1100); page.keyboard.up("d")
        for _ in range(2):
            page.keyboard.down("j"); page.wait_for_timeout(180); page.keyboard.up("j"); page.wait_for_timeout(180)
        page.keyboard.down("k"); page.wait_for_timeout(220); page.keyboard.up("k")
        page.keyboard.down("l"); page.wait_for_timeout(500); page.keyboard.up("l")
        page.wait_for_timeout(900)
    elif task == "platformer-zero":
        page.keyboard.down("d"); page.wait_for_timeout(1000)
        page.keyboard.down("Space"); page.wait_for_timeout(180); page.keyboard.up("Space")
        page.wait_for_timeout(700)
        page.keyboard.down("Space"); page.wait_for_timeout(180); page.keyboard.up("Space")
        page.wait_for_timeout(900)
        page.keyboard.up("d")
        page.wait_for_timeout(700)
    elif task == "shmup-zero":
        page.keyboard.down("ArrowUp"); page.wait_for_timeout(350); page.keyboard.up("ArrowUp")
        page.keyboard.down("ArrowLeft"); page.wait_for_timeout(350); page.keyboard.up("ArrowLeft")
        page.keyboard.down("j"); page.wait_for_timeout(2400); page.keyboard.up("j")
        page.keyboard.down("ArrowRight"); page.wait_for_timeout(700); page.keyboard.up("ArrowRight")
        page.wait_for_timeout(700)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/opencode/game-demo")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = ["brawler-1shot", "fighter-zero", "platformer-zero", "shmup-zero"]

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-background-networking"])
        for task in tasks:
            html = SHOWCASE / f"{task}.html"
            if not html.exists():
                print("missing", html)
                continue
            clip_dir = out / f"raw-{task}"
            clip_dir.mkdir(parents=True, exist_ok=True)
            ctx = browser.new_context(
                viewport={"width": 1280, "height": 720},
                record_video_dir=str(clip_dir),
                record_video_size={"width": 1280, "height": 720},
            )
            page = ctx.new_page()
            page.goto(html.resolve().as_uri(), wait_until="load", timeout=15000)
            page.wait_for_timeout(700)
            act(page, task)
            video = page.video.path()
            ctx.close()
            dest = out / f"{task}.webm"
            shutil.copy2(video, dest)
            print(task, "->", dest)
        browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
