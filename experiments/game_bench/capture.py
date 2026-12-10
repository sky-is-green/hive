#!/usr/bin/env python3
"""Capture an action screenshot for each generated game in a run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    run = Path(args.run).resolve()
    out = Path(args.out).resolve() if args.out else run / "showcase"
    out.mkdir(parents=True, exist_ok=True)
    specs = {t["id"]: t for t in json.loads((HERE / "tasks.json").read_text())["tasks"]}

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-background-networking"])
        for tid, spec in specs.items():
            html = run / tid / "index.html"
            if not html.exists():
                continue
            context = browser.new_context(viewport={"width": 1280, "height": 720}, device_scale_factor=1)
            page = context.new_page()
            page.goto(html.resolve().as_uri(), wait_until="load", timeout=15000)
            try:
                page.wait_for_function("() => !!(window.__hive && window.__hive.ready)", timeout=10000)
            except Exception:
                pass
            page.wait_for_timeout(400)
            move = spec.get("move_key", "ArrowRight")
            action = spec.get("action_key", "j")
            if spec.get("effect") == "score":
                page.keyboard.down(action)
                page.wait_for_timeout(2600)
                page.keyboard.up(action)
            else:
                page.keyboard.down(move)
                page.wait_for_timeout(1400)
                for _ in range(3):
                    page.keyboard.down(action)
                    page.wait_for_timeout(220)
                    page.keyboard.up(action)
                    page.wait_for_timeout(180)
                page.keyboard.up(move)
                page.wait_for_timeout(700)
            page.screenshot(path=str(out / f"{tid}.png"), full_page=False)
            print(tid, "->", out / f"{tid}.png")
            context.close()
        browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
