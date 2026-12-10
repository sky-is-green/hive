#!/usr/bin/env python3
"""Assemble the game-bench demo reel from recorded WebM clips."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_BOLD = "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"
FONT = "/usr/share/fonts/TTF/DejaVuSans.ttf"
LABELS = {
    "brawler-1shot": "2D brawler  ·  one-shot",
    "fighter-zero": "1v1 fighter  ·  zero-shot",
    "platformer-zero": "platformer  ·  zero-shot",
    "shmup-zero": "vertical shooter  ·  zero-shot",
}


def font(path: str, size: int):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def card(path: Path, title: str, main: str, sub: str, foot: str = "") -> None:
    im = Image.new("RGB", (1280, 720), (11, 11, 18))
    d = ImageDraw.Draw(im)
    for y in range(720):
        c = int(11 + 18 * (1 - y / 720))
        d.line([(0, y), (1280, y)], fill=(c, c, min(40, c + 10)))
    d.text((64, 110), title, font=font(FONT_BOLD, 26), fill=(255, 221, 0))
    d.text((64, 165), main, font=font(FONT_BOLD, 64), fill=(244, 241, 232))
    d.text((64, 290), sub, font=font(FONT, 28), fill=(154, 160, 180))
    if foot:
        d.text((64, 600), foot, font=font(FONT, 24), fill=(94, 234, 212))
    im.save(path)


def run(cmd: list[str]) -> None:
    print(" ".join(cmd[:6]), "...")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="/tmp/opencode/game-demo")
    ap.add_argument("--out", default="/run/media/penis/cbfa1404-241a-484e-9136-de07ee2fa8ad/work/hivebench/experiments/game_bench/showcase/game-bench-demo.mp4")
    args = ap.parse_args()
    clips = Path(args.clips)
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    build = clips / "build"
    build.mkdir(parents=True, exist_ok=True)

    title_png = build / "title.png"
    end_png = build / "end.png"
    card(
        title_png,
        "HIVE GAME BATTERY",
        "Four games. One prompt each.",
        "Facet Qwen4 35B A4B  ·  Loom v1.0.1  ·  one RX 7900 XT",
        "4/4 tasks  ·  11/11 checks each  ·  128k context",
    )
    card(
        end_png,
        "PLAYABLE GALLERY",
        "hive / Facet",
        "github.com/sky-is-green/hive  ·  huggingface.co/SkyIsNotGreen/Facet-Qwen4-35B-A4B",
        "Generated in 22m11s  ·  165,956 completion tokens",
    )

    segments: list[Path] = []
    for name, png in (("title", title_png), ("end", end_png)):
        seg = build / f"{name}.mp4"
        run([
            "ffmpeg", "-y", "-loop", "1", "-i", str(png), "-t", "2.5",
            "-vf", "fps=30,format=yuv420p", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-movflags", "+faststart", str(seg),
        ])
        segments.append(seg)

    for task, label in LABELS.items():
        src = clips / f"{task}.webm"
        if not src.exists():
            continue
        seg = build / f"{task}.mp4"
        draw = (
            f"drawtext=fontfile={FONT_BOLD}:text='{label}':x=24:y=h-54:fontsize=26:"
            "fontcolor=0xFFDD00:box=1:boxcolor=black@0.55:boxborderw=8"
        )
        vf = (
            "fps=30,scale=1280:720:force_original_aspect_ratio=decrease,"
            "pad=1280:720:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"{draw},format=yuv420p"
        )
        run([
            "ffmpeg", "-y", "-i", str(src), "-vf", vf, "-an",
            "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-movflags", "+faststart", str(seg),
        ])
        segments.append(seg)

    # title, games, end
    ordered = [segments[0]] + segments[2:] + [segments[1]]
    listfile = build / "list.txt"
    listfile.write_text("".join(f"file '{p}'\n" for p in ordered), encoding="utf-8")
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listfile), "-c", "copy", "-movflags", "+faststart", str(out)])
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
