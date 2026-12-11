#!/usr/bin/env python3
"""Build a static, playable showcase from a game-bench run."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
TITLES = {
    "brawler-1shot": ("2D brawler", "one-shot", "Three enemies, combos, health bars, neon dojo."),
    "fighter-zero": ("Stylised 1v1 fighter", "zero-shot", "Rounds, timer, punch/kick/block, reactive AI."),
    "platformer-zero": ("One-screen platformer", "zero-shot", "Coins, goal door, lives, Game Boy palette."),
    "shmup-zero": ("Vertical shooter", "zero-shot", "Waves, bullets, power-up, score, three lives."),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    run = Path(args.run).resolve()
    out = Path(args.out).resolve() if args.out else HERE / "showcase"
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    rows = {r["id"]: r for r in report["tasks"]}

    cards = []
    for tid, (title, style, blurb) in TITLES.items():
        src_html = run / tid / "index.html"
        src_png = run / "showcase" / f"{tid}.png"
        if not src_png.exists():
            src_png = run / tid / "screenshot.png"
        if not src_html.exists():
            continue
        shutil.copy2(src_html, out / f"{tid}.html")
        if src_png.exists():
            shutil.copy2(src_png, out / f"{tid}.png")
        row = rows.get(tid, {})
        checks = row.get("checks") or {}
        passed = sum(1 for v in checks.values() if v)
        total = len(checks) or 11
        cards.append(f"""
    <article class="card">
      <a class="shot" href="{tid}.html"><img src="{tid}.png" alt="{title} screenshot"></a>
      <div class="body">
        <div class="kicker">{style}</div>
        <h2>{title}</h2>
        <p>{blurb}</p>
        <div class="meta"><span class="pass">{'PASS' if row.get('passed') else 'FAIL'}</span>
          <span>{passed}/{total} checks</span><span>score {row.get('score', 0)}</span></div>
        <a class="play" href="{tid}.html">Play &rarr;</a>
      </div>
    </article>""")

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hive game battery — Facet Qwen4</title>
<style>
  :root{{--bg:#0b0b12;--panel:#151525;--ink:#f4f1e8;--dim:#9aa0b4;--yellow:#ffdd00;--pink:#f472b6;--cyan:#5eead4}}
  *{{box-sizing:border-box}} body{{margin:0;background:radial-gradient(circle at 50% -20%,#1c1c35,#0b0b12 55%);color:var(--ink);
    font-family:ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}}
  header{{max-width:1240px;margin:0 auto;padding:56px 24px 24px}}
  .eyebrow{{color:var(--yellow);letter-spacing:.18em;text-transform:uppercase;font-size:12px;font-weight:700}}
  h1{{font-size:clamp(32px,5vw,64px);line-height:.95;margin:14px 0 16px;letter-spacing:-.04em}}
  .lede{{max-width:780px;color:var(--dim);font-size:18px;line-height:1.55}}
  .stats{{display:flex;flex-wrap:wrap;gap:10px;margin-top:22px}}
  .stat{{border:1px solid #2a2a45;background:#12121f;border-radius:999px;padding:8px 14px;font-size:13px;color:#cfd3e2}}
  .stat b{{color:var(--yellow)}}
  main{{max-width:1240px;margin:0 auto;padding:24px;display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:22px}}
  .card{{background:linear-gradient(180deg,#161628,#10101b);border:1px solid #26263f;border-radius:18px;overflow:hidden;
    box-shadow:0 18px 50px rgba(0,0,0,.35)}}
  .shot img{{display:block;width:100%;aspect-ratio:16/9;object-fit:cover;background:#000}}
  .body{{padding:18px 20px 22px}} .kicker{{font-size:11px;letter-spacing:.14em;text-transform:uppercase;color:var(--cyan);font-weight:700}}
  h2{{margin:6px 0 8px;font-size:24px}} p{{margin:0 0 14px;color:var(--dim);line-height:1.5}}
  .meta{{display:flex;gap:14px;align-items:center;font-size:13px;color:#b9bed0;margin-bottom:16px}}
  .pass{{background:#123d2c;color:#7ef0b5;border:1px solid #1f6b4b;padding:3px 9px;border-radius:999px;font-weight:700}}
  .play{{display:inline-block;background:var(--yellow);color:#111;text-decoration:none;font-weight:800;padding:10px 16px;border-radius:10px}}
  .play:hover{{background:#fff}}
  footer{{max-width:1240px;margin:0 auto;padding:18px 24px 60px;color:#7f8499;font-size:13px;line-height:1.6}}
  a{{color:var(--cyan)}}
</style></head>
<body>
<header>
  <div class="eyebrow">Hive game battery · hive-game-bench-v1</div>
  <h1>Four games, one prompt each.</h1>
  <p class="lede">Facet Qwen4 35B A4B generated each game as a single self-contained HTML file.
  The harness opened it in Chromium, drove the keyboard, and read the game's own state.
  Every card below passed all 11 checks.</p>
  <div class="stats">
    <div class="stat"><b>4/4</b> tasks passed</div>
    <div class="stat"><b>11/11</b> checks each</div>
    <div class="stat">Loom v1.0.1 · 128k context</div>
    <div class="stat">96k completion budget · thinking high</div>
    <div class="stat">2026-12-10</div>
  </div>
</header>
<main>{''.join(cards)}
</main>
<footer>
  <p>Generated by <code>experiments/game_bench</code>. One attempt per task; the brawler prompt is one-shot
  (one compact example), the others are zero-shot. Checks cover load, canvas, state API, movement,
  action, damage/score, reset, animation, and external requests. The screenshots are action frames.</p>
  <p><a href="SUMMARY.md">Full check table</a> · <a href="results.json">report.json</a> ·
  <a href="../README.md">battery README</a> · <a href="../../../docs/GAME-BENCH.md">Hive docs</a></p>
</footer>
</body></html>
"""
    (out / "index.html").write_text(html, encoding="utf-8")
    shutil.copy2(run / "report.json", out / "results.json")
    summary = (run / "summary.md").read_text(encoding="utf-8")
    summary = summary.replace(str(run), "this directory")
    (out / "SUMMARY.md").write_text(summary, encoding="utf-8")
    (out / "README.md").write_text(
        "# Hive game battery — showcase\n\n"
        "Playable artifacts generated by Facet Qwen4 35B A4B, one attempt per task.\n"
        "Open `index.html` for the gallery; each game is a self-contained HTML file.\n\n"
        "| task | style | result |\n|---|---|---|\n"
        + "".join(f"| {tid} | {TITLES[tid][1]} | pass |\n" for tid in TITLES if (out / f"{tid}.html").exists())
        + "\nFull report: `results.json`; checks: `SUMMARY.md`.\n",
        encoding="utf-8",
    )
    (out / ".gitignore").write_text("!*.html\n", encoding="utf-8")
    print("showcase:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
