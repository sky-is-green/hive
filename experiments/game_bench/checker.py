"""Deterministic Chromium checks for the Hive game battery.

The generated artifact is a single HTML file. The page exposes
``window.__hive`` (see the task prompts); the checker drives real keyboard
events and reads that state, so a passing game is not just a screenshot.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

try:
    from playwright.sync_api import (
        Error as PlaywrightError,
        TimeoutError as PlaywrightTimeout,
        sync_playwright,
    )
except Exception as exc:  # noqa: BLE001
    sync_playwright = None  # type: ignore
    PlaywrightError = Exception  # type: ignore
    PlaywrightTimeout = Exception  # type: ignore
    _PLAYWRIGHT_ERROR = str(exc)
else:
    _PLAYWRIGHT_ERROR = ""

CHECKER_VERSION = "2.6"

CORE_CHECKS = ("loads", "canvas", "api", "initial", "move", "action", "effect", "no_errors", "no_external")
QUALITY_CHECKS = ("reset", "restart", "animates")
ALL_CHECKS = CORE_CHECKS + QUALITY_CHECKS


def _dig(state: dict[str, Any], path: str, default=None):
    cur: Any = state
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _random_script(seed: int) -> str:
    """Deterministic Math.random for generated games (mulberry32)."""
    return (
        "(() => { let s = %d >>> 0; Math.random = function () {"
        " s |= 0; s = (s + 0x6D2B79F5) | 0;"
        " let t = Math.imul(s ^ (s >>> 15), 1 | s);"
        " t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;"
        " return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; })();" % seed
    )


def _state(page) -> dict[str, Any]:
    value = page.evaluate("() => window.__hive.state()")
    return value if isinstance(value, dict) else {}


def check_game(html_path: Path, spec: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Open *html_path* and return a check record. Never raises for a bad game."""
    if sync_playwright is None:
        raise RuntimeError(f"Playwright is not available: {_PLAYWRIGHT_ERROR}")

    out_dir.mkdir(parents=True, exist_ok=True)
    skipped = set(spec.get("skip_checks") or ())
    checks = {name: False for name in ALL_CHECKS if name not in skipped}
    if spec.get("spawn_safe") and "spawn_safe" not in skipped:
        checks["spawn_safe"] = False
    details: dict[str, Any] = {}
    console_errors: list[str] = []
    page_errors: list[str] = []
    external: list[str] = []
    shots: list[str] = []
    initial_state: dict[str, Any] = {}
    final_state: dict[str, Any] = {}

    move_key = spec.get("move_key", "ArrowRight")
    action_key = spec.get("action_key", "j")
    action_field = spec.get("action_field", "attacks")
    effect = spec.get("effect", "hits")

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=[
                "--no-sandbox",
                "--disable-background-networking",
                "--disable-component-update",
                "--no-first-run",
            ],
        )
        context = browser.new_context(
            viewport={"width": 1280, "height": 720},
            device_scale_factor=1,
            service_workers="block",
            accept_downloads=False,
        )
        page = context.new_page()
        page.add_init_script(_random_script(int(spec.get("random_seed", 1234))))
        page.set_default_timeout(15_000)
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda exc: page_errors.append(str(exc)))

        def route_handler(route):
            url = route.request.url
            if url.startswith(("file:", "data:", "blob:", "about:")):
                route.continue_()
            else:
                external.append(url)
                route.abort()

        page.route("**/*", route_handler)

        try:
            page.goto(html_path.resolve().as_uri(), wait_until="load", timeout=15_000)
            checks["loads"] = True
        except (PlaywrightTimeout, PlaywrightError) as exc:
            details["load_error"] = str(exc)[:300]

        canvas = None
        try:
            canvas = page.evaluate(
                """() => {
                    const c = document.querySelector('canvas');
                    if (!c) return null;
                    const ctx = c.getContext('2d');
                    return {w: c.width, h: c.height, has2d: !!ctx};
                }"""
            )
        except Exception as exc:  # noqa: BLE001
            details["canvas_error"] = str(exc)[:200]
        details["canvas"] = canvas
        checks["canvas"] = bool(canvas and canvas.get("has2d") and canvas.get("w", 0) >= 640 and canvas.get("h", 0) >= 360)

        try:
            page.wait_for_function("() => !!(window.__hive && window.__hive.ready)", timeout=10_000)
            checks["api"] = True
        except (PlaywrightTimeout, PlaywrightError) as exc:
            details["api_error"] = str(exc)[:200]

        if checks["api"]:
            try:
                initial_state = _state(page)
                player_ok = (
                    isinstance(initial_state.get("player"), dict)
                    and float(_dig(initial_state, "player.hp", 0) or 0) > 0
                )
                if spec.get("effect") == "jump":
                    checks["initial"] = player_ok and "coinsTotal" in initial_state
                elif spec.get("effect") == "choice":
                    choices = initial_state.get("choices")
                    checks["initial"] = (
                        isinstance(choices, list) and len(choices) >= 2
                        and isinstance(initial_state.get("scene"), str)
                    )
                elif spec.get("effect") == "push":
                    boxes = initial_state.get("boxes")
                    goals = initial_state.get("goals")
                    checks["initial"] = (
                        player_ok and isinstance(boxes, list) and bool(boxes)
                        and isinstance(goals, list) and bool(goals)
                    )
                elif spec.get("effect") == "score":
                    # wave shooters may start with no target on screen
                    checks["initial"] = player_ok and "enemies" in initial_state
                else:
                    checks["initial"] = (
                        player_ok
                        and isinstance(initial_state.get("enemy", {}), dict)
                        and float(_dig(initial_state, "enemy.hp", 0) or 0) > 0
                    )
            except Exception as exc:  # noqa: BLE001
                details["initial_error"] = str(exc)[:200]
        details["initial_state"] = initial_state

        # Move: sample through the hold. Combat knockback or a spawn hazard can
        # move the player backward after a correct rightward input, so the
        # final position alone is not evidence that the control failed.
        if "move" not in skipped:
          try:
              before_x = float(_dig(initial_state, "player.x", 0) or 0)
              samples: list[float] = []
              page.keyboard.down(move_key)
              for _ in range(10):
                  page.wait_for_timeout(100)
                  try:
                      samples.append(float(_dig(_state(page), "player.x", before_x) or before_x))
                  except Exception:  # noqa: BLE001 - a game may be between frames
                      pass
              page.keyboard.up(move_key)
              page.wait_for_timeout(100)
              moved = _state(page)
              after_x = float(_dig(moved, "player.x", before_x) or before_x)
              direction = str(spec.get("move_direction", "right"))
              peak = max(samples) if direction == "right" else min(samples)
              threshold = float(spec.get("move_threshold", 2))
              details["move"] = {"before": before_x, "peak": peak, "after": after_x,
                                 "samples": samples, "direction": direction,
                                 "threshold": threshold}
              checks["move"] = (peak > before_x + threshold if direction == "right"
                                else peak < before_x - threshold)
          except Exception as exc:  # noqa: BLE001
              details["move_error"] = str(exc)[:200]

        # Action counter (or a choice for narrative tasks).
        try:
            y_samples = []
            for _ in range(6):
                # hold briefly: games that fire from the update loop need a
                # real key-down window, not an instantaneous press
                page.keyboard.down(action_key)
                page.wait_for_timeout(180)
                page.keyboard.up(action_key)
                page.wait_for_timeout(80)
                if effect == "jump":
                    y_samples.append(float(_dig(_state(page), "player.y", 0) or 0))
            acted = _state(page)
            if effect == "choice":
                before_hist = initial_state.get("history") or []
                after_hist = acted.get("history") or []
                details["action"] = {"kind": "choice",
                                     "history_before": len(before_hist),
                                     "history_after": len(after_hist),
                                     "chosen": acted.get("chosen")}
                checks["action"] = (len(after_hist) > len(before_hist)
                                    or acted.get("chosen") != initial_state.get("chosen"))
            else:
                before_a = int(_dig(initial_state, action_field, 0) or 0)
                after_a = int(_dig(acted, action_field, 0) or 0)
                details["action"] = {"field": action_field, "before": before_a,
                                     "after": after_a, "y_samples": y_samples}
                checks["action"] = after_a > before_a
        except Exception as exc:  # noqa: BLE001
            details["action_error"] = str(exc)[:200]

        # Effect: approach, attack, and sample while the action is held. A
        # single final reading made shmups flaky because a hit could land
        # between checks (or the player could die and reset the score).
        try:
            effect_move = bool(spec.get("effect_move", True))
            effect_sweep = bool(spec.get("effect_sweep", False))
            hits0 = int(_dig(initial_state, "hits", 0) or 0)
            hp0 = float(_dig(initial_state, "enemy.hp", 0) or 0)
            score0 = float(_dig(initial_state, "score", 0) or 0)
            peak_hits, peak_score, low_hp = hits0, score0, hp0
            if effect_move and not effect_sweep:
                page.keyboard.down(move_key)
            page.keyboard.down(action_key)
            for index in range(16 if effect_sweep else 12):
                if effect_sweep:
                    sweep_key = move_key if index % 2 == 0 else (
                        "ArrowLeft" if move_key == "ArrowRight" else "ArrowRight")
                    page.keyboard.down(sweep_key)
                    page.wait_for_timeout(450)
                    page.keyboard.up(sweep_key)
                    page.wait_for_timeout(50)
                else:
                    page.wait_for_timeout(500)
                try:
                    sample = _state(page)
                    peak_hits = max(peak_hits, int(_dig(sample, "hits", 0) or 0))
                    peak_score = max(peak_score, float(_dig(sample, "score", 0) or 0))
                    low_hp = min(low_hp, float(_dig(sample, "enemy.hp", 0) or 0))
                except Exception:  # noqa: BLE001 - sample after a frame
                    pass
            page.keyboard.up(action_key)
            if effect_move and not effect_sweep:
                page.keyboard.up(move_key)
            page.wait_for_timeout(500)
            final_state = _state(page)
            if effect == "jump":
                y0 = float(_dig(initial_state, "player.y", 0) or 0)
                y1 = float(_dig(final_state, "player.y", 0) or 0)
                details["effect"] = {"kind": "jump", "y_before": y0, "y_after": y1, "y_samples": y_samples}
                checks["effect"] = any(abs(y - y0) > 1 for y in y_samples) or abs(y1 - y0) > 1
            elif effect == "choice":
                hist0 = initial_state.get("history") or []
                hist1 = final_state.get("history") or []
                details["effect"] = {"kind": "choice",
                                     "chosen": final_state.get("chosen"),
                                     "scene": final_state.get("scene"),
                                     "history": [len(hist0), len(hist1)]}
                checks["effect"] = (len(hist1) > len(hist0)
                                    or final_state.get("chosen") != initial_state.get("chosen")
                                    or final_state.get("scene") != initial_state.get("scene"))
            elif effect == "push":
                boxes0 = initial_state.get("boxes") or []
                boxes1 = final_state.get("boxes") or []
                pushes0 = int(_dig(initial_state, "pushes", 0) or 0)
                pushes1 = int(_dig(final_state, "pushes", 0) or 0)
                def _box_set(rows):
                    return sorted((int(row.get("x", 0)), int(row.get("y", 0)))
                                  for row in rows if isinstance(row, dict))
                details["effect"] = {"kind": "push", "pushes": [pushes0, pushes1],
                                     "boxes": [_box_set(boxes0), _box_set(boxes1)]}
                checks["effect"] = (pushes1 > pushes0
                                    or _box_set(boxes0) != _box_set(boxes1))
            else:
                details["effect"] = {"kind": effect,
                                     "hits": [hits0, peak_hits],
                                     "enemy_hp": [hp0, low_hp],
                                     "score": [score0, peak_score]}
                checks["effect"] = (peak_hits > hits0 or low_hp < hp0
                                    or peak_score > score0)
        except Exception as exc:  # noqa: BLE001
            details["effect_error"] = str(exc)[:200]
        details["final_state"] = final_state

        # Spawn/idle safety: a platformer that loses health before input is not
        # playable even if its controls work. Only tasks that opt in run this.
        if spec.get("spawn_safe"):
            try:
                page.evaluate("() => window.__hive.reset()")
                page.wait_for_timeout(150)
                safe_initial = _state(page)
                page.wait_for_timeout(int(spec.get("spawn_safe_ms", 1200)))
                stable = _state(page)
                hp0 = float(_dig(safe_initial, "player.hp", 0) or 0)
                hp1 = float(_dig(stable, "player.hp", 0) or 0)
                max_hp = float(_dig(stable, "player.maxHp", 0) or 0)
                phase = stable.get("phase")
                details["spawn_safe"] = {"hp_before": hp0, "hp_after": hp1,
                                         "max_hp": max_hp, "phase": phase}
                checks["spawn_safe"] = phase == "play" and hp1 >= hp0 and hp0 > 0
            except Exception as exc:  # noqa: BLE001
                details["spawn_safe_error"] = str(exc)[:200]

        # Reset.
        try:
            page.evaluate("() => window.__hive.reset()")
            page.wait_for_timeout(150)
            reset_state = _state(page)
            hp_ok = float(_dig(reset_state, "player.hp", -1) or -1) == float(_dig(reset_state, "player.maxHp", -2) or -2)
            counters = [action_field, "hits", "score"]
            zero_ok = all(int(_dig(reset_state, k, 0) or 0) == 0 for k in counters if k != "score")
            if effect == "choice":
                hp_ok = (reset_state.get("scene") == initial_state.get("scene")
                         and reset_state.get("chosen") in (None, initial_state.get("chosen"))
                         and len(reset_state.get("history") or []) == 0)
                zero_ok = True
            if effect == "push":
                def _box_set(rows):
                    return sorted((int(row.get("x", 0)), int(row.get("y", 0)))
                                  for row in (rows or []) if isinstance(row, dict))
                pos_ok = (_dig(reset_state, "player.x") == _dig(initial_state, "player.x")
                          and _dig(reset_state, "player.y") == _dig(initial_state, "player.y"))
                boxes_ok = _box_set(reset_state.get("boxes")) == _box_set(initial_state.get("boxes"))
                hp_ok = hp_ok and pos_ok and boxes_ok
            details["reset_state"] = reset_state
            checks["reset"] = hp_ok and zero_ok
        except Exception as exc:  # noqa: BLE001
            details["reset_error"] = str(exc)[:200]

        # QA restart: every brief requires R to restart, so exercise the key
        # path rather than trusting reset() alone.
        try:
            if "move" in skipped:
                page.keyboard.press(str(spec.get("action_key", "1")))
            else:
                move_key = str(spec.get("move_key", "ArrowRight"))
                page.keyboard.down(move_key)
                page.wait_for_timeout(350)
                page.keyboard.up(move_key)
            page.wait_for_timeout(100)
            before_restart = _state(page)
            page.keyboard.press(str(spec.get("restart_key", "r")))
            page.wait_for_timeout(250)
            after_restart = _state(page)

            def _zero(value) -> bool:
                try:
                    return int(value or 0) == 0
                except (TypeError, ValueError):
                    return False

            counters = ["hits", "score", "moves", "pushes"]
            if effect != "choice":
                counters.append(action_field)
            counters_zero = all(_zero(_dig(after_restart, name, 0))
                                for name in counters)
            hp_ok = True
            if isinstance(after_restart.get("player"), dict):
                hp = float(_dig(after_restart, "player.hp", 0) or 0)
                max_hp = float(_dig(after_restart, "player.maxHp", 0) or 0)
                hp_ok = max_hp <= 0 or hp == max_hp
            scene_ok = True
            if effect == "choice":
                scene_ok = (after_restart.get("scene") == initial_state.get("scene")
                            and len(after_restart.get("history") or []) == 0)
            phase_ok = after_restart.get("phase") == initial_state.get("phase")
            details["restart"] = {
                "before": before_restart, "after": after_restart,
                "counters_zero": counters_zero, "hp_ok": hp_ok,
                "scene_ok": scene_ok, "phase_ok": phase_ok,
            }
            checks["restart"] = (counters_zero and hp_ok and scene_ok
                                 and phase_ok)
        except Exception as exc:  # noqa: BLE001
            details["restart_error"] = str(exc)[:200]

        # Performance is a diagnostic, not a pass gate: the briefs do not
        # promise a frame rate.
        try:
            frames = page.evaluate(
                """() => new Promise(resolve => {
                    const times = [];
                    const start = performance.now();
                    function tick(t) {
                        times.push(t);
                        if (t - start < 900) requestAnimationFrame(tick);
                        else resolve(times);
                    }
                    requestAnimationFrame(tick);
                })"""
            )
            if isinstance(frames, list) and len(frames) > 1:
                span = (frames[-1] - frames[0]) / 1000
                fps = round((len(frames) - 1) / span, 1) if span > 0 else 0.0
            else:
                fps = 0.0
            details["performance"] = {"frames": len(frames or []), "fps": fps}
        except Exception as exc:  # noqa: BLE001
            details["performance_error"] = str(exc)[:200]

        # Animation: two screenshots.
        try:
            p1 = out_dir / "frame-a.png"
            p2 = out_dir / "frame-b.png"
            page.screenshot(path=str(p1), full_page=False)
            page.wait_for_timeout(700)
            page.screenshot(path=str(p2), full_page=False)
            shots = [str(p1), str(p2)]
            checks["animates"] = _sha(p1) != _sha(p2)
        except Exception as exc:  # noqa: BLE001
            details["animate_error"] = str(exc)[:200]

        checks["no_errors"] = not page_errors and not console_errors
        checks["no_external"] = not external
        details["console_errors"] = console_errors[:10]
        details["page_errors"] = page_errors[:10]
        details["external_requests"] = external[:10]

        # One clean final screenshot for the report.
        try:
            final_png = out_dir / "screenshot.png"
            page.screenshot(path=str(final_png), full_page=False)
            shots.append(str(final_png))
        except Exception:
            pass

        context.close()
        browser.close()

    passed = all(checks[k] for k in CORE_CHECKS if k in checks) \
        and checks.get("spawn_safe", True)
    score = round(sum(1 for k in checks if checks[k]) / len(checks), 4)
    record = {
        "task_id": spec.get("id"),
        "title": spec.get("title"),
        "checks": checks,
        "passed": passed,
        "score": score,
        "details": details,
        "screenshots": shots,
    }
    (out_dir / "checks.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    (out_dir / "state-initial.json").write_text(json.dumps(initial_state, indent=2) + "\n", encoding="utf-8")
    (out_dir / "state-final.json").write_text(json.dumps(final_state, indent=2) + "\n", encoding="utf-8")
    return record
