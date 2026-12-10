# One-screen platformer — zero-shot

You are building a playable game in one file.

**Task.** Build a one-screen 2D platformer with a Game Boy-ish four-shade
palette, scaled up to a 960x540 canvas. The player runs and jumps across
platforms, collects five coins, reaches a door, and has three lives. Add coyote
time, a short jump buffer, and a clear win/lose state with restart.

**Output.** Return exactly one complete `index.html`. No markdown fences, no
commentary before or after. All CSS and JavaScript inline. No external fonts,
images, libraries, modules, or network requests. Use a 2D canvas at
**960x540**.

**Controls.** `A`/`D` or arrow keys move, `Space` jumps, `R` restarts. The game
starts automatically; no click or keypress is needed to begin.

**Required test API.** The page must expose this object before the first frame:

```js
window.__hive = {
  ready: true,
  reset() { /* restore the initial state */ },
  state() {
    return {
      phase: "play" | "win" | "lose",
      player: { x: 0, y: 0, hp: 3, maxHp: 3, onGround: true },
      coins: 0,
      coinsTotal: 5,
      jumps: 0,      // increment on every jump
      score: 0,
      gameOver: false
    };
  }
};
```

`state()` must be cheap and side-effect free. `reset()` must restore the
initial state, including coins, lives, jumps, and score.

**Acceptance.** The harness opens the file in Chromium and checks:

- the page loads with no page errors;
- a 2D canvas exists at 960x540;
- `window.__hive.ready` is true and `state()` returns the required fields;
- holding `D` moves `player.x` to the right;
- pressing `Space` increments `jumps` and changes `player.y`;
- the canvas animates between two frames;
- `reset()` restores coins, lives, jumps, and score;
- no external network request is made.

Keep the level readable: solid platforms, a visible goal door, five coins, and
a HUD with lives, coins, and a small timer.
