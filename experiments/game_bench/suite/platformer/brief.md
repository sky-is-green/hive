# One-screen platformer

Build a playable one-screen 2D platformer in one `index.html`. The player runs
and jumps across platforms, collects five coins, reaches a door, and has three
lives. Add a clear win/lose state and restart.

## Output

Return exactly one complete `index.html`. No markdown fences or commentary.
All CSS and JavaScript inline. No external fonts, images, libraries, modules,
or network requests. Use a 2D canvas at **960x540**. The game starts
automatically.

## Controls

`A`/`D` or arrow keys move. `Space` jumps. `R` restarts.

## Required test API

The page exposes this object before the first frame:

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
      jumps: 0,
      score: 0,
      gameOver: false
    };
  }
};
```

`state()` is cheap and side-effect free. `reset()` restores coins, lives,
jumps, and score.

## Acceptance

The harness opens the file in Chromium and checks:

- the page loads with no page errors;
- a 2D canvas exists at 960x540;
- `window.__hive.ready` is true and `state()` returns the required fields;
- holding `D` moves `player.x` to the right;
- pressing `Space` increments `jumps` and changes `player.y`;
- the canvas animates between two frames;
- `reset()` restores coins, lives, jumps, and score;
- no external network request is made.
{{EXAMPLE_SECTION}}
