# Vertical shooter

Build a playable vertical-scrolling shoot-'em-up in one `index.html`. The
player's ship moves along the bottom, fires upward, and survives waves of
enemies. Add score, three lives, a power-up, and a clear game-over with
restart.

## Output

Return exactly one complete `index.html`. No markdown fences or commentary.
All CSS and JavaScript inline. No external fonts, images, libraries, modules,
or network requests. Use a 2D canvas at **960x540**. The game starts
automatically.

## Controls

Arrow keys move. `J` or `Space` fires; firing can be held. `R` restarts.

## Required test API

The page exposes this object before the first frame:

```js
window.__hive = {
  ready: true,
  reset() { /* restore the initial state */ },
  state() {
    return {
      phase: "play" | "win" | "lose",
      player: { x: 0, y: 0, hp: 3, maxHp: 3 },
      enemy: { x: 0, y: 0, hp: 10, maxHp: 10 },
      enemies: [],
      score: 0,
      shots: 0,
      hits: 0,
      gameOver: false
    };
  }
};
```

`state()` is cheap and side-effect free. `reset()` restores lives, score,
shots, hits, and all HP.

## Acceptance

The harness opens the file in Chromium and checks:

- the page loads with no page errors;
- a 2D canvas exists at 960x540;
- `window.__hive.ready` is true and `state()` returns the required fields;
- holding `ArrowRight` moves `player.x` to the right;
- pressing `J` increments `shots`;
- a shot can damage an enemy (hits up, enemy HP down, or score up);
- `reset()` restores lives, score, shots, and hits;
- the canvas animates between two frames;
- no external network request is made.
{{EXAMPLE_SECTION}}
