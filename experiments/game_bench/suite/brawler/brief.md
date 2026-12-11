# 2D brawler

Build a playable side-scrolling 2D brawler in one `index.html`. The player
fights three enemies with punch, kick, and block; track health and score; show
a win/lose state; restart with `R`.

## Output

Return exactly one complete `index.html`. No markdown fences or commentary.
All CSS and JavaScript inline. No external fonts, images, libraries, modules,
or network requests. Use a 2D canvas at **960x540**. The game starts
automatically.

## Controls

Arrow keys move. `J` punches. `K` kicks. `L` blocks. `R` restarts.

## Required test API

The page exposes this object before the first frame:

```js
window.__hive = {
  ready: true,
  reset() { /* restore the initial state */ },
  state() {
    return {
      phase: "fight" | "win" | "lose",
      player: { x: 0, y: 0, hp: 100, maxHp: 100 },
      enemy: { x: 0, y: 0, hp: 100, maxHp: 100 },
      enemies: [],
      score: 0,
      attacks: 0,
      hits: 0,
      gameOver: false
    };
  }
};
```

`state()` is cheap and side-effect free. It must return the full shape on the
first call, including before enemies spawn, and after `reset()`. `reset()`
restores HP, score, attacks, hits, and all enemies.

## Acceptance

The harness opens the file in Chromium and checks:

- the page loads with no page errors;
- a 2D canvas exists at 960x540;
- `window.__hive.ready` is true and `state()` returns the required fields;
- holding `ArrowRight` moves `player.x` to the right;
- pressing `J` increments `attacks`;
- an attack can damage an enemy (hits up, enemy HP down, or score up);
- `reset()` restores HP and counters;
- the canvas animates between two frames;
- no external network request is made.
{{EXAMPLE_SECTION}}
