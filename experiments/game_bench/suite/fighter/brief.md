# 1v1 fighter

Build a playable stylised 1v1 fighting game in one `index.html`. Two fighters
face each other. The player has punch, kick, and block; the opponent has a
simple reactive AI. Best of three rounds, a 60-second timer, health bars,
knockback, KO, and restart.

## Output

Return exactly one complete `index.html`. No markdown fences or commentary.
All CSS and JavaScript inline. No external fonts, images, libraries, modules,
or network requests. Use a 2D canvas at **960x540**. The game starts
automatically.

## Controls

`A`/`D` move. `W` jumps. `J` punches. `K` kicks. `L` blocks. `R` restarts.

## Required test API

The page exposes this object before the first frame:

```js
window.__hive = {
  ready: true,
  reset() { /* restore the initial state */ },
  state() {
    return {
      phase: "fight" | "round-over" | "win" | "lose",
      round: 1,
      timer: 60,
      player: { x: 0, y: 0, hp: 100, maxHp: 100 },
      enemy: { x: 0, y: 0, hp: 100, maxHp: 100 },
      score: 0,
      attacks: 0,
      hits: 0,
      gameOver: false
    };
  }
};
```

`state()` is cheap and side-effect free. `reset()` restores HP, round, timer,
score, attacks, and hits.

## Acceptance

The harness opens the file in Chromium and checks:

- the page loads with no page errors;
- a 2D canvas exists at 960x540;
- `window.__hive.ready` is true and `state()` returns the required fields;
- holding `D` moves `player.x` to the right;
- pressing `J` increments `attacks`;
- an attack can damage the opponent (hits up or enemy HP down);
- `reset()` restores HP, round, timer, and counters;
- the canvas animates between two frames;
- no external network request is made.
{{EXAMPLE_SECTION}}
