# Vertical shooter — zero-shot

You are building a playable game in one file.

**Task.** Build a vertical-scrolling shoot-'em-up in the spirit of an early
arcade shmup. The player's ship moves along the bottom, fires upward, and
survives waves of enemies with simple patterns. Add a score, three lives,
brief invulnerability after a hit, a power-up drop, and a clear game-over with
restart.

**Output.** Return exactly one complete `index.html`. No markdown fences, no
commentary before or after. All CSS and JavaScript inline. No external fonts,
images, libraries, modules, or network requests. Use a 2D canvas at
**960x540**.

**Controls.** Arrow keys move, `J` or `Space` fires, `R` restarts. Firing can
be held; the game starts automatically.

**Style.** Deep-space palette, parallax starfield, crisp ship silhouettes,
small bullet trails, and a compact HUD. Keep the playfield uncluttered.

**Required test API.** The page must expose this object before the first frame:

```js
window.__hive = {
  ready: true,
  reset() { /* restore the initial state */ },
  state() {
    return {
      phase: "play" | "win" | "lose",
      player: { x: 0, y: 0, hp: 3, maxHp: 3 },
      enemy: { x: 0, y: 0, hp: 10, maxHp: 10 },
      enemies: [ /* active enemies */ ],
      score: 0,
      shots: 0,     // increment on every player shot
      hits: 0,      // increment when a shot damages an enemy
      gameOver: false
    };
  }
};
```

`state()` must be cheap and side-effect free. `reset()` must restore lives,
score, shots, hits, and all HP.

**Acceptance.** The harness opens the file in Chromium and checks:

- the page loads with no page errors;
- a 2D canvas exists at 960x540;
- `window.__hive.ready` is true and `state()` returns the required fields;
- holding `ArrowRight` moves `player.x` to the right;
- pressing `J` increments `shots`;
- at least one shot lands: `hits` increases and an enemy's `hp` drops or the
  score rises;
- `reset()` restores lives, score, shots, hits, and HP;
- the canvas animates between two frames;
- no external network request is made.

Make the waves escalate: a few slow targets, then a formation, then a faster
enemy that fires back.
