# Stylised 1v1 fighter — zero-shot

You are building a playable game in one file.

**Task.** Build a stylised but simple 1v1 fighting game in the spirit of an
early-90s arcade fighter. Two silhouetted fighters face each other on a neon
rooftop. The player has punch, kick, and block; the opponent has a simple
reactive AI. Best of three rounds, 60-second timer, health bars, hitstun,
knockback, KO, and restart.

**Output.** Return exactly one complete `index.html`. No markdown fences, no
commentary before or after. All CSS and JavaScript inline. No external fonts,
images, libraries, modules, or network requests. Use a 2D canvas at
**960x540**.

**Controls.** `A`/`D` move, `W` jumps, `J` punches, `K` kicks, `L` blocks,
`R` restarts. The game starts automatically; no click or keypress is needed to
begin.

**Style.** A limited palette (deep blue, hot pink, cyan, warm white), parallax
city skyline, scanlines, dust particles, and a clean upper HUD. Keep it
readable at a glance: two fighters, two health bars, a round timer, and a
round counter.

**Required test API.** The page must expose this object before the first frame:

```js
window.__hive = {
  ready: true,
  reset() { /* restore the initial state */ },
  state() {
    return {
      phase: "fight" | "ko" | "win" | "lose" | "round-over",
      round: 1,
      timer: 60,
      player: { x: 0, y: 0, hp: 100, maxHp: 100 },
      enemy: { x: 0, y: 0, hp: 100, maxHp: 100 },
      score: 0,
      attacks: 0,   // increment when the player starts a punch/kick
      hits: 0,      // increment when an attack damages the opponent
      gameOver: false
    };
  }
};
```

`state()` must be cheap and side-effect free. `reset()` must restore the
initial state, including `score`, `attacks`, `hits`, `round`, `timer`, and all
HP.

**Acceptance.** The harness opens the file in Chromium and checks:

- the page loads with no page errors;
- a 2D canvas exists at 960x540;
- `window.__hive.ready` is true and `state()` returns the required fields;
- holding `D` moves `player.x` to the right;
- pressing `J` increments `attacks`;
- at least one attack lands: `hits` increases and the opponent's `hp` drops;
- `reset()` restores HP, round, timer, and counters;
- the canvas animates between two frames;
- no external network request is made.

Make the AI feel alive: it should approach, retreat, block sometimes, and
punish whiffs, without becoming unbeatable.
