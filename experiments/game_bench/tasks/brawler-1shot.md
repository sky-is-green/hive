# 2D brawler — one-shot

You are building a playable game in one file.

**Task.** Build a side-scrolling 2D brawler in the spirit of a simple arcade
beat-'em-up. The player fights three enemies in a neon dojo, with punch and
kick combos, hit sparks, screen shake, health bars, a score, and a win/lose
state with restart.

**Output.** Return exactly one complete `index.html`. No markdown fences, no
commentary before or after. All CSS and JavaScript inline. No external fonts,
images, libraries, modules, or network requests. Use a 2D canvas at
**960x540**.

**Controls.** Arrow keys move; `J` punches; `K` kicks; `L` blocks; `R`
restarts. The game starts automatically; no click or keypress is needed to
begin.

**Required test API.** The page must expose this object before the first frame:

```js
window.__hive = {
  ready: true,
  reset() { /* restore the initial state */ },
  state() {
    return {
      phase: "fight" | "win" | "lose",
      player: { x: 0, y: 0, hp: 100, maxHp: 100 },
      enemy: { x: 0, y: 0, hp: 100, maxHp: 100 },
      enemies: [ /* optional extras */ ],
      score: 0,
      attacks: 0,   // increment when the player starts a punch/kick
      hits: 0,      // increment when an attack damages an enemy
      gameOver: false
    };
  }
};
```

`state()` must be cheap and side-effect free. `reset()` must restore the
initial state, including `score`, `attacks`, `hits`, and all HP.

**One-shot example.** This is a minimal starting point, not the finished
game. Extend it into the brawler described above:

```html
<!doctype html>
<html>
<head><meta charset="utf-8"><title>Brawler</title>
<style>
  html,body{margin:0;height:100%;background:#0b0b12;display:grid;place-items:center}
  canvas{background:#151525}
</style></head>
<body>
<canvas id="game" width="960" height="540"></canvas>
<script>
const canvas = document.getElementById('game');
const ctx = canvas.getContext('2d');
const keys = {};
const state = {
  phase: 'fight',
  player: { x: 120, y: 380, hp: 100, maxHp: 100 },
  enemy:  { x: 760, y: 380, hp: 100, maxHp: 100 },
  enemies: [],
  score: 0, attacks: 0, hits: 0, gameOver: false
};
function reset() {
  state.phase = 'fight';
  state.player = { x: 120, y: 380, hp: 100, maxHp: 100 };
  state.enemy  = { x: 760, y: 380, hp: 100, maxHp: 100 };
  state.score = 0; state.attacks = 0; state.hits = 0; state.gameOver = false;
}
addEventListener('keydown', e => {
  keys[e.code] = true;
  if (e.code === 'KeyJ' || e.code === 'KeyK') state.attacks++;
  if (e.code === 'KeyR') reset();
});
addEventListener('keyup', e => { keys[e.code] = false; });
window.__hive = { ready: true, state: () => state, reset };

function loop() {
  if (keys.ArrowRight) state.player.x = Math.min(900, state.player.x + 4);
  if (keys.ArrowLeft)  state.player.x = Math.max(0, state.player.x - 4);
  ctx.fillStyle = '#151525'; ctx.fillRect(0, 0, 960, 540);
  ctx.fillStyle = '#5eead4'; ctx.fillRect(state.player.x, state.player.y, 48, 96);
  ctx.fillStyle = '#f472b6'; ctx.fillRect(state.enemy.x, state.enemy.y, 48, 96);
  requestAnimationFrame(loop);
}
loop();
</script>
</body>
</html>
```

**Acceptance.** The harness opens the file in Chromium and checks:

- the page loads with no page errors;
- a 2D canvas exists at 960x540;
- `window.__hive.ready` is true and `state()` returns the required fields;
- holding `ArrowRight` moves `player.x` to the right;
- pressing `J` increments `attacks`;
- at least one attack lands: `hits` increases and an enemy's `hp` drops;
- `reset()` restores HP and counters;
- the canvas animates between two frames;
- no external network request is made.

Make it feel like a game, not a rectangle demo: silhouettes, a parallax dojo,
impact sparks, a combo counter, and readable health bars.
