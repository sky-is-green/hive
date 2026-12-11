# 2D brawler — A2 specification

You are building one playable game in one `index.html`. This is a showcase
artifact, not a prototype. The quality bar is deliberate: a rectangle demo, a
single looping GIF, or a game that only satisfies the test API is a failure.

## The game

A side-scrolling neon-dojo brawler. The camera follows the player through a
wide arena. Three enemy archetypes attack in three escalating waves, ending
with a mini-boss. The player has a three-hit punch chain, a kick launcher, a
block, hitstop, knockback, and a combo meter. The game has a title card, a
short control card, a win screen, a lose screen, and a clean restart.

Everything below is required.

## Visual direction

- Deep indigo/black dojo interior with a hot-pink moon, cyan practical lights,
  paper lanterns, wooden beams, and a reflective floor.
- Three parallax layers: distant skyline/moon, mid-ground dojo, foreground
  floor/particles. The camera moves; the layers move at different rates.
- Player and enemies are **articulated silhouettes**, not plain rectangles or
  circles. Draw head, torso, upper/lower arms, and legs. Animate at least idle,
  walk, punch, kick, hit, and KO poses. Use simple 2–4 frame procedural
  animation; no sprite files.
- Impact language: hit sparks, dust puffs, speed lines, a brief white flash,
  screen shake, hitstop, and floating damage numbers. Keep it readable.
- The HUD is part of the composition: player health, enemy health, combo
  counter, score, wave number, and a small control hint. Use crisp text and
  consistent spacing.
- Do not use emoji as art. Do not leave the canvas mostly empty. Do not draw
  the player as a stick figure made of one-pixel lines.

## Readability and palette contract

- The player uses a cyan rim. Enemy rims are fixed and distinct:
  grunt = hot pink, heavy = amber, agile = violet, boss = bone/gold.
  Never give an enemy the player's cyan rim.
- Fighters are at least 120 px tall on the 960x540 canvas and stand on the
  same floor baseline. The camera may follow, but it must not zoom the
  fighters down to tiny silhouettes.
- Use one HUD block on the left for the player, one on the right for the
  current target, and one centered block for wave / score / combo. Do not
  add a second wave/foe block. When there is no target, hide the target
  block; never render a “NO FOE” placeholder.
- During the title and wave cards, show the overlay only. The fight HUD must
  not show stale or empty target panels behind the card.
- The player must be distinguishable from every enemy by both silhouette and
  rim colour, and each enemy archetype must be distinguishable from the
  others.

## Mechanics

- Movement: acceleration and friction, not instant teleporting. Keep the
  player inside the arena and the camera tracking with a dead zone.
- Punch chain: three punches with increasing damage; the third has a stronger
  hit and a wider spark. A kick is slower, launches a little, and can start a
  juggle. Block reduces damage and has a short guard-break window.
- Enemies:
  - **Grunt**: walks in, telegraphs, punches. Low HP.
  - **Heavy**: slower, more HP, armored wind-up, heavy hit.
  - **Agile**: circles, feints, quick jabs, retreats after attacking.
- Waves: 1) three grunts, 2) two grunts + heavy, 3) agile pair + mini-boss.
  Spawn from both sides, with a short “WAVE N” card between waves.
- Win when all waves are cleared. Lose when player HP reaches zero. R restarts
  immediately from any state.
- Game feel: hitstop on impact, screen shake scaled to damage, knockback,
  brief invulnerability after a hit, and a combo timer that decays.

## Audio

Use only the Web Audio API; no external files. Add short procedural sounds for
punch, kick, hit, block, KO, wave start, and win/lose. Browsers require a
gesture before audio can start: create/resume the AudioContext on the first
keydown. The game must remain fully playable if audio is unavailable. Include
a small mute toggle (`M`) and show its state in the HUD.

## Output contract

Return exactly one complete `index.html`. No markdown fences, no commentary
before or after. All CSS and JavaScript inline. No external fonts, images,
libraries, modules, or network requests. Use a 2D canvas at **960x540**.

Controls: arrow keys or A/D move, `J` punch, `K` kick, `L` block, `M` mute,
`R` restart. The game starts automatically after a short title card; input
must work without a click.

The page must expose this object before the first frame:

```js
window.__hive = {
  ready: true,
  reset() { /* restore the initial state */ },
  state() {
    return {
      phase: "title" | "fight" | "wave" | "win" | "lose",
      wave: 1,
      player: { x: 0, y: 0, hp: 100, maxHp: 100, blocking: false },
      enemy: { x: 0, y: 0, hp: 100, maxHp: 100 },
      enemies: [ /* active enemies */ ],
      score: 0,
      combo: 0,
      attacks: 0,   // increment when the player starts a punch/kick
      hits: 0,      // increment when an attack damages an enemy
      gameOver: false
    };
  }
};
```

`state()` must be cheap and side-effect free. It must return the full shape on
the very first call, including during the title card and after `reset()`, even
when no enemies have spawned. Initialise `enemies: []` with the rest of the
state; do not leave `game.enemies` undefined. `reset()` must restore the
initial state, including wave, score, combo, attacks, hits, and all HP.

## Acceptance

The harness opens the file in Chromium and checks:

- the page loads with no page errors;
- the test API is valid before the first enemy spawns and after every reset;
- a 2D canvas exists at 960x540;
- `window.__hive.ready` is true and `state()` returns the required fields;
- holding `ArrowRight` moves `player.x` to the right;
- pressing `J` increments `attacks`;
- at least one attack lands: `hits` increases and an enemy's `hp` drops;
- the first wave can be cleared or damaged in a short play session;
- `reset()` restores HP, wave, score, combo, and counters;
- the canvas animates between two frames;
- no external network request is made.

A human will also score the result on mechanics, level design, art, HUD, QA,
and polish. A passing test with a blank or ugly canvas will not be promoted to
the showcase.

## Implementation guidance

- Use a fixed-timestep update with a capped accumulator; render with
  `requestAnimationFrame`.
- Use a small entity list with simple state machines rather than one giant
  update function.
- Draw in layers: background, parallax, floor, shadows, entities, particles,
  HUD, overlays.
- Keep the first playable frame under one second; the title card should not
  block the test API.
- Prefer a coherent 6–8 colour palette over many gradients.
- Test the actual file in a browser before returning it. Fix obvious runtime
  errors rather than leaving them for the harness.
